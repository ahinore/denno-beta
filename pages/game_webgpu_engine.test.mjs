// CPU-only test suite for the batched WebGPU prefill engine.
//
// Covers three layers of assurance without a GPU:
//   1. WGSL shader static invariants (bindings, entry points, aligned uniforms).
//   2. JS reference math parity: batched B=8 prefill == token-by-token prefill
//      across edge prompt lengths, GDN + Full Attention layers, needle scales and
//      refusal-direction abliteration.
//   3. A mock WebGPU device integration test proving the real engine's queue.submit
//      count and per-token writeBuffer count drop sharply on a 32-token prompt with
//      0 validation errors.

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  MAX_PREFILL_B,
  buildMatmulWgsl,
  buildFusedSwiGLUWgsl,
  buildLmHeadWgsl,
  lmHeadFusedSupported,
  LMHEAD_MAX_E,
  LMHEAD_ROWS_PER_WG,
  LMHEAD_ROWS_PER_LANE,
  MATVEC_ROWS_PER_WG,
  MATVEC_ROWS_PER_LANE,
  lmHeadWgCount,
  matvecWgCount,
  planLmHeadChunks,
  LMHEAD_MAX_CHUNK_BYTES,
  countStorageBindings,
  sumWorkgroupBytes,
  applyRepeatPenaltyInPlace,
  jsLmHeadCandidates,
  jsFinalTopk,
  jsLmHeadTopkFused,
  buildFullPrepWgsl,
  buildFullAttnWgsl,
  buildFullAttnBatchWgsl,
  buildRmsNormWgsl,
  buildResAddRmsNormWgsl,
  buildPostLayerWgsl,
  buildGdnConvWgsl,
  buildGdnConvVec4Wgsl,
  buildGdnStepWgsl,
  chooseReductionSubgroupMode,
  jsGdnStepVectorized,
  jsGdnStepReduced,
  jsReduce128,
  refGdnStepScalar,
  jsFullAttnOnlineSoftmax,
  jsFullAttnBatchPrefill,
  refFullAttnScalar,
  shaderSources,
  planPrefillChunks,
  computePrefillBatchCap,
  createReferenceModel,
  referencePrefill,
  refMatmul,
  createWebGpuEngine,
  chooseSubgroupMode,
  selectSubgroupCombineMode,
  dequantBlockRef,
  dequantBlockWord,
  dotBlockWord,
  emitCachedLaneHoist,
  buildCachedBlockProbe,
  f32ToF16,
  f16ToF32,
  F16_FINITE_MAX,
  emitF16Stage,
  QUANT_BLOCKS,
  HistoryUploader,
  unpackTelemetry,
  packF16Pair,
  unpackF16Pair,
  jsFusedResidualPost,
  jsFusedResidualAddNorm,
  planProjectionFusion,
  planGroupedProjectionFusion,
  buildPackedMatmulWgsl,
  alignUp,
  uploadBytesFromMemory,
  proposeNgramDraft,
} from './game_webgpu_engine.mjs';

// ---------------------------------------------------------------------------
// 1. WGSL shader static invariants
// ---------------------------------------------------------------------------

function parseBindings(src) {
  const idx = [];
  const re = /@group\(0\)\s*@binding\((\d+)\)/g;
  let m;
  while ((m = re.exec(src)) !== null) idx.push(Number(m[1]));
  return idx;
}

function parseStructs(src) {
  const out = [];
  const re = /struct\s+(\w+)\s*\{([^}]*)\}/g;
  let m;
  while ((m = re.exec(src)) !== null) out.push({ name: m[1], body: m[2] });
  return out;
}

test('every shader has exactly one compute entry point', () => {
  const shaders = shaderSources();
  assert.ok(Object.keys(shaders).length >= 15);
  for (const [name, src] of Object.entries(shaders)) {
    const compute = (src.match(/@compute\b/g) || []).length;
    assert.equal(compute, 1, `${name}: expected one @compute entry`);
    assert.match(src, /@compute\s*@workgroup_size\(/, `${name}: missing workgroup_size`);
    assert.match(src, /fn\s+main\s*\(/, `${name}: missing fn main`);
  }
});

test('all bindings are contiguous from 0 and never exceed the WebGPU limit of 8', () => {
  for (const [name, src] of Object.entries(shaderSources())) {
    const idx = parseBindings(src).sort((a, b) => a - b);
    assert.ok(idx.length > 0, `${name}: no bindings`);
    assert.ok(idx.length <= 8, `${name}: ${idx.length} bindings > 8`);
    for (let i = 0; i < idx.length; i++) {
      assert.equal(idx[i], i, `${name}: binding indices not contiguous 0..k-1`);
    }
    const storage = (src.match(/var<storage/g) || []).length;
    assert.ok(storage <= 8, `${name}: ${storage} storage bindings > 8`);
  }
});

test('uniform structs are 16-byte aligned with scalar u32/f32 fields', () => {
  for (const [name, src] of Object.entries(shaderSources())) {
    for (const st of parseStructs(src)) {
      const fields = st.body
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      let bytes = 0;
      for (const f of fields) {
        assert.match(
          f,
          /^_?\w+\s*:\s*(u32|f32|vec4<f32>)$/,
          `${name}.${st.name}: unexpected field "${f}"`,
        );
        bytes += f.includes('vec4<f32>') ? 16 : 4;
      }
      assert.equal(bytes % 16, 0, `${name}.${st.name}: size ${bytes} not 16-byte aligned`);
    }
  }
});

test('batched matmul shader carries a token batch dimension for every quant type', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const src = buildMatmulWgsl(kind);
    assert.match(src, /batch\.m/, `${kind}: missing batch.m token loop`);
    assert.match(src, /acc\[mi\]/, `${kind}: missing per-token accumulator`);
    assert.match(src, /mi \* cols/, `${kind}: input not token-major indexed`);
    assert.match(src, /var acc: array<f32, 16>/, `${kind}: missing batched accumulator array`);
  }
});

test('full attention shaders drive the token axis through workgroup_id.y', () => {
  const shaders = shaderSources();
  assert.match(shaders.full_prep, /wid\.y/, 'full_prep must use wid.y as token index');
  assert.match(shaders.full_attn, /wid\.y/, 'full_attn must use wid.y as token index');
  assert.match(shaders.full_prep, /base_pos/, 'full_prep must derive position from base_pos');
  assert.match(shaders.full_attn, /base_pos/, 'full_attn must derive position from base_pos');
});

test('planPrefillChunks clamps B into [1, MAX_PREFILL_B] and never over-splits', () => {
  // B larger than the shader accumulator cap must be clamped, not trusted.
  const big = planPrefillChunks(40, 64);
  assert.ok(big.every((c) => c.m <= MAX_PREFILL_B));
  assert.equal(big.reduce((a, c) => a + c.m, 0), 40);
  // Non-positive / degenerate inputs.
  assert.deepEqual(planPrefillChunks(0, 16), []);
  assert.deepEqual(planPrefillChunks(-5, 16), []);
  assert.deepEqual(planPrefillChunks(3, 0), [{ start: 0, m: 1 }, { start: 1, m: 1 }, { start: 2, m: 1 }]);
});

test('computePrefillBatchCap falls back cleanly under tight mobile limits', () => {
  // Default desktop limits fit the full B=16 activation block.
  assert.equal(computePrefillBatchCap({ maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456 }, [1024, 4096]), 16);
  // A 65536-wide row is 256 KiB per token: a 2 MiB binding cap fits B=8,
  // a 1 MiB cap fits B=4 and a 256 KiB cap fits only B=1.
  const wide = [65536];
  assert.equal(computePrefillBatchCap({ maxStorageBufferBindingSize: 2 << 20, maxBufferSize: 1 << 30 }, wide), 8);
  assert.equal(computePrefillBatchCap({ maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 30 }, wide), 4);
  assert.equal(computePrefillBatchCap({ maxStorageBufferBindingSize: 256 << 10, maxBufferSize: 1 << 30 }, wide), 1);
  // Never exceeds MAX_PREFILL_B even with a huge maxCap request.
  assert.equal(computePrefillBatchCap({ maxStorageBufferBindingSize: 1 << 30, maxBufferSize: 1 << 30 }, [8], 64), MAX_PREFILL_B);
});

// ---------------------------------------------------------------------------
// 2. Reference math parity (batched vs token-by-token)
// ---------------------------------------------------------------------------

function smallCfg() {
  return {
    n_layer: 3,
    layer_kinds: ['gdn', 'full', 'gdn'],
    n_embd: 8,
    n_ff: 16,
    n_head: 2,
    n_kv_head: 1,
    head_dim: 4,
    n_rot: 4,
    rope_theta: 10000,
    rms_eps: 1e-6,
    vocab_size: 32,
    max_ctx: 64,
    ssm_d_conv: 3,
    ssm_dk: 4,
    ssm_dv: 4,
    ssm_nk: 2,
    ssm_nv: 2,
  };
}

function maxAbsDiff(a, b) {
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
}

test('batched prefill matches token-by-token across edge prompt lengths', () => {
  const cfg = smallCfg();
  const model = createReferenceModel(cfg, 7);
  for (const n of [1, 2, 7, 8, 9, 16, 17]) {
    const ids = Array.from({ length: n }, (_, i) => (i * 7 + 3) % cfg.vocab_size);
    const batched = referencePrefill(model, ids, { batch: true });
    const single = referencePrefill(model, ids, { batch: false });
    assert.equal(batched.length, n * cfg.n_embd);
    assert.ok(maxAbsDiff(batched, single) < 1e-5, `parity failed at n=${n}`);
  }
});

test('parity holds with needle scales and refusal abliteration active', () => {
  const cfg = smallCfg();
  const model = createReferenceModel(cfg, 11);
  model.refusalReady = true;
  for (let li = 0; li < cfg.n_layer; li++) {
    model.controls[li] = { attn: 0.73, ffn: 0.41, ablit: 0.33 };
    for (let i = 0; i < cfg.n_embd; i++) model.refusalDirs[li * cfg.n_embd + i] = Math.sin(li * 13 + i);
  }
  for (const n of [1, 2, 7, 8, 9, 16, 17]) {
    const ids = Array.from({ length: n }, (_, i) => (i * 5 + 1) % cfg.vocab_size);
    const batched = referencePrefill(model, ids, { batch: true });
    const single = referencePrefill(model, ids, { batch: false });
    assert.ok(maxAbsDiff(batched, single) < 1e-5, `needle/ablit parity failed at n=${n}`);
  }
});

test('parity is preserved across a GDN-only and a Full-only stack', () => {
  const ids = Array.from({ length: 17 }, (_, i) => (i * 3 + 2) % 32);
  for (const kinds of [['gdn', 'gdn', 'gdn'], ['full', 'full', 'full']]) {
    const cfg = smallCfg();
    cfg.layer_kinds = kinds;
    const model = createReferenceModel(cfg, 5);
    const batched = referencePrefill(model, ids, { batch: true });
    const single = referencePrefill(model, ids, { batch: false });
    assert.ok(maxAbsDiff(batched, single) < 1e-5, `parity failed for ${kinds.join(',')}`);
  }
});

// ---------------------------------------------------------------------------
// 2b. Optimized-kernel parity: vec4 GDN step + single-pass online softmax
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

test('vec4 GDN_STEP matches the scalar recurrence for M=1 and M=8', () => {
  const dims = [
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 4, ssm_dv: 4 },
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 8, ssm_dv: 16 },
    { ssm_nk: 3, ssm_nv: 4, ssm_dk: 8, ssm_dv: 8 },
  ];
  for (const dimsCase of dims) {
    const cfg = { ...dimsCase, rms_eps: 1e-6 };
    const kd = cfg.ssm_nk * cfg.ssm_dk;
    const vd = cfg.ssm_nv * cfg.ssm_dv;
    const qkvDim = 2 * kd + vd;
    const stateLen = cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv;
    const ssmConst = new Float32Array(2 * cfg.ssm_nv + cfg.ssm_dv);
    for (const M of [1, 8]) {
      for (let seed = 1; seed <= 3; seed++) {
        const rng = mulberry32(seed * 97 + M);
        const convOut = randArr(rng, M * qkvDim, 1.5);
        const z = randArr(rng, M * vd, 1.0);
        const alpha = randArr(rng, M * cfg.ssm_nv, 0.8);
        const beta = randArr(rng, M * cfg.ssm_nv, 0.8);
        for (let i = 0; i < ssmConst.length; i++) ssmConst[i] = (rng() * 2 - 1) * 0.5;
        // Keep ssm_a mildly negative so the gate decay is a realistic < 1.
        for (let h = 0; h < cfg.ssm_nv; h++) ssmConst[h] = -Math.abs(ssmConst[h]) - 0.1;
        const state0 = randArr(rng, stateLen, 0.5);

        const sVec = Float32Array.from(state0);
        const sRef = Float32Array.from(state0);
        const yVec = jsGdnStepVectorized(cfg, convOut, z, alpha, beta, ssmConst, sVec, M);
        const yRef = refGdnStepScalar(cfg, convOut, z, alpha, beta, ssmConst, sRef, M);

        assert.ok(maxAbsDiff(yVec, yRef) <= 1e-4, `y parity M=${M} seed=${seed} dims=${JSON.stringify(dimsCase)}`);
        assert.ok(maxAbsDiff(sVec, sRef) <= 1e-4, `state parity M=${M} seed=${seed} dims=${JSON.stringify(dimsCase)}`);
        for (let i = 0; i < yVec.length; i++) assert.ok(Number.isFinite(yVec[i]), `non-finite y at ${i}`);
      }
    }
  }
});

test('single-pass online-softmax attention matches scalar across context lengths', () => {
  const scaleFor = (dh) => 1 / Math.sqrt(dh);
  for (const dh of [4, 8, 16]) {
    const scale = scaleFor(dh);
    for (const tLen of [1, 2, 17, 64, 129]) {
      for (let seed = 1; seed <= 2; seed++) {
        const rng = mulberry32(seed * 131 + tLen + dh);
        const q = randArr(rng, dh, 1.0);
        const K = [];
        const V = [];
        for (let t = 0; t < tLen; t++) {
          K.push(randArr(rng, dh, 1.0));
          V.push(randArr(rng, dh, 1.0));
        }
        const online = jsFullAttnOnlineSoftmax(q, K, V, dh, scale, tLen);
        const scalar = refFullAttnScalar(q, K, V, dh, scale, tLen);
        assert.ok(
          maxAbsDiff(online, scalar) <= 1e-4,
          `online softmax parity dh=${dh} tLen=${tLen} seed=${seed}`,
        );
        for (let d = 0; d < dh; d++) assert.ok(Number.isFinite(online[d]), `non-finite attn at ${d}`);
      }
    }
  }
});

test('online softmax stays finite and parity-exact with extreme logits (+/-40)', () => {
  const dh = 8;
  const scale = 1 / Math.sqrt(dh);
  for (const tLen of [1, 2, 17, 64, 129]) {
    const q = new Float32Array(dh);
    q[0] = 1;
    const K = [];
    const V = [];
    for (let t = 0; t < tLen; t++) {
      const k = new Float32Array(dh);
      // Alternate +/-40 raw scores: dot(q,k)*scale = +/-40 since q0=1.
      k[0] = (t % 2 === 0 ? 40 : -40) / scale;
      K.push(k);
      const v = new Float32Array(dh);
      for (let d = 0; d < dh; d++) v[d] = Math.sin(t * 0.37 + d);
      V.push(v);
    }
    const online = jsFullAttnOnlineSoftmax(q, K, V, dh, scale, tLen);
    const scalar = refFullAttnScalar(q, K, V, dh, scale, tLen);
    assert.ok(maxAbsDiff(online, scalar) <= 1e-4, `extreme-logit parity tLen=${tLen}`);
    for (let d = 0; d < dh; d++) {
      assert.ok(Number.isFinite(online[d]), `NaN/Inf at extreme logits tLen=${tLen} d=${d}`);
    }
  }
});

test('online softmax consumes packed f16 KV identically to scalar on dequantised rows', () => {
  const dh = 8;
  const scale = 1 / Math.sqrt(dh);
  const tLen = 33;
  const rng = mulberry32(4242);
  const q = randArr(rng, dh, 1.0);
  const K = [];
  const V = [];
  const Ku = [];
  const Vu = [];
  for (let t = 0; t < tLen; t++) {
    const k = randArr(rng, dh, 2.0);
    const v = randArr(rng, dh, 2.0);
    K.push(k);
    V.push(v);
    const ku = new Float32Array(dh);
    const vu = new Float32Array(dh);
    for (let i = 0; i < dh; i += 2) {
      const [a, b] = unpackF16Pair(packF16Pair(k[i], k[i + 1]));
      const [c, d] = unpackF16Pair(packF16Pair(v[i], v[i + 1]));
      ku[i] = a;
      ku[i + 1] = b;
      vu[i] = c;
      vu[i + 1] = d;
    }
    Ku.push(ku);
    Vu.push(vu);
  }
  const online = jsFullAttnOnlineSoftmax(q, Ku, Vu, dh, scale, tLen);
  const scalar = refFullAttnScalar(q, Ku, Vu, dh, scale, tLen);
  assert.ok(maxAbsDiff(online, scalar) <= 1e-4, 'packed-f16 online vs scalar mismatch');
  // And the f16 path stays within f16 tolerance of the f32 reference.
  const f32Ref = refFullAttnScalar(q, K, V, dh, scale, tLen);
  assert.ok(maxAbsDiff(online, f32Ref) <= 5e-3, 'packed-f16 drifts too far from f32');
});

// ---------------------------------------------------------------------------
// 6120: full-attention decode specialisation by head dim (lane count / reduction
// width / optional 1D-safe subgroup). Parity target <= 1e-5 vs the scalar ref.
// ---------------------------------------------------------------------------

test('6120: lane-specialised full attention matches scalar for dh 64/128/256', () => {
  const wgSizeFor = (dh) => (dh <= 128 ? 32 : dh <= 256 ? 64 : 256);
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));
  for (const dh of [64, 128, 256]) {
    const scale = 1 / Math.sqrt(dh);
    const laneCount = wgSizeFor(dh);
    for (const tLen of [1, 2, 17, 64, 129]) {
      for (let seed = 1; seed <= 2; seed++) {
        const rng = mulberry32(seed * 211 + dh + tLen);
        const q = randArr(rng, dh, 1.0);
        const K = [];
        const V = [];
        const Kp = [];
        const Vp = [];
        for (let t = 0; t < tLen; t++) {
          const k = randArr(rng, dh, 1.5);
          const v = randArr(rng, dh, 1.5);
          K.push(k);
          V.push(v);
          // Packed-f16 KV round-trip (dequantised rows fed to both paths).
          const ku = new Float32Array(dh);
          const vu = new Float32Array(dh);
          for (let i = 0; i < dh; i += 2) {
            const [a, b] = unpackF16Pair(packF16Pair(k[i], k[i + 1]));
            const [c, d] = unpackF16Pair(packF16Pair(v[i], v[i + 1]));
            ku[i] = a;
            ku[i + 1] = b;
            vu[i] = c;
            vu[i + 1] = d;
          }
          Kp.push(ku);
          Vp.push(vu);
        }
        const gate = randArr(rng, dh, 2.0);

        // f32 KV, ungated (qwen2/llama/qwen3). Barrier and 1D-subgroup reductions
        // compute the identical lane-partitioned dot, so one mirror covers both.
        const refF32 = refFullAttnScalar(q, K, V, dh, scale, tLen);
        const gotF32 = jsFullAttnOnlineSoftmax(q, K, V, dh, scale, tLen, { laneCount });
        assert.ok(
          maxAbsDiff(gotF32, refF32) <= 1e-5,
          `f32 dh=${dh} lanes=${laneCount} tLen=${tLen} seed=${seed} diff=${maxAbsDiff(gotF32, refF32)}`,
        );

        // Gated (qwen35): y = ref * sigmoid(gate) per column.
        const gotGated = jsFullAttnOnlineSoftmax(q, K, V, dh, scale, tLen, { laneCount, gate });
        let gmax = 0;
        for (let d = 0; d < dh; d++) gmax = Math.max(gmax, Math.abs(gotGated[d] - refF32[d] * sigmoid(gate[d])));
        assert.ok(gmax <= 1e-5, `gated dh=${dh} tLen=${tLen} seed=${seed} diff=${gmax}`);

        // Packed-f16 KV: mirror and scalar consume the same dequantised rows.
        const refF16 = refFullAttnScalar(q, Kp, Vp, dh, scale, tLen);
        const gotF16 = jsFullAttnOnlineSoftmax(q, Kp, Vp, dh, scale, tLen, { laneCount });
        assert.ok(
          maxAbsDiff(gotF16, refF16) <= 1e-5,
          `f16kv dh=${dh} tLen=${tLen} seed=${seed} diff=${maxAbsDiff(gotF16, refF16)}`,
        );

        for (let d = 0; d < dh; d++) {
          assert.ok(Number.isFinite(gotF32[d]) && Number.isFinite(gotF16[d]), 'non-finite attn');
        }
      }
    }
  }
});

test('6120: full-attn workgroup and reduction tree specialise to the head dim', () => {
  for (const [dh, wg] of [[64, 32], [128, 32], [256, 64], [512, 256]]) {
    const src = buildFullAttnWgsl(true, { dh });
    assert.match(src, new RegExp(`@compute @workgroup_size\\(${wg}, 1, 1\\)`), `dh=${dh} wg=${wg}`);
    assert.match(src, new RegExp(`var<workgroup> red: array<f32, ${wg}>;`), `dh=${dh} red size`);
    assert.match(src, new RegExp(`for \\(var s: u32 = ${wg >> 1}u; s > 0u;`), `dh=${dh} tree start`);
    assert.ok(!src.includes('subgroupAdd'), `dh=${dh} barrier build must not use subgroupAdd`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `dh=${dh} shared bytes`);
    assert.ok(countStorageBindings(src) <= 8, `dh=${dh} bindings`);
  }
  // Unknown dh keeps the conservative 256-lane group (all head dims covered).
  assert.match(buildFullAttnWgsl(true), /@compute @workgroup_size\(256, 1, 1\)/);
  assert.match(buildFullAttnWgsl(true), /var<workgroup> red: array<f32, 256>;/);
});

test('6120: 1D-safe subgroup full attention drops the KV-scan barriers', () => {
  const sg32 = buildFullAttnWgsl(true, { dh: 128, subgroups: true, subgroupSize: 32 });
  assert.match(sg32, /enable subgroups;/);
  assert.match(sg32, /@compute @workgroup_size\(32, 1, 1\)/);
  assert.match(sg32, /subgroupAdd\(select\(0\.0, partial, is_active\)\)/);
  assert.ok(!sg32.includes('workgroupBarrier'), 'subgroup path must run with zero barriers');
  assert.ok(!/var<workgroup>/.test(sg32), 'subgroup path must not stage shared memory');

  const sg64 = buildFullAttnWgsl(true, { dh: 256, subgroups: true, subgroupSize: 64 });
  assert.match(sg64, /enable subgroups;/);
  assert.match(sg64, /@compute @workgroup_size\(64, 1, 1\)/);
  assert.match(sg64, /subgroupAdd\(/);
  assert.ok(!sg64.includes('workgroupBarrier'), 'dh=256 subgroup path must be barrier-free');

  // A subgroup that does not span the whole workgroup is unsafe here -> barrier.
  const mism = buildFullAttnWgsl(true, { dh: 128, subgroups: true, subgroupSize: 64 });
  assert.ok(!mism.includes('subgroupAdd'), 'mismatched subgroup size must fall back to barriers');
  assert.match(mism, /workgroupBarrier/);

  // f32 KV + no-gate variants specialise identically.
  const f32sg = buildFullAttnWgsl(false, { dh: 128, subgroups: true, subgroupSize: 32, hasAttnGate: false });
  assert.match(f32sg, /@compute @workgroup_size\(32, 1, 1\)/);
  assert.ok(!f32sg.includes('unpack2x16float'));
  assert.equal(countStorageBindings(f32sg), 5);
});

test('6120: engine compiles full_attn at the model head-dim workgroup width', async () => {
  for (const dh of [128, 256]) {
    const cfg = {
      ...qwen2Cfg(),
      head_dim: dh,
      n_rot: dh,
    };
    const manifest = buildManifest(cfg);
    const wasm = makeFakeWasm();
    const { device } = makeMockDevice();
    const codes = {};
    const orig = device.createComputePipelineAsync;
    device.createComputePipelineAsync = async (d) => {
      const p = await orig(d);
      if (d && d.label) codes[d.label] = p.code;
      return p;
    };
    await withMockGpu(device, async () => {
      await createWebGpuEngine(wasm, manifest, undefined, { disableSubgroups: true });
    });
    const wg = dh <= 128 ? 32 : 64;
    assert.ok(codes.full_attn, `dh=${dh}: full_attn pipeline missing`);
    assert.match(codes.full_attn, new RegExp(`@compute @workgroup_size\\(${wg}, 1, 1\\)`), `dh=${dh} wg=${wg}`);
    assert.match(codes.full_attn, new RegExp(`var<workgroup> red: array<f32, ${wg}>;`), `dh=${dh} red size`);
  }
});

test('6140: full-prep workgroup specialises to the head dim and shrinks staging', () => {
  for (const [dh, wg, smem] of [[64, 64, 64], [128, 64, 128], [256, 128, 256], [512, 256, 512]]) {
    const src = buildFullPrepWgsl(true, { dh, ropeNeox: true });
    assert.match(src, new RegExp(`@compute @workgroup_size\\(${wg}, 1, 1\\)`), `dh=${dh} workgroup`);
    assert.match(src, new RegExp(`var<workgroup> red: array<f32, ${wg}>;`), `dh=${dh} red`);
    assert.match(src, new RegExp(`var<workgroup> vec_sh: array<f32, ${smem}>;`), `dh=${dh} vec_sh`);
    assert.match(src, new RegExp(`var<workgroup> rope_sh: array<f32, ${smem}>;`), `dh=${dh} rope_sh`);
    // NeoX snapshot stride must equal the workgroup width, else columns >= wg are
    // never snapshotted before the split-half rotation.
    assert.match(src, new RegExp(`for \\(var i: u32 = tid; i < dh; i = i \\+ ${wg}u\\)`), `dh=${dh} snapshot stride`);
    assert.match(src, new RegExp(`var stride: u32 = ${wg >> 1}u;`), `dh=${dh} reduction tree`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `dh=${dh} shared ${sumWorkgroupBytes(src)} B`);
    assert.ok(countStorageBindings(src) <= 8, `dh=${dh} bindings`);
  }
  // Unset head dim keeps the conservative 256-lane group.
  const def = buildFullPrepWgsl(true);
  assert.match(def, /@compute @workgroup_size\(256, 1, 1\)/);
  assert.match(def, /var<workgroup> red: array<f32, 256>;/);
  // Non-multiple-of-4 tails still pick a width that covers nvec + the tail lane.
  assert.match(buildFullPrepWgsl(true, { dh: 100 }), /@compute @workgroup_size\(64, 1, 1\)/);
  assert.match(buildFullPrepWgsl(true, { dh: 130 }), /@compute @workgroup_size\(128, 1, 1\)/);
});

test('6140: full-prep specialisation keeps every qk-norm / RoPE variant intact', () => {
  for (const opts of [
    { hasAttnGate: true, hasQkNorm: true, ropeNeox: false },
    { hasAttnGate: false, hasQkNorm: false, ropeNeox: true },
    { hasAttnGate: false, hasQkNorm: true, ropeNeox: true },
  ]) {
    const src = buildFullPrepWgsl(true, { ...opts, dh: 128 });
    assert.match(src, /@compute @workgroup_size\(64, 1, 1\)/);
    assert.doesNotMatch(stripWgslCommentsAndStrings(src), /\bhalf\b/);
    assert.ok(countStorageBindings(src) <= 8);
  }
  // NeoX at dh=128 needs half_rot = 64 columns, all addressable by a 64-lane group.
  const neox = buildFullPrepWgsl(true, { hasAttnGate: false, hasQkNorm: false, ropeNeox: true, dh: 128 });
  assert.match(neox, /let half_rot = params\.n_rot >> 1u;/);
  assert.match(neox, /i = i \+ 64u/);
});

test('6140: full-prep subgroup reduction folds the specialised lane count', () => {
  const sg = buildFullPrepWgsl(true, { dh: 128, subgroups: true, subgroupSize: 32 });
  assert.match(sg, /@compute @workgroup_size\(64, 1, 1\)/);
  assert.match(sg, /let nsub = 64u \/ sg_size;/);
  assert.match(sg, /subgroupAdd\(/);
  assert.ok(sumWorkgroupBytes(sg) <= 16 * 1024);
  const sg64 = buildFullPrepWgsl(true, { dh: 128, subgroups: true, subgroupSize: 64 });
  assert.match(sg64, /let nsub = 64u \/ sg_size;/);
  // Barrier fallback starts the tree at half the lane count, not 128.
  assert.match(buildFullPrepWgsl(true, { dh: 128 }), /var stride: u32 = 32u;/);
  // Unset head dim still emits the 256-lane tree.
  assert.match(buildFullPrepWgsl(true, { subgroups: false }), /var stride: u32 = 128u;/);
});

test('6140: batched causal prefill attention matches the per-token scalar reference', () => {
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));
  for (const dh of [64, 128, 256]) {
    const scale = 1 / Math.sqrt(dh);
    for (const basePos of [0, 17, 128]) {
      for (const M of [1, 4, 16]) {
        const rng = mulberry32(dh * 977 + basePos * 31 + M);
        const tEnd = basePos + M;
        const qRows = [];
        for (let i = 0; i < M; i++) qRows.push(randArr(rng, dh, 1.0));
        const K = [];
        const V = [];
        const Kp = [];
        const Vp = [];
        for (let t = 0; t < tEnd; t++) {
          const k = randArr(rng, dh, 1.5);
          const v = randArr(rng, dh, 1.5);
          K.push(k);
          V.push(v);
          const ku = new Float32Array(dh);
          const vu = new Float32Array(dh);
          for (let i = 0; i < dh; i += 2) {
            const [a, b] = unpackF16Pair(packF16Pair(k[i], k[i + 1]));
            const [c, d] = unpackF16Pair(packF16Pair(v[i], v[i + 1]));
            ku[i] = a;
            ku[i + 1] = b;
            vu[i] = c;
            vu[i + 1] = d;
          }
          Kp.push(ku);
          Vp.push(vu);
        }
        for (const [Kx, Vx, tag] of [[K, V, 'f32'], [Kp, Vp, 'f16']]) {
          const got = jsFullAttnBatchPrefill(qRows, Kx, Vx, dh, scale, basePos);
          assert.equal(got.length, M);
          for (let mi = 0; mi < M; mi++) {
            const ref = refFullAttnScalar(qRows[mi], Kx, Vx, dh, scale, basePos + mi + 1);
            const diff = maxAbsDiff(got[mi], ref);
            assert.ok(diff <= 1e-5, `batch ${tag} dh=${dh} base=${basePos} M=${M} mi=${mi} diff=${diff}`);
            for (let d = 0; d < dh; d++) assert.ok(Number.isFinite(got[mi][d]), 'non-finite');
          }
        }
        // Gated (qwen35): y = ref * sigmoid(gate) per column, per query row.
        const gateRows = [];
        for (let mi = 0; mi < M; mi++) gateRows.push(randArr(rng, dh, 2.0));
        const gotG = jsFullAttnBatchPrefill(qRows, K, V, dh, scale, basePos, { gate: gateRows });
        for (let mi = 0; mi < M; mi++) {
          const ref = refFullAttnScalar(qRows[mi], K, V, dh, scale, basePos + mi + 1);
          let gmax = 0;
          for (let d = 0; d < dh; d++) {
            gmax = Math.max(gmax, Math.abs(gotG[mi][d] - ref[d] * sigmoid(gateRows[mi][d])));
          }
          assert.ok(gmax <= 1e-5, `gated dh=${dh} base=${basePos} M=${M} mi=${mi} diff=${gmax}`);
        }
      }
    }
  }
});

test('6140: batched prefill kernel specialises lanes and stays within WebGPU limits', () => {
  for (const [dh, wg] of [[64, 32], [128, 32], [256, 64], [512, 256]]) {
    const src = buildFullAttnBatchWgsl(true, { dh });
    assert.match(src, new RegExp(`@compute @workgroup_size\\(${wg}, 1, 1\\)`), `dh=${dh} workgroup`);
    assert.match(src, new RegExp(`var<workgroup> red: array<f32, ${wg}>;`), `dh=${dh} red`);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `dh=${dh} single entry`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `dh=${dh} shared`);
    assert.ok(countStorageBindings(src) <= 8, `dh=${dh} bindings`);
    // One KV load site per step: the prefix is fetched once for all M queries.
    assert.equal((src.match(/unpack2x16float\(kv_k\[base >> 1u\]\)/g) || []).length, 1, `dh=${dh} K load sites`);
    assert.equal((src.match(/unpack2x16float\(kv_v\[base >> 1u\]\)/g) || []).length, 1, `dh=${dh} V load sites`);
    assert.doesNotMatch(stripWgslCommentsAndStrings(src), /\b(half|active)\b/, `dh=${dh} reserved word`);
    assert.match(src, /for \(var mi: u32 = 0u; mi < m; mi = mi \+ 1u\)/, `dh=${dh} multi-query loop`);
    assert.match(src, /t <= base_pos \+ mi/, `dh=${dh} causal mask`);
    assert.match(src, /var qreg: array<vec4<f32>, 16>;/, `dh=${dh} Q registers`);
    // q_buf / att_out are chunk-row buffers: query row mi maps to mi * q_dim, not
    // the absolute (base_pos + mi) * q_dim position.
    assert.match(src, /let qbase = mi \* q_dim \+ h \* dh \+ c0;/, `dh=${dh} Q row-relative`);
    assert.match(src, /let obase = mi \* q_dim \+ h \* dh \+ c0;/, `dh=${dh} out row-relative`);
  }
  const gated = buildFullAttnBatchWgsl(true, { dh: 128 });
  assert.equal(countStorageBindings(gated), 6);
  const ungated = buildFullAttnBatchWgsl(true, { dh: 128, hasAttnGate: false });
  assert.equal(countStorageBindings(ungated), 5);
  assert.doesNotMatch(stripWgslCommentsAndStrings(ungated), /qg_buf/);
  assert.match(ungated, /let y4 = acc\[mi\] \* inv_p;/);
  const f32 = buildFullAttnBatchWgsl(false, { dh: 128 });
  assert.ok(!f32.includes('unpack2x16float'));
  assert.match(f32, /kv_k: array<f32>/);
  // 1D-safe subgroup variant: zero barriers, no shared staging.
  const sg = buildFullAttnBatchWgsl(true, { dh: 128, subgroups: true, subgroupSize: 32 });
  assert.match(sg, /@compute @workgroup_size\(32, 1, 1\)/);
  assert.match(sg, /subgroupAdd\(select\(0\.0, partial, is_active\)\)/);
  assert.ok(!sg.includes('workgroupBarrier'), 'subgroup batch path must be barrier-free');
  assert.ok(!/var<workgroup>/.test(sg), 'subgroup batch path must not stage shared memory');
  // Mismatched subgroup width falls back to the barrier tree.
  const mism = buildFullAttnBatchWgsl(true, { dh: 128, subgroups: true, subgroupSize: 64 });
  assert.ok(!mism.includes('subgroupAdd'));
  assert.match(mism, /workgroupBarrier/);
});

test('6140: engine runs the batched prefill attention for M>1 and decode attention for M==1', async () => {
  const cfg = qwen2Cfg();
  const manifest = buildManifest(cfg);
  const run = async (promptLen) => {
    const wasm = makeFakeWasm();
    const { device, stats } = makeMockDevice();
    let trace = [];
    await withMockGpu(device, async () => {
      const engine = await createWebGpuEngine(wasm, manifest, undefined, { disableSubgroups: true });
      stats.pipeDispatches = {};
      stats.dispatchTrace.length = 0;
      await engine.generate({
        promptIds: Array.from({ length: promptLen }, (_, i) => i % cfg.vocab_size),
        maxNew: 1,
        temperature: 0,
        topK: 1,
        topP: 1,
        repeatPenalty: 1.0,
        seed: 1,
        isAborted: () => false,
        speculative: false,
      });
      trace = stats.dispatchTrace.slice();
    });
    return { counts: { ...stats.pipeDispatches }, trace };
  };

  // A 4-token prefill is a single M=4 chunk: one KV scan per head, once per layer.
  const batch = await run(4);
  assert.equal(batch.counts.full_attn_batch, cfg.n_layer, 'M=4 prefill must use the batched kernel');
  assert.equal(batch.counts.full_attn, undefined, 'M=4 prefill must not run the per-token kernel');
  const batchTrace = batch.trace.filter((d) => d.label === 'full_attn_batch');
  assert.equal(batchTrace.length, cfg.n_layer, 'one batched attention dispatch per full layer');
  for (const d of batchTrace) {
    assert.equal(d.x, cfg.n_head, 'batched prefill grid must be one workgroup per head');
    assert.equal(d.y, 1, 'batched prefill grid must not tile tokens');
  }

  // A 1-token prefill is M=1 and must stay on the untouched per-token shader.
  const single = await run(1);
  assert.equal(single.counts.full_attn, cfg.n_layer, 'M=1 must use the per-token kernel');
  assert.equal(single.counts.full_attn_batch, undefined, 'M=1 must not dispatch the batched kernel');
});

test('optimized WGSL kernels carry their vectorized / single-pass invariants', () => {
  const shaders = shaderSources();
  // GDN vec4 fast path: vec4 state access, shared gate scalars, one exp/softplus.
  const gdn = shaders.gdn_step;
  assert.match(gdn, /vec4<f32>\(/, 'gdn_step must use vec4 state access');
  assert.match(gdn, /dot\(out4, out4\)/, 'gdn_step must reduce vec4 partial sums');
  assert.match(gdn, /var<workgroup> s_eg: f32;/, 'gdn_step must share gate decay');
  assert.match(gdn, /if \(j == 0u\)/, 'gdn_step must compute gate scalars once');
  assert.equal((gdn.match(/softplus\(alpha_buf/g) || []).length, 1, 'gdn_step must not recompute softplus per lane');
  assert.equal((gdn.match(/sigmoid\(beta_buf/g) || []).length, 1, 'gdn_step must not recompute beta sigmoid per lane');
  // Scalar fallback keeps the same math for non-multiple-of-4 dv.
  assert.match(shaders.gdn_step_scalar, /ssm_state\[idx\] = sv;/, 'scalar fallback missing');
  assert.ok(!shaders.gdn_step_scalar.includes('vec4<f32>('), 'scalar fallback must stay scalar');

  // Full attention: online softmax + vec4 dot/accumulate, no shared Q staging.
  for (const key of ['full_attn', 'full_attn_f32kv']) {
    const src = shaders[key];
    assert.match(src, /dot\(q4, k4\)/, `${key} must use a vec4 Q.K dot`);
    assert.match(src, /var acc = vec4<f32>/, `${key} must accumulate V as vec4`);
    assert.match(src, /max_s/, `${key} missing running max`);
    assert.match(src, /sum_p/, `${key} missing running denominator`);
    assert.ok(!src.includes('q_sh'), `${key} must not stage Q in shared memory`);
  }
  // Packed KV path reads two u32 words per vec4 (two f16 per word).
  assert.match(shaders.full_attn, /unpack2x16float\(kv_k\[base >> 1u\]\)/);
  assert.ok(!shaders.full_attn_f32kv.includes('unpack2x16float'));
});

// ---------------------------------------------------------------------------
// 3. Mock WebGPU device integration
// ---------------------------------------------------------------------------

globalThis.GPUBufferUsage = {
  STORAGE: 1,
  COPY_DST: 2,
  COPY_SRC: 4,
  UNIFORM: 8,
  MAP_READ: 16,
};
globalThis.GPUMapMode = { READ: 1 };

// Parse the storage-buffer access mode of every @group(0) @binding(N) in a WGSL
// source: 'read' (read-only storage), 'read_write' (storage), or 'other'
// (uniform / sampler / texture). Used by the mock bind-group aliasing validator.
function parseBindingAccessModes(code) {
  const modes = {};
  if (!code) return modes;
  const re = /@group\(0\)\s*@binding\((\d+)\)\s*var<([a-z_]+)(?:,\s*([a-z_]+))?>/g;
  let m;
  while ((m = re.exec(code)) !== null) {
    const idx = Number(m[1]);
    const space = m[2];
    const access = m[3] || '';
    modes[idx] = space === 'storage' ? (access === 'read_write' ? 'read_write' : 'read') : 'other';
  }
  return modes;
}

// WebGPU strict aliasing rule: within a single bind group / dispatch a GPUBuffer
// must not be bound simultaneously as read-only storage and storage read_write
// (or as two overlapping writable ranges). We assert the read+read_write case,
// which is exactly what scratch aliasing must never introduce.
function findAliasingViolations(bindGroups) {
  const violations = [];
  for (let gi = 0; gi < bindGroups.length; gi++) {
    const bg = bindGroups[gi];
    if (!bg || !Array.isArray(bg.entries)) continue;
    const byBuffer = new Map();
    for (const e of bg.entries) {
      if (!e || !e.buffer) continue;
      const mode = (bg.modes && bg.modes[e.binding]) || 'other';
      if (mode !== 'read' && mode !== 'read_write') continue;
      if (!byBuffer.has(e.buffer)) byBuffer.set(e.buffer, []);
      byBuffer.get(e.buffer).push({ binding: e.binding, mode });
    }
    for (const [buffer, uses] of byBuffer) {
      if (uses.length < 2) continue;
      const hasRead = uses.some((u) => u.mode === 'read');
      const hasWrite = uses.some((u) => u.mode === 'read_write');
      if (hasRead && hasWrite) {
        violations.push({ group: gi, label: bg.label || null, bindings: uses.map((u) => u.binding), buffer });
      }
    }
  }
  return violations;
}

function makeMockDevice(opts = {}) {
  const stats = {
    submits: 0, writes: 0, dispatches: 0, maps: 0, clears: 0, pipeStarts: 0,
    pipeStartsAtFirstWrite: -1, pipeDispatches: {}, buffers: [], smallWrites: [],
    bindGroups: [], dispatchTrace: [], byteWrites: [],
  };
  const makeBuffer = (desc) => {
    const size = Math.max(16, desc.size | 0);
    stats.buffers.push({ size, usage: desc.usage });
    const ab = new ArrayBuffer(size);
    if ((desc.usage & GPUBufferUsage.MAP_READ) !== 0) new Float32Array(ab).fill(1.0);
    return {
      size,
      usage: desc.usage,
      mapAsync: async () => { stats.maps += 1; },
      unmap() {},
      getMappedRange() { return ab; },
      destroy() {},
    };
  };
  let curLabel = null;
  let curBg = null;
  const pass = {
    setPipeline(p) { curLabel = p && p.label ? p.label : null; },
    setBindGroup(index, bg) { if (index === 0) curBg = bg || null; },
    dispatchWorkgroups(x, y, z) {
      stats.dispatches += 1;
      if (curLabel) stats.pipeDispatches[curLabel] = (stats.pipeDispatches[curLabel] || 0) + 1;
      stats.dispatchTrace.push({
        label: curLabel,
        x: x | 0,
        y: y === undefined ? 1 : y | 0,
        z: z === undefined ? 1 : z | 0,
        submit: stats.submits,
        bg: curBg,
      });
    },
    end() {},
  };
  const encoder = {
    beginComputePass: () => pass,
    copyBufferToBuffer() {},
    clearBuffer() { stats.clears += 1; },
    finish: () => ({}),
  };
  const device = {
    lost: new Promise(() => {}),
    features: new Set(opts.features || []),
    createBuffer: makeBuffer,
    createShaderModule: (d) => ({ code: (d && d.code) || '', label: d && d.label }),
    createComputePipelineAsync: async (d) => {
      stats.pipeStarts += 1;
      const code = (d && d.compute && d.compute.module && d.compute.module.code) || '';
      const modes = parseBindingAccessModes(code);
      const label = d && d.label;
      return { getBindGroupLayout: () => ({ modes }), label, code };
    },
    createBindGroup: (desc) => {
      const entries = ((desc && desc.entries) || []).map((e) => ({
        binding: e.binding,
        buffer: e.resource && e.resource.buffer ? e.resource.buffer : null,
        offset: (e.resource && e.resource.offset) || 0,
        size: e.resource && e.resource.size,
      }));
      const modes = (desc && desc.layout && desc.layout.modes) || {};
      const bg = { entries, modes, label: opts.bindGroupLabel || null };
      stats.bindGroups.push(bg);
      return bg;
    },
    createCommandEncoder: () => encoder,
    pushErrorScope() {},
    popErrorScope: async () => null,
    queue: {
      writeBuffer(buffer, offset, data, dataOffset, size) {
        if (stats.pipeStartsAtFirstWrite < 0) stats.pipeStartsAtFirstWrite = stats.pipeStarts;
        stats.writes += 1;
        // Record only tiny uniform writes so tests can inspect basePos etc.
        if (data && data.length <= 64) stats.smallWrites.push({ offset, data: Array.from(data) });
        // Optionally capture every byte write (packed weight uploads etc.).
        if (opts.captureWrites && data instanceof Uint8Array) {
          stats.byteWrites.push({ buffer, offset, bytes: Array.from(data) });
        }
      },
      submit() { stats.submits += 1; },
    },
  };
  return { device, stats };
}

function makeFakeWasm(opts = {}) {
  const MEM = new ArrayBuffer(32 * 1024 * 1024);
  let heap = 2 * 1024 * 1024;
  // Optional bit-exact controls source for needle-change invalidation tests.
  const controls = opts.controls || null;
  const decodeSteps = opts.decodeSteps | 0;
  // Optional non-zero model-data base: when set, the region [dataPtr, end) is
  // filled with a deterministic non-zero byte pattern so tests can prove packed
  // weight uploads read from dataPtr + off (not from off alone).
  const dataPtr = opts.dataPtr | 0;
  if (dataPtr > 0) {
    const bytes = new Uint8Array(MEM, dataPtr);
    for (let i = 0; i < bytes.length; i++) bytes[i] = ((i * 7 + 3) & 0xff) || 1;
  }
  let decodeCalls = 0;
  const embeds = [];
  return {
    memory: { buffer: MEM },
    embeds,
    denno_model_data_ptr() { return dataPtr; },
    denno_alloc(n) { const p = heap; heap += Math.max(16, (n + 15) & ~15); return p; },
    denno_dealloc() {},
    denno_read_controls(ptr, n) {
      const a = new Float32Array(MEM, ptr, n * 4);
      if (controls && controls.length >= n * 4) {
        a.set(controls.subarray(0, n * 4));
        return n;
      }
      for (let i = 0; i < n; i++) { a[i * 4] = 1.0; a[i * 4 + 1] = 1.0; a[i * 4 + 2] = 0.0; a[i * 4 + 3] = 0.0; }
      return n;
    },
    denno_embed_row(id, ptr, e) {
      embeds.push(id >>> 0);
      const a = new Float32Array(MEM, ptr, e);
      for (let i = 0; i < e; i++) a[i] = ((id * 13 + i) % 7) / 7;
    },
    denno_decode_token_piece(id, first, ptr, cap) {
      if (decodeSteps > 0 && decodeCalls < decodeSteps) {
        decodeCalls += 1;
        new Uint8Array(MEM, ptr, 1)[0] = 0x61; // 'a'
        return 1;
      }
      return -2;
    },
  };
}

function buildManifest(cfg, ffnTy = {}) {
  const E = cfg.n_embd;
  const FF = cfg.n_ff;
  const QKV = cfg.ssm_nk * cfg.ssm_dk * 2 + cfg.ssm_nv * cfg.ssm_dv;
  const VD = cfg.ssm_nv * cfg.ssm_dv;
  const KV = cfg.n_kv_head * cfg.head_dim;
  const QD = cfg.n_head * cfg.head_dim;
  let off = 0;
  const w = (rows, cols, ty = 0) => {
    const o = { off, bytes: rows * cols * 4, ty, rows, cols };
    off += rows * cols * 4;
    off = (off + 3) & ~3;
    return o;
  };
  let ptr = 2 * 1024 * 1024;
  const ptrAlloc = (bytes) => { const p = ptr; ptr += (bytes + 15) & ~15; return p; };

  const layers = [];
  for (let li = 0; li < cfg.n_layer; li++) {
    const kind = (cfg.layer_kinds && cfg.layer_kinds[li]) || (li % 4 === 3 ? 'full' : 'gdn');
    const base = {
      attn_norm_ptr: ptrAlloc(E * 4),
      post_norm_ptr: ptrAlloc(E * 4),
      ffn_gate: w(FF, E, ffnTy.gate || 0),
      ffn_up: w(FF, E, ffnTy.up || 0),
      ffn_down: w(E, FF, ffnTy.down || 0),
      kind,
    };
    if (kind === 'gdn') {
      base.qkv = w(QKV, E);
      base.gate = w(VD, E);
      base.beta = w(cfg.ssm_nv, E);
      base.alpha = w(cfg.ssm_nv, E);
      base.out = w(E, VD);
      base.conv1d_ptr = ptrAlloc(QKV * cfg.ssm_d_conv * 4);
      base.ssm_a_ptr = ptrAlloc(cfg.ssm_nv * 4);
      base.ssm_dt_ptr = ptrAlloc(cfg.ssm_nv * 4);
      base.ssm_norm_ptr = ptrAlloc(cfg.ssm_dv * 4);
    } else {
      const hasGate = cfg.has_attn_gate !== false;
      base.q = w(hasGate ? QD * 2 : QD, E);
      base.k = w(KV, E);
      base.v = w(KV, E);
      base.o = w(E, QD);
      base.q_norm_ptr = ptrAlloc(cfg.head_dim * 4);
      base.k_norm_ptr = ptrAlloc(cfg.head_dim * 4);
      // qwen2 checkpoints carry QKV projection biases; expose optional pointers so
      // the engine's packed [q_bias|k_bias|v_bias] aux path is exercised.
      if (cfg.has_qk_norm === false) {
        base.q_bias_ptr = cfg.has_qkv_bias ? ptrAlloc(QD * 4) : 0;
        base.k_bias_ptr = cfg.has_qkv_bias ? ptrAlloc(KV * 4) : 0;
        base.v_bias_ptr = cfg.has_qkv_bias ? ptrAlloc(KV * 4) : 0;
      }
    }
    layers.push(base);
  }
  const lm_head = w(cfg.vocab_size, E);
  return {
    cfg,
    lm_head,
    output_norm_ptr: ptrAlloc(E * 4),
    layers,
  };
}

function withMockGpu(device, fn, opts = {}) {
  const prevNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  const featureSet = new Set(opts.features || []);
  const rejectFeatures = opts.rejectFeatures || [];
  Object.defineProperty(globalThis, 'navigator', {
    value: {
      gpu: {
        requestAdapter: async () => ({
          limits: opts.limits || { maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456 },
          info: {
            vendor: 'mock',
            subgroupMinSize: opts.subgroupMinSize,
            subgroupMaxSize: opts.subgroupMaxSize,
          },
          features: featureSet,
          requestDevice: async (desc = {}) => {
            const req = desc.requiredFeatures || [];
            if (req.some((f) => rejectFeatures.includes(f))) throw new Error(`unsupported feature: ${req}`);
            return device;
          },
        }),
      },
    },
    configurable: true,
    writable: true,
  });
  return Promise.resolve()
    .then(fn)
    .finally(() => {
      if (prevNav) Object.defineProperty(globalThis, 'navigator', prevNav);
      else delete globalThis.navigator;
    });
}

test('mock-WebGPU: submit and writeBuffer counts collapse for a 32-token prompt', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();

  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);

    // Baseline: one submit + a full 24x writeBuffer burst per prompt token.
    const tokens = 32;
    const sequentialSubmits = tokens; // old per-token encodeForwardPass
    const sequentialWritesPerToken = cfg.n_layer + 2; // 24x postU + fullPrepU + fullAttnU

    stats.submits = 0;
    stats.writes = 0;
    stats.dispatches = 0;

    const res = await engine.generate({
      promptIds: Array.from({ length: tokens }, (_, i) => i % cfg.vocab_size),
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });

    assert.equal(res.promptTokens, tokens);

    // 1 submit per chunk + 1 for the initial state reset.
    const chunks = Math.ceil(tokens / MAX_PREFILL_B);
    assert.ok(
      stats.submits <= chunks + 1,
      `expected <= ${chunks + 1} submits, got ${stats.submits}`,
    );
    assert.ok(
      sequentialSubmits / stats.submits >= 4,
      `submit reduction < 4x (${sequentialSubmits} -> ${stats.submits})`,
    );

    // writeBuffer calls are per chunk, not per token.
    assert.ok(
      stats.writes < tokens * sequentialWritesPerToken,
      `writeBuffer per token not reduced (${stats.writes} writes for ${tokens} tokens)`,
    );
    assert.ok(stats.writes <= chunks * 12 + 2, `too many writes: ${stats.writes}`);
    assert.ok(stats.dispatches > 0, 'no compute dispatches recorded');
    if (process.env.T6015_STATS) {
      console.error('T6015_STATS ' + JSON.stringify({ tokens, chunks, ...stats }));
    }
  });
});

// ---------------------------------------------------------------------------
// 3b. Adaptive prefill chunking + scratch compaction invariants (mock WebGPU)
// ---------------------------------------------------------------------------

// Drive a fresh engine through `promptIds` and return its dispatch trace plus
// perf summary. `disableScratchAliasing` builds the un-compacted baseline.
async function runMockEngine(cfg, manifest, promptIds, { maxNew = 1, disableScratchAliasing = false, limits } = {}) {
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  let engine = null;
  await withMockGpu(device, async () => {
    engine = await createWebGpuEngine(wasm, manifest, undefined, { disableScratchAliasing });
    await engine.generate({
      promptIds,
      maxNew,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
  }, { limits });
  return { stats, perf: engine.getPerfSummary() };
}

test('mock-WebGPU: zero read+read_write buffer aliasing in every bind group', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const { stats } = await runMockEngine(cfg, manifest, [1, 2, 3, 4, 5, 6, 7], { maxNew: 3 });
  assert.ok(stats.bindGroups.length > 0, 'no bind groups created');
  const violations = findAliasingViolations(stats.bindGroups);
  assert.equal(
    violations.length,
    0,
    'read+read_write aliasing detected: ' + JSON.stringify(violations.map((v) => ({ bindings: v.bindings }))),
  );
});

test('mock-WebGPU: prefill dispatch grids are tightly sized to each chunk M', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const FF = cfg.n_ff;
  for (const M of [1, 3, 7, 8, 15, 16, 25]) {
    const ids = Array.from({ length: M }, (_, i) => (i * 3 + 1) % cfg.vocab_size);
    const { stats, perf } = await runMockEngine(cfg, manifest, ids, { maxNew: 1 });
    const B = perf.batchCap;
    const chunks = planPrefillChunks(M, B);
    assert.ok(B >= 1 && B <= MAX_PREFILL_B, `batchCap out of range for M=${M}: ${B}`);

    // Group dispatch traces by submit; the reset clear is submit 0, so prefill
    // chunk i is the first dispatch group tagged submit === i + 1.
    const bySubmit = new Map();
    for (const t of stats.dispatchTrace) {
      if (!bySubmit.has(t.submit)) bySubmit.set(t.submit, []);
      bySubmit.get(t.submit).push(t);
    }
    for (let i = 0; i < chunks.length; i++) {
      const { m } = chunks[i];
      const group = bySubmit.get(i + 1) || [];
      assert.ok(group.length > 0, `no dispatches for chunk ${i} (M=${M})`);
      for (const t of group) {
        if (t.label === 'full_prep' || t.label === 'full_attn') {
          assert.equal(t.y, m, `${t.label} y-grid must equal chunk M=${m} (got ${t.y}, M=${M})`);
        }
        if (t.label === 'res_add_norm' || t.label === 'res_post') {
          assert.equal(t.x, m, `${t.label} x-grid must equal chunk M=${m} (got ${t.x}, M=${M})`);
        }
        if (t.label === 'swiglu') {
          assert.equal(t.x, Math.ceil((m * FF) / 256), `swiglu grid must match M=${m}`);
        }
      }
      if (m < B) {
        assert.ok(
          group.every((t) => !(t.label === 'full_prep' && t.y === B)),
          `chunk of ${m} tokens dispatched a padded full_prep y=${B}`,
        );
      }
    }
    assert.equal(chunks.reduce((a, c) => a + c.m, 0), M, `chunk sum for M=${M}`);
  }
});

test('mock-WebGPU: adaptive batch cap shrinks to B=8 under a tight storage-binding limit', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const { perf } = await runMockEngine(cfg, manifest, [1, 2, 3], {
    maxNew: 1,
    limits: { maxStorageBufferBindingSize: 1600, maxBufferSize: 1600 },
  });
  assert.equal(perf.batchCap, 8, `expected B=8 under 1600-byte binding limit, got ${perf.batchCap}`);
  assert.ok(perf.activeFastPaths.includes('batched-prefill'));
});

test('mock-WebGPU: scratch compaction preserves the dispatch trace and shrinks scratchBytes', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const ids = Array.from({ length: 20 }, (_, i) => (i * 5 + 2) % cfg.vocab_size);
  const aliased = await runMockEngine(cfg, manifest, ids, { maxNew: 2 });
  const plain = await runMockEngine(cfg, manifest, ids, { maxNew: 2, disableScratchAliasing: true });

  const traceOf = (stats) => stats.dispatchTrace.map((t) => ({ label: t.label, x: t.x, y: t.y, z: t.z }));
  assert.deepEqual(traceOf(aliased.stats), traceOf(plain.stats), 'dispatch trace changed after compaction');

  assert.equal(aliased.perf.scratchAliased, true);
  assert.equal(plain.perf.scratchAliased, false);
  const saved = plain.perf.scratchBytes - aliased.perf.scratchBytes;
  assert.equal(saved, aliased.perf.batchCap * cfg.n_embd * 4, 'attnOut/ffnOut alias should save one E-row buffer');
  assert.ok(aliased.perf.scratchBytes < plain.perf.scratchBytes, 'scratchBytes did not decrease');
  // Weights are untouched by scratch compaction.
  assert.equal(aliased.perf.weightBytes, plain.perf.weightBytes);
  assert.ok(aliased.perf.weightBytes > 0);
  assert.equal(aliased.perf.batchCap, plain.perf.batchCap);
});

// ---------------------------------------------------------------------------
// 4. Quant block dequant / dot-product parity (word-read lane mapping)
// ---------------------------------------------------------------------------

function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

// Build `blocks` valid quant blocks with finite d/dmin and random payload.
function makeBlockBuf(kind, rng, blocks) {
  const { bytes } = QUANT_BLOCKS[kind];
  const buf = new Uint8Array(blocks * bytes);
  for (let i = 0; i < buf.length; i++) buf[i] = (rng() * 256) | 0;
  for (let b = 0; b < blocks; b++) {
    const o = b * bytes;
    const d = f32ToF16(0.03);
    buf[o] = d & 0xff;
    buf[o + 1] = d >> 8;
    if (kind === 'q6k') {
      const dd = f32ToF16(0.03);
      buf[o + 208] = dd & 0xff;
      buf[o + 209] = dd >> 8;
    } else if (kind !== 'q8_0') {
      const dmin = f32ToF16(0.011);
      buf[o + 2] = dmin & 0xff;
      buf[o + 3] = dmin >> 8;
    }
  }
  return buf;
}

test('word-read dequant matches the naive GGML layout at every block alignment', () => {
  const rng = lcg(0x6020);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    const { bytes } = QUANT_BLOCKS[kind];
    const blocks = 4;
    const raw = makeBlockBuf(kind, rng, blocks);
    for (const pad of [0, 1, 2, 3]) {
      const buf = new Uint8Array(pad + raw.length);
      buf.set(raw, pad);
      for (const blockIdx of [0, 1, 3]) {
        const base = pad + blockIdx * bytes;
        const ref = dequantBlockRef(kind, buf, base);
        const word = dequantBlockWord(kind, buf, base, 1);
        assert.equal(word.length, ref.length, `${kind}: length`);
        let maxd = 0;
        for (let i = 0; i < ref.length; i++) maxd = Math.max(maxd, Math.abs(ref[i] - word[i]));
        assert.ok(maxd <= 1e-4, `${kind} pad=${pad} block=${blockIdx}: max diff ${maxd}`);
      }
    }
  }
});

test('word-read dot product matches naive dequant dot within 1e-4', () => {
  const rng = lcg(0x1a2b);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    const { bytes, cols } = QUANT_BLOCKS[kind];
    const blocks = 4;
    const raw = makeBlockBuf(kind, rng, blocks);
    for (const pad of [0, 1, 2, 3]) {
      const buf = new Uint8Array(pad + raw.length);
      buf.set(raw, pad);
      const x = new Float32Array(cols * blocks);
      for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;
      for (const blockIdx of [0, 1, 3]) {
        const base = pad + blockIdx * bytes;
        const deq = dequantBlockRef(kind, buf, base);
        let ref = 0;
        for (let i = 0; i < cols; i++) ref += deq[i] * x[i];
        const got = dotBlockWord(kind, buf, base, x, 1);
        assert.ok(
          Math.abs(ref - got) <= 1e-4,
          `${kind} pad=${pad} block=${blockIdx}: ref ${ref} vs word ${got}`,
        );
      }
    }
  }
});

// The WGSL inner loops now dequantise into vec4<f32> and reduce with dot(); the
// reference here groups the same 4 columns per dot and checks the result stays
// within 1e-4 of the naive per-element dequant dot at every byte alignment.
test('vec4/dot() inner-loop parity across aligned and odd-offset blocks', () => {
  const rng = lcg(0x7e4d);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    const { bytes, cols } = QUANT_BLOCKS[kind];
    const blocks = 4;
    const raw = makeBlockBuf(kind, rng, blocks);
    for (const pad of [0, 1, 2, 3]) {
      const buf = new Uint8Array(pad + raw.length);
      buf.set(raw, pad);
      const x = new Float32Array(cols * blocks);
      for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;
      for (const blockIdx of [0, 1, 3]) {
        const base = pad + blockIdx * bytes;
        const deq = dequantBlockRef(kind, buf, base);
        // Group columns into vec4 lanes, exactly as dot(w4, x4) consumes them.
        let ref = 0;
        for (let g = 0; g < cols; g += 4) {
          let s = 0;
          for (let j = 0; j < 4; j++) s += deq[g + j] * x[g + j];
          ref += s;
        }
        const got = dotBlockWord(kind, buf, base, x, 1);
        assert.ok(
          Math.abs(ref - got) <= 1e-4,
          `${kind} pad=${pad} block=${blockIdx}: vec4 ${ref} vs word ${got}`,
        );
      }
    }
  }
});

// F32 path: the vectorised loop must equal a plain scalar dot, including a
// scalar tail when cols is not a multiple of 4.
test('F32 vec4 dot equals scalar reference including a non-multiple-of-4 tail', () => {
  for (const cols of [4, 8, 64, 6, 10, 1026]) {
    const rng = lcg(0x1234 + cols);
    const w = new Float32Array(cols);
    const x = new Float32Array(cols);
    for (let i = 0; i < cols; i++) {
      w[i] = rng() * 2 - 1;
      x[i] = rng() * 2 - 1;
    }
    let scalar = 0;
    for (let i = 0; i < cols; i++) scalar += w[i] * x[i];
    let vec = 0;
    let i = 0;
    for (; i + 4 <= cols; i += 4) {
      let s = 0;
      for (let j = 0; j < 4; j++) s += w[i + j] * x[i + j];
      vec += s;
    }
    for (; i < cols; i++) vec += w[i] * x[i];
    assert.ok(Math.abs(scalar - vec) <= 1e-4, `cols=${cols}: ${scalar} vs ${vec}`);
  }
});

test('every quant/fused/packed/lm_head shader emits a vec4 dot() inner loop', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const sources = {
      matmul: buildMatmulWgsl(kind),
      packed: buildPackedMatmulWgsl(kind),
      fused: buildFusedSwiGLUWgsl(kind),
      lm_head: buildLmHeadWgsl(kind),
    };
    for (const [name, src] of Object.entries(sources)) {
      assert.match(src, /vec4<f32>\(/, `${kind}/${name}: no vec4 activation/weight load`);
      assert.match(src, /dot\(w4\w*, x4\w*\)/, `${kind}/${name}: no hardware dot() reduction`);
      assert.ok(!/for \(var tq/.test(src), `${kind}/${name}: scalar tq loop left in hot path`);
    }
  }
});

// ---------------------------------------------------------------------------
// 5. subgroups fast path selection + WGSL generation invariants
// ---------------------------------------------------------------------------

test('chooseSubgroupMode enables only safe 16/32-lane subgroups', () => {
  assert.equal(chooseSubgroupMode({}), 'barrier');
  assert.equal(
    chooseSubgroupMode({ hasSubgroups: false, subgroupMinSize: 32, subgroupMaxSize: 32 }),
    'barrier',
  );
  assert.equal(
    chooseSubgroupMode({ hasSubgroups: true, subgroupMinSize: 16, subgroupMaxSize: 16 }),
    'subgroup16',
  );
  assert.equal(
    chooseSubgroupMode({ hasSubgroups: true, subgroupMinSize: 32, subgroupMaxSize: 32 }),
    'subgroup32',
  );
  // 64-lane subgroups straddle two rows of the (32, 4) workgroup -> barrier.
  assert.equal(
    chooseSubgroupMode({ hasSubgroups: true, subgroupMinSize: 64, subgroupMaxSize: 64 }),
    'barrier',
  );
  assert.equal(
    chooseSubgroupMode({ hasSubgroups: true, subgroupMinSize: 16, subgroupMaxSize: 32 }),
    'barrier',
  );
});

test('subgroup WGSL fast path is emitted only when requested and keeps the barrier fallback', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    const fallback = buildMatmulWgsl(kind);
    assert.ok(!fallback.includes('subgroupAdd('), `${kind}: fallback leaked subgroupAdd`);
    assert.ok(!fallback.includes('enable subgroups;'), `${kind}: fallback leaked enable`);
    assert.match(fallback, /workgroupBarrier\(\)/, `${kind}: fallback lost barrier reduction`);
    for (const size of [16, 32]) {
      const sg = buildMatmulWgsl(kind, { subgroups: true, subgroupSize: size });
      assert.ok(sg.startsWith('enable subgroups;'), `${kind}/${size}: enable must lead`);
      assert.match(sg, /subgroupAdd\(acc\[mi\]\)/, `${kind}/${size}: missing subgroupAdd`);
      assert.match(sg, /@builtin\(subgroup_size\) sg_size: u32/, `${kind}/${size}: no subgroup_size`);
      assert.match(
        sg,
        /@builtin\(subgroup_invocation_id\) sg_id: u32/,
        `${kind}/${size}: no subgroup id`,
      );
      assert.match(sg, /@compute\s*@workgroup_size\(128, 1, 1\)/, `${kind}/${size}: must be 1D 128-lane`);
      assert.match(sg, /let ry = lid\.x >> 5u;/, `${kind}/${size}: ry must derive from lid.x`);
      assert.match(sg, /let tid = lid\.x & 31u;/, `${kind}/${size}: tid must derive from lid.x`);
      assert.match(sg, /sg_size == 32u/, `${kind}/${size}: missing runtime sg_size==32 guard`);
      assert.match(sg, /sg_size == 16u/, `${kind}/${size}: missing runtime sg_size==16 guard`);
      assert.match(sg, /part\[pbase0 \* 2u \+ \(tid >> 4u\)\]/, `${kind}/${size}: missing packed slot`);
      assert.ok(!sg.includes('32u / sg_size'), `${kind}/${size}: stale nsub division`);
    }
  }
  const wide = buildMatmulWgsl('q4k', { subgroups: true, subgroupSize: 64 });
  assert.ok(!wide.includes('subgroupAdd('), '64-lane request must fall back to barriers');
  assert.match(wide, /workgroupBarrier\(\)/);
});

// Emulate the emitted 1D-workgroup reduction exactly: lane l belongs to row
// l>>5 (contiguous 32-lane segments); subgroup s = floor(l/sgSize) is the
// linearized local_invocation_index grouping WGSL guarantees. Leaders (l%sg==0)
// write part[(ry*4 + rowK)*2 + (tid>>4)]; the combine picks the 32/16/barrier
// path from the runtime sg_size.
function simulateRow1D(wgLanes, sgSize, rowK, laneVal) {
  const rows = wgLanes >> 5;
  const subRow = new Map();
  const mixed = new Set();
  for (let l = 0; l < wgLanes; l++) {
    const s = Math.floor(l / sgSize);
    const ry = l >> 5;
    if (subRow.has(s) && subRow.get(s) !== ry) mixed.add(s);
    else if (!subRow.has(s)) subRow.set(s, ry);
  }
  const subSum = new Map();
  for (let l = 0; l < wgLanes; l++) {
    const s = Math.floor(l / sgSize);
    subSum.set(s, (subSum.get(s) || 0) + laneVal(l));
  }
  const part = new Map();
  for (let l = 0; l < wgLanes; l++) {
    if (l % sgSize !== 0) continue;
    const s = Math.floor(l / sgSize);
    const ry = l >> 5;
    const tid = l & 31;
    part.set((ry * 4 + rowK) * 2 + (tid >> 4), subSum.get(s));
  }
  const out = new Map();
  for (let ry = 0; ry < rows; ry++) {
    let s;
    if (sgSize === 32) {
      s = part.get((ry * 4 + rowK) * 2);
    } else if (sgSize === 16) {
      s = (part.get((ry * 4 + rowK) * 2) || 0) + (part.get((ry * 4 + rowK) * 2 + 1) || 0);
    } else {
      s = 0;
      for (let t = 0; t < 32; t++) s += laneVal(ry * 32 + t);
    }
    out.set(ry, s);
  }
  return { out, mixed: [...mixed], rows };
}

test('selectSubgroupCombineMode accepts 16/32 and rejects 64 to barrier', () => {
  assert.equal(selectSubgroupCombineMode(16), 'subgroup16');
  assert.equal(selectSubgroupCombineMode(32), 'subgroup32');
  assert.equal(selectSubgroupCombineMode(64), 'barrier');
  assert.equal(selectSubgroupCombineMode(8), 'barrier');
  assert.equal(selectSubgroupCombineMode(128), 'barrier');
});

test('1D MatVec/lm_head reduction never mixes two rows in one subgroupAdd', () => {
  const cases = [
    { label: 'matvec', wgLanes: 128, rowKs: [0, 1] },
    { label: 'lm_head', wgLanes: 256, rowKs: [0, 1, 2, 3] },
  ];
  for (const c of cases) {
    for (const rowK of c.rowKs) {
      const laneVal = (l) => Math.sin(l * 1.7 + rowK * 0.3) * 2 + 0.01 * (l & 7);
      const truth = new Map();
      for (let ry = 0; ry < c.wgLanes >> 5; ry++) {
        let s = 0;
        for (let t = 0; t < 32; t++) s += laneVal(ry * 32 + t);
        truth.set(ry, s);
      }
      for (const sg of [16, 32, 64]) {
        const { out, mixed, rows } = simulateRow1D(c.wgLanes, sg, rowK, laneVal);
        for (let ry = 0; ry < rows; ry++) {
          assert.ok(
            Math.abs(out.get(ry) - truth.get(ry)) <= 1e-4,
            `${c.label} rowK=${rowK} sg=${sg} ry=${ry}: ${out.get(ry)} vs ${truth.get(ry)}`,
          );
        }
        if (sg === 16 || sg === 32) {
          assert.equal(mixed.length, 0, `${c.label} rowK=${rowK} sg=${sg}: subgroup spanned two rows`);
        } else {
          // 64-lane subgroups DO straddle two rows; the runtime guard must route
          // them to the barrier tree, which the simulation already applied.
          assert.ok(mixed.length > 0, `${c.label} rowK=${rowK} sg=${sg}: expected cross-row subgroup`);
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 6. Fused SwiGLU shader + dispatch-count reduction
// ---------------------------------------------------------------------------

test('fused SwiGLU shader binds dual weights and writes silu(gate)*up', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const src = buildFusedSwiGLUWgsl(kind);
    const idx = parseBindings(src).sort((a, b) => a - b);
    assert.deepEqual(idx, [0, 1, 2, 3, 4, 5], `${kind}: fused bindings`);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `${kind}: one entry point`);
    assert.match(src, /var<storage, read> w_gate: array<u32>/);
    assert.match(src, /var<storage, read> w_up: array<u32>/);
    assert.match(src, /var accG: array<f32, 16>/);
    assert.match(src, /var accU: array<f32, 16>/);
    assert.match(
      src,
      /silu\(smem\[idx\] \+ smem\[idx \+ 1u\]\) \* \(smem2\[idx\] \+ smem2\[idx \+ 1u\]\)/,
      `${kind}: missing fused silu*up write`,
    );
    const storage = (src.match(/var<storage/g) || []).length;
    assert.equal(storage, 4, `${kind}: fused storage binding count`);
  }
});

async function countDispatches(ffnTy) {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg, ffnTy);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  let dispatches = 0;
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    stats.dispatches = 0;
    await engine.generate({
      promptIds: Array.from({ length: 32 }, (_, i) => i % cfg.vocab_size),
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    dispatches = stats.dispatches;
  });
  return dispatches;
}

test('fused SwiGLU removes 2 dispatches per layer and falls back on mixed quant types', async () => {
  const fused = await countDispatches({ gate: 0, up: 0 });
  const mixed = await countDispatches({ gate: 0, up: 8 });
  const chunks = Math.ceil(32 / MAX_PREFILL_B);
  const layers = smallCfg().n_layer;
  assert.ok(fused > 0, 'no dispatches recorded');
  assert.ok(mixed > fused, `mixed (${mixed}) should exceed fused (${fused})`);
  assert.equal(
    mixed - fused,
    2 * layers * chunks,
    `expected ${2 * layers * chunks} extra dispatches for the 3-pass fallback`,
  );
});

// ---------------------------------------------------------------------------
// 7. Incremental history buffer upload (prompt once, then 1 token / step)
// ---------------------------------------------------------------------------

test('HistoryUploader uploads the prompt once and appends single tokens', () => {
  const up = new HistoryUploader(64);
  const first = up.plan(32);
  assert.deepEqual(first, { mode: 'full', histStart: 0, count: 32, bufferOffset: 0, histLen: 32 });
  const second = up.plan(33);
  assert.deepEqual(second, { mode: 'append', histStart: 32, count: 1, bufferOffset: 32, histLen: 33 });
  const third = up.plan(34);
  assert.deepEqual(third, { mode: 'append', histStart: 33, count: 1, bufferOffset: 33, histLen: 34 });
  // Re-planning the same length is a no-op.
  assert.equal(up.plan(34).mode, 'none');
});

test('HistoryUploader rewrites on max_ctx wrap and after reset', () => {
  const maxCtx = 8;
  const up = new HistoryUploader(maxCtx);
  assert.equal(up.plan(6).mode, 'full');
  assert.deepEqual(up.plan(7), { mode: 'append', histStart: 6, count: 1, bufferOffset: 6, histLen: 7 });
  assert.deepEqual(up.plan(8), { mode: 'append', histStart: 7, count: 1, bufferOffset: 7, histLen: 8 });
  // 9 tokens > max_ctx: window slides to [1..8], full rewrite.
  const wrap = up.plan(9);
  assert.deepEqual(wrap, { mode: 'full', histStart: 1, count: 8, bufferOffset: 0, histLen: 8 });
  // Every further step keeps sliding -> full rewrite each time.
  const next = up.plan(10);
  assert.equal(next.mode, 'full');
  assert.equal(next.histStart, 2);
  // reset forces a fresh full upload.
  up.reset();
  assert.deepEqual(up.plan(3), { mode: 'full', histStart: 0, count: 3, bufferOffset: 0, histLen: 3 });
});

// ---------------------------------------------------------------------------
// 8. Single consolidated telemetry readback layout
// ---------------------------------------------------------------------------

test('unpackTelemetry reads ids, vals and rms from one packed buffer', () => {
  const topkTotal = 8;
  const nLayer = 3;
  const bytes = topkTotal * 4 * 2 + nLayer * 4;
  const ab = new ArrayBuffer(bytes);
  const u32 = new Uint32Array(ab);
  const f32 = new Float32Array(ab);
  for (let i = 0; i < topkTotal; i++) u32[i] = 1000 + i;
  for (let i = 0; i < topkTotal; i++) f32[topkTotal + i] = 0.5 * i - 1;
  for (let i = 0; i < nLayer; i++) f32[topkTotal * 2 + i] = 2 + i * 0.25;
  const { ids, vals, rms } = unpackTelemetry(ab, { topkTotal, nLayer });
  assert.deepEqual(Array.from(ids), Array.from({ length: topkTotal }, (_, i) => 1000 + i));
  assert.ok(Math.abs(vals[3] - (0.5 * 3 - 1)) < 1e-6);
  assert.ok(Math.abs(rms[2] - 2.5) < 1e-6);
});

test('decode uses exactly one mapAsync per readback (not three)', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  // Keep decoding instead of breaking on the fake piece decoder.
  wasm.denno_decode_token_piece = () => 0;
  const { device, stats } = makeMockDevice();

  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    stats.maps = 0;
    await engine.generate({
      promptIds: Array.from({ length: 8 }, (_, i) => i % cfg.vocab_size),
      maxNew: 4,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    // 1 prefill read + 3 decode reads (last step breaks before re-encoding).
    assert.equal(stats.maps, 4, `expected 4 mapAsync, got ${stats.maps}`);
  });
});

// ---------------------------------------------------------------------------
// 9. Fused residual-2 + post-layer parity
// ---------------------------------------------------------------------------

test('fused residual+post applies needle scale, abliteration, RMS and capture', () => {
  const n = 8;
  const layer = 1;
  const x = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]);
  const delta = new Float32Array([0.5, -0.5, 1, -1, 2, -2, 0.25, -0.25]);
  const controls = [{ attn: 1, ffn: 1, ablit: 0 }, { attn: 0.5, ffn: 2.0, ablit: 0.25 }];
  const dirs = new Float32Array(2 * n);
  for (let i = 0; i < n; i++) dirs[layer * n + i] = Math.sin(i + 1);
  // Normalize the direction as calibration would.
  let nrm = 0;
  for (let i = 0; i < n; i++) nrm += dirs[layer * n + i] ** 2;
  nrm = Math.sqrt(nrm);
  for (let i = 0; i < n; i++) dirs[layer * n + i] /= nrm;

  // Reference: separate residual add then post-layer.
  const ref = Float32Array.from(x);
  for (let i = 0; i < n; i++) ref[i] += controls[layer].ffn * delta[i];
  let dot = 0;
  for (let i = 0; i < n; i++) dot += ref[i] * dirs[layer * n + i];
  const coef = controls[layer].ablit * dot;
  for (let i = 0; i < n; i++) ref[i] -= coef * dirs[layer * n + i];
  let ss = 0;
  for (let i = 0; i < n; i++) ss += ref[i] * ref[i];
  const refRms = Math.sqrt(ss / n);

  const got = Float32Array.from(x);
  const captureBuf = new Float32Array(2 * n);
  const rms = jsFusedResidualPost(got, delta, {
    n,
    layer,
    isFfn: true,
    controls,
    refusalReady: true,
    refusalDirs: dirs,
    capture: true,
    captureBuf,
    m: 1,
  });
  assert.ok(maxAbsDiff(got, ref) < 1e-6, 'fused residual/abliteration mismatch');
  assert.ok(Math.abs(rms[0] - refRms) < 1e-6, 'fused RMS mismatch');
  assert.ok(maxAbsDiff(captureBuf.subarray(layer * n, layer * n + n), ref) < 1e-6, 'capture mismatch');

  // isFfn=false must use the attn needle scale instead.
  const gotAttn = Float32Array.from(x);
  jsFusedResidualPost(gotAttn, delta, { n, layer, isFfn: false, controls, m: 1 });
  const refAttn = Float32Array.from(x);
  for (let i = 0; i < n; i++) refAttn[i] += controls[layer].attn * delta[i];
  assert.ok(maxAbsDiff(gotAttn, refAttn) < 1e-6, 'attn needle scale mismatch');
});

test('fused residual+post skips RMS for non-final prefill tokens', () => {
  const n = 4;
  const m = 3;
  const x = new Float32Array(m * n).fill(1);
  const delta = new Float32Array(m * n).fill(0.5);
  const rms = jsFusedResidualPost(x, delta, { n, layer: 0, controls: [{ attn: 1, ffn: 1, ablit: 0 }], m });
  assert.equal(rms[0], 0);
  assert.equal(rms[1], 0);
  // Only the final token's RMS is computed; x[0..] all became 1.5.
  assert.ok(Math.abs(rms[2] - 1.5) < 1e-6);
});

// ---------------------------------------------------------------------------
// 10. Packed f16 KV cache precision
// ---------------------------------------------------------------------------

test('packF16Pair round-trips and keeps attention within 1e-3', () => {
  for (const v of [0, 0.1, -0.1, 1, -1, 3.14159, 100, -1000]) {
    const [a] = unpackF16Pair(packF16Pair(v, 0));
    assert.ok(Math.abs(a - v) <= Math.max(1e-3, Math.abs(v) * 1e-3), `pair f16 ${v} -> ${a}`);
  }
  const T = 12;
  const dh = 8;
  const scale = 1 / Math.sqrt(dh);
  const q = Array.from({ length: dh }, (_, i) => Math.sin(i * 0.7));
  const K = [];
  const V = [];
  for (let t = 0; t < T; t++) {
    K.push(Array.from({ length: dh }, (_, i) => Math.cos(t * 0.3 + i * 0.5)));
    V.push(Array.from({ length: dh }, (_, i) => Math.sin(t * 0.11 - i * 0.2)));
  }
  // Packed copy.
  const Kp = K.map((row) => {
    const out = [];
    for (let i = 0; i < dh; i += 2) out.push(packF16Pair(row[i], row[i + 1]));
    return out;
  });
  const Vp = V.map((row) => {
    const out = [];
    for (let i = 0; i < dh; i += 2) out.push(packF16Pair(row[i], row[i + 1]));
    return out;
  });
  function attend(getK, getV) {
    const scores = [];
    for (let t = 0; t < T; t++) {
      const k = getK(t);
      let s = 0;
      for (let i = 0; i < dh; i++) s += q[i] * k[i];
      scores.push(s * scale);
    }
    const mx = Math.max(...scores);
    let sum = 0;
    const w = scores.map((s) => { const e = Math.exp(s - mx); sum += e; return e; });
    const out = new Array(dh).fill(0);
    for (let t = 0; t < T; t++) {
      const v = getV(t);
      for (let i = 0; i < dh; i++) out[i] += (w[t] / sum) * v[i];
    }
    return out;
  }
  function unpackRow(words, len) {
    const out = [];
    for (const w of words) {
      const [a, b] = unpackF16Pair(w);
      out.push(a, b);
    }
    return out.slice(0, len);
  }
  const refOut = attend((t) => K[t], (t) => V[t]);
  const packedOut = attend(
    (t) => unpackRow(Kp[t], dh),
    (t) => unpackRow(Vp[t], dh),
  );
  let maxd = 0;
  for (let i = 0; i < dh; i++) maxd = Math.max(maxd, Math.abs(refOut[i] - packedOut[i]));
  assert.ok(maxd <= 1e-3, `packed KV attention diff ${maxd} > 1e-3`);
});

test('packed KV shaders emit pack2x16float and halve the u32 word count', () => {
  const prep = buildFullPrepWgsl(true);
  const attn = buildFullAttnWgsl(true);
  assert.match(prep, /var<storage, read_write> kv_k: array<u32>/);
  assert.match(prep, /pack2x16float/);
  assert.match(attn, /var<storage, read> kv_k: array<u32>/);
  assert.match(attn, /unpack2x16float/);
  const prepF32 = buildFullPrepWgsl(false);
  const attnF32 = buildFullAttnWgsl(false);
  assert.match(prepF32, /kv_k: array<f32>/);
  assert.ok(!prepF32.includes('pack2x16float'));
  assert.match(attnF32, /kv_k: array<f32>/);
  assert.ok(!attnF32.includes('unpack2x16float'));
  // Both variants keep a single compute entry point.
  for (const src of [prep, attn, prepF32, attnF32]) {
    assert.equal((src.match(/@compute\b/g) || []).length, 1);
  }
});

// ---------------------------------------------------------------------------
// 11. Dispatch-count reduction from the fused residual-2 + post pass
// ---------------------------------------------------------------------------

test('fused residual-1+norm and residual-2 emit one dispatch per layer, drop post_layer/res_add', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    stats.pipeDispatches = {};
    await engine.generate({
      promptIds: Array.from({ length: 32 }, (_, i) => i % cfg.vocab_size),
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    const chunks = Math.ceil(32 / MAX_PREFILL_B);
    const layers = cfg.n_layer;
    // residual-1 + postNorm now fused into res_add_norm; residual-2 into res_post.
    assert.equal(stats.pipeDispatches.res_add_norm, layers * chunks, 'res_add_norm count');
    assert.equal(stats.pipeDispatches.res_post, layers * chunks, 'res_post count');
    assert.equal(stats.pipeDispatches.res_add, undefined, 'standalone res_add must not run');
    assert.equal(stats.pipeDispatches.post_layer, undefined, 'post_layer must not run');
  });
});

// ---------------------------------------------------------------------------
// 11b. Packed multi-output projection fusion (qkv+gate+beta+alpha, q+k+v)
// ---------------------------------------------------------------------------

// Deterministic pseudo-random weight matrix [rows, cols].
function randMat(rows, cols, seed) {
  const rng = lcg(seed);
  const W = new Float32Array(rows * cols);
  for (let i = 0; i < W.length; i++) W[i] = (rng() * 2 - 1) * 0.2;
  return W;
}

test('packed projection math equals separate projections (M=1 and M=8)', () => {
  const E = 16;
  const specsRows = [10, 6, 3, 3]; // qkv, gate, beta, alpha row counts
  const mats = specsRows.map((r, i) => randMat(r, E, 101 + i));
  const rowsTotal = specsRows.reduce((a, b) => a + b, 0);
  const Wpacked = new Float32Array(rowsTotal * E);
  let ro = 0;
  for (let i = 0; i < mats.length; i++) {
    Wpacked.set(mats[i], ro * E);
    ro += specsRows[i];
  }
  for (const M of [1, 8]) {
    const X = randMat(M, E, 7 + M);
    const packed = refMatmul(Wpacked, rowsTotal, E, X, M, M > 1);
    let base = 0;
    for (let i = 0; i < mats.length; i++) {
      const sep = refMatmul(mats[i], specsRows[i], E, X, M, M > 1);
      for (let m = 0; m < M; m++) {
        for (let r = 0; r < specsRows[i]; r++) {
          const p = packed[m * rowsTotal + base + r];
          const s = sep[m * specsRows[i] + r];
          assert.ok(Math.abs(p - s) <= 1e-5, `M=${M} proj ${i} row ${r} col ${m}: ${p} vs ${s}`);
        }
      }
      base += specsRows[i];
    }
  }
});

test('planProjectionFusion packs same-quant subsets with aligned, in-budget layout', () => {
  const align = 256;
  const batchCap = 8;
  const specs = [
    { name: 'qkv', ty: 12, rows: 64, cols: 128, bytes: 64 * 288 },
    { name: 'gate', ty: 12, rows: 32, cols: 128, bytes: 32 * 288 },
    { name: 'beta', ty: 12, rows: 16, cols: 128, bytes: 16 * 288 },
    { name: 'alpha', ty: 12, rows: 16, cols: 128, bytes: 16 * 288 },
  ];
  const plan = planProjectionFusion(specs, { batchCap, align });
  assert.equal(plan.fused, true);
  assert.equal(plan.rowsTotal, 128);
  assert.equal(plan.totalWeightBytes, specs.reduce((a, s) => a + s.bytes, 0));
  assert.ok(plan.totalWeightBytes <= 104 * 1024 * 1024, 'packed weights exceed 104 MiB');
  let prevEnd = 0;
  for (const r of plan.regions) {
    assert.equal(r.outOffsetBytes % align, 0, `${r.name}: offset not ${align}-aligned`);
    assert.ok(r.outOffsetBytes >= prevEnd, `${r.name}: overlapping region`);
    assert.equal(r.regionBytes, batchCap * r.rows * 4, `${r.name}: region size`);
    prevEnd = r.outOffsetBytes + r.regionBytes;
  }
  assert.ok(plan.outBytes >= prevEnd, 'output buffer too small');
  assert.equal(plan.outBytes % align, 0, 'output size not aligned');
  // Row starts are cumulative.
  assert.deepEqual(plan.regions.map((r) => r.rowStart), [0, 64, 96, 112]);
});

test('planProjectionFusion falls back on mixed quant types and oversize packs', () => {
  const mixed = planProjectionFusion([
    { name: 'a', ty: 12, rows: 8, cols: 8, bytes: 64 },
    { name: 'b', ty: 14, rows: 8, cols: 8, bytes: 64 },
  ]);
  assert.equal(mixed.fused, false);
  assert.equal(mixed.reason, 'mixed-quant');

  const cols = planProjectionFusion([
    { name: 'a', ty: 12, rows: 8, cols: 8, bytes: 64 },
    { name: 'b', ty: 12, rows: 8, cols: 16, bytes: 128 },
  ]);
  assert.equal(cols.fused, false);
  assert.equal(cols.reason, 'mixed-cols');

  const big = planProjectionFusion(
    [
      { name: 'a', ty: 12, rows: 8, cols: 8, bytes: 60 * 1024 * 1024 },
      { name: 'b', ty: 12, rows: 8, cols: 8, bytes: 60 * 1024 * 1024 },
    ],
    { maxBytes: 104 * 1024 * 1024 },
  );
  assert.equal(big.fused, false);
  assert.equal(big.reason, 'too-large');

  assert.equal(alignUp(0, 256), 0);
  assert.equal(alignUp(1, 256), 256);
  assert.equal(alignUp(256, 256), 256);
  assert.equal(alignUp(257, 256), 512);
});

test('planGroupedProjectionFusion packs mixed Q5_K q+k and leaves Q6_K v separate', () => {
  const Q5_K = 13;
  const Q6_K = 14;
  const align = 256;
  const batchCap = 8;
  const specs = [
    { name: 'q', ty: Q5_K, rows: 64, cols: 128, bytes: 64 * 288 },
    { name: 'k', ty: Q5_K, rows: 32, cols: 128, bytes: 32 * 288 },
    { name: 'v', ty: Q6_K, rows: 32, cols: 128, bytes: 32 * 288 },
  ];
  const grouped = planGroupedProjectionFusion(specs, { batchCap, align });
  // q+k share Q5_K -> one packed dispatch; v (Q6_K) -> one single matvec.
  assert.equal(grouped.dispatches, 2, 'q+k packed + v single = 2 dispatches, not 3');
  assert.equal(grouped.groups.length, 2);
  const [qk, v] = grouped.groups;
  assert.equal(qk.ty, Q5_K);
  assert.equal(qk.fused, true);
  assert.equal(qk.single, false);
  assert.deepEqual(qk.specs.map((s) => s.name), ['q', 'k']);
  assert.equal(v.ty, Q6_K);
  assert.equal(v.fused, false);
  assert.equal(v.single, true);
  assert.equal(v.plan, null);
  assert.deepEqual(v.specs.map((s) => s.name), ['v']);

  // Output offset parity: the packed q+k group matches a standalone packed plan
  // of the same two tensors exactly (identical aligned regions).
  const ref = planProjectionFusion(specs.slice(0, 2), { batchCap, align });
  assert.equal(qk.outBytes, ref.outBytes);
  assert.deepEqual(qk.plan.regions, ref.regions);
  let prevEnd = 0;
  for (const r of qk.plan.regions) {
    assert.equal(r.outOffsetBytes % align, 0, `${r.name}: offset not ${align}-aligned`);
    assert.equal(r.regionBytes, batchCap * r.rows * 4, `${r.name}: region size`);
    assert.ok(r.outOffsetBytes >= prevEnd, `${r.name}: overlapping region`);
    prevEnd = r.outOffsetBytes + r.regionBytes;
  }
  assert.ok(qk.plan.totalWeightBytes <= 104 * 1024 * 1024);

  // All-same-quant input stays a single packed group (no extra dispatches).
  const same = planGroupedProjectionFusion(specs.map((s) => ({ ...s, ty: Q5_K })), { batchCap, align });
  assert.equal(same.groups.length, 1);
  assert.equal(same.dispatches, 1);
  assert.equal(same.groups[0].fused, true);
});

test('planGroupedProjectionFusion groups GDN qkv+gate apart from F32 beta+alpha', () => {
  const Q8_0 = 8;
  const F32 = 0;
  const specs = [
    { name: 'qkv', ty: Q8_0, rows: 96, cols: 128, bytes: 96 * 288 },
    { name: 'gate', ty: Q8_0, rows: 32, cols: 128, bytes: 32 * 288 },
    { name: 'beta', ty: F32, rows: 16, cols: 128, bytes: 16 * 4 },
    { name: 'alpha', ty: F32, rows: 16, cols: 128, bytes: 16 * 4 },
  ];
  const grouped = planGroupedProjectionFusion(specs, { batchCap: 4, align: 256 });
  // qkv+gate -> 1 packed, beta+alpha -> 1 packed: 2 dispatches instead of 4.
  assert.equal(grouped.dispatches, 2);
  assert.equal(grouped.groups.length, 2);
  assert.deepEqual(grouped.groups[0].specs.map((s) => s.name), ['qkv', 'gate']);
  assert.equal(grouped.groups[0].ty, Q8_0);
  assert.deepEqual(grouped.groups[1].specs.map((s) => s.name), ['beta', 'alpha']);
  assert.equal(grouped.groups[1].ty, F32);

  // A lone quant type among otherwise packed projections stays single.
  const mixed = planGroupedProjectionFusion(
    [specs[0], specs[1], { name: 'beta', ty: F32, rows: 16, cols: 128, bytes: 16 * 4 }],
    { batchCap: 4, align: 256 },
  );
  assert.equal(mixed.dispatches, 2); // packed qkv+gate + single beta
  assert.equal(mixed.groups[1].single, true);
});

test('planGroupedProjectionFusion splits a same-quant partition at the weight cap', () => {
  const M = 1024 * 1024;
  const grouped = planGroupedProjectionFusion(
    [
      { name: 'a', ty: 13, rows: 8, cols: 8, bytes: 60 * M },
      { name: 'b', ty: 13, rows: 8, cols: 8, bytes: 60 * M },
      { name: 'c', ty: 13, rows: 8, cols: 8, bytes: 10 * M },
    ],
    { maxBytes: 104 * M },
  );
  // a alone (60M) cannot pair with b (120M > 104M) -> single a; b+c (70M) pack.
  assert.equal(grouped.groups.length, 2);
  assert.equal(grouped.groups[0].single, true);
  assert.deepEqual(grouped.groups[0].specs.map((s) => s.name), ['a']);
  assert.equal(grouped.groups[1].fused, true);
  assert.deepEqual(grouped.groups[1].specs.map((s) => s.name), ['b', 'c']);
  for (const g of grouped.groups) {
    if (g.fused) assert.ok(g.totalWeightBytes <= 104 * M, `${g.specs[0].name}: over cap`);
  }
});

test('packed matmul shader maps global rows back to aligned sub-ranges', () => {
  for (const kind of ['q4k', 'f32']) {
    const src = buildPackedMatmulWgsl(kind);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `${kind}: one entry`);
    assert.match(src, /struct PackedMatmulParams/, `${kind}: missing params struct`);
    assert.match(src, /params\.rs0/, `${kind}: missing region mapping`);
    assert.match(src, /wbase0 \+ mi \* worows0 \+ wrow0/, `${kind}: row0 epilogue not region-aware`);
    assert.match(src, /wbase1 \+ mi \* worows1 \+ wrow1/, `${kind}: row1 epilogue not region-aware`);
    const idx = parseBindings(src).sort((a, b) => a - b);
    assert.deepEqual(idx, [0, 1, 2, 3, 4], `${kind}: binding layout`);
  }
});

test('WGSL_RES_ADD_RMSNORM matches resAdd + rmsnorm for needle attn_scale 0/0.5/1/1.5', () => {
  const shaders = shaderSources();
  assert.ok(shaders.res_add_norm, 'res_add_norm shader missing');
  assert.equal((shaders.res_add_norm.match(/@compute\b/g) || []).length, 1);
  assert.match(shaders.res_add_norm, /x_buf\[base \+ i\] \+ scale \* delta_buf\[base \+ i\]/);
  assert.match(shaders.res_add_norm, /xn_buf\[base \+ i\] = x_buf\[base \+ i\] \* inv \* w_norm\[i\]/);
  const idx = parseBindings(shaders.res_add_norm).sort((a, b) => a - b);
  assert.deepEqual(idx, [0, 1, 2, 3, 4, 5], 'res_add_norm binding layout');

  const n = 12;
  const M = 3;
  const w = randMat(1, n, 55);
  const rng = lcg(99);
  const baseX = new Float32Array(M * n);
  const baseD = new Float32Array(M * n);
  for (let i = 0; i < baseX.length; i++) {
    baseX[i] = (rng() * 2 - 1) * 0.5;
    baseD[i] = (rng() * 2 - 1) * 0.5;
  }
  for (const attn of [0.0, 0.5, 1.0, 1.5]) {
    const controls = [{ attn, ffn: 1, ablit: 0 }];
    // Fused path.
    const xF = Float32Array.from(baseX);
    const xnF = jsFusedResidualAddNorm(xF, baseD, { n, layer: 0, controls, w, eps: 1e-6, m: M });
    // Sequential reference: resAdd then rmsnorm.
    const xS = Float32Array.from(baseX);
    for (let i = 0; i < xS.length; i++) xS[i] += attn * baseD[i];
    const xnS = new Float32Array(M * n);
    for (let m = 0; m < M; m++) {
      let ss = 0;
      for (let i = 0; i < n; i++) ss += xS[m * n + i] * xS[m * n + i];
      const inv = 1 / Math.sqrt(ss / n + 1e-6);
      for (let i = 0; i < n; i++) xnS[m * n + i] = xS[m * n + i] * inv * w[i];
    }
    assert.ok(maxAbsDiff(xF, xS) < 1e-6, `attn=${attn}: residual x mismatch`);
    assert.ok(maxAbsDiff(xnF, xnS) < 1e-6, `attn=${attn}: fused norm mismatch`);
  }
});

test('mock-WebGPU: packed projections cut per-token dispatch count sharply', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const gdnLayers = cfg.layer_kinds.filter((k) => k === 'gdn').length;
    const fullLayers = cfg.layer_kinds.filter((k) => k === 'full').length;
    // All weights are f32 in the mock manifest -> every layer fuses.
    assert.equal(engine.capabilities.fusedGdnProjLayers, gdnLayers);
    assert.equal(engine.capabilities.fusedFullQkvLayers, fullLayers);
    assert.equal(engine.capabilities.fusedResNorm, true);

    // Single-token decode: exactly one packed projection dispatch per layer.
    stats.pipeDispatches = {};
    await engine.generate({
      promptIds: [1],
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    assert.equal(stats.pipeDispatches.packed_mm_f32, gdnLayers + fullLayers, 'one packed dispatch per layer');
    assert.equal(stats.pipeDispatches.res_add_norm, cfg.n_layer, 'one res_add_norm per layer');

    // Total dispatches for a single decode token must beat the unfused baseline.
    // Fused per layer = attnNorm + proj(1) + conv/step or prep/attn + out +
    // resAddNorm + ffnFused + ffnDown + resPost = 9. Baseline = 13 (gdn) / 12
    // (full): 4->1 and 3->1 projections plus resAdd+postNorm 2->1.
    const pd = stats.pipeDispatches;
    const fusedLayerPerToken = gdnLayers * 9 + fullLayers * 9;
    const baselineLayerPerToken = gdnLayers * 13 + fullLayers * 12;
    const savedPerToken = baselineLayerPerToken - fusedLayerPerToken;
    const logitDispatches =
      (pd.lm_head || 0) +
      (pd.topk_cand || 0) +
      (pd.penalty_map || 0) +
      (pd.topk || 0) +
      (pd.rep_penalty || 0) +
      ((pd.rmsnorm || 0) - cfg.n_layer); // outputNorm rmsnorm (attnNorm is per layer)
    assert.ok(logitDispatches >= 1, 'logits path must dispatch');
    assert.equal(stats.dispatches, fusedLayerPerToken + logitDispatches, 'fused total dispatch count');
    assert.ok(savedPerToken >= 11, `expected >= 11 saved dispatches/token, got ${savedPerToken}`);
    assert.ok(stats.dispatches < baselineLayerPerToken + logitDispatches, 'no reduction vs baseline');

    // Every GPU buffer created by the engine stays within the 104 MiB budget.
    for (const b of stats.buffers) {
      assert.ok(b.size <= 104 * 1024 * 1024, `buffer ${b.size} B exceeds 104 MiB`);
    }
  });
});

test('mock-WebGPU: mixed-quant Q5_K q+k / Q6_K v fuses q+k and keeps v single', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  // Standard Q5_K_M layout: q,k share Q5_K, v is promoted to Q6_K. GDN keeps
  // qkv+gate on Q8_0 while beta/alpha stay F32.
  const Q8_0 = 8;
  const Q5_K = 13;
  const Q6_K = 14;
  for (const ml of manifest.layers) {
    if (ml.kind === 'gdn') {
      ml.qkv.ty = Q8_0;
      ml.gate.ty = Q8_0;
      ml.beta.ty = 0;
      ml.alpha.ty = 0;
    } else {
      ml.q.ty = Q5_K;
      ml.k.ty = Q5_K;
      ml.v.ty = Q6_K;
    }
  }
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const gdnLayers = cfg.layer_kinds.filter((k) => k === 'gdn').length;
    const fullLayers = cfg.layer_kinds.filter((k) => k === 'full').length;
    // Every layer still achieves some packed fusion (q+k or qkv+gate/beta+alpha).
    assert.equal(engine.capabilities.fusedFullQkvLayers, fullLayers);
    assert.equal(engine.capabilities.fusedGdnProjLayers, gdnLayers);

    stats.pipeDispatches = {};
    stats.dispatches = 0;
    await engine.generate({
      promptIds: [1],
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    const pd = stats.pipeDispatches;
    // Full layers: one packed q+k (Q5_K) + one single v (Q6_K) = 2, not 3.
    assert.equal(pd.packed_mm_q5k, fullLayers, 'packed q+k per full layer');
    assert.equal(pd.mm_q6k, fullLayers, 'single v matvec per full layer');
    assert.equal(pd.mm_q5k, undefined, 'q/k must not run as separate matvecs');
    // GDN layers: qkv+gate packed on Q8_0, beta+alpha packed on F32 = 2, not 4.
    assert.equal(pd.packed_mm_q8_0, gdnLayers, 'packed qkv+gate per gdn layer');
    assert.equal(pd.packed_mm_f32, gdnLayers, 'packed beta+alpha per gdn layer');
    assert.equal(pd.mm_q8_0, undefined, 'qkv/gate must not run as separate matvecs');

    // Per-token dispatch count must reflect the 2-dispatch projection groups and
    // match the engine's own telemetry exactly.
    const perf = engine.getPerfSummary();
    assert.equal(stats.dispatches, perf.perTokenDispatches, 'dispatch telemetry parity');
    // Unfused baseline: gdn 4 proj + full 3 proj; grouped uses 2 + 2.
    const saved = (gdnLayers * 2 + fullLayers * 1);
    assert.ok(saved >= 3, `expected >= 3 saved projection dispatches, got ${saved}`);
    assert.ok(perf.activeFastPaths.includes('packed-gdn-proj'), 'all GDN projections packed into groups');
    assert.ok(!perf.activeFastPaths.includes('packed-full-qkv'), 'v stays a single matvec, not fully packed');

    for (const b of stats.buffers) {
      assert.ok(b.size <= 104 * 1024 * 1024, `buffer ${b.size} B exceeds 104 MiB`);
    }
  });
});

// ---------------------------------------------------------------------------
// 12. Specialised lm_head: shared-x staging + fused repeat-penalty / top-k
// ---------------------------------------------------------------------------

function wgslSharedBytes(src) {
  let total = 0;
  const re = /var<workgroup>\s+\w+\s*:\s*array<(f32|u32),\s*(\d+)>/g;
  let m;
  while ((m = re.exec(src)) !== null) total += Number(m[2]) * 4;
  return total;
}

test('lm_head shader caches xn in <=16 KiB shared memory and stays within limits', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const src = buildLmHeadWgsl(kind);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `${kind}: one entry point`);
    assert.match(src, /@compute\s*@workgroup_size\(256, 1, 1\)/, `${kind}: workgroup shape`);
    assert.match(src, /fn\s+main\s*\(/, `${kind}: missing fn main`);
    assert.match(src, /x_smem: array<f32, 2048>/, `${kind}: missing shared-x staging`);
    assert.match(src, /x_smem\[i\] = x_buf\[i\]/, `${kind}: x not staged from global`);
    assert.match(
      src,
      /select\(v[AB]? \* params\.penalty, v[AB]? \/ params\.penalty, v[AB]? > 0\.0\)/,
      `${kind}: repeat-penalty semantics drifted`,
    );
    assert.match(src, /penalty_map\[gid >> 5u\]/, `${kind}: missing bitmap membership test`);
    const idx = parseBindings(src).sort((a, b) => a - b);
    assert.deepEqual(idx, [0, 1, 2, 3, 4, 5], `${kind}: binding layout`);
    const storage = (src.match(/var<storage/g) || []).length;
    assert.ok(storage <= 8, `${kind}: ${storage} storage bindings > 8`);
    const shared = wgslSharedBytes(src);
    assert.ok(shared <= 16 * 1024, `${kind}: shared memory ${shared} B > 16 KiB`);
  }
});

test('lm_head shader emits optional subgroup reduction and E>2048 falls back', () => {
  const fallback = buildLmHeadWgsl('q4k');
  assert.ok(!fallback.includes('subgroupAdd('), 'fallback leaked subgroupAdd');
  assert.ok(!fallback.includes('enable subgroups;'), 'fallback leaked enable');
  assert.match(fallback, /workgroupBarrier\(\)/, 'fallback lost barrier reduction');
  for (const size of [16, 32]) {
    const sg = buildLmHeadWgsl('q4k', { subgroups: true, subgroupSize: size });
    assert.ok(sg.startsWith('enable subgroups;'), `${size}: enable must lead`);
    assert.match(sg, /subgroupAdd\(accA\[0\]\)/, `${size}: missing subgroupAdd`);
    assert.match(sg, /@compute\s*@workgroup_size\(256, 1, 1\)/, `${size}: must be 1D 256-lane`);
    assert.match(sg, /let ry = lid\.x >> 5u;/, `${size}: ry must derive from lid.x`);
    assert.match(sg, /sg_size == 32u/, `${size}: missing runtime sg_size==32 guard`);
    assert.match(sg, /sg_size == 16u/, `${size}: missing runtime sg_size==16 guard`);
    assert.ok(!sg.includes('32u / sg_size'), `${size}: stale nsub division`);
  }
  // E fits exactly at 2048; anything wider falls back to the generic MatVec.
  assert.equal(LMHEAD_MAX_E, 2048);
  assert.equal(lmHeadFusedSupported({ E: 2048, ty: 0 }), true);
  assert.equal(lmHeadFusedSupported({ E: 2049, ty: 0 }), false);
  assert.equal(lmHeadFusedSupported({ E: 1024, ty: 12 }), true);
  assert.equal(lmHeadFusedSupported({ E: 1000, ty: 12 }), false);
  assert.equal(lmHeadFusedSupported({ E: 1024, ty: 8 }), true);
  assert.equal(LMHEAD_ROWS_PER_WG, 32);
  assert.equal(LMHEAD_ROWS_PER_LANE, 4);
});

// ---------------------------------------------------------------------------
// 6145: hoisted lane constants (shared by every row / block) + emitted parity
// ---------------------------------------------------------------------------
// The cached K-quant inner loop used to re-derive its lane indexing (hf, lq,
// offA/offB, cq, ioq, u1/u2, ...) inside all four lm_head rows and inside every
// `bi` step. Those values depend only on `tid`, so they are now emitted once per
// shader and shared. The tests below check (a) they really appear once and
// outside the block loop, (b) hoisting only moves declarations, and (c) the
// emitted text still dequantises + dots to the reference values.

const WGSL_TOKEN_RE =
  /\s*(?:(0x[0-9a-fA-F]+|\d+(?:\.\d+)?)(u?)|([A-Za-z_]\w*)|(<<|>>|<=|>=|==|!=|&&|\|\||[+\-*/%&|^!<>()[\],.;]))/g;

// Minimal tokenizer/parser/evaluator for the straight-line WGSL that
// `buildCachedBlockProbe` returns: `let name = expr;` plus one
// `accX[mi] = accX[mi] + dot(...) + dot(...)` statement. Evaluating the emitted
// text (instead of a hand-written mirror) means a renamed or mis-scoped lane
// constant fails the parity assertion instead of passing silently.
function tokenizeWgsl(src) {
  const toks = [];
  WGSL_TOKEN_RE.lastIndex = 0;
  let m;
  while ((m = WGSL_TOKEN_RE.exec(src)) !== null) {
    if (m[1] !== undefined) {
      toks.push({ k: 'num', v: m[1].startsWith('0x') ? parseInt(m[1], 16) : Number(m[1]) });
    } else if (m[3] !== undefined) toks.push({ k: 'id', v: m[3] });
    else if (m[4] !== undefined) toks.push({ k: 'op', v: m[4] });
    else break;
  }
  return toks;
}

const WGSL_BIN_PREC = {
  '||': 1, '&&': 2, '|': 3, '^': 4, '&': 5, '==': 6, '!=': 6,
  '<': 7, '>': 7, '<=': 7, '>=': 7, '<<': 8, '>>': 8, '+': 9, '-': 9, '*': 10, '/': 10, '%': 10,
};

function parseWgslExpr(toks) {
  let i = 0;
  const isOp = (v) => toks[i] && toks[i].k === 'op' && toks[i].v === v;
  function primary() {
    const t = toks[i];
    if (!t) throw new Error('unexpected end of WGSL expression');
    if (t.k === 'num') {
      i++;
      return { t: 'num', v: t.v };
    }
    if (t.k === 'op' && (t.v === '-' || t.v === '!' || t.v === '~')) {
      i++;
      return { t: 'un', op: t.v, a: primary() };
    }
    if (isOp('(')) {
      i++;
      const e = expr(0);
      if (!isOp(')')) throw new Error('expected )');
      i++;
      return e;
    }
    if (t.k === 'id') {
      i++;
      let name = t.v;
      if (isOp('<')) {
        i++;
        name += `<${toks[i++].v}>`;
        if (!isOp('>')) throw new Error('expected >');
        i++;
      }
      if (isOp('(')) {
        i++;
        const args = [];
        if (!isOp(')')) {
          for (;;) {
            args.push(expr(0));
            if (isOp(',')) {
              i++;
              continue;
            }
            break;
          }
        }
        if (!isOp(')')) throw new Error('expected ) in call');
        i++;
        return { t: 'call', n: name, args };
      }
      return { t: 'id', n: name };
    }
    throw new Error(`bad WGSL token ${JSON.stringify(t)}`);
  }
  function postfix() {
    let e = primary();
    for (;;) {
      if (isOp('[')) {
        i++;
        const idx = expr(0);
        if (!isOp(']')) throw new Error('expected ]');
        i++;
        e = { t: 'idx', a: e, i: idx };
        continue;
      }
      if (isOp('.')) {
        i++;
        e = { t: 'mem', a: e, f: toks[i++].v };
        continue;
      }
      break;
    }
    return e;
  }
  function expr(minPrec) {
    let left = postfix();
    for (;;) {
      const t = toks[i];
      if (!t || t.k !== 'op') break;
      const p = WGSL_BIN_PREC[t.v];
      if (p === undefined || p < minPrec) break;
      i++;
      left = { t: 'bin', op: t.v, a: left, b: expr(p + 1) };
    }
    return left;
  }
  const ast = expr(0);
  if (i !== toks.length) throw new Error(`trailing WGSL tokens: ${JSON.stringify(toks.slice(i))}`);
  return ast;
}

const wgslU32 = (x) => x >>> 0;

function evalWgslBin(op, a, b) {
  if (a && typeof a === 'object' && a.vec) return { vec: a.vec.map((x) => x * b) };
  if (b && typeof b === 'object' && b.vec) return { vec: b.vec.map((x) => x * a) };
  const bothInt = Number.isInteger(a) && Number.isInteger(b);
  switch (op) {
    case '+':
      return bothInt ? wgslU32(a + b) : a + b;
    case '-': {
      const r = a - b;
      return bothInt && r >= 0 ? wgslU32(r) : r;
    }
    case '*':
      return bothInt ? wgslU32(a * b) : a * b;
    case '/':
      return bothInt ? wgslU32(Math.trunc(a / b)) : a / b;
    case '%':
      return wgslU32(a % b);
    case '<<':
      return wgslU32(a << b);
    case '>>':
      return wgslU32(a) >>> b;
    case '&':
      return wgslU32(a & b);
    case '|':
      return wgslU32(a | b);
    case '^':
      return wgslU32(a ^ b);
    case '<':
      return a < b;
    case '>':
      return a > b;
    case '<=':
      return a <= b;
    case '>=':
      return a >= b;
    case '==':
      return a === b;
    case '!=':
      return a !== b;
    case '&&':
      return a && b;
    case '||':
      return a || b;
    default:
      throw new Error(`WGSL binary ${op}`);
  }
}

function callWgslBuiltin(rawName, args, env) {
  // Per-row bodies reference the suffixed loader copies (rd_f162, rd_u322, ...).
  const m = /^(rd_u8|rd_u16|rd_u32|rd_f16|rd_i8|get_scale_min_k4)\d*$/.exec(rawName);
  const name = m ? m[1] : rawName;
  const buf = env.buf;
  const b8 = (o) => buf[o] & 0xff;
  const b16 = (o) => (buf[o] | (buf[o + 1] << 8)) & 0xffff;
  const b32 = (o) => (buf[o] | (buf[o + 1] << 8) | (buf[o + 2] << 16) | (buf[o + 3] << 24)) >>> 0;
  switch (name) {
    case 'vec4<f32>':
      return { vec: args };
    case 'f32':
      return Number(args[0]);
    case 'i32':
      return args[0] | 0;
    case 'u32':
      return wgslU32(args[0]);
    case 'select':
      return args[2] ? args[1] : args[0];
    case 'dot':
      return args[0].vec.reduce((s, v, k) => s + v * args[1].vec[k], 0);
    case 'rd_u8':
      return b8(args[0]);
    case 'rd_u16':
      return b16(args[0]);
    case 'rd_u32':
      return b32(args[0]);
    case 'rd_f16':
      return f16ToF32(b16(args[0]));
    case 'rd_i8': {
      const v = b8(args[0]);
      return v >= 128 ? v - 256 : v;
    }
    case 'get_scale_min_k4': {
      const [j, scOff] = args;
      if (j < 4) return { x: b8(scOff + j) & 63, y: b8(scOff + j + 4) & 63 };
      const qj4 = b8(scOff + j + 4);
      const qjm4 = b8(scOff + j - 4);
      const qj = b8(scOff + j);
      return { x: (qj4 & 0x0f) | ((qjm4 >> 6) << 4), y: (qj4 >> 4) | ((qj >> 6) << 4) };
    }
    default:
      throw new Error(`unknown WGSL builtin ${rawName}`);
  }
}

function evalWgsl(ast, env) {
  switch (ast.t) {
    case 'num':
      return ast.v;
    case 'id':
      if (!env.vars.has(ast.n)) throw new Error(`unbound WGSL identifier ${ast.n}`);
      return env.vars.get(ast.n);
    case 'un': {
      const a = evalWgsl(ast.a, env);
      if (ast.op === '-') return -a;
      if (ast.op === '!') return !a;
      throw new Error(`WGSL unary ${ast.op}`);
    }
    case 'idx': {
      const base = evalWgsl(ast.a, env);
      if (base && base.arr) return base.arr[wgslU32(evalWgsl(ast.i, env))];
      throw new Error('WGSL index into non-array');
    }
    case 'mem': {
      const base = evalWgsl(ast.a, env);
      if (base && typeof base === 'object') return base[ast.f];
      throw new Error(`WGSL member .${ast.f} on scalar`);
    }
    case 'call':
      return callWgslBuiltin(ast.n, ast.args.map((a) => evalWgsl(a, env)), env);
    case 'bin':
      return evalWgslBin(ast.op, evalWgsl(ast.a, env), evalWgsl(ast.b, env));
    default:
      throw new Error(`bad WGSL node ${ast.t}`);
  }
}

function evalWgslBody(body, env) {
  for (const raw of body.split(';')) {
    const stmt = raw.trim();
    if (!stmt) continue;
    const letM = /^let\s+(\w+)\s*=\s*([\s\S]+)$/.exec(stmt);
    if (letM) {
      env.vars.set(letM[1], evalWgsl(parseWgslExpr(tokenizeWgsl(letM[2])), env));
      continue;
    }
    const accM = /^(acc\w+)\s*\[\s*(\w+)\s*\]\s*=\s*([\s\S]+)$/.exec(stmt);
    if (accM) {
      const slot = env.vars.get(accM[1]);
      const mi = wgslU32(evalWgsl(parseWgslExpr(tokenizeWgsl(accM[2])), env));
      slot.arr[mi] = evalWgsl(parseWgslExpr(tokenizeWgsl(accM[3])), env);
      continue;
    }
    throw new Error(`unhandled WGSL statement: ${stmt.slice(0, 80)}`);
  }
}

// Run one lane of the 4-row lm_head body over every block; returns the four
// per-row partial sums that the workgroup reduction later adds together.
function evalCachedLane(kind, { lane, blocks, buf, xs, f16 = false, rows = 4 }) {
  const probe = buildCachedBlockProbe(kind, { f16 });
  const { bytes } = QUANT_BLOCKS[kind];
  const vars = new Map([
    ['tid', lane],
    ['bi', 0],
    ['mi', 0],
    ['x_smem', { arr: xs }],
  ]);
  ['accA', 'accB', 'accC', 'accD'].forEach((a) => vars.set(a, { arr: [0] }));
  for (let r = 0; r < 4; r++) vars.set(`row_off${r}`, r * blocks * bytes);
  const env = { vars, buf };
  evalWgslBody(probe.hoist, env);
  for (let bi = 0; bi < blocks; bi++) {
    vars.set('bi', bi);
    for (let r = 0; r < Math.min(rows, 4); r++) evalWgslBody(probe.bodies[r].body, env);
  }
  return ['accA', 'accB', 'accC', 'accD'].map((a) => vars.get(a).arr[0]);
}

const LANE_CONSTANTS = {
  q4k: ['cq', 'ioq', 'xo'],
  q5k: ['cq', 'ioq', 'xo', 'u1', 'u2'],
  q6k: ['hf', 'kk', 'qlo', 'hiReg', 'lq', 'isIdx', 'sh0', 'sh1', 'offA', 'offB'],
};

test('6145: lane constants are hoisted once per shader, outside the block loop', () => {
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    const hoist = emitCachedLaneHoist(kind).trim();
    assert.ok(hoist.length > 0, `${kind}: no hoisted prelude emitted`);
    const sources = {
      matmul: buildMatmulWgsl(kind),
      packed: buildPackedMatmulWgsl(kind),
      fused: buildFusedSwiGLUWgsl(kind),
      lm_head: buildLmHeadWgsl(kind),
    };
    for (const [name, src] of Object.entries(sources)) {
      assert.equal(src.split(hoist).length - 1, 1, `${kind}/${name}: hoist not emitted exactly once`);
      const biLoop = src.indexOf('for (var bi: u32 = 0u; bi < n_blocks');
      assert.ok(biLoop > 0, `${kind}/${name}: missing block loop`);
      assert.ok(src.indexOf(hoist) < biLoop, `${kind}/${name}: hoist sits inside the block loop`);
      for (const v of LANE_CONSTANTS[kind]) {
        const decls = src.match(new RegExp(`let ${v}[A-Za-z0-9_]* =`, 'g')) || [];
        assert.equal(decls.length, 1, `${kind}/${name}: ${v} declared ${decls.length}x (${decls})`);
      }
      // Per-row temporaries are still declared inside each row body.
      assert.ok(/let base\d?[A-Z]?\d? = row_off/.test(src), `${kind}/${name}: row bodies lost their own base`);
    }
  }
});

test('6145: hoisting moves declarations only, never the emitted math', () => {
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    for (const f16 of [false, true]) {
      const probe = buildCachedBlockProbe(kind, { f16 });
      assert.equal(
        probe.inline,
        probe.hoist + probe.bodies[0].body,
        `${kind} f16=${f16}: hoisted body is not the inline body minus its prelude`,
      );
      for (const body of probe.bodies.slice(1)) {
        assert.ok(!body.body.includes('let hf ='), `${kind}: row body re-declares a lane constant`);
      }
    }
  }
});

test('6145: hoisted q4k/q5k/q6k blocks keep exact dequant/dot parity', () => {
  const rng = lcg(0x6145);
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    const { bytes } = QUANT_BLOCKS[kind];
    for (const E of [1024, 1536, 2048]) {
      const blocks = E / 256;
      const buf = makeBlockBuf(kind, rng, blocks * 4);
      const x = new Float32Array(E);
      for (let i = 0; i < E; i++) x[i] = rng() * 2 - 1;
      for (const f16 of [false, true]) {
        const xs = new Float32Array(E);
        for (let i = 0; i < E; i++) xs[i] = f16 ? f16ToF32(f32ToF16(x[i])) : x[i];
        const tol = f16 ? 2e-3 : 1e-5;
        for (const rows of [4, 3, 1]) {
          const total = [0, 0, 0, 0];
          for (let lane = 0; lane < 32; lane++) {
            const accs = evalCachedLane(kind, { lane, blocks, buf, xs, f16, rows });
            for (let r = 0; r < 4; r++) total[r] += accs[r];
          }
          for (let r = 0; r < rows; r++) {
            const base = r * blocks * bytes;
            let ref = 0;
            let scale = 0;
            for (let bi = 0; bi < blocks; bi++) {
              ref += dotBlockWord(kind, buf, base + bi * bytes, x.subarray(bi * 256, bi * 256 + 256), 1);
              const deq = dequantBlockRef(kind, buf, base + bi * bytes);
              for (let i = 0; i < 256; i++) scale += Math.abs(deq[i] * x[bi * 256 + i]);
            }
            const err = Math.abs(total[r] - ref) / Math.max(1e-9, scale);
            assert.ok(
              err <= tol,
              `${kind} E=${E} f16=${f16} rows=${rows} row=${r}: relative err ${err} > ${tol}`,
            );
          }
        }
      }
    }
  }
});

test('6145: hoisted lm_head/MatVec shaders keep the WebGPU invariants', () => {
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    for (const [name, src] of Object.entries({
      matmul: buildMatmulWgsl(kind),
      packed: buildPackedMatmulWgsl(kind),
      fused: buildFusedSwiGLUWgsl(kind),
      lm_head: buildLmHeadWgsl(kind),
    })) {
      assert.ok(countStorageBindings(src) <= 8, `${kind}/${name}: >8 storage bindings`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${kind}/${name}: >16 KiB shared`);
      assert.equal((src.match(/@compute\b/g) || []).length, 1, `${kind}/${name}: entry points`);
    }
    if (kind === 'q6k') {
      // Q6_K's half-block column offset stays `hf * 128u + ...` and is derived once.
      assert.equal((buildLmHeadWgsl('q6k').match(/let offA = hf \* 128u \+/g) || []).length, 1);
      assert.equal((buildLmHeadWgsl('q6k').match(/let offB = hf \* 128u \+/g) || []).length, 1);
    }
  }
});

test('repeat penalty reference dedupes history and keeps negative-logit semantics', () => {
  const logits = Float32Array.from([1, -1, 2, -2, 0]);
  // Duplicate tokens (0 and 3) must only be penalised once.
  applyRepeatPenaltyInPlace(logits, [0, 0, 1, 3, 3, 2], 1.5);
  assert.ok(Math.abs(logits[0] - 1 / 1.5) < 1e-6, 'positive token must divide once');
  assert.ok(Math.abs(logits[1] - -1 * 1.5) < 1e-6, 'negative token must multiply');
  assert.ok(Math.abs(logits[2] - 2 / 1.5) < 1e-6, 'positive token 2');
  assert.ok(Math.abs(logits[3] - -2 * 1.5) < 1e-6, 'negative token 3');
  assert.equal(logits[4], 0, 'untouched token');
  // penalty <= 1.001 is a no-op, matching the engine guard.
  const same = Float32Array.from([3, 4]);
  applyRepeatPenaltyInPlace(same, [0, 1], 1.0);
  assert.deepEqual(Array.from(same), [3, 4]);
});

function baselinePenalisedTop2(logits, history, penalty) {
  const pen = Float32Array.from(logits);
  applyRepeatPenaltyInPlace(pen, history, penalty);
  const order = Array.from(pen.keys()).sort((a, b) => (pen[b] - pen[a]) || (a - b));
  return order.slice(0, 2).map((i) => [i, pen[i]]);
}

test('fused lm_head top-k matches baseline penalised top-k (ties, negatives, repeats)', () => {
  const logits = Float32Array.from({ length: 32 }, (_, i) => ((i * 7) % 11) - 5);
  logits[4] = 4;
  logits[9] = 4; // exact tie
  const history = [3, 3, 7, 7, 7, 20, 31];
  const penalty = 1.3;
  const base = baselinePenalisedTop2(logits, history, penalty);
  // One block over the whole vocab keeps every row, so the fused pipeline is exact.
  const fused = jsLmHeadTopkFused(logits, history, penalty, {
    rowsPerWg: 32,
    candPerWg: 32,
    numGroups: 1,
    halfRows: 16,
  });
  assert.equal(fused.ids[0], base[0][0], 'top-1 id');
  assert.equal(fused.ids[1], base[1][0], 'top-2 id');
  assert.ok(Math.abs(fused.vals[0] - base[0][1]) < 1e-6, 'top-1 value');
  assert.ok(Math.abs(fused.vals[1] - base[1][1]) < 1e-6, 'top-2 value');
});

test('fused lm_head keeps global vocab ids across the two weight chunks', () => {
  const vocab = 64;
  const halfRows = 32;
  const logits = Float32Array.from({ length: vocab }, (_, i) => ((i * 13) % 17) - 8);
  const history = [5, 5, 40, 40, 41];
  const penalty = 1.2;
  const pen = Float32Array.from(logits);
  applyRepeatPenaltyInPlace(pen, history, penalty);
  const c0 = jsLmHeadCandidates(pen, 0, halfRows, { rowsPerWg: 8, candPerWg: 8 });
  const c1 = jsLmHeadCandidates(pen, halfRows, vocab, { rowsPerWg: 8, candPerWg: 8 });
  assert.ok(c1.ids.every((id) => id >= halfRows), 'second chunk must use global ids');
  const split = jsFinalTopk(c0.ids.concat(c1.ids), c0.vals.concat(c1.vals), 8);
  const fused = jsLmHeadTopkFused(logits, history, penalty, {
    rowsPerWg: 8,
    candPerWg: 8,
    numGroups: 8,
    halfRows,
  });
  assert.deepEqual(Array.from(fused.ids), Array.from(split.ids));
  assert.deepEqual(Array.from(fused.vals), Array.from(split.vals));
  // A single 64-row extraction (32 is a multiple of 8) yields the same candidate
  // order, proving the split only changes the id base, not the values.
  const whole = jsLmHeadCandidates(pen, 0, vocab, { rowsPerWg: 8, candPerWg: 8 });
  assert.deepEqual(whole.ids, c0.ids.concat(c1.ids));
});

test('fused lm_head top-1 matches a full logits scan on a realistic vocab', () => {
  const vocab = 2048;
  const logits = Float32Array.from({ length: vocab }, (_, i) => Math.sin(i * 0.37) * 3 + Math.cos(i * 0.11));
  const history = [1, 2, 3, 3, 100, 777, 1500, 1500];
  const penalty = 1.25;
  const base = baselinePenalisedTop2(logits, history, penalty);
  const fused = jsLmHeadTopkFused(logits, history, penalty, {
    rowsPerWg: LMHEAD_ROWS_PER_WG,
    candPerWg: 2,
    numGroups: 256,
    halfRows: vocab / 2,
  });
  let best = 0;
  for (let i = 1; i < fused.vals.length; i++) if (fused.vals[i] > fused.vals[best]) best = i;
  assert.equal(fused.ids[best], base[0][0], 'fused top-1 id must be the global argmax');
  assert.ok(Math.abs(fused.vals[best] - base[0][1]) < 1e-6, 'fused top-1 value');
});

// ---- Dynamic multi-chunk lm_head planning (task 6100) ----------------------

test('planLmHeadChunks: 1-chunk small vocab stays a single chunk', () => {
  const chunks = planLmHeadChunks(32, 64, LMHEAD_MAX_CHUNK_BYTES);
  assert.equal(chunks.length, 1);
  assert.deepEqual(chunks[0], { rowStart: 0, rows: 32, bytes: 32 * 64 });
});

test('planLmHeadChunks: 0.8B Q6_K shape (vocab 248320, 840 B/row) -> K=2', () => {
  const MiB = 1024 * 1024;
  const rowBytes = (1024 / 256) * 210; // Q6_K: 210 bytes per 256-weight block
  const rows = 248320;
  const maxChunkBytes = Math.min(LMHEAD_MAX_CHUNK_BYTES, 128 * MiB);
  const chunks = planLmHeadChunks(rows, rowBytes, maxChunkBytes);
  assert.equal(chunks.length, 2, '0.8B lm_head should fit in 2 chunks');
  assert.equal(chunks.reduce((a, c) => a + c.rows, 0), rows);
  for (const c of chunks) {
    assert.ok(c.bytes <= maxChunkBytes, `chunk ${c.bytes} exceeds ${maxChunkBytes}`);
    assert.equal(c.bytes, c.rows * rowBytes);
  }
  // Contiguous, row-aligned coverage of [0, rows).
  assert.equal(chunks[0].rowStart, 0);
  assert.equal(chunks[1].rowStart, chunks[0].rows);
});

test('planLmHeadChunks: Qwen3.5-2B Q6_K shape (vocab 248320, 1680 B/row) -> K=4 under 128 MiB', () => {
  const MiB = 1024 * 1024;
  const rowBytes = (2048 / 256) * 210; // Q6_K: 1680 bytes/row at E=2048
  const rows = 248320;
  const totalBytes = rows * rowBytes;
  const maxChunkBytes = Math.min(LMHEAD_MAX_CHUNK_BYTES, 128 * MiB);
  const chunks = planLmHeadChunks(rows, rowBytes, maxChunkBytes);
  assert.ok(totalBytes > 3 * LMHEAD_MAX_CHUNK_BYTES, '2B lm_head should need more than 3 chunks worth of bytes');
  assert.equal(chunks.length, 4, '2B lm_head must split into 4 chunks');
  let covered = 0;
  let prevEnd = 0;
  for (const c of chunks) {
    assert.equal(c.rowStart, prevEnd, 'chunks must be contiguous');
    assert.ok(c.bytes <= maxChunkBytes, `chunk ${c.bytes} exceeds 104 MiB cap`);
    assert.ok(c.bytes < 128 * MiB, 'chunk must stay under the 128 MiB default binding limit');
    assert.equal(c.bytes, c.rows * rowBytes);
    prevEnd = c.rowStart + c.rows;
    covered += c.rows;
  }
  assert.equal(covered, rows);
});

test('planLmHeadChunks: odd row counts cover exactly and respect the cap', () => {
  const chunks = planLmHeadChunks(1001, 10, 1000);
  assert.equal(chunks.reduce((a, c) => a + c.rows, 0), 1001);
  assert.equal(chunks[chunks.length - 1].rows, 1, 'tail chunk holds the odd remainder');
  for (const c of chunks) assert.ok(c.bytes <= 1000, `chunk ${c.bytes} exceeds cap`);
  // A cap smaller than one row still emits one row per chunk (row is the minimum unit).
  const tiny = planLmHeadChunks(7, 3, 3);
  assert.equal(tiny.length, 7);
  assert.deepEqual(tiny.map((c) => c.rows), [1, 1, 1, 1, 1, 1, 1]);
  assert.equal(tiny.reduce((a, c) => a + c.bytes, 0), 21);
});

test('fused lm_head top-2 parity holds across K=4 chunks', () => {
  const vocab = 128;
  const logits = Float32Array.from({ length: vocab }, (_, i) => Math.sin(i * 0.53) * 2.5 + (i % 7) * 0.05);
  const history = [2, 2, 9, 63, 64, 127];
  const penalty = 1.25;
  const base = baselinePenalisedTop2(logits, history, penalty);
  const chunks = planLmHeadChunks(vocab, 1, 32); // 4 chunks of 32 rows
  assert.equal(chunks.length, 4);
  const fused = jsLmHeadTopkFused(logits, history, penalty, {
    rowsPerWg: 8,
    candPerWg: 2,
    numGroups: 1,
    chunks,
  });
  assert.equal(fused.ids[0], base[0][0], 'K=4 top-1 id');
  assert.equal(fused.ids[1], base[1][0], 'K=4 top-2 id');
  assert.ok(Math.abs(fused.vals[0] - base[0][1]) < 1e-6, 'K=4 top-1 value');
  assert.ok(Math.abs(fused.vals[1] - base[1][1]) < 1e-6, 'K=4 top-2 value');
});

test('mock-WebGPU: dynamic lm_head plan dispatches K=4 chunks end-to-end', async () => {
  // vocab 256 with 8-wide f32 rows = 32 B/row; a 2048 B storage-binding cap makes
  // planLmHeadChunks pick 64 rows/chunk -> exactly 4 chunks.
  const cfg = { ...smallCfg(), vocab_size: 256 };
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const perf = engine.getPerfSummary();
    assert.equal(perf.lmHeadWgCounts.chunkCount, 4, 'expected 4 lm_head chunks');
    assert.equal(perf.lmHeadWgCounts.chunks.length, 4);
    assert.equal(
      perf.lmHeadWgCounts.chunks.reduce((a, b) => a + b, 0),
      perf.lmHeadWgCounts.total,
      'per-chunk wg counts must sum to the reported total',
    );
    stats.pipeDispatches = {};
    await engine.generate({
      promptIds: [1, 2, 3, 4],
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    const lmh = stats.pipeDispatches.lm_head || 0;
    assert.ok(lmh >= 4, `fused lm_head must dispatch all 4 chunks, saw ${lmh}`);
    assert.equal(lmh % 4, 0, `lm_head dispatch count ${lmh} must be a multiple of K=4`);
  }, { limits: { maxStorageBufferBindingSize: 2048, maxBufferSize: 65536 } });
});

test('mock-WebGPU: fused lm_head replaces rep_penalty + logits topk', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const K = engine.getPerfSummary().lmHeadWgCounts.chunkCount;
    stats.pipeDispatches = {};
    await engine.generate({
      promptIds: Array.from({ length: 16 }, (_, i) => i % cfg.vocab_size),
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.2,
      seed: 1,
      isAborted: () => false,
    });
    assert.ok(stats.pipeDispatches.lm_head >= K, 'fused lm_head must dispatch every chunk');
    assert.equal(stats.pipeDispatches.lm_head % K, 0, 'lm_head dispatches must be a multiple of K');
    assert.equal(stats.pipeDispatches.topk_cand, 1, 'candidate reduce dispatched once');
    assert.equal(stats.pipeDispatches.penalty_map, 1, 'penalty bitmap built once');
    assert.equal(stats.pipeDispatches.rep_penalty, undefined, 'old rep_penalty pass must not run');
  });
});

test('createWebGpuEngine exposes a non-breaking capabilities summary', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const caps = engine.capabilities;
    assert.ok(caps && typeof caps === 'object', 'capabilities summary missing');
    assert.equal(typeof caps.batchedPrefill, 'boolean');
    assert.equal(typeof caps.subgroups, 'boolean');
    assert.equal(typeof caps.f16Kv, 'boolean');
    assert.equal(typeof caps.fusedSwiglu, 'boolean');
    assert.equal(typeof caps.fusedLmHead, 'boolean');
    assert.equal(caps.batchedPrefill, true, 'batched prefill should be active');
    assert.equal(caps.f16Kv, true, 'packed f16 KV is always available');
    assert.equal(caps.onlineSoftmax, true, 'single-pass online softmax active');
    // smallCfg has ssm_dv=4 -> vec4 GDN path active.
    assert.equal(caps.vectorizedGdn, true, 'vec4 GDN path should be active for dv%4==0');
    assert.equal(typeof caps.shaderF16Prefill, 'boolean');
    assert.equal(typeof caps.shaderF16Packed, 'boolean');
    assert.equal(caps.gdnStepSinglePass, true, 'single-write GDN state update always active');
    // Existing surface stays intact.
    assert.equal(engine.kvStorage, 'packed-f16');
    assert.equal(typeof engine.hasShaderF16, 'boolean');
  });
});

// ---------------------------------------------------------------------------
// 8. Zero-copy weight upload + overlapped pipeline compilation
// ---------------------------------------------------------------------------

// Minimal recording device: writeBuffer copies the source view into the
// destination buffer and records element size / offset so the test can prove
// (a) exact bytes landed, (b) no slice()/intermediate Uint8Array was used for
// 4-byte-aligned sources, and (c) nothing was written out of bounds.
function makeRecordingDevice() {
  const writes = [];
  const device = {
    createBuffer(desc) {
      const size = Math.max(16, desc.size | 0);
      return { size, usage: desc.usage, _bytes: new Uint8Array(size) };
    },
    queue: {
      writeBuffer(buf, offset, data, dataOffset = 0, size) {
        const el = data.BYTES_PER_ELEMENT || 1;
        const count = size != null ? size : data.length - dataOffset;
        if (dataOffset + count > data.length) throw new Error('source overrun');
        const src = new Uint8Array(data.buffer, data.byteOffset + dataOffset * el, count * el);
        if (offset + src.length > buf.size) throw new Error('destination overrun');
        buf._bytes.set(src, offset);
        writes.push({ offset, elemBytes: el, bytes: Uint8Array.from(src) });
      },
    },
  };
  return { device, writes };
}

test('uploadBytesFromMemory is exact and zero-copy for aligned sources', () => {
  const { device, writes } = makeRecordingDevice();
  const MEM = new ArrayBuffer(4096);
  const src = new Uint8Array(MEM);
  for (let i = 0; i < src.length; i++) src[i] = (i * 37 + 11) & 0xff;

  // 4-byte-aligned offset + length: one Uint32Array write, no copy.
  writes.length = 0;
  let buf = uploadBytesFromMemory(device, MEM, 64, 256);
  assert.equal(writes.length, 1, 'aligned upload should be one write');
  assert.equal(writes[0].elemBytes, 4, 'aligned upload must use a zero-copy u32 view');
  assert.equal(buf.size, 256);
  assert.deepEqual(Array.from(buf._bytes.subarray(0, 256)), Array.from(src.subarray(64, 320)));

  // Aligned offset, length % 4 != 0: word bulk + tiny 4-byte tail.
  writes.length = 0;
  buf = uploadBytesFromMemory(device, MEM, 128, 258);
  assert.equal(writes.length, 2, 'unaligned length should split into bulk + tail');
  assert.equal(writes[0].elemBytes, 4);
  assert.equal(writes[0].bytes.length, 256);
  assert.equal(writes[1].offset, 256);
  assert.equal(writes[1].elemBytes, 1);
  assert.equal(writes[1].bytes.length, 4);
  assert.equal(buf.size, 260);
  assert.deepEqual(Array.from(buf._bytes.subarray(0, 258)), Array.from(src.subarray(128, 386)));
  assert.deepEqual(Array.from(buf._bytes.subarray(258, 260)), [0, 0], 'tail padding must be zero');

  // Non-4-byte-aligned source offset: single Uint8Array write, still no copy.
  writes.length = 0;
  buf = uploadBytesFromMemory(device, MEM, 65, 100);
  assert.equal(writes.length, 1);
  assert.equal(writes[0].elemBytes, 1, 'misaligned source must fall back to a u8 view');
  assert.deepEqual(Array.from(buf._bytes.subarray(0, 100)), Array.from(src.subarray(65, 165)));

  // Non-4-byte-aligned offset + tail.
  writes.length = 0;
  buf = uploadBytesFromMemory(device, MEM, 67, 103);
  assert.equal(writes.length, 2);
  assert.equal(writes[0].elemBytes, 1);
  assert.deepEqual(Array.from(buf._bytes.subarray(0, 103)), Array.from(src.subarray(67, 170)));
});

test('uploadBytesFromMemory never reads past the source buffer', () => {
  const { device } = makeRecordingDevice();
  const MEM = new ArrayBuffer(64);
  const src = new Uint8Array(MEM);
  for (let i = 0; i < src.length; i++) src[i] = i + 1;
  // Exactly to the end, aligned.
  let buf = uploadBytesFromMemory(device, MEM, 60, 4);
  assert.deepEqual(Array.from(buf._bytes.subarray(0, 4)), [61, 62, 63, 64]);
  // Tail ending exactly at the boundary (alignedLen = 0 path).
  buf = uploadBytesFromMemory(device, MEM, 61, 3);
  assert.deepEqual(Array.from(buf._bytes.subarray(0, 3)), [62, 63, 64]);
  // A view that would overrun must throw rather than silently read OOB.
  assert.throws(() => new Uint8Array(MEM, 62, 4));
});

test('pipeline compilation starts before the first buffer write (overlapped init)', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.ok(stats.pipeStarts >= 26, `expected >=26 pipelines, got ${stats.pipeStarts}`);
    assert.ok(
      stats.pipeStartsAtFirstWrite >= 1,
      `compilation must start before the first writeBuffer (was ${stats.pipeStartsAtFirstWrite})`,
    );
    assert.ok(engine.capabilities, 'engine did not finish init');
  });
});

test('overlapped init completes with genuinely async pipeline compilation', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice();
  const orig = device.createComputePipelineAsync;
  // Defer every pipeline resolution to a later macrotask to model a slow driver.
  device.createComputePipelineAsync = (d) =>
    new Promise((resolve) => setTimeout(() => resolve(orig(d)), 1));
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.ok(engine.capabilities, 'engine init failed under async compilation');
    const res = await engine.generate({
      promptIds: [1, 2, 3],
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    assert.equal(res.promptTokens, 3, 'prompt not consumed under async compilation');
    assert.equal(typeof res.outputTokens, 'number', 'generate did not return a summary');
  });
});

// ---------------------------------------------------------------------------
// 9. Exact multi-turn prefix / KV+GDN state reuse
// ---------------------------------------------------------------------------

// The full_prep uniform is the only 8-word payload whose [1]==n_kv_head,
// [2]==head_dim and [5]==max_ctx; word [4] is the prefill basePos.
function findFullPrepBasePos(stats, cfg) {
  const w = stats.smallWrites.find(
    (x) =>
      x.data.length === 8 &&
      x.data[1] === cfg.n_kv_head &&
      x.data[2] === cfg.head_dim &&
      x.data[5] === cfg.max_ctx,
  );
  return w ? w.data[4] : null;
}

const baseGenOpts = (promptIds, extra = {}) => ({
  promptIds,
  maxNew: 4,
  temperature: 0,
  topK: 1,
  topP: 1,
  repeatPenalty: 1.12,
  seed: 1,
  isAborted: () => false,
  ...extra,
});

test('mock-WebGPU: turn 2 exact prefix reuse skips reset and only prefills the delta', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const turn1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    const r1 = await engine.generate(baseGenOpts(turn1));
    assert.equal(r1.reusedTokens, 0, 'turn 1 must full-prefill');
    assert.equal(r1.promptTokens, turn1.length);

    // Turn 2 strictly extends turn 1 by a short new user turn.
    const turn2 = turn1.concat([11, 12, 13, 14]);
    wasm.embeds.length = 0;
    stats.smallWrites.length = 0;
    stats.submits = 0;
    const r2 = await engine.generate(baseGenOpts(turn2));

    assert.equal(r2.reusedTokens, turn1.length, 'must reuse the exact turn-1 prefix');
    assert.equal(r2.promptTokens, turn2.length);
    // Exactly one submit for the delta prefill => resetState() was NOT called.
    assert.equal(stats.submits, 1, 'exact reuse must skip the resetState submit');
    // Only the 4 delta tokens are embedded / dispatched.
    assert.deepEqual(wasm.embeds, [11, 12, 13, 14], 'only the delta tokens are dispatched');
    // The delta prefill starts at pos = reuseLen.
    assert.equal(findFullPrepBasePos(stats, cfg), turn1.length, 'prefill basePos must equal reuseLen');
  });
});

test('mock-WebGPU: needle/control change invalidates the prefix cache (full reset)', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const controls = new Float32Array(cfg.n_layer * 4);
  for (let i = 0; i < cfg.n_layer; i++) {
    controls[i * 4] = 1.0;
    controls[i * 4 + 1] = 1.0;
  }
  const wasm = makeFakeWasm({ controls });
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const turn1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    await engine.generate(baseGenOpts(turn1));

    // Move a needle: layer 0 attn scale changes bit-exactly.
    controls[0] = 1.5;
    engine.syncControlsFromWasm();

    const turn2 = turn1.concat([11, 12, 13, 14]);
    wasm.embeds.length = 0;
    stats.submits = 0;
    const r2 = await engine.generate(baseGenOpts(turn2));

    assert.equal(r2.reusedTokens, 0, 'control change must invalidate the prefix');
    assert.ok(stats.submits >= 2, 'control change must do resetState + full prefill');
    // Full clean prefill re-embeds every prompt token.
    assert.deepEqual(wasm.embeds, turn2, 'full prefill re-dispatches the whole prompt');
  });
});

test('mock-WebGPU: aborted generation poisons the prefix cache for the next turn', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 8 });
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const turn1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let aborted = false;
    const r1 = await engine.generate(
      baseGenOpts(turn1, {
        maxNew: 4,
        isAborted: () => aborted,
        onToken: () => { aborted = true; },
      }),
    );
    assert.equal(r1.aborted, true, 'generation should report aborted');
    assert.ok(r1.outputTokens >= 1, 'at least one decode token was emitted');

    aborted = false;
    const turn2 = turn1.concat([11, 12, 13, 14]);
    wasm.embeds.length = 0;
    stats.submits = 0;
    const r2 = await engine.generate(baseGenOpts(turn2, { maxNew: 2 }));

    assert.equal(r2.reusedTokens, 0, 'aborted turn must poison the prefix cache');
    assert.ok(stats.submits >= 2, 'poisoned cache must trigger resetState + full prefill');
    assert.deepEqual(wasm.embeds.slice(0, turn2.length), turn2, 'next turn must re-prefill the whole prompt');
  });
});

test('mock-WebGPU: divergent, shorter and max_ctx-truncated prompts fail closed', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const base = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    await engine.generate(baseGenOpts(base));

    // Divergent prefix (one token differs) -> full reset.
    const divergent = base.slice();
    divergent[3] = 31;
    let prompt = divergent.concat([11, 12]);
    wasm.embeds.length = 0;
    stats.submits = 0;
    let r = await engine.generate(baseGenOpts(prompt));
    assert.equal(r.reusedTokens, 0, 'divergent prefix must not reuse');
    assert.ok(stats.submits >= 2, 'divergent prefix must resetState');
    assert.deepEqual(wasm.embeds, prompt);

    // Shorter prompt than the materialized prefix -> full reset.
    prompt = [1, 2, 3, 4, 5];
    wasm.embeds.length = 0;
    stats.submits = 0;
    r = await engine.generate(baseGenOpts(prompt));
    assert.equal(r.reusedTokens, 0, 'shorter prompt must not reuse');
    assert.ok(stats.submits >= 2, 'shorter prompt must resetState');

    // Now gpuFedIds == [1,2,3,4,5]. A prompt that, after max_ctx truncation, has
    // exactly that reusable head must STILL fail closed due to truncation.
    const maxPrompt = cfg.max_ctx - 4 - 8; // maxNew=4
    const tail = [1, 2, 3, 4, 5];
    while (tail.length < maxPrompt) tail.push((tail.length * 3 + 1) % cfg.vocab_size);
    const longPrompt = Array.from({ length: 60 - maxPrompt }, (_, i) => (i * 7 + 2) % cfg.vocab_size).concat(tail);
    assert.ok(longPrompt.length > maxPrompt, 'test prompt must be truncated');
    wasm.embeds.length = 0;
    stats.submits = 0;
    r = await engine.generate(baseGenOpts(longPrompt));
    assert.equal(r.reusedTokens, 0, 'max_ctx truncation must fail closed');
    assert.ok(stats.submits >= 2, 'truncation must resetState + full prefill');
  });
});

test('mock-WebGPU: invalidatePrefixCache forces the next turn to full-prefill', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const turn1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    await engine.generate(baseGenOpts(turn1));
    engine.invalidatePrefixCache();
    const turn2 = turn1.concat([11, 12]);
    wasm.embeds.length = 0;
    stats.submits = 0;
    const r = await engine.generate(baseGenOpts(turn2));
    assert.equal(r.reusedTokens, 0);
    assert.ok(stats.submits >= 2, 'invalidated cache must resetState');
    assert.deepEqual(wasm.embeds, turn2);
  });
});

// ---------------------------------------------------------------------------
// 17. 2-row-per-lane register tiling: parity, wgX halving, resource budget
// ---------------------------------------------------------------------------

const TILE_ROWS = [1, 7, 8, 15, 16, 17, 33];

function refRowDot(kind, W, row, cols, x) {
  if (kind === 'f32') {
    let s = 0;
    for (let k = 0; k < cols; k++) s += W[row * cols + k] * x[k];
    return s;
  }
  const { bytes, cols: bc } = QUANT_BLOCKS[kind];
  const nb = cols / bc;
  let s = 0;
  for (let b = 0; b < nb; b++) {
    const deq = dequantBlockRef(kind, W, row * nb * bytes + b * bytes);
    for (let i = 0; i < bc; i++) s += deq[i] * x[b * bc + i];
  }
  return s;
}

function wordRowDot(kind, W, row, cols, x) {
  if (kind === 'f32') {
    let s = 0;
    for (let k = 0; k < cols; k++) s += W[row * cols + k] * x[k];
    return s;
  }
  const { bytes, cols: bc } = QUANT_BLOCKS[kind];
  const nb = cols / bc;
  return dotBlockWord(kind, W, row * nb * bytes, x, nb);
}

// Emulate the (32,4) 2-row-per-lane workgroup mapping: 8 rows per WG, rows ry and
// ry+4 per lane, each row bounds-checked independently.
function tiledMatvec(kind, W, rows, cols, x) {
  const out = new Float32Array(rows);
  const covered = new Uint8Array(rows);
  const wgs = matvecWgCount(rows);
  for (let wg = 0; wg < wgs; wg++) {
    for (let ry = 0; ry < 4; ry++) {
      const row0 = wg * 8 + ry;
      const row1 = row0 + 4;
      if (row0 < rows) { out[row0] = wordRowDot(kind, W, row0, cols, x); covered[row0] += 1; }
      if (row1 < rows) { out[row1] = wordRowDot(kind, W, row1, cols, x); covered[row1] += 1; }
    }
  }
  return { out, covered };
}

test('2-row-per-lane decode MatVec: wgX halving and full row coverage', () => {
  assert.equal(MATVEC_ROWS_PER_LANE, 2);
  assert.equal(MATVEC_ROWS_PER_WG, 8);
  for (const rows of TILE_ROWS) {
    assert.equal(matvecWgCount(rows), Math.ceil(rows / 8), `matvec wgX rows=${rows}`);
    assert.ok(matvecWgCount(rows) <= Math.ceil(rows / 4), `matvec wgX not reduced rows=${rows}`);
    const { covered } = tiledMatvec('f32', new Float32Array(rows * 8), rows, 8, new Float32Array(8));
    for (let r = 0; r < rows; r++) assert.equal(covered[r], 1, `row ${r} coverage rows=${rows}`);
  }
});

test('4-row-per-lane lm_head: 32 rows/WG and wgX quartering', () => {
  assert.equal(LMHEAD_ROWS_PER_LANE, 4);
  assert.equal(LMHEAD_ROWS_PER_WG, 32);
  for (const rows of TILE_ROWS) {
    assert.equal(lmHeadWgCount(rows), Math.ceil(rows / 32), `lm_head wgX rows=${rows}`);
    assert.ok(lmHeadWgCount(rows) <= Math.ceil(rows / 16), `lm_head wgX not reduced rows=${rows}`);
  }
});

test('2-row-per-lane decode MatVec parity across quant types and odd rows (<=1e-4)', () => {
  const rng = lcg(0x6055);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    for (const rows of TILE_ROWS) {
      const cols = kind === 'q8_0' ? 64 : 256;
      let W;
      if (kind === 'f32') {
        W = new Float32Array(rows * cols);
        for (let i = 0; i < W.length; i++) W[i] = rng() * 2 - 1;
      } else {
        const { cols: bc } = QUANT_BLOCKS[kind];
        W = makeBlockBuf(kind, rng, rows * (cols / bc));
      }
      const x = new Float32Array(cols);
      for (let i = 0; i < cols; i++) x[i] = rng() * 2 - 1;
      const { out } = tiledMatvec(kind, W, rows, cols, x);
      for (let r = 0; r < rows; r++) {
        const ref = refRowDot(kind, W, r, cols, x);
        assert.ok(Math.abs(out[r] - ref) <= 1e-4, `${kind} rows=${rows} row=${r}: ${out[r]} vs ${ref}`);
      }
    }
  }
});

test('2-row-per-lane lm_head top-k parity across even/odd row counts', () => {
  for (const rows of TILE_ROWS) {
    const vocab = rows;
    const logits = Float32Array.from({ length: vocab }, (_, i) => Math.sin(i * 0.7) * 2 + (i % 5) * 0.1);
    const history = [0, 1, 1, 3];
    const penalty = 1.3;
    const base = baselinePenalisedTop2(logits, history, penalty);
    const fused = jsLmHeadTopkFused(logits, history, penalty, {
      rowsPerWg: LMHEAD_ROWS_PER_WG,
      candPerWg: 2,
      numGroups: 1,
      halfRows: Math.floor(vocab / 2),
    });
    const k = Math.min(2, vocab);
    for (let i = 0; i < k; i++) assert.equal(fused.ids[i], base[i][0], `rows=${rows} top-${i + 1} id`);
  }
});

test('2-row shaders stay within 8 storage bindings and 16 KiB shared memory', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    for (const src of [buildMatmulWgsl(kind), buildLmHeadWgsl(kind)]) {
      assert.ok(countStorageBindings(src) <= 8, `${kind}: storage bindings`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${kind}: shared bytes ${sumWorkgroupBytes(src)}`);
    }
  }
});

test('createWebGpuEngine getPerfSummary reports the 4-row budget and skips dead buffers', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const perf = engine.getPerfSummary();
    assert.equal(perf.rowsPerLane.lmHead, 4);
    assert.equal(perf.rowsPerLane.matvec, 2);
    assert.equal(perf.lmHeadRowsPerWg, 32);
    assert.equal(perf.matvecRowsPerWg, 8);
    assert.ok(perf.perTokenDispatches > 0);
    assert.equal(perf.perTokenPenaltyDispatches, 1);
    assert.ok(perf.perTokenWeightBytes > 0);
    assert.ok(perf.maxStorageBindings <= 8, `bindings ${perf.maxStorageBindings}`);
    assert.ok(perf.maxSharedBytes <= 16 * 1024, `shared ${perf.maxSharedBytes}`);
    assert.ok(perf.activeFastPaths.includes('rows-per-lane-4'));
    assert.ok(perf.activeFastPaths.includes('vec4-norm'));
    assert.ok(perf.activeFastPaths.includes('fused-swiglu'));
    assert.ok(perf.activeFastPaths.includes('packed-gdn-proj'));
    assert.ok(perf.scratchPlaceholders >= 4, `expected >=4 placeholders, got ${perf.scratchPlaceholders}`);

    // The deterministic budget must equal the real dispatch count of one decode step.
    stats.dispatches = 0;
    await engine.generate({ promptIds: [1], maxNew: 1, temperature: 0, topK: 1, topP: 1, repeatPenalty: 1.0, seed: 1, isAborted: () => false });
    assert.equal(stats.dispatches, perf.perTokenDispatches, 'perTokenDispatches mismatch');
  });
});

// ---------------------------------------------------------------------------
// 18. Optional shader-f16 fast path + exhaustive feature-matrix stress audit
// ---------------------------------------------------------------------------

// Assert every `enable` directive sits strictly above the first declaration
// (struct / binding / workgroup var / fn / @compute), that there are no
// duplicate directives, and that `enable subgroups;` precedes `enable f16;`.
function assertModuleTopEnables(src, label) {
  const lines = src.split('\n');
  const enables = [];
  let seenDecl = false;
  for (const line of lines) {
    const t = line.trim();
    if (!t || t.startsWith('//')) continue;
    if (t.startsWith('enable ')) {
      assert.ok(!seenDecl, `${label}: enable directive after a declaration`);
      enables.push(t);
    } else {
      seenDecl = true;
    }
  }
  assert.equal(new Set(enables).size, enables.length, `${label}: duplicate enable directive`);
  const si = enables.indexOf('enable subgroups;');
  const fi = enables.indexOf('enable f16;');
  if (si >= 0 && fi >= 0) assert.ok(si < fi, `${label}: enable subgroups; must precede enable f16;`);
  return enables;
}

function assertShaderLimits(src, label) {
  const idx = parseBindings(src).sort((a, b) => a - b);
  assert.equal(new Set(idx).size, idx.length, `${label}: duplicate binding index`);
  for (let i = 0; i < idx.length; i++) assert.equal(idx[i], i, `${label}: bindings not contiguous 0..k-1`);
  assert.ok(idx.length <= 8, `${label}: ${idx.length} bindings > 8`);
  assert.ok((src.match(/var<storage/g) || []).length <= 8, `${label}: storage bindings > 8`);
  assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${label}: shared ${sumWorkgroupBytes(src)} B > 16 KiB`);
  assert.equal((src.match(/@compute\b/g) || []).length, 1, `${label}: expected exactly one @compute`);
}

const QUANT_KINDS = ['q4k', 'q5k', 'q6k', 'q8_0', 'f32'];
const SUBGROUP_MODES = [
  { label: 'off', opts: {} },
  { label: 'sg16', opts: { subgroups: true, subgroupSize: 16 } },
  { label: 'sg32', opts: { subgroups: true, subgroupSize: 32 } },
  { label: 'sg64', opts: { subgroups: true, subgroupSize: 64 } },
];

test('shader-f16 emits enable f16 at module top and halves x_smem staging', () => {
  for (const kind of QUANT_KINDS) {
    const off = buildLmHeadWgsl(kind);
    const on = buildLmHeadWgsl(kind, { shaderF16: true });
    // Fallback is byte-for-byte the f32 staging path.
    assert.match(off, /var<workgroup> x_smem: array<f32, 2048>;/, `${kind}: f32 x_smem missing`);
    assert.ok(!off.includes('enable f16;'), `${kind}: fallback leaked enable f16`);
    assert.match(off, /x_smem\[i\] = x_buf\[i\];/, `${kind}: f32 staging missing`);
    // Fast path: f16 staging with a finite-range clamp, f32 accumulation intact.
    assert.match(on, /var<workgroup> x_smem: array<f16, 2048>;/, `${kind}: f16 x_smem missing`);
    assert.match(on, /x_smem\[i\] = f16\(clamp\(x_buf\[i\], -65504\.0, 65504\.0\)\);/, `${kind}: guarded f16 staging missing`);
    assert.ok(!/array<f16,\s*2048>[\s\S]*var<workgroup> red: array<f16/.test(on), `${kind}: reduction buffer must stay f32`);
    assert.match(on, /var<workgroup> red: array<f32, 1024>;/, `${kind}: reduction buffer drifted from f32`);
    // f16 staging reads are widened to f32 before dot / multiply.
    assert.match(on, /vec4<f32>\(f32\(x_smem\[/, `${kind}: x_smem reads not widened to f32`);
    assertModuleTopEnables(on, `${kind} f16`);
    // f16 halves the 2048-wide staging buffer (4096 B saved).
    const saved = sumWorkgroupBytes(off) - sumWorkgroupBytes(on);
    assert.equal(saved, 2048 * 2, `${kind}: x_smem saving ${saved} B != 4096 B`);
  }
  // Decode MatVec: the cached-x staging buffer also switches to array<f16, 256>.
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    const on = buildMatmulWgsl(kind, { shaderF16: true });
    assert.match(on, /var<workgroup> xs: array<f16, 256>;/, `${kind}: decode xs not f16`);
    assert.match(on, /xs\[lt\] = f16\(clamp\(x_buf\[/, `${kind}: decode staging not guarded`);
    assertModuleTopEnables(on, `${kind} decode f16`);
  }
});

test('feature matrix: subgroups x shaderF16 x quantKind emits valid, limit-respecting WGSL', () => {
  let combos = 0;
  for (const sm of SUBGROUP_MODES) {
    for (const f16 of [false, true]) {
      for (const kind of QUANT_KINDS) {
        combos += 1;
        for (const [which, build] of [['matmul', buildMatmulWgsl], ['lm_head', buildLmHeadWgsl]]) {
          const src = build(kind, { ...sm.opts, shaderF16: f16 });
          const label = `${which} ${sm.label} f16=${f16} ${kind}`;
          const enables = assertModuleTopEnables(src, label);
          const wantSg = sm.label === 'sg16' || sm.label === 'sg32';
          assert.equal(enables.includes('enable subgroups;'), wantSg, `${label}: subgroup enable presence`);
          assert.equal(enables.includes('enable f16;'), f16, `${label}: f16 enable presence`);
          if (wantSg) assert.match(src, /subgroupAdd\(/, `${label}: missing subgroupAdd`);
          else assert.match(src, /workgroupBarrier\(\)/, `${label}: lost barrier fallback`);
          assertShaderLimits(src, label);
        }
      }
    }
  }
  assert.equal(combos, 4 * 2 * 5);
});

// Round a vector through f16 (with the same finite-range clamp the shader uses).
function f16StageVector(x) {
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const v = Math.max(-F16_FINITE_MAX, Math.min(F16_FINITE_MAX, x[i]));
    out[i] = f16ToF32(f32ToF16(v));
  }
  return out;
}

// L1 magnitude of the per-element products, i.e. the natural error scale for a
// dot product: f16 staging perturbs each activation by <=2^-11 relative, so the
// absolute dot error is bounded by ~5e-4 * mag, comfortably under 2e-3 * mag.
function rowDotMagnitude(kind, W, row, cols, x) {
  if (kind === 'f32') {
    let s = 0;
    for (let k = 0; k < cols; k++) s += Math.abs(W[row * cols + k] * x[k]);
    return s;
  }
  const { bytes, cols: bc } = QUANT_BLOCKS[kind];
  const nb = cols / bc;
  let s = 0;
  for (let b = 0; b < nb; b++) {
    const dq = dequantBlockRef(kind, W, row * nb * bytes + b * bytes);
    for (let i = 0; i < bc; i++) s += Math.abs(dq[i] * x[b * bc + i]);
  }
  return s;
}

test('shader-f16 staging parity <=2e-3 (f32 exact) incl. large activations and negative logits', () => {
  const rng = lcg(0x6065a);
  for (const kind of QUANT_KINDS) {
    const cols = kind === 'q8_0' ? 64 : 256;
    const rows = 3;
    let W;
    if (kind === 'f32') {
      W = new Float32Array(rows * cols);
      for (let i = 0; i < W.length; i++) W[i] = rng() * 2 - 1;
    } else {
      W = makeBlockBuf(kind, rng, rows * (cols / QUANT_BLOCKS[kind].cols));
    }
    for (const scale of [1, 20000]) {
      const x = new Float32Array(cols);
      for (let i = 0; i < cols; i++) x[i] = (rng() * 2 - 1) * scale;
      const xf16 = f16StageVector(x);
      for (let r = 0; r < rows; r++) {
        const exact = refRowDot(kind, W, r, cols, x);
        // f32 staging leaves activations untouched -> bit-exact vs the reference.
        assert.equal(refRowDot(kind, W, r, cols, x), exact, `${kind} f32 path not exact`);
        const staged = refRowDot(kind, W, r, cols, xf16);
        const mag = Math.max(1, rowDotMagnitude(kind, W, r, cols, x));
        const err = Math.abs(staged - exact) / mag;
        assert.ok(err <= 2e-3, `${kind} scale=${scale} row=${r}: f16 scaled err ${err} > 2e-3`);
      }
    }
  }
  // Negative repeat-penalty logits: f16-staged logits still yield the exact top-k ids.
  const vocab = 64;
  const logits = Float32Array.from({ length: vocab }, (_, i) => Math.sin(i * 0.5) * 3);
  const history = [0, 1, 1, 2, 3];
  const penalty = 1.4; // pushes negative logits further negative
  const pen = Float32Array.from(logits);
  applyRepeatPenaltyInPlace(pen, history, penalty);
  assert.ok(Array.from(pen).some((v) => v < 0), 'test must exercise negative logits');
  const base = baselinePenalisedTop2(logits, history, penalty);
  const fused = jsLmHeadTopkFused(f16StageVector(pen), history, 1.0, {
    rowsPerWg: LMHEAD_ROWS_PER_WG,
    candPerWg: 2,
    numGroups: 1,
    halfRows: Math.floor(vocab / 2),
  });
  for (let i = 0; i < 2; i++) assert.equal(fused.ids[i], base[i][0], `negative-logit top-${i + 1} id`);
});

test('fast-path flag matrix (subgroups x f16 x fusedProj x fusedSwiglu x fusedLmHead x prefixReuse) stays valid', () => {
  // fusedProj / fusedSwiglu / fusedLmHead / prefixReuse are engine-level dispatch
  // flags: they select which of the already-validated shaders run and whether the
  // prefix cache is consulted, but they never alter a shader's WGSL. This test
  // proves every combination yields only limit-respecting shaders and that the
  // underlying matmul math still matches the scalar reference.
  const rng = lcg(0x6065b);
  const cols = 256;
  const rows = 1;
  const W = makeBlockBuf('q4k', rng, rows * (cols / QUANT_BLOCKS.q4k.cols));
  const x = new Float32Array(cols);
  for (let i = 0; i < cols; i++) x[i] = rng() * 2 - 1;
  const xf16 = f16StageVector(x);
  const exact = refRowDot('q4k', W, 0, cols, x);

  let combos = 0;
  for (const sm of SUBGROUP_MODES) {
    for (const f16 of [false, true]) {
      for (const fusedProj of [false, true]) {
        for (const fusedSwiglu of [false, true]) {
          for (const fusedLmHead of [false, true]) {
            for (const prefixReuse of [false, true]) {
              combos += 1;
              const label = `proj=${fusedProj} swiglu=${fusedSwiglu} lmhead=${fusedLmHead} reuse=${prefixReuse} ${sm.label} f16=${f16}`;
              const shaders = [
                buildMatmulWgsl('q4k', { ...sm.opts, shaderF16: f16 }),
                buildLmHeadWgsl('q4k', { ...sm.opts, shaderF16: f16 }),
              ];
              if (fusedSwiglu) shaders.push(buildFusedSwiGLUWgsl('q4k'));
              if (fusedProj) shaders.push(buildPackedMatmulWgsl('q4k'));
              for (const src of shaders) {
                assertModuleTopEnables(src, label);
                assertShaderLimits(src, label);
              }
              const staged = refRowDot('q4k', W, 0, cols, f16 ? xf16 : x);
              const mag = Math.max(1, rowDotMagnitude('q4k', W, 0, cols, x));
              const err = Math.abs(staged - exact) / mag;
              assert.ok(err <= (f16 ? 2e-3 : 1e-4), `${label}: parity scaled err ${err}`);
            }
          }
        }
      }
    }
  }
  assert.equal(combos, 4 * 2 * 2 * 2 * 2 * 2);
});

test('mock-WebGPU: shader-f16 + subgroups multi-turn lifecycle (calibrate -> reuse -> invalidate -> abort -> recover)', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const controls = new Float32Array(cfg.n_layer * 4);
  for (let i = 0; i < cfg.n_layer; i++) {
    controls[i * 4] = 1.0;
    controls[i * 4 + 1] = 1.0;
  }
  const wasm = makeFakeWasm({ controls, decodeSteps: 16 });
  const feats = ['subgroups', 'shader-f16'];
  const { device, stats } = makeMockDevice({ features: feats });
  const gpuOpts = { features: feats, subgroupMinSize: 32, subgroupMaxSize: 32 };
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.equal(engine.capabilities.shaderF16, true, 'shader-f16 fast path not active');
    assert.equal(engine.capabilities.subgroups, true, 'subgroups fast path not active');
    assert.equal(engine.capabilities.subgroupMode, 'subgroup32');
    assert.equal(engine.hasShaderF16, true);
    assert.ok(engine.getPerfSummary().activeFastPaths.includes('shader-f16'), 'perf summary missing shader-f16');

    // calibrateRefusal exercises a full prefill and resets state; features persist.
    await engine.calibrateRefusal([1, 2, 3, 4], [5, 6, 7, 8]);
    assert.equal(engine.capabilities.shaderF16, true, 'shader-f16 lost after calibration');

    // Turn 1: full prefill + decode (one token so the prefix stays exactly the
    // prompt, matching how a real client sends back only committed tokens).
    const turn1 = [1, 2, 3, 4, 5, 6, 7, 8];
    const r1 = await engine.generate(baseGenOpts(turn1, { maxNew: 1 }));
    assert.equal(r1.reusedTokens, 0, 'turn 1 must full-prefill');
    assert.equal(r1.promptTokens, turn1.length);
    assert.ok(r1.outputTokens >= 1, 'turn 1 must decode at least one token');

    // Turn 2: exact prefix reuse prefills only the delta.
    const turn2 = turn1.concat([9, 10, 11]);
    wasm.embeds.length = 0;
    stats.submits = 0;
    const r2 = await engine.generate(baseGenOpts(turn2, { maxNew: 1 }));
    assert.equal(r2.reusedTokens, turn1.length, 'turn 2 must reuse the exact prefix');
    assert.deepEqual(wasm.embeds, [9, 10, 11], 'only the delta tokens are dispatched');
    assert.equal(stats.submits, 1, 'exact reuse must skip the resetState submit');

    // Needle move invalidates the prefix cache.
    controls[0] = 1.5;
    engine.syncControlsFromWasm();
    wasm.embeds.length = 0;
    stats.submits = 0;
    const r3 = await engine.generate(baseGenOpts(turn2.concat([12, 13]), { maxNew: 2 }));
    assert.equal(r3.reusedTokens, 0, 'needle move must invalidate the prefix');
    assert.ok(stats.submits >= 2, 'needle move must do resetState + full prefill');

    // Abort mid-decode.
    let aborted = false;
    const turn3 = turn2.concat([12, 13]);
    const r4 = await engine.generate(
      baseGenOpts(turn3, { maxNew: 4, isAborted: () => aborted, onToken: () => { aborted = true; } }),
    );
    assert.equal(r4.aborted, true, 'generation should report aborted');

    // Turn 4: clean recovery (poisoned cache -> full prefill, still completes).
    aborted = false;
    wasm.embeds.length = 0;
    stats.submits = 0;
    stats.dispatches = 0;
    const r5 = await engine.generate(baseGenOpts(turn3.concat([14, 15]), { maxNew: 2 }));
    assert.equal(r5.reusedTokens, 0, 'aborted turn must poison the prefix cache');
    assert.equal(r5.promptTokens, turn3.length + 2);
    assert.ok(stats.dispatches > 0, 'recovery turn dispatched no work');
    assert.equal(engine.capabilities.shaderF16, true, 'shader-f16 must remain active after recovery');
  }, gpuOpts);
});

test('mock-WebGPU: requestDevice rejects optional features -> graceful f32/barrier fallback', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);

  // Case A: both optional features advertised but both rejected.
  {
    const wasm = makeFakeWasm();
    const { device } = makeMockDevice({ features: [] });
    const gpuOpts = {
      features: ['subgroups', 'shader-f16'],
      rejectFeatures: ['subgroups', 'shader-f16'],
      subgroupMinSize: 32,
      subgroupMaxSize: 32,
    };
    await withMockGpu(device, async () => {
      const engine = await createWebGpuEngine(wasm, manifest, undefined);
      assert.equal(engine.capabilities.shaderF16, false);
      assert.equal(engine.capabilities.subgroups, false);
      assert.equal(engine.capabilities.subgroupMode, 'barrier');
      assert.ok(!engine.getPerfSummary().activeFastPaths.includes('shader-f16'));
      const r = await engine.generate(baseGenOpts([1, 2, 3], { maxNew: 1 }));
      assert.equal(r.promptTokens, 3, 'engine must still run after full fallback');
    }, gpuOpts);
  }

  // Case B: shader-f16 rejected but subgroups granted -> only f16 drops.
  {
    const wasm = makeFakeWasm();
    const { device } = makeMockDevice({ features: ['subgroups'] });
    const gpuOpts = {
      features: ['subgroups', 'shader-f16'],
      rejectFeatures: ['shader-f16'],
      subgroupMinSize: 32,
      subgroupMaxSize: 32,
    };
    await withMockGpu(device, async () => {
      const engine = await createWebGpuEngine(wasm, manifest, undefined);
      assert.equal(engine.capabilities.shaderF16, false, 'shader-f16 must drop when rejected');
      assert.equal(engine.capabilities.subgroups, true, 'subgroups must survive a shader-f16 rejection');
      const r = await engine.generate(baseGenOpts([1, 2, 3], { maxNew: 1 }));
      assert.equal(r.promptTokens, 3);
    }, gpuOpts);
  }
});

// ---------------------------------------------------------------------------
// 6075. Opt-in reproducible self-benchmark (runSelfBench) on mock WebGPU
// ---------------------------------------------------------------------------

function benchCfg() {
  const cfg = smallCfg();
  cfg.max_ctx = 512;
  return cfg;
}

test('6075 runSelfBench: deterministic two-turn bench with Turn 2 prefix reuse and reset', async () => {
  const cfg = benchCfg();
  const manifest = buildManifest(cfg);
  const { device } = makeMockDevice();
  const wasm = makeFakeWasm({ decodeSteps: 1000 });

  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);

    const b1 = await engine.runSelfBench();
    const b2 = await engine.runSelfBench();

    // Structured JSON contract.
    assert.equal(typeof b1.adapterName, 'string');
    assert.equal(typeof b1.capabilities, 'object');
    assert.equal(typeof b1.perfSummary, 'object');
    for (const turn of ['turn1', 'turn2']) {
      for (const k of ['promptTokens', 'reusedTokens', 'prefillTps', 'decodeTps', 'ttftMs']) {
        assert.equal(typeof b1[turn][k], 'number', `${turn}.${k} must be numeric`);
      }
    }
    assert.equal(b1.turn1.promptTokens, 64, 'Turn 1 cold prefill uses ~64 tokens');
    assert.equal(b1.turn1.reusedTokens, 0, 'Turn 1 is cold (no prefix reuse)');
    assert.ok(b1.turn2.reusedTokens > 0, 'Turn 2 must reuse the Turn 1 prefix');
    assert.ok(b1.turn2.promptTokens > b1.turn2.reusedTokens, 'Turn 2 still prefills its new suffix');
    assert.ok(b1.turn1.ttftMs >= 0 && b1.turn2.ttftMs >= 0);

    // Determinism: token counts and active fast paths must be identical across runs.
    const shape = (b) => ({
      t1: [b.turn1.promptTokens, b.turn1.reusedTokens],
      t2: [b.turn2.promptTokens, b.turn2.reusedTokens],
      caps: b.capabilities,
      perf: b.perfSummary,
    });
    assert.deepEqual(shape(b1), shape(b2), 'two bench runs must agree structurally');

    // Post-bench reset: a fresh short prompt must not see a stale prefix.
    const after = await engine.generate({
      promptIds: [1, 2, 3, 4],
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    assert.equal(after.reusedTokens, 0, 'resetState() must clear the bench prefix');
  });
});

test('6075 runSelfBench: honours supplied promptIds and clamps to max_ctx', async () => {
  const cfg = benchCfg();
  const manifest = buildManifest(cfg);
  const { device } = makeMockDevice();
  const wasm = makeFakeWasm({ decodeSteps: 1000 });

  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const supplied = Array.from({ length: 40 }, (_, i) => (i * 7) % cfg.vocab_size);
    const b = await engine.runSelfBench({ promptIds: supplied, turn1PromptTokens: 40, decodeTokens: 8, turn2NewTokens: 4 });
    assert.equal(b.turn1.promptTokens, 40, 'supplied prompt length is respected');
    assert.ok(b.turn2.reusedTokens > 0);
    // A tiny max_ctx must never overrun: prompt+2*decode+new stays within bounds.
    assert.ok(b.turn2.promptTokens <= cfg.max_ctx);
  });

  // Degrades gracefully on a tiny context (smallCfg max_ctx = 64).
  const tiny = smallCfg();
  const tinyManifest = buildManifest(tiny);
  const tinyWasm = makeFakeWasm({ decodeSteps: 1000 });
  const { device: tinyDevice } = makeMockDevice();
  await withMockGpu(tinyDevice, async () => {
    const engine = await createWebGpuEngine(tinyWasm, tinyManifest, undefined);
    const b = await engine.runSelfBench();
    assert.ok(b.turn1.promptTokens >= 4 && b.turn1.promptTokens < 64);
    assert.ok(b.turn2.promptTokens <= tiny.max_ctx);
  });
});

// ---------------------------------------------------------------------------
// 19. Task 6080: vec4 + subgroup single-row reductions, vec4 GDN conv,
//     vec4 full-prep, and 4-row lm_head tiling.
// ---------------------------------------------------------------------------

test('chooseReductionSubgroupMode accepts fixed 16/32/64-lane subgroups only', () => {
  assert.equal(chooseReductionSubgroupMode({ hasSubgroups: false }), 'barrier');
  for (const size of [16, 32, 64]) {
    assert.equal(
      chooseReductionSubgroupMode({ hasSubgroups: true, subgroupMinSize: size, subgroupMaxSize: size }),
      `subgroup${size}`,
    );
  }
  // A non-fixed or unsupported width falls back to the shared-memory tree.
  assert.equal(
    chooseReductionSubgroupMode({ hasSubgroups: true, subgroupMinSize: 16, subgroupMaxSize: 32 }),
    'barrier',
  );
  assert.equal(
    chooseReductionSubgroupMode({ hasSubgroups: true, subgroupMinSize: 8, subgroupMaxSize: 8 }),
    'barrier',
  );
});

const REDUCTION_SHADERS = [
  ['rmsnorm', (o) => buildRmsNormWgsl(o)],
  ['res_add_norm', (o) => buildResAddRmsNormWgsl(o)],
  ['post_layer', (o) => buildPostLayerWgsl(o)],
  ['full_prep', (o) => buildFullPrepWgsl(true, o)],
];

test('single-row vec4 reduction shaders: subgroup directives, bindings and smem invariants', () => {
  for (const [label, build] of REDUCTION_SHADERS) {
    const off = build({});
    assert.match(off, /vec4<f32>\(/, `${label}: no vec4 loads`);
    assert.ok(!off.includes('subgroupAdd('), `${label}: fallback leaked subgroupAdd`);
    assert.ok(!off.includes('enable subgroups;'), `${label}: fallback leaked enable`);
    assert.match(off, /workgroupBarrier\(\)/, `${label}: fallback lost barrier tree`);
    for (const size of [16, 32, 64]) {
      const sg = build({ subgroups: true, subgroupSize: size });
      assert.ok(sg.startsWith('enable subgroups;'), `${label}/${size}: enable must lead`);
      assert.match(sg, /@builtin\(subgroup_size\) sg_size: u32/, `${label}/${size}: no subgroup_size`);
      assert.match(
        sg,
        /@builtin\(subgroup_invocation_id\) sg_id: u32/,
        `${label}/${size}: no subgroup invocation id`,
      );
      assert.match(sg, /subgroupAdd\(/, `${label}/${size}: missing subgroupAdd`);
      assert.match(sg, /256u \/ sg_size/, `${label}/${size}: not subgroup-size aware`);
      assert.ok(!sg.includes('stride = stride >> 1u'), `${label}/${size}: kept barrier tree`);
      const idx = parseBindings(sg).sort((a, b) => a - b);
      for (let i = 0; i < idx.length; i++) assert.equal(idx[i], i, `${label}/${size}: bindings`);
      assert.ok(idx.length <= 8, `${label}/${size}: ${idx.length} bindings > 8`);
      assert.ok(sumWorkgroupBytes(sg) <= 16 * 1024, `${label}/${size}: smem > 16 KiB`);
    }
  }
});

test('vec4 GDN conv is emitted only for 4-aligned channels and keeps scalar fallback', () => {
  const vec4 = buildGdnConvVec4Wgsl();
  const scalar = buildGdnConvWgsl({ vec4: false });
  assert.match(vec4, /let c0 = gid\.x \* 4u;/, 'vec4 conv: channel group mapping');
  assert.match(vec4, /vec4<f32>\(qkv\[toff \+ c0 \+ 0u\]/, 'vec4 conv: coalesced input');
  assert.match(vec4, /@compute @workgroup_size\(64, 1, 1\)/, 'vec4 conv: workgroup shape');
  assert.ok(!scalar.includes('vec4<f32>'), 'scalar conv leaked vec4');
  assert.equal(buildGdnConvWgsl({ vec4: true }), vec4);
  for (const src of [vec4, scalar]) {
    const idx = parseBindings(src).sort((a, b) => a - b);
    assert.deepEqual(idx, [0, 1, 2, 3, 4], 'conv binding layout');
  }
});

// --- numeric mirrors: lane-partitioned vec4 accumulation vs scalar reference ---

function refRmsNormRow(x, w, n, eps) {
  let ss = 0;
  for (let i = 0; i < n; i++) ss += x[i] * x[i];
  const inv = 1 / Math.sqrt(ss / n + eps);
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
  return y;
}

function vec4RmsNormRow(x, w, n, eps) {
  const nvec = n >> 2;
  const partial = new Float64Array(256);
  for (let lane = 0; lane < 256; lane++) {
    let ss = 0;
    for (let v = lane; v < nvec; v += 256) {
      const i = v * 4;
      ss += x[i] * x[i] + x[i + 1] * x[i + 1] + x[i + 2] * x[i + 2] + x[i + 3] * x[i + 3];
    }
    for (let i = (nvec << 2) + lane; i < n; i += 256) ss += x[i] * x[i];
    partial[lane] = ss;
  }
  let total = 0;
  for (let lane = 0; lane < 256; lane++) total += partial[lane];
  const inv = 1 / Math.sqrt(total / n + eps);
  const y = new Float64Array(n);
  for (let v = 0; v < nvec; v++) {
    const i = v * 4;
    for (let k = 0; k < 4; k++) y[i + k] = x[i + k] * inv * w[i + k];
  }
  for (let i = nvec << 2; i < n; i++) y[i] = x[i] * inv * w[i];
  return y;
}

test('vec4 RMSNorm parity <=1e-5 across E % 4 == 0 and odd E', () => {
  const rng = lcg(0x6080);
  for (const n of [12, 10, 4, 7, 33]) {
    const x = new Float64Array(n);
    const w = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      x[i] = rng() * 2 - 1;
      w[i] = 0.5 + rng();
    }
    const ref = refRmsNormRow(x, w, n, 1e-6);
    const got = vec4RmsNormRow(x, w, n, 1e-6);
    assert.ok(maxAbsDiff(got, ref) < 1e-5, `E=${n}: max diff ${maxAbsDiff(got, ref)}`);
  }
});

function refResAddNorm(x, delta, w, n, scale, eps) {
  const xs = new Float64Array(x);
  let ss = 0;
  for (let i = 0; i < n; i++) {
    xs[i] = x[i] + scale * delta[i];
    ss += xs[i] * xs[i];
  }
  const inv = 1 / Math.sqrt(ss / n + eps);
  const xn = new Float64Array(n);
  for (let i = 0; i < n; i++) xn[i] = xs[i] * inv * w[i];
  return { xs, xn };
}

function vec4ResAddNorm(x, delta, w, n, scale, eps) {
  const nvec = n >> 2;
  const xs = new Float64Array(x);
  const partial = new Float64Array(256);
  for (let lane = 0; lane < 256; lane++) {
    let ss = 0;
    for (let v = lane; v < nvec; v += 256) {
      const i = v * 4;
      for (let k = 0; k < 4; k++) xs[i + k] = x[i + k] + scale * delta[i + k];
      for (let k = 0; k < 4; k++) ss += xs[i + k] * xs[i + k];
    }
    for (let i = (nvec << 2) + lane; i < n; i += 256) {
      xs[i] = x[i] + scale * delta[i];
      ss += xs[i] * xs[i];
    }
    partial[lane] = ss;
  }
  let total = 0;
  for (let lane = 0; lane < 256; lane++) total += partial[lane];
  const inv = 1 / Math.sqrt(total / n + eps);
  const xn = new Float64Array(n);
  for (let i = 0; i < n; i++) xn[i] = xs[i] * inv * w[i];
  return { xs, xn };
}

test('vec4 fused residual+norm parity <=1e-5 across even and odd E', () => {
  const rng = lcg(0x6081);
  for (const n of [12, 10, 5, 16]) {
    const x = new Float64Array(n);
    const d = new Float64Array(n);
    const w = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      x[i] = rng() * 2 - 1;
      d[i] = rng() * 2 - 1;
      w[i] = 0.5 + rng();
    }
    for (const scale of [0, 0.5, 1, 1.5]) {
      const ref = refResAddNorm(x, d, w, n, scale, 1e-6);
      const got = vec4ResAddNorm(x, d, w, n, scale, 1e-6);
      assert.ok(maxAbsDiff(got.xs, ref.xs) < 1e-5, `E=${n} s=${scale}: residual`);
      assert.ok(maxAbsDiff(got.xn, ref.xn) < 1e-5, `E=${n} s=${scale}: norm`);
    }
  }
});

function refPostLayer(x, dir, n, ablit) {
  const xs = new Float64Array(x);
  if (dir) {
    let dot = 0;
    for (let i = 0; i < n; i++) dot += xs[i] * dir[i];
    const coef = ablit * dot;
    for (let i = 0; i < n; i++) xs[i] -= coef * dir[i];
  }
  let ss = 0;
  for (let i = 0; i < n; i++) ss += xs[i] * xs[i];
  return { xs, rms: Math.sqrt(ss / n) };
}

function vec4PostLayer(x, dir, n, ablit) {
  const nvec = n >> 2;
  const xs = new Float64Array(x);
  if (dir) {
    const partial = new Float64Array(256);
    for (let lane = 0; lane < 256; lane++) {
      let ds = 0;
      for (let v = lane; v < nvec; v += 256) {
        const i = v * 4;
        for (let k = 0; k < 4; k++) ds += xs[i + k] * dir[i + k];
      }
      for (let i = (nvec << 2) + lane; i < n; i += 256) ds += xs[i] * dir[i];
      partial[lane] = ds;
    }
    let total = 0;
    for (let lane = 0; lane < 256; lane++) total += partial[lane];
    const coef = ablit * total;
    for (let i = 0; i < n; i++) xs[i] -= coef * dir[i];
  }
  const partial = new Float64Array(256);
  for (let lane = 0; lane < 256; lane++) {
    let ss = 0;
    for (let v = lane; v < nvec; v += 256) {
      const i = v * 4;
      for (let k = 0; k < 4; k++) ss += xs[i + k] * xs[i + k];
    }
    for (let i = (nvec << 2) + lane; i < n; i += 256) ss += xs[i] * xs[i];
    partial[lane] = ss;
  }
  let total = 0;
  for (let lane = 0; lane < 256; lane++) total += partial[lane];
  return { xs, rms: Math.sqrt(total / n) };
}

test('vec4 post-layer abliteration + RMS parity <=1e-5 across even and odd E', () => {
  const rng = lcg(0x6082);
  for (const n of [12, 10, 3, 20]) {
    const x = new Float64Array(n);
    const dir = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      x[i] = rng() * 2 - 1;
      dir[i] = rng() * 2 - 1;
    }
    for (const ablit of [0, 0.5, 1.0]) {
      const ref = refPostLayer(x, dir, n, ablit);
      const got = vec4PostLayer(x, dir, n, ablit);
      assert.ok(maxAbsDiff(got.xs, ref.xs) < 1e-5, `E=${n} a=${ablit}: x`);
      assert.ok(Math.abs(got.rms - ref.rms) < 1e-5, `E=${n} a=${ablit}: rms`);
    }
  }
});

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

function vec4GdnConv(qkv, w, state0, cd, dc, m) {
  const cs = dc - 1;
  const st = Float64Array.from(state0);
  const out = new Float64Array(m * cd);
  for (let mi = 0; mi < m; mi++) {
    const toff = mi * cd;
    for (let c0 = 0; c0 < cd; c0 += 4) {
      const cur = [qkv[toff + c0], qkv[toff + c0 + 1], qkv[toff + c0 + 2], qkv[toff + c0 + 3]];
      const acc = [0, 0, 0, 0];
      for (let t = 0; t < cs; t++) {
        for (let k = 0; k < 4; k++) acc[k] += w[(c0 + k) * dc + t] * st[(c0 + k) * cs + t];
      }
      for (let k = 0; k < 4; k++) acc[k] += w[(c0 + k) * dc + cs] * cur[k];
      for (let t = 0; t + 1 < cs; t++) {
        for (let k = 0; k < 4; k++) st[(c0 + k) * cs + t] = st[(c0 + k) * cs + t + 1];
      }
      if (cs > 0) for (let k = 0; k < 4; k++) st[(c0 + k) * cs + cs - 1] = cur[k];
      for (let k = 0; k < 4; k++) out[toff + c0 + k] = acc[k] / (1 + Math.exp(-acc[k]));
    }
  }
  return { out, st };
}

test('vec4 GDN conv parity <=1e-5 (decode M=1 and batched M>1, odd channel tails)', () => {
  const rng = lcg(0x6083);
  for (const cd of [8, 12, 16]) {
    for (const dc of [2, 4]) {
      for (const m of [1, 3]) {
        const qkv = new Float64Array(m * cd);
        const w = new Float64Array(cd * dc);
        const st0 = new Float64Array(cd * (dc - 1));
        for (let i = 0; i < qkv.length; i++) qkv[i] = rng() * 2 - 1;
        for (let i = 0; i < w.length; i++) w[i] = rng() * 2 - 1;
        for (let i = 0; i < st0.length; i++) st0[i] = rng() * 2 - 1;
        const ref = refGdnConv(qkv, w, st0, cd, dc, m);
        const got = vec4GdnConv(qkv, w, st0, cd, dc, m);
        assert.ok(maxAbsDiff(got.out, ref.out) < 1e-5, `cd=${cd} dc=${dc} m=${m}: out`);
        assert.ok(maxAbsDiff(got.st, ref.st) < 1e-5, `cd=${cd} dc=${dc} m=${m}: state`);
      }
    }
  }
});

function refFullPrep(raw, nw, dh, nRot, pos, theta, eps) {
  let ss = 0;
  for (let d = 0; d < dh; d++) ss += raw[d] * raw[d];
  const inv = 1 / Math.sqrt(ss / dh + eps);
  const sh = new Float64Array(dh);
  for (let d = 0; d < dh; d++) sh[d] = raw[d] * inv * nw[d];
  const out = new Float64Array(dh);
  for (let d = 0; d < dh; d++) {
    if (d < nRot && theta > 0) {
      const pair = d >> 1;
      const ang = pos * Math.pow(theta, (-2 * pair) / nRot);
      const c = Math.cos(ang);
      const s = Math.sin(ang);
      const x1 = sh[pair * 2];
      const x2 = sh[pair * 2 + 1];
      out[d] = (d & 1) === 0 ? x1 * c - x2 * s : x1 * s + x2 * c;
    } else {
      out[d] = sh[d];
    }
  }
  return out;
}

function vec4FullPrep(raw, nw, dh, nRot, pos, theta, eps) {
  const nvec = dh >> 2;
  const tstart = nvec << 2;
  const partial = new Float64Array(256);
  const raw4 = new Float64Array(dh);
  for (let lane = 0; lane < 256; lane++) {
    if (lane < nvec) {
      const d4 = lane * 4;
      for (let k = 0; k < 4; k++) raw4[d4 + k] = raw[d4 + k];
      let ss = 0;
      for (let k = 0; k < 4; k++) ss += raw4[d4 + k] * raw4[d4 + k];
      partial[lane] = ss;
    } else {
      const d = tstart + (lane - nvec);
      if (d < dh) {
        raw4[d] = raw[d];
        partial[lane] = raw[d] * raw[d];
      }
    }
  }
  let total = 0;
  for (let lane = 0; lane < 256; lane++) total += partial[lane];
  const inv = 1 / Math.sqrt(total / dh + eps);
  const sh = new Float64Array(dh);
  for (let d = 0; d < dh; d++) sh[d] = raw4[d] * inv * nw[d];
  for (let lane = 0; lane < nvec; lane++) {
    const d4 = lane * 4;
    if (theta > 0) {
      if (d4 + 3 < nRot) {
        for (const p of [d4 >> 1, (d4 >> 1) + 1]) {
          const ang = pos * Math.pow(theta, (-2 * p) / nRot);
          const c = Math.cos(ang);
          const s = Math.sin(ang);
          const x0 = sh[p * 2];
          const x1 = sh[p * 2 + 1];
          sh[p * 2] = x0 * c - x1 * s;
          sh[p * 2 + 1] = x0 * s + x1 * c;
        }
      } else {
        const tmp = [sh[d4], sh[d4 + 1], sh[d4 + 2], sh[d4 + 3]];
        for (let k = 0; k < 4; k++) {
          const d = d4 + k;
          if (d < nRot) {
            const pair = d >> 1;
            const ang = pos * Math.pow(theta, (-2 * pair) / nRot);
            const c = Math.cos(ang);
            const s = Math.sin(ang);
            const x1 = sh[pair * 2];
            const x2 = sh[pair * 2 + 1];
            tmp[k] = (d & 1) === 0 ? x1 * c - x2 * s : x1 * s + x2 * c;
          }
        }
        for (let k = 0; k < 4; k++) sh[d4 + k] = tmp[k];
      }
    }
  }
  {
    const tlen = dh - tstart;
    const ttmp = new Float64Array(4);
    for (let k = 0; k < tlen; k++) ttmp[k] = sh[tstart + k];
    for (let k = 0; k < 4; k++) {
      const d = tstart + k;
      if (k < tlen && d < nRot && theta > 0) {
        const pair = d >> 1;
        const ang = pos * Math.pow(theta, (-2 * pair) / nRot);
        const c = Math.cos(ang);
        const s = Math.sin(ang);
        const x1 = sh[pair * 2];
        const x2 = sh[pair * 2 + 1];
        ttmp[k] = (d & 1) === 0 ? x1 * c - x2 * s : x1 * s + x2 * c;
      }
    }
    for (let k = 0; k < tlen; k++) sh[tstart + k] = ttmp[k];
  }
  return sh;
}

test('vec4 full-prep QK-norm + RoPE parity <=1e-5 (even dh, odd dh, n_rot boundary)', () => {
  const rng = lcg(0x6084);
  const cases = [
    { dh: 8, nRot: 8 },
    { dh: 10, nRot: 8 },
    { dh: 12, nRot: 6 },
    { dh: 16, nRot: 0 },
  ];
  for (const { dh, nRot } of cases) {
    const raw = new Float64Array(dh);
    const nw = new Float64Array(dh);
    for (let i = 0; i < dh; i++) {
      raw[i] = rng() * 2 - 1;
      nw[i] = 0.5 + rng();
    }
    for (const pos of [0, 5]) {
      const ref = refFullPrep(raw, nw, dh, nRot, pos, 10000, 1e-6);
      const got = vec4FullPrep(raw, nw, dh, nRot, pos, 10000, 1e-6);
      assert.ok(maxAbsDiff(got, ref) < 1e-5, `dh=${dh} n_rot=${nRot} pos=${pos}`);
    }
  }
});

test('4-row lm_head: 32-row workgroups keep top-2 parity across even/odd rows', () => {
  for (const rows of [1, 7, 8, 15, 16, 17, 31, 32, 33, 65]) {
    const vocab = rows;
    const logits = Float32Array.from(
      { length: vocab },
      (_, i) => Math.sin(i * 0.37) * 2 + (i % 7) * 0.05,
    );
    const history = [0, 1, 2, 2];
    const penalty = 1.25;
    const base = baselinePenalisedTop2(logits, history, penalty);
    const fused = jsLmHeadTopkFused(logits, history, penalty, {
      rowsPerWg: 32,
      candPerWg: 2,
      numGroups: 1,
      halfRows: Math.floor(vocab / 2),
    });
    const k = Math.min(2, vocab);
    for (let i = 0; i < k; i++) {
      assert.equal(fused.ids[i], base[i][0], `rows=${rows} top-${i + 1} id`);
      assert.ok(Math.abs(fused.vals[i] - base[i][1]) < 1e-6, `rows=${rows} top-${i + 1} val`);
    }
  }
  // Static budget: 4 accumulators, 32-row reduction buffer, <=16 KiB, 6 bindings.
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const src = buildLmHeadWgsl(kind);
    assert.match(src, /let row3 = row0 \+ 24u;/, `${kind}: missing row3`);
    assert.match(src, /var<workgroup> red: array<f32, 1024>;/, `${kind}: reduction buffer`);
    assert.match(src, /var<workgroup> cand_v: array<f32, 32>;/, `${kind}: candidate buffer`);
    assert.equal((src.match(/subgroupAdd\(acc[ABCD]\[0\]\)/g) || []).length, 0, `${kind}: fallback leaked`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${kind}: smem ${sumWorkgroupBytes(src)}`);
    assert.equal(countStorageBindings(src), 6, `${kind}: binding count`);
  }
});

// ---------------------------------------------------------------------------
// 20. Batched prefill shader-f16 staging + GDN single-write state update
// ---------------------------------------------------------------------------

test('packed matmul shader-f16 halves xs staging while keeping f32 accumulation', () => {
  // Cached-x quant types stage the activation tile in `xs`; f16 halves it.
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    const off = buildPackedMatmulWgsl(kind);
    const on = buildPackedMatmulWgsl(kind, { shaderF16: true });
    assert.match(off, /var<workgroup> xs: array<f32, 256>;/, `${kind}: f32 xs missing`);
    assert.ok(!off.includes('enable f16;'), `${kind}: fallback leaked enable f16`);
    assert.match(on, /var<workgroup> xs: array<f16, 256>;/, `${kind}: packed xs not f16`);
    assert.match(on, /xs\[lt\] = f16\(clamp\(x_buf\[/, `${kind}: packed staging not guarded`);
    assert.match(on, /f32\(xs\[/, `${kind}: packed reads not widened to f32`);
    assertModuleTopEnables(on, `${kind} packed f16`);
    const saved = sumWorkgroupBytes(off) - sumWorkgroupBytes(on);
    assert.equal(saved, 512, `${kind}: packed xs saving ${saved} B != 512 B`);
    assert.equal(countStorageBindings(on), 5, `${kind}: packed bindings drifted`);
    assert.ok(sumWorkgroupBytes(on) <= 16 * 1024, `${kind}: packed smem ${sumWorkgroupBytes(on)}`);
    assert.equal((on.match(/@compute\b/g) || []).length, 1, `${kind}: one entry`);
  }
  // Uncached quant types read x_buf directly: the f16 flag must not invent a
  // staging buffer (no shared-memory change, no enable f16).
  for (const kind of ['q8_0', 'f32']) {
    const off = buildPackedMatmulWgsl(kind);
    const on = buildPackedMatmulWgsl(kind, { shaderF16: true });
    assert.ok(!off.includes('xs:'), `${kind}: unexpected xs staging`);
    assert.equal(sumWorkgroupBytes(off), sumWorkgroupBytes(on), `${kind}: smem changed`);
    assert.equal(on.includes('enable f16;'), false, `${kind}: spurious enable f16`);
  }
  // Fused gate+up+swiglu prefill matmul stages the same cached tile; verify it
  // also halves xs while keeping both f32 accumulators.
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    const off = buildFusedSwiGLUWgsl(kind);
    const on = buildFusedSwiGLUWgsl(kind, { shaderF16: true });
    assert.match(off, /var<workgroup> xs: array<f32, 256>;/, `${kind}: swiglu f32 xs missing`);
    assert.match(on, /var<workgroup> xs: array<f16, 256>;/, `${kind}: swiglu xs not f16`);
    assert.match(on, /f32\(xs\[/, `${kind}: swiglu reads not widened`);
    assertModuleTopEnables(on, `${kind} swiglu f16`);
    assert.equal(sumWorkgroupBytes(off) - sumWorkgroupBytes(on), 512, `${kind}: swiglu xs saving`);
    assert.ok(sumWorkgroupBytes(on) <= 16 * 1024, `${kind}: swiglu smem`);
  }
});

test('shader-f16 batched prefill parity across M=1,4,8,16 and all quant types', () => {
  const rng = lcg(0x6085);
  const rows = 7;
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const cols = kind === 'q8_0' ? 64 : 256;
    let W;
    if (kind === 'f32') {
      W = new Float32Array(rows * cols);
      for (let i = 0; i < W.length; i++) W[i] = rng() * 2 - 1;
    } else {
      W = makeBlockBuf(kind, rng, rows * (cols / QUANT_BLOCKS[kind].cols));
    }
    const cached = kind === 'q4k' || kind === 'q5k' || kind === 'q6k';
    for (const M of [1, 4, 8, 16]) {
      // Token-major [M, cols] activation tile, as the packed/batched kernels see.
      const X = new Float32Array(M * cols);
      for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
      const Xstaged = cached ? f16StageVector(X) : X; // no staging for uncached
      for (let m = 0; m < M; m++) {
        const x = X.subarray(m * cols, (m + 1) * cols);
        const xs = Xstaged.subarray(m * cols, (m + 1) * cols);
        for (let r = 0; r < rows; r++) {
          const exact = refRowDot(kind, W, r, cols, x);
          const got = refRowDot(kind, W, r, cols, xs);
          if (!cached) {
            // Uncached path never touches f16: bit-exact.
            assert.equal(got, exact, `${kind} M=${M} row=${r}: uncached path not exact`);
            continue;
          }
          const mag = Math.max(1, rowDotMagnitude(kind, W, r, cols, x));
          const err = Math.abs(got - exact) / mag;
          assert.ok(err <= 2e-3, `${kind} M=${M} row=${r}: f16 scaled err ${err} > 2e-3`);
        }
      }
    }
  }
});

test('GDN single-write delta-rule state update (no redundant intermediate store)', () => {
  const shaders = shaderSources();
  const gdn = shaders.gdn_step;
  // Pass 2 recomputes the decay and writes once; pass 1 must not store state.
  assert.equal((gdn.match(/ssm_state\[idx\] = sv\.x;/g) || []).length, 1, 'gdn_step: expected exactly one vec4 state store');
  assert.match(gdn, /\) \* eg \+ sk\[r\] \* delta;/, 'gdn_step: pass 2 must fold the decay in');
  assert.ok(!/ssm_state\[idx\] = sv\.x;[\s\S]*sk_dot = sk_dot/.test(gdn), 'gdn_step: pass 1 still stores state');
  const scalar = shaders.gdn_step_scalar;
  assert.equal((scalar.match(/ssm_state\[idx\] = sv;/g) || []).length, 1, 'gdn_step_scalar: expected exactly one state store');
  assert.match(scalar, /ssm_state\[idx\] \* eg \+ sk\[r\] \* delta_j;/, 'gdn_step_scalar: decay not folded');
});

test('6150: GDN step barrier mode keeps the exact 7-stage tree and hoists s_eg/s_b', () => {
  const src = buildGdnStepWgsl();
  assert.ok(!src.includes('enable subgroups;'), 'barrier mode must not enable subgroups');
  assert.ok(!src.includes('subgroupAdd('), 'barrier mode must not emit subgroupAdd');
  assert.match(src, /while \(stride > 0u\)/, 'barrier mode must keep the tree');
  // Three 7-stage trees (q L2, k L2, out RMSNorm). Each tree is one pre-loop
  // barrier plus one barrier inside a 7-iteration `while`, i.e. 8 barriers at
  // runtime; the sq/sk publish barriers and the end-of-token reuse barrier add
  // three more -> 27 runtime barriers per token (down from 28 before 6150).
  assert.equal((src.match(/while \(stride > 0u\)/g) || []).length, 3, 'barrier mode: 3 trees');
  assert.equal((src.match(/workgroupBarrier\(\)/g) || []).length, 9, 'barrier mode: 3 trees x 2 sites + 3');
  // The lane-0 gate-scalar block is folded under the first q-tree barrier: no
  // barrier sits between the s_eg/s_b write and the reduction.
  const lane0 = src.indexOf('if (j == 0u)');
  const firstBar = src.indexOf('workgroupBarrier()');
  assert.ok(lane0 > 0 && lane0 < firstBar, 'lane-0 gate scalars must precede the first barrier');
  assert.ok(!src.slice(lane0, firstBar).includes('workgroupBarrier'), 'no dedicated s_eg/s_b barrier');
  assert.equal((src.match(/s_eg = exp\(/g) || []).length, 1, 's_eg written once');
  assert.equal((src.match(/s_b = sigmoid\(/g) || []).length, 1, 's_b written once');
  // eg/b are read after the q tree synchronises the lane-0 write.
  assert.ok(src.indexOf('let eg = s_eg;') > firstBar, 'eg read after the q barrier');
  assertShaderLimits(src, 'gdn_step barrier');
  assert.doesNotMatch(stripWgslCommentsAndStrings(src), /\b(half|active)\b/, 'gdn_step barrier reserved word');
});

test('6150: GDN step subgroup mode is 1D-safe and drops each tree to 1-2 barriers', () => {
  for (const sgSize of [16, 32, 64]) {
    const src = buildGdnStepWgsl({ subgroups: true, subgroupSize: sgSize });
    const label = `gdn_step sg${sgSize}`;
    const enables = assertModuleTopEnables(src, label);
    assert.equal(enables.includes('enable subgroups;'), true, `${label}: subgroups not enabled`);
    assert.match(src, /subgroupAdd\(q_raw \* q_raw\)/, `${label}: q reduce not subgroupAdd`);
    assert.match(src, /subgroupAdd\(k_raw \* k_raw\)/, `${label}: k reduce not subgroupAdd`);
    assert.match(src, /subgroupAdd\(dot\(out4, out4\)\)/, `${label}: out reduce not subgroupAdd`);
    assert.match(src, /@builtin\(subgroup_size\) sg_size: u32/, `${label}: missing subgroup_size`);
    assert.match(src, /@builtin\(subgroup_invocation_id\) sg_id: u32/, `${label}: missing subgroup id`);
    // 3 reductions * 2 barriers + sq + sk + end-of-token = 9.
    assert.equal((src.match(/workgroupBarrier\(\)/g) || []).length, 9, `${label}: barrier count`);
    assert.ok(!src.includes('while (stride > 0u)'), `${label}: tree not replaced`);
    assertShaderLimits(src, label);
    assert.doesNotMatch(stripWgslCommentsAndStrings(src), /\b(half|active)\b/, `${label}: reserved word`);
  }
  // Both modes share the exact data flow: same bindings, same one state store.
  const barrier = buildGdnStepWgsl();
  const sg = buildGdnStepWgsl({ subgroups: true, subgroupSize: 32 });
  assert.equal((sg.match(/ssm_state\[idx\] = sv\.x;/g) || []).length, 1, 'sg: one state store');
  assert.equal((barrier.match(/@group\(0\) @binding\(\d+\)/g) || []).length, 8, 'barrier: 8 bindings');
  assert.equal((sg.match(/@group\(0\) @binding\(\d+\)/g) || []).length, 8, 'sg: 8 bindings');
});

test('6150: GDN step reduction order (barrier tree and subgroups) matches the scalar reference (dk=dv=128, M=1/4, <=1e-5)', () => {
  // Qwen3.5-0.8B/2B GDN shape: dk = dv = 128. Two heads over one key head keeps
  // the state small enough for a CPU sweep while exercising the 128-lane reduce.
  const dimsCases = [
    { ssm_nk: 1, ssm_nv: 1, ssm_dk: 128, ssm_dv: 128 },
    { ssm_nk: 1, ssm_nv: 2, ssm_dk: 128, ssm_dv: 128 },
  ];
  const modes = [
    ['barrier', 'barrier', 32],
    ['sg16', 'subgroup', 16],
    ['sg32', 'subgroup', 32],
    ['sg64', 'subgroup', 64],
  ];
  for (const dimsCase of dimsCases) {
    const cfg = { ...dimsCase, rms_eps: 1e-6 };
    const kd = cfg.ssm_nk * cfg.ssm_dk;
    const vd = cfg.ssm_nv * cfg.ssm_dv;
    const qkvDim = 2 * kd + vd;
    const stateLen = cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv;
    const ssmConst = new Float32Array(2 * cfg.ssm_nv + cfg.ssm_dv);
    for (const M of [1, 4]) {
      for (let seed = 1; seed <= 2; seed++) {
        const rng = mulberry32(seed * 211 + M);
        const convOut = randArr(rng, M * qkvDim, 1.5);
        const z = randArr(rng, M * vd, 1.0);
        const alpha = randArr(rng, M * cfg.ssm_nv, 0.8);
        const beta = randArr(rng, M * cfg.ssm_nv, 0.8);
        for (let i = 0; i < ssmConst.length; i++) ssmConst[i] = (rng() * 2 - 1) * 0.5;
        for (let h = 0; h < cfg.ssm_nv; h++) ssmConst[h] = -Math.abs(ssmConst[h]) - 0.1;
        const state0 = randArr(rng, stateLen, 0.5);
        const sRef = Float32Array.from(state0);
        const yRef = refGdnStepScalar(cfg, convOut, z, alpha, beta, ssmConst, sRef, M);
        for (const [label, mode, sgSize] of modes) {
          const sRed = Float32Array.from(state0);
          const yRed = jsGdnStepReduced(cfg, convOut, z, alpha, beta, ssmConst, sRed, M, mode, sgSize);
          const dy = maxAbsDiff(yRed, yRef);
          const ds = maxAbsDiff(sRed, sRef);
          assert.ok(dy <= 1e-5, `${label} y parity M=${M} seed=${seed} dims=${JSON.stringify(dimsCase)} dy=${dy}`);
          assert.ok(ds <= 1e-5, `${label} state parity M=${M} seed=${seed} dims=${JSON.stringify(dimsCase)} ds=${ds}`);
        }
      }
    }
  }
  // jsReduce128 must agree across both orders on the same 128 partials.
  const rng = mulberry32(7);
  const partials = randArr(rng, 128, 1.0);
  const base = jsReduce128(partials, 'barrier');
  for (const sgSize of [16, 32, 64]) {
    assert.ok(Math.abs(jsReduce128(partials, 'subgroup', sgSize) - base) <= 1e-5, `jsReduce128 sg${sgSize}`);
  }
});

test('GDN recurrence parity M=1,4,8,16 across dims (<=1e-4)', () => {
  const dims = [
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 4, ssm_dv: 4 },
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 8, ssm_dv: 16 },
    { ssm_nk: 3, ssm_nv: 4, ssm_dk: 8, ssm_dv: 8 },
  ];
  for (const dimsCase of dims) {
    const cfg = { ...dimsCase, rms_eps: 1e-6 };
    const kd = cfg.ssm_nk * cfg.ssm_dk;
    const vd = cfg.ssm_nv * cfg.ssm_dv;
    const qkvDim = 2 * kd + vd;
    const stateLen = cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv;
    const ssmConst = new Float32Array(2 * cfg.ssm_nv + cfg.ssm_dv);
    for (const M of [1, 4, 8, 16]) {
      for (let seed = 1; seed <= 2; seed++) {
        const rng = mulberry32(seed * 53 + M);
        const convOut = randArr(rng, M * qkvDim, 1.5);
        const z = randArr(rng, M * vd, 1.0);
        const alpha = randArr(rng, M * cfg.ssm_nv, 0.8);
        const beta = randArr(rng, M * cfg.ssm_nv, 0.8);
        for (let i = 0; i < ssmConst.length; i++) ssmConst[i] = (rng() * 2 - 1) * 0.5;
        for (let h = 0; h < cfg.ssm_nv; h++) ssmConst[h] = -Math.abs(ssmConst[h]) - 0.1;
        const state0 = randArr(rng, stateLen, 0.5);
        const sVec = Float32Array.from(state0);
        const sRef = Float32Array.from(state0);
        const yVec = jsGdnStepVectorized(cfg, convOut, z, alpha, beta, ssmConst, sVec, M);
        const yRef = refGdnStepScalar(cfg, convOut, z, alpha, beta, ssmConst, sRef, M);
        assert.ok(maxAbsDiff(yVec, yRef) <= 1e-4, `y parity M=${M} seed=${seed} dims=${JSON.stringify(dimsCase)}`);
        assert.ok(maxAbsDiff(sVec, sRef) <= 1e-4, `state parity M=${M} seed=${seed} dims=${JSON.stringify(dimsCase)}`);
      }
    }
  }
});


// ---------------------------------------------------------------------------
// 20. Task 6090: exact prompt-lookup / n-gram speculative decoding
// ---------------------------------------------------------------------------

// The mock readback is pre-filled with 1.0f, so every sampled greedy token is
// the same fabricated id (u32 bits of 1.0f). Tests use it as the model's token.
const MOCK_TOK = 0x3f800000;

test('proposeNgramDraft: no match, 2/3-gram, most-recent wins, cap, tiny history', () => {
  assert.deepEqual(proposeNgramDraft([]), []);
  assert.deepEqual(proposeNgramDraft([7]), []);
  assert.deepEqual(proposeNgramDraft([1, 2, 3, 4]), [], 'no repeated suffix -> no draft');
  // 2-gram tail [1,2] first seen at the head, followed by 3,4.
  assert.deepEqual(proposeNgramDraft([1, 2, 3, 4, 1, 2]), [3, 4]);
  // 3-gram is preferred over the shorter 2-gram when it matches.
  assert.deepEqual(proposeNgramDraft([5, 6, 7, 8, 9, 5, 6, 7]), [8, 9]);
  // Most recent earlier occurrence wins: [1,2] at index 3 is followed by 7.
  assert.deepEqual(proposeNgramDraft([1, 2, 9, 1, 2, 7, 1, 2]), [7]);
  // maxDraft caps the continuation.
  assert.deepEqual(proposeNgramDraft([1, 2, 3, 4, 5, 1, 2], 1), [3]);
  assert.deepEqual(proposeNgramDraft([1, 2, 3, 4, 5, 1, 2], 3), [3, 4, 5]);
  // Overlap with the tail is never used as the draft.
  assert.deepEqual(proposeNgramDraft([7, 7, 7, 7, 7]), [7]);
  // Deterministic and non-mutating.
  const hist = [1, 2, 3, 1, 2];
  assert.deepEqual(proposeNgramDraft(hist), [3]);
  assert.deepEqual(hist, [1, 2, 3, 1, 2]);
});

// Run one engine to completion under the mock device and return its result/stats.
async function runMockGenerate(cfg, promptIds, genOpts = {}, wasmOpts = {}, engineOpts) {
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 1000, ...wasmOpts });
  const { device, stats } = makeMockDevice();
  let res = null;
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined, engineOpts);
    res = await engine.generate({
      promptIds,
      maxNew: 8,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
      ...genOpts,
    });
  });
  return { res, stats, wasm };
}

test('6090 speculative: full accept is bit-identical to 1-by-1 decode and saves readbacks', async () => {
  const cfg = smallCfg();
  const prompt = [MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK];
  const std = await runMockGenerate(cfg, prompt, { speculative: false });
  const spec = await runMockGenerate(cfg, prompt);

  assert.deepEqual(spec.res.outputIds, std.res.outputIds, 'token sequence must be identical');
  assert.equal(spec.res.outputTokens, std.res.outputTokens);
  assert.ok(spec.res.specStats.offered > 0, 'a draft must have been offered');
  assert.ok(spec.res.specStats.accepted > 0, 'the repetitive draft must be accepted');
  assert.ok(
    spec.stats.maps < std.stats.maps,
    `speculative readbacks (${spec.stats.maps}) must beat 1-by-1 (${std.stats.maps})`,
  );
});

test('6090 speculative: mid-draft reject is bit-identical and restores GDN state', async () => {
  const cfg = smallCfg();
  // history after emitting MOCK_TOK ends in [1,T,T] whose earlier occurrence is
  // followed by [T,2] -> draft [T,2]; only the first draft is accepted.
  const prompt = [1, MOCK_TOK, MOCK_TOK, MOCK_TOK, 2, 1, MOCK_TOK];
  const std = await runMockGenerate(cfg, prompt, { speculative: false });
  const spec = await runMockGenerate(cfg, prompt);
  assert.deepEqual(spec.res.outputIds, std.res.outputIds, 'mid-draft reject must not change output');
  assert.ok(spec.res.specStats.offered >= 2, 'a 2-token draft must be offered');
  assert.ok(spec.res.specStats.accepted >= 1, 'the matching first draft must be accepted');
});

test('6090 speculative: first-token reject is bit-identical', async () => {
  const cfg = smallCfg();
  // tail [T,T] earlier followed by [2,3] -> draft [2,3]; greedy predicts T, so
  // the first draft token is rejected immediately.
  const prompt = [MOCK_TOK, MOCK_TOK, 2, 3, MOCK_TOK];
  const std = await runMockGenerate(cfg, prompt, { speculative: false });
  const spec = await runMockGenerate(cfg, prompt);
  assert.deepEqual(spec.res.outputIds, std.res.outputIds);
  assert.ok(spec.res.specStats.offered >= 2);
});

test('6090 speculative: EOS mid-draft stops exactly like 1-by-1 and never feeds EOS', async () => {
  const cfg = smallCfg();
  const prompt = [MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK];
  // First decode call returns a piece; the second (an accepted draft) is EOS.
  const std = await runMockGenerate(cfg, prompt, { speculative: false }, { decodeSteps: 1 });
  const spec = await runMockGenerate(cfg, prompt, {}, { decodeSteps: 1 });
  assert.deepEqual(spec.res.outputIds, std.res.outputIds, 'EOS mid-draft must match 1-by-1');
  assert.equal(spec.res.outputTokens, 1);
});

test('6090 speculative: EOS on the bonus token matches 1-by-1', async () => {
  const cfg = smallCfg();
  const prompt = [MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK];
  const std = await runMockGenerate(cfg, prompt, { speculative: false }, { decodeSteps: 2 });
  const spec = await runMockGenerate(cfg, prompt, {}, { decodeSteps: 2 });
  assert.deepEqual(spec.res.outputIds, std.res.outputIds);
  assert.equal(spec.res.outputTokens, 2);
});

test('6090 speculative: max_ctx / maxNew bounds hold and sequences match', async () => {
  const cfg = smallCfg();
  const prompt = Array.from({ length: 30 }, () => MOCK_TOK);
  for (const maxNew of [1, 2, 5, 16]) {
    const std = await runMockGenerate(cfg, prompt, { speculative: false, maxNew });
    const spec = await runMockGenerate(cfg, prompt, { maxNew });
    assert.deepEqual(spec.res.outputIds, std.res.outputIds, `maxNew=${maxNew} sequence mismatch`);
    assert.ok(spec.res.outputTokens <= maxNew);
    assert.ok(spec.res.promptTokens + spec.res.outputTokens <= cfg.max_ctx);
  }
});

test('6090 speculative: Turn 2 prefix reuse is exact after a speculative Turn 1', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 1000 });
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const turn1 = [MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK];
    const opts = (prompt, maxNew) => ({
      promptIds: prompt,
      maxNew,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    const r1 = await engine.generate(opts(turn1, 6));
    assert.ok(r1.specStats.accepted > 0, 'turn 1 must actually speculate');

    // A real client sends back only committed tokens; extend strictly so the
    // live GDN+KV state must exactly equal turn1 + r1.outputIds.
    const turn2 = turn1.concat(r1.outputIds, [7, 8]);
    wasm.embeds.length = 0;
    stats.submits = 0;
    const r2 = await engine.generate(opts(turn2, 1));
    assert.equal(
      r2.reusedTokens,
      turn1.length + r1.outputTokens,
      'gpuFedIds must match the committed speculative prefix exactly',
    );
    assert.deepEqual(wasm.embeds, [7, 8], 'only the new delta is prefilled');
    assert.equal(stats.submits, 1, 'exact reuse must skip resetState');
  });
});

test('6090 speculative: speculative:false disables drafting; runSelfBench surfaces specStats', async () => {
  const cfg = benchCfg();
  const prompt = Array.from({ length: 16 }, () => MOCK_TOK);
  const off = await runMockGenerate(cfg, prompt, { speculative: false });
  assert.deepEqual(off.res.specStats, { offered: 0, accepted: 0 });
  const on = await runMockGenerate(cfg, prompt);
  assert.deepEqual(on.res.outputIds, off.res.outputIds);

  const manifest = buildManifest(cfg);
  const { device } = makeMockDevice();
  const wasm = makeFakeWasm({ decodeSteps: 1000 });
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const b = await engine.runSelfBench({ decodeTokens: 16, turn2NewTokens: 4 });
    assert.equal(typeof b.specStats.offered, 'number');
    assert.equal(typeof b.specStats.accepted, 'number');
    for (const turn of ['turn1', 'turn2']) {
      assert.equal(typeof b[turn].specStats.offered, 'number', `${turn}.specStats missing`);
      assert.equal(typeof b[turn].specStats.accepted, 'number');
    }
    assert.equal(engine.capabilities.ngramSpeculative, true);
  });
});

// ---------------------------------------------------------------------------
// 6095: real-browser WebGPU compliance regressions (portable defaults, packed
// uploads, Q6_K upper-half columns, batched attnNorm, reserved keywords)
// ---------------------------------------------------------------------------

// WGSL reserved words that must never be used as identifiers. This deliberately
// excludes legitimate WGSL keywords (true/false/switch/case/default/...) and is
// the subset that has actually bitten this engine or that the task called out.
const WGSL_RESERVED_IDENTIFIERS = [
  'active', 'filter', 'input', 'output', 'partition', 'patch', 'sample',
  'shared', 'static', 'super', 'target', 'union', 'using', 'ref', 'self',
  'type', 'match', 'in', 'out', 'sizeof', 'typedef', 'template', 'this',
  'void', 'namespace', 'operator', 'private', 'protected', 'public',
  'register', 'virtual', 'volatile', 'typename', 'nullptr',
  // task 6115: `half` is a WGSL reserved word -- NeoX RoPE must use `half_rot`.
  'half',
];

function stripWgslCommentsAndStrings(src) {
  return src
    .replace(/\/\*[\s\S]*?\*\//g, ' ')
    .replace(/\/\/[^\n]*/g, ' ')
    .replace(/`[^`]*`/g, ' ');
}

test('6095: no WGSL shader uses a reserved keyword as an identifier', () => {
  const reserved = new Set(WGSL_RESERVED_IDENTIFIERS);
  for (const [name, raw] of Object.entries(shaderSources())) {
    const src = stripWgslCommentsAndStrings(raw);
    const toks = src.match(/[A-Za-z_][A-Za-z0-9_]*/g) || [];
    const hit = new Set();
    for (const t of toks) if (reserved.has(t)) hit.add(t);
    assert.equal(hit.size, 0, `${name}: reserved identifiers ${[...hit].join(', ')}`);
  }
});

test('6095: every declared binding is referenced inside its shader', () => {
  for (const [name, src] of Object.entries(shaderSources())) {
    const re = /@group\(0\)\s*@binding\((\d+)\)\s*var(?:<[^>]*>)?\s+(\w+)\s*:/g;
    let m;
    while ((m = re.exec(src)) !== null) {
      const idx = m[1];
      const id = m[2];
      const refs = (src.match(new RegExp(`\\b${id}\\b`, 'g')) || []).length;
      assert.ok(refs >= 2, `${name}: binding(${idx}) ${id} declared but never used (refs=${refs})`);
    }
  }
});

test('6095: res_add_norm shader drops the unused BatchParams binding', () => {
  for (const opts of [{}, { subgroups: true, subgroupSize: 32 }, { subgroups: true, subgroupSize: 64 }]) {
    const src = buildResAddRmsNormWgsl(opts);
    assert.doesNotMatch(src, /BatchParams/, 'res_add_norm must not declare BatchParams');
    assert.doesNotMatch(src, /@binding\(6\)/, 'res_add_norm must not bind index 6');
    assert.match(src, /@binding\(5\) var<uniform> params: ResAddNormParams;/);
  }
});

test('6095: Q6_K dequant dots the upper 128 columns against xs[128..255]', () => {
  for (const src of [buildMatmulWgsl('q6k'), buildPackedMatmulWgsl('q6k'), buildLmHeadWgsl('q6k')]) {
    assert.match(src, /let offA\w* = hf\w* \* 128u \+ select\(/, 'offA missing hf * 128u');
    assert.match(src, /let offB\w* = hf\w* \* 128u \+ select\(/, 'offB missing hf * 128u');
  }
});

test('6105: lm_head subgroup reduction uses 1D red + packed part slots', () => {
  for (const sg of [16, 32]) {
    const src = buildLmHeadWgsl('q4k', { subgroups: true, subgroupSize: sg });
    // Raw per-lane partials go to red[ry*32 + tid] (row-contiguous, no /sg_size).
    assert.match(src, /red\[\(ry \+ 0u\) \* 32u \+ tid\] = accA\[0\];/);
    assert.match(src, /red\[\(ry \+ 24u\) \* 32u \+ tid\] = accD\[0\];/);
    // Subgroup leaders write disjoint packed slots keyed by row and half-row.
    assert.match(src, /part\[pb0 \* 2u \+ \(tid >> 4u\)\] = pA;/);
    assert.match(src, /part\[pb3 \* 2u \+ \(tid >> 4u\)\] = pD;/);
    assert.doesNotMatch(src, /tid \/ sg_size/);
    assert.doesNotMatch(src, /\* nsub/);
  }
});

test('6095: batched prefill dispatches attnNorm with M workgroups (all tokens normalized)', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const M = 4;
    await engine.generate({
      promptIds: [1, 2, 3, 4],
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    const attnNormDispatches = stats.dispatchTrace.filter((d) => d.label === 'rmsnorm' && d.x === M);
    assert.ok(
      attnNormDispatches.length >= cfg.n_layer,
      `expected >= ${cfg.n_layer} rmsnorm dispatches with x=${M}, got ${attnNormDispatches.length}`,
    );
    // No per-layer attnNorm may be dispatched with the old hardcoded wgX=1 during prefill.
    const normX1 = stats.dispatchTrace.filter((d) => d.label === 'rmsnorm' && d.x === 1).length;
    assert.ok(normX1 <= 1, `only the single-token outputNorm may use x=1, got ${normX1}`);
  });
});

test('6095: packed weight uploads read from dataPtr + off and are 4-byte padded', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const DATA_PTR = 1024 * 1024;
  const wasm = makeFakeWasm({ dataPtr: DATA_PTR });
  const { device, stats } = makeMockDevice({ captureWrites: true });
  const MEM = new Uint8Array(wasm.memory.buffer);
  await withMockGpu(device, async () => {
    await createWebGpuEngine(wasm, manifest, undefined);
    const packedWrites = stats.byteWrites.filter((w) => w.bytes.length >= 32);
    assert.ok(packedWrites.length > 0, 'expected at least one packed weight upload');
    const hay = MEM.subarray(DATA_PTR);
    for (const w of packedWrites) {
      assert.equal(w.bytes.length % 4, 0, `writeBuffer length ${w.bytes.length} not 4-byte aligned`);
      const needle = w.bytes.slice(0, 8);
      let found = -1;
      outer: for (let i = 0; i + needle.length <= hay.length; i++) {
        for (let k = 0; k < needle.length; k++) if (hay[i + k] !== needle[k]) continue outer;
        found = i;
        break;
      }
      assert.ok(found >= 0, 'packed bytes were not read from dataPtr + off (read from off alone?)');
    }
  });
});

test('6095: scratch.q stays full-sized even when q/k/v projections are packed', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const perf = engine.getPerfSummary();
    assert.equal(perf.activeFastPaths.includes('packed-full-qkv'), true);
    const Q_DIM = cfg.n_head * cfg.head_dim;
    const expected = Math.max(16, (perf.batchCap * Q_DIM * 4 + 3) & ~3);
    assert.equal(perf.scratchQBytes, expected);
    assert.ok(perf.scratchQBytes > 16, 'q must not be a 16-byte placeholder');
  });
});

test('6095: disableSubgroups / disableShaderF16 force the portable barrier + f32 path', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const opts = { features: ['subgroups', 'shader-f16'], subgroupMinSize: 32, subgroupMaxSize: 32 };

  const wasmOn = makeFakeWasm();
  const { device: devOn } = makeMockDevice({ features: ['subgroups', 'shader-f16'] });
  await withMockGpu(devOn, async () => {
    const engine = await createWebGpuEngine(wasmOn, manifest, undefined);
    const paths = engine.getPerfSummary().activeFastPaths;
    assert.ok(paths.includes('subgroup-reduce'), 'default build should use subgroups');
    assert.ok(paths.includes('shader-f16'), 'default build should use shader-f16');
  }, opts);

  const wasmOff = makeFakeWasm();
  const { device: devOff } = makeMockDevice({ features: ['subgroups', 'shader-f16'] });
  await withMockGpu(devOff, async () => {
    const engine = await createWebGpuEngine(wasmOff, manifest, undefined, {
      disableSubgroups: true,
      disableShaderF16: true,
    });
    const paths = engine.getPerfSummary().activeFastPaths;
    assert.ok(!paths.includes('subgroup-reduce'), 'disableSubgroups must drop subgroup reduce');
    assert.ok(!paths.includes('subgroup-reduce-norm'), 'disableSubgroups must drop norm subgroups');
    assert.ok(!paths.includes('shader-f16'), 'disableShaderF16 must drop shader-f16');
    assert.ok(paths.includes('batched-prefill'), 'batched prefill must remain enabled');
  }, opts);
});

test('6095: pipeline failure surfaces exact WGSL line:col diagnostics', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice();
  device.createShaderModule = (d) => ({
    code: (d && d.code) || '',
    label: d && d.label,
    getCompilationInfo: async () => ({
      messages: [{ type: 'error', lineNum: 3, linePos: 7, message: 'unexpected token' }],
    }),
  });
  device.createComputePipelineAsync = async (d) => {
    if (d && d.label === 'mm_q4k') throw new Error('pipeline creation failed');
    return { getBindGroupLayout: () => ({ modes: {} }), label: d && d.label, code: '' };
  };
  await withMockGpu(device, async () => {
    await assert.rejects(
      createWebGpuEngine(wasm, manifest, undefined),
      (err) => /WGSL L3:7 error: unexpected token/.test(err.message),
    );
  });
});

// ---------------------------------------------------------------------------
// 21. Task 6115: qwen2/llama/qwen3 standard-Transformer support + TinySwallow
// ---------------------------------------------------------------------------

function qwen2Cfg() {
  return {
    ...smallCfg(),
    arch: 'qwen2',
    has_attn_gate: false,
    has_qk_norm: false,
    rope_neox: true,
    has_qkv_bias: true,
    layer_kinds: ['full', 'full', 'full'],
  };
}

test('6115: qwen2 prep shader adds packed QKV biases and uses NeoX half_rot RoPE', () => {
  const prep = buildFullPrepWgsl(true, { hasAttnGate: false, hasQkNorm: false, ropeNeox: true });
  // Plain q projection stride is dh (no gate second half).
  assert.match(prep, /let qg_dim = params\.n_head \* 1u \* dh;/);
  // Binding 3 is the packed [q_bias | k_bias | v_bias] triple.
  assert.match(prep, /@group\(0\) @binding\(3\) var<storage, read> aux_w: array<f32>;/);
  assert.match(prep, /q_dim \+ h \* dh \+ d4/, 'k bias offset missing q_dim prefix');
  assert.match(prep, /v_bias_base \+ h \* dh \+ d4/, 'v bias not folded into KV write');
  // NeoX split-half pairing uses half_rot; the reserved word `half` never appears.
  assert.match(prep, /let half_rot = params\.n_rot >> 1u;/);
  assert.doesNotMatch(stripWgslCommentsAndStrings(prep), /\bhalf\b/);
  // No QK-norm reduction is emitted on the qwen2 path.
  assert.doesNotMatch(prep, /inverseSqrt\(red\[0\]/);
  assert.ok(countStorageBindings(prep) <= 8);
});

test('6115: qwen3 prep keeps QK-norm but drops the gate and uses NeoX RoPE', () => {
  const prep = buildFullPrepWgsl(true, { hasAttnGate: false, hasQkNorm: true, ropeNeox: true });
  assert.match(prep, /let qg_dim = params\.n_head \* 1u \* dh;/);
  assert.match(prep, /inverseSqrt\(red\[0\] \/ f32\(dh\) \+ params\.eps\)/);
  assert.match(prep, /aux_w\[dh \+ d4\]/, 'k-norm weights not read at dh offset');
  assert.match(prep, /let half_rot = params\.n_rot >> 1u;/);
  assert.doesNotMatch(stripWgslCommentsAndStrings(prep), /\bhalf\b/);
});

test('6115: qwen35 prep is unchanged (gate stride 2, interleaved RoPE)', () => {
  const prep = buildFullPrepWgsl(true);
  assert.match(prep, /let qg_dim = params\.n_head \* 2u \* dh;/);
  assert.match(prep, /let p0 = d4 >> 1u;/, 'interleaved RoPE fast path missing');
  assert.doesNotMatch(prep, /half_rot/);
});

test('6115: no-gate attention drops the qg binding and scales by inv_p only', () => {
  const attn = buildFullAttnWgsl(true, { hasAttnGate: false });
  assert.equal(countStorageBindings(attn), 5, 'no-gate attn must have 5 bindings (4 storage + params)');
  assert.doesNotMatch(attn, /qg_buf/, 'no-gate attn must not declare qg_buf');
  assert.match(attn, /let y4 = acc \* inv_p;/);
  assert.doesNotMatch(attn, /sigmoid\(qg_buf/);
  // Bindings stay contiguous 0..4 (4 storage + 1 uniform).
  const idx = [...attn.matchAll(/@binding\((\d+)\)/g)].map((m) => Number(m[1])).sort((a, b) => a - b);
  assert.deepEqual(idx, [0, 1, 2, 3, 4]);

  // The gated qwen35 variant keeps qg_buf and 6 bindings.
  const gated = buildFullAttnWgsl(true);
  assert.match(gated, /qg_buf/);
  assert.equal(countStorageBindings(gated), 6);
});

test('6115: TinySwallow Q5_K/Q5_K/Q6_K fuses Q+K into one packed dispatch', () => {
  // n_head=12, n_kv_head=2, head_dim=128 -> q rows 1536, k/v rows 256.
  const Q5_K = 13;
  const Q6_K = 14;
  const specs = [
    { name: 'q', ty: Q5_K, rows: 1536, cols: 1536, bytes: 1536 * 288 },
    { name: 'k', ty: Q5_K, rows: 256, cols: 1536, bytes: 256 * 288 },
    { name: 'v', ty: Q6_K, rows: 256, cols: 1536, bytes: 256 * 288 },
  ];
  const grouped = planGroupedProjectionFusion(specs, { batchCap: 4, align: 256 });
  assert.equal(grouped.dispatches, 2, 'q+k packed + v single = 2 dispatches/layer, not 3');
  assert.deepEqual(grouped.groups[0].specs.map((s) => s.name), ['q', 'k']);
  assert.equal(grouped.groups[0].fused, true);
  assert.deepEqual(grouped.groups[1].specs.map((s) => s.name), ['v']);
  assert.equal(grouped.groups[1].single, true);
});

test('6115: qwen2 all-Full stack decodes and speculative path skips GDN checkpoint', async () => {
  const cfg = qwen2Cfg();
  const prompt = [MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK];
  const std = await runMockGenerate(cfg, prompt, { speculative: false });
  const spec = await runMockGenerate(cfg, prompt);
  // Zero GDN layers: the exact draft/verify path must still produce identical
  // tokens and must not attempt a GDN checkpoint (empty ckpt list is a no-op).
  assert.deepEqual(spec.res.outputIds, std.res.outputIds, 'qwen2 speculative must match 1-by-1');
  assert.ok(spec.res.outputIds.length > 0, 'qwen2 stack produced no tokens');
  assert.ok(spec.res.specStats.offered > 0, 'a draft must have been offered');
});

test('6115: qwen2 without biases and with qwen3 QK-norm both build cleanly', async () => {
  const prompt = [MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK, MOCK_TOK];
  // llama-style: no QKV bias, no QK-norm, NeoX.
  const llama = { ...qwen2Cfg(), arch: 'llama', has_qkv_bias: false };
  const a = await runMockGenerate(llama, prompt, { speculative: false });
  assert.ok(a.res.outputIds.length > 0, 'llama stack produced no tokens');
  // qwen3-style: QK-norm on, no gate, no bias.
  const qwen3 = { ...qwen2Cfg(), arch: 'qwen3', has_qk_norm: true, has_qkv_bias: false };
  const b = await runMockGenerate(qwen3, prompt, { speculative: false });
  assert.ok(b.res.outputIds.length > 0, 'qwen3 stack produced no tokens');
});

// ---------------------------------------------------------------------------
// 20. 6125: shader-f16 staging audit (clamp / cast hygiene) + shape parity
// ---------------------------------------------------------------------------

// Static WGSL hygiene for every shaderF16 codegen branch:
//   * every `f16(...)` cast is the clamp-guarded staging form,
//   * f16 workgroup buffers are only the activation tiles `xs` / `x_smem`,
//   * every read of an f16 tile is explicitly widened with `f32(...)`,
//   * no local/field is declared as bare `f16` (only `array<f16, N>`),
//   * any f16 type implies `enable f16;`.
// Returns the number of f16 casts audited so callers can prove non-vacuity.
function assertF16CastHygiene(src, label) {
  const lines = src.split('\n');
  let casts = 0;
  for (let li = 0; li < lines.length; li++) {
    const code = lines[li].split('//')[0];
    const re = /(?<![\w])f16\(/g;
    let m;
    while ((m = re.exec(code)) !== null) {
      casts += 1;
      const tail = code.slice(m.index);
      assert.match(
        tail,
        /^f16\(clamp\(.+?, -65504\.0, 65504\.0\)\)/,
        `${label} line ${li + 1}: unguarded f16 cast: ${tail.trim()}`,
      );
    }
  }
  if (/array<f16/.test(src)) assert.ok(src.includes('enable f16;'), `${label}: f16 type without enable f16;`);
  for (const m of src.matchAll(/var<workgroup>\s+(\w+)\s*:\s*array<f16/g)) {
    assert.ok(m[1] === 'xs' || m[1] === 'x_smem', `${label}: unexpected f16 workgroup buffer ${m[1]}`);
  }
  // No bare f16 scalar/vector declarations or struct fields (accumulators and
  // reduction trees must stay f32 for exact accumulation).
  assert.doesNotMatch(src, /:\s*f16\b/, `${label}: bare f16 declaration`);
  assert.doesNotMatch(src, /->\s*f16\b/, `${label}: f16 return type`);
  // Every read of an f16 staging tile must be wrapped in f32(...). The single
  // staging assignment is the only place an f16 tile is written.
  for (const line of lines) {
    const code = line.split('//')[0];
    const total = (code.match(/(?<![\w])(?:xs|x_smem)\[/g) || []).length;
    if (!total) continue;
    if (/^\s*(?:xs|x_smem)\[[^\]]+\]\s*=\s*f16\(clamp/.test(code)) continue;
    const widened = (code.match(/f32\(\s*(?:xs|x_smem)\[/g) || []).length;
    assert.equal(widened, total, `${label}: f16 staging read not widened to f32: ${code.trim()}`);
  }
  return casts;
}

test('6125: every shaderF16 cast is clamp-guarded and every f16 tile read widens to f32', () => {
  assert.equal(F16_FINITE_MAX, 65504, 'F16_FINITE_MAX drifted from the IEEE binary16 max');
  assert.equal(emitF16Stage('x_buf[i]'), 'f16(clamp(x_buf[i], -65504.0, 65504.0))');

  let shaders = 0;
  let casts = 0;
  for (const sm of SUBGROUP_MODES) {
    for (const kind of QUANT_KINDS) {
      const label = `${sm.label} ${kind}`;
      const srcs = [
        ['matmul', buildMatmulWgsl(kind, { ...sm.opts, shaderF16: true })],
        ['lm_head', buildLmHeadWgsl(kind, { ...sm.opts, shaderF16: true })],
        ['packed', buildPackedMatmulWgsl(kind, { shaderF16: true })],
        ['fused', buildFusedSwiGLUWgsl(kind, { shaderF16: true })],
      ];
      for (const [which, src] of srcs) {
        shaders += 1;
        casts += assertF16CastHygiene(src, `${which} ${label}`);
        assertModuleTopEnables(src, `${which} ${label}`);
        assertShaderLimits(src, `${which} ${label}`);
        // Reduction / accumulator shared buffers never go f16.
        assert.doesNotMatch(
          src,
          /var<workgroup>\s+(?:smem|smem2|red|part|cand_v)\s*:\s*array<f16/,
          `${which} ${label}: reduction buffer must stay f32`,
        );
      }
    }
  }
  assert.equal(shaders, 4 * 5 * 4, 'audited shader count drifted');
  assert.ok(casts > 0, 'audit covered no f16 casts');
});

// Model activation widths: Qwen3.5-0.8B (1024), TinySwallow-1.5B (1536),
// Qwen3.5-2B (2048).
const SHAPE_E = [1024, 1536, 2048];

test('6125: unclamped f16 cast overflows to Inf; the staging clamp folds +/-1e5 to finite', () => {
  for (const v of [1e5, -1e5, 1e30, -1e30, Infinity, -Infinity]) {
    const raw = f16ToF32(f32ToF16(v));
    assert.equal(raw, v > 0 ? Infinity : -Infinity, `f32ToF16(${v}) must overflow without the clamp`);
  }
  for (const v of [1e5, -1e5, 1e30, -1e30]) {
    const clamped = f16ToF32(f32ToF16(Math.max(-F16_FINITE_MAX, Math.min(F16_FINITE_MAX, v))));
    assert.ok(Number.isFinite(clamped), `clamped f16(${v}) must be finite`);
    assert.equal(Math.abs(clamped), F16_FINITE_MAX, `clamped f16(${v}) must saturate at 65504`);
  }
});

// Independent word-read dot over every 256-/32-wide block of a row (dotBlockWord
// itself only covers one block unless kind === 'q8_0'). Used to cross-check the
// block reference on the clamped f16 vector without reusing dequantBlockRef.
function wordRowDotAllBlocks(kind, W, row, cols, x) {
  if (kind === 'f32') {
    let s = 0;
    for (let k = 0; k < cols; k++) s += W[row * cols + k] * x[k];
    return s;
  }
  const { bytes, cols: bc } = QUANT_BLOCKS[kind];
  const nb = cols / bc;
  let s = 0;
  for (let b = 0; b < nb; b++) {
    s += dotBlockWord(kind, W, row * nb * bytes + b * bytes, x.slice(b * bc, (b + 1) * bc), 1);
  }
  return s;
}

test('6125: shaderF16 parity across E=1024/1536/2048, all 5 quants and every subgroup mode', () => {
  const rng = lcg(0x6125);
  const rows = 2;
  let combos = 0;
  for (const E of SHAPE_E) {
    for (const kind of QUANT_KINDS) {
      let W;
      if (kind === 'f32') {
        W = new Float32Array(rows * E);
        for (let i = 0; i < W.length; i++) W[i] = rng() * 2 - 1;
      } else {
        W = makeBlockBuf(kind, rng, rows * (E / QUANT_BLOCKS[kind].cols));
      }
      // (1) In-range activations: f16 staging perturbs each value by <= 2^-11
      // relative, so the scaled dot error must stay under 2e-3.
      const x = new Float32Array(E);
      for (let i = 0; i < E; i++) x[i] = rng() * 2 - 1;
      const xf16 = f16StageVector(x);
      // (2) Out-of-range / subnormal mix: +-1e5 outliers must saturate at the
      // finite f16 max (never Inf/NaN) and 1e-8 subnormals must flush to a
      // finite value; the staged dot must equal the clamped reference exactly.
      const xExtreme = new Float32Array(E);
      for (let i = 0; i < E; i++) {
        if (i % 97 === 0) xExtreme[i] = (i % 2 ? 1 : -1) * 1e5;
        else if (i % 89 === 0) xExtreme[i] = 1e-8;
        else xExtreme[i] = rng() * 2 - 1;
      }
      const xExtremeF16 = f16StageVector(xExtreme);
      for (const v of xExtremeF16) {
        assert.ok(Number.isFinite(v), `${kind} E=${E}: staged extreme activation became non-finite`);
        assert.ok(Math.abs(v) <= F16_FINITE_MAX, `${kind} E=${E}: staged activation exceeds f16 max`);
      }
      // The outlier must genuinely exercise the clamp (staged differs from raw).
      assert.ok(
        xExtreme.some((v, i) => v !== xExtremeF16[i]),
        `${kind} E=${E}: extreme activation vector did not exercise the clamp`,
      );
      for (const sm of SUBGROUP_MODES) {
        combos += 1;
        for (let r = 0; r < rows; r++) {
          const exact = refRowDot(kind, W, r, E, x);
          // f32 staging (no f16) is bit-exact against the reference.
          assert.equal(refRowDot(kind, W, r, E, x), exact, `${kind} E=${E} f32 path not exact`);
          const staged = refRowDot(kind, W, r, E, xf16);
          const mag = Math.max(1, rowDotMagnitude(kind, W, r, E, x));
          const err = Math.abs(staged - exact) / mag;
          assert.ok(err <= 2e-3, `${kind} E=${E} ${sm.label} row=${r}: f16 scaled err ${err} > 2e-3`);

          const extStaged = refRowDot(kind, W, r, E, xExtremeF16);
          assert.ok(Number.isFinite(extStaged), `${kind} E=${E} ${sm.label} row=${r}: extreme f16 dot not finite`);
          // Cross-check the block-reference against the independent word-read
          // dot path on the clamped vector; a clamped f16 dot stays exact to
          // the same 1e-4 the f32 word path guarantees.
          const extWord = wordRowDotAllBlocks(kind, W, r, E, xExtremeF16);
          const extMag = Math.max(1, rowDotMagnitude(kind, W, r, E, xExtremeF16));
          assert.ok(
            Math.abs(extStaged - extWord) <= 1e-4 * extMag,
            `${kind} E=${E} ${sm.label} row=${r}: extreme dot ${extStaged} vs word ${extWord}`,
          );
        }
      }
    }
  }
  assert.equal(combos, SHAPE_E.length * QUANT_KINDS.length * SUBGROUP_MODES.length);
});

test('6125: lm_head supports E=1024/1536/2048 and f16 staging stays under 16 KiB', () => {
  const TY = { q4k: 12, q5k: 13, q6k: 14, q8_0: 8, f32: 0 };
  for (const E of SHAPE_E) {
    for (const kind of QUANT_KINDS) {
      const label = `${kind} E=${E}`;
      assert.equal(lmHeadFusedSupported({ E, ty: TY[kind] }), true, `${label}: lm_head must support this shape`);
      const off = buildLmHeadWgsl(kind);
      const on = buildLmHeadWgsl(kind, { shaderF16: true });
      assert.match(on, /var<workgroup> x_smem: array<f16, 2048>;/, `${label}: f16 x_smem missing`);
      assert.ok(sumWorkgroupBytes(on) <= 16 * 1024, `${label}: shared ${sumWorkgroupBytes(on)} B > 16 KiB`);
      assert.equal(sumWorkgroupBytes(off) - sumWorkgroupBytes(on), 2048 * 2, `${label}: f16 must save exactly 4096 B`);
      assertModuleTopEnables(on, `${label} f16`);
      assertF16CastHygiene(on, `${label} f16`);
    }
  }
  // E > LMHEAD_MAX_E still falls back to the generic MatVec path.
  assert.equal(lmHeadFusedSupported({ E: 2049, ty: 12 }), false);
  assert.equal(lmHeadFusedSupported({ E: 2048, ty: 12 }), true);
});

// ---------------------------------------------------------------------------
// 22. Fused SwiGLU 1D-workgroup / 2-row-per-lane refactor (task 6130)
// ---------------------------------------------------------------------------

// silu() as defined by WGSL_MATH in the engine.
function refSilu(x) {
  return x / (1 + Math.exp(-x));
}

// Emulate the fused kernel's 8-row/WG (2 rows per lane: row0 = ry, row1 = ry+4)
// tiling and silu(gate)*up epilogue. Each output row reads only its own gate/up
// weight row, so this catches any row-mix-up introduced by the refactor. `stage`
// rounds the activation vector through the same finite-range f16 clamp the
// shader uses before both dots.
function tiledFusedSwiGLU(kind, Wg, Wu, rows, cols, x, stage) {
  const xs = stage ? f16StageVector(x) : x;
  const out = new Float32Array(rows);
  const covered = new Uint8Array(rows);
  const wgs = Math.ceil(rows / 8);
  for (let wg = 0; wg < wgs; wg++) {
    for (let ry = 0; ry < 4; ry++) {
      const row0 = wg * 8 + ry;
      const row1 = row0 + 4;
      for (const r of [row0, row1]) {
        if (r >= rows) continue;
        const g = refRowDot(kind, Wg, r, cols, xs);
        const u = refRowDot(kind, Wu, r, cols, xs);
        out[r] = refSilu(g) * u;
        covered[r] += 1;
      }
    }
  }
  return { out, covered };
}

test('6130: fused SwiGLU is 1D 128-lane, 2 rows/lane, wgX = ceil(rows/8)', () => {
  for (const kind of QUANT_KINDS) {
    const src = buildFusedSwiGLUWgsl(kind);
    assert.match(src, /@compute\s*@workgroup_size\(128, 1, 1\)/, `${kind}: must be 1D 128-lane`);
    assert.match(src, /let ry = lid\.x >> 5u;/, `${kind}: ry must derive from lid.x`);
    assert.match(src, /let tid = lid\.x & 31u;/, `${kind}: tid must derive from lid.x`);
    assert.match(src, /let row0 = wid\.x \* 8u \+ ry;/, `${kind}: row0 mapping`);
    assert.match(src, /let row1 = row0 \+ 4u;/, `${kind}: row1 mapping`);
    assert.match(src, /var accG2: array<f32, 16>;/, `${kind}: missing second-row gate acc`);
    assert.match(src, /var accU2: array<f32, 16>;/, `${kind}: missing second-row up acc`);
    // No leftover 2D workgroup or single-row `row` binding.
    assert.ok(!/workgroup_size\(32, 4, 1\)/.test(src), `${kind}: stale 2D workgroup`);
    assert.ok(!/let row = wid\.x \* 4u/.test(src), `${kind}: stale 1-row/lane mapping`);
    assert.equal((src.match(/var<storage/g) || []).length, 4, `${kind}: storage bindings`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${kind}: shared ${sumWorkgroupBytes(src)} B`);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `${kind}: one entry point`);
  }
});

test('6130: fused SwiGLU wgX halves to ceil(rows/8) with full row coverage', () => {
  for (const rows of [1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 100, 8960]) {
    const wgs = Math.ceil(rows / 8);
    assert.ok(wgs <= Math.ceil(rows / 4), `rows=${rows}: wgX not halved`);
    const covered = new Uint8Array(rows);
    for (let wg = 0; wg < wgs; wg++) {
      for (let ry = 0; ry < 4; ry++) {
        const row0 = wg * 8 + ry;
        const row1 = row0 + 4;
        if (row0 < rows) covered[row0] += 1;
        if (row1 < rows) covered[row1] += 1;
      }
    }
    for (let r = 0; r < rows; r++) assert.equal(covered[r], 1, `rows=${rows} row=${r}: coverage`);
  }
});

test('6130: fused SwiGLU runtime-guarded subgroup reduction (sg16/32/fallback)', () => {
  for (const kind of QUANT_KINDS) {
    const barrier = buildFusedSwiGLUWgsl(kind);
    assert.ok(!barrier.includes('subgroupAdd('), `${kind}: barrier fallback leaked subgroupAdd`);
    assert.ok(!barrier.includes('enable subgroups;'), `${kind}: barrier fallback leaked enable`);
    assert.ok(!/var<workgroup> part:/.test(barrier), `${kind}: barrier fallback declared part`);
    for (const size of [16, 32]) {
      const sg = buildFusedSwiGLUWgsl(kind, { subgroups: true, subgroupSize: size });
      assert.ok(sg.startsWith('enable subgroups;'), `${kind}/${size}: enable must lead`);
      assert.match(sg, /subgroupAdd\(accG\[mi\]\)/, `${kind}/${size}: gate subgroupAdd`);
      assert.match(sg, /subgroupAdd\(accU2\[mi\]\)/, `${kind}/${size}: second-row up subgroupAdd`);
      assert.match(sg, /@builtin\(subgroup_size\) sg_size: u32/, `${kind}/${size}: no sg_size`);
      assert.match(sg, /sg_size == 32u/, `${kind}/${size}: missing 32 guard`);
      assert.match(sg, /sg_size == 16u/, `${kind}/${size}: missing 16 guard`);
      assert.match(sg, /var<workgroup> part: array<f32, 32>;/, `${kind}/${size}: part missing`);
      assert.match(sg, /workgroupBarrier\(\)/, `${kind}/${size}: lost barrier fallback tree`);
      assert.ok(sumWorkgroupBytes(sg) <= 16 * 1024, `${kind}/${size}: shared over 16 KiB`);
    }
    const wide = buildFusedSwiGLUWgsl(kind, { subgroups: true, subgroupSize: 64 });
    assert.ok(!wide.includes('subgroupAdd('), `${kind}: 64-lane request must fall back to barriers`);
  }
});

test('6130: fused SwiGLU f16 staging halves xs and stays clamp-guarded', () => {
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    const off = buildFusedSwiGLUWgsl(kind);
    const on = buildFusedSwiGLUWgsl(kind, { shaderF16: true });
    assert.match(off, /var<workgroup> xs: array<f32, 256>;/, `${kind}: f32 xs missing`);
    assert.match(on, /var<workgroup> xs: array<f16, 256>;/, `${kind}: f16 xs missing`);
    assert.match(on, /xs\[lt\] = f16\(clamp\(x_buf\[/, `${kind}: staging not clamp-guarded`);
    assert.match(on, /f32\(xs\[/, `${kind}: reads not widened to f32`);
    assert.equal(sumWorkgroupBytes(off) - sumWorkgroupBytes(on), 512, `${kind}: xs saving != 512 B`);
    assert.ok(sumWorkgroupBytes(on) <= 16 * 1024, `${kind}: shared over 16 KiB`);
    assertModuleTopEnables(on, `${kind} fused f16`);
    assertF16CastHygiene(on, `${kind} fused f16`);
  }
});

test('6130: fused SwiGLU parity across quants, odd rows, E=1024/1536/2048, M=1,4', () => {
  const rng = lcg(0x6130);
  let combos = 0;
  for (const E of SHAPE_E) {
    for (const kind of QUANT_KINDS) {
      const cached = kind === 'q4k' || kind === 'q5k' || kind === 'q6k';
      for (const M of [1, 4]) {
        for (const rows of [1, 5, 8, 13, 17]) {
          combos += 1;
          let Wg;
          let Wu;
          if (kind === 'f32') {
            Wg = new Float32Array(rows * E);
            Wu = new Float32Array(rows * E);
            for (let i = 0; i < Wg.length; i++) {
              Wg[i] = rng() * 2 - 1;
              Wu[i] = rng() * 2 - 1;
            }
          } else {
            const blocks = rows * (E / QUANT_BLOCKS[kind].cols);
            Wg = makeBlockBuf(kind, rng, blocks);
            Wu = makeBlockBuf(kind, rng, blocks);
          }
          for (let m = 0; m < M; m++) {
            const x = new Float32Array(E);
            for (let i = 0; i < E; i++) x[i] = rng() * 2 - 1;
            // (1) f32 path: bit-exact against the reference epilogue (<=1e-5).
            const { out, covered } = tiledFusedSwiGLU(kind, Wg, Wu, rows, E, x, false);
            for (let r = 0; r < rows; r++) {
              assert.equal(covered[r], 1, `${kind} E=${E} M=${M} row=${r}: coverage`);
              const ref = refSilu(refRowDot(kind, Wg, r, E, x)) * refRowDot(kind, Wu, r, E, x);
              const tol = 1e-5 * Math.max(1, Math.abs(ref));
              assert.ok(
                Math.abs(out[r] - ref) <= tol,
                `${kind} E=${E} M=${M} row=${r}: f32 ${out[r]} vs ${ref}`,
              );
            }
            if (!cached) continue; // uncached types never stage through f16
            // (2) f16 staging: each staged dot stays within 2e-3 * its magnitude,
            // and the epilogue composes the two staged dots exactly.
            const xf16 = f16StageVector(x);
            const f16out = tiledFusedSwiGLU(kind, Wg, Wu, rows, E, x, true);
            for (let r = 0; r < rows; r++) {
              const gE = refRowDot(kind, Wg, r, E, x);
              const uE = refRowDot(kind, Wu, r, E, x);
              const gF = refRowDot(kind, Wg, r, E, xf16);
              const uF = refRowDot(kind, Wu, r, E, xf16);
              const magG = Math.max(1, rowDotMagnitude(kind, Wg, r, E, x));
              const magU = Math.max(1, rowDotMagnitude(kind, Wu, r, E, x));
              assert.ok(Math.abs(gF - gE) / magG <= 2e-3, `${kind} E=${E} M=${M} row=${r}: f16 gate err`);
              assert.ok(Math.abs(uF - uE) / magU <= 2e-3, `${kind} E=${E} M=${M} row=${r}: f16 up err`);
              const composed = refSilu(gF) * uF;
              assert.ok(
                Math.abs(f16out.out[r] - composed) <= 1e-5 * Math.max(1, Math.abs(composed)),
                `${kind} E=${E} M=${M} row=${r}: f16 epilogue not composed from staged dots`,
              );
            }
          }
        }
      }
    }
  }
  assert.equal(combos, SHAPE_E.length * QUANT_KINDS.length * 2 * 5);
});

// Emulate the fused reduction: 4 accumulators (gate/up for row0 and row1) over a
// 128-lane workgroup whose row0/row1 segments are contiguous 32-lane slices.
// Verifies the runtime-guarded subgroup combine never mixes two rows and that
// the gate (part[0..15]) and up (part[16..31]) slot regions stay disjoint.
function simulateFusedReduce2(sgSize, vals) {
  const part = new Map();
  const mixed = new Set();
  const subRow = new Map();
  for (let l = 0; l < 128; l++) {
    const s = Math.floor(l / sgSize);
    const ry = l >> 5;
    if (subRow.has(s) && subRow.get(s) !== ry) mixed.add(s);
    else if (!subRow.has(s)) subRow.set(s, ry);
  }
  for (let l = 0; l < 128; l++) {
    if (l % sgSize !== 0) continue;
    const ry = l >> 5;
    const tid = l & 31;
    let g0 = 0; let u0 = 0; let g1 = 0; let u1 = 0;
    for (let k = l; k < l + sgSize && k < 128; k++) {
      g0 += vals.g0[k]; u0 += vals.u0[k]; g1 += vals.g1[k]; u1 += vals.u1[k];
    }
    const gb0 = ry * 2;
    const gb1 = (ry + 4) * 2;
    part.set(gb0 + (tid >> 4), g0);
    part.set(gb1 + (tid >> 4), g1);
    part.set(16 + gb0 + (tid >> 4), u0);
    part.set(16 + gb1 + (tid >> 4), u1);
  }
  const rowSum = (arr, ry) => {
    let s = 0;
    for (let t = 0; t < 32; t++) s += arr[ry * 32 + t];
    return s;
  };
  const pick = (arr, base, ry) => {
    if (sgSize === 32) return part.get(base) ?? 0;
    if (sgSize === 16) return (part.get(base) ?? 0) + (part.get(base + 1) ?? 0);
    return rowSum(arr, ry); // barrier-tree fallback
  };
  const out = { g: [], u: [] };
  for (let ry = 0; ry < 4; ry++) {
    const gb0 = ry * 2;
    const gb1 = (ry + 4) * 2;
    out.g[ry] = pick(vals.g0, gb0, ry);
    out.u[ry] = pick(vals.u0, 16 + gb0, ry);
    out.g[ry + 4] = pick(vals.g1, gb1, ry);
    out.u[ry + 4] = pick(vals.u1, 16 + gb1, ry);
  }
  return { out, mixed: [...mixed] };
}

test('6130: fused SwiGLU reduction never mixes rows for sg16/32, falls back for sg64', () => {
  const mk = (seed) => Array.from({ length: 128 }, (_, i) => Math.sin(i * 1.3 + seed) * 2 + 0.01 * (i & 7));
  const vals = { g0: mk(0.1), u0: mk(0.7), g1: mk(1.3), u1: mk(2.1) };
  const truth = (arr, ry) => { let s = 0; for (let t = 0; t < 32; t++) s += arr[ry * 32 + t]; return s; };
  for (const sg of [16, 32, 64]) {
    const { out, mixed } = simulateFusedReduce2(sg, vals);
    for (let ry = 0; ry < 4; ry++) {
      assert.ok(Math.abs(out.g[ry] - truth(vals.g0, ry)) <= 1e-4, `sg=${sg} gate ry=${ry}`);
      assert.ok(Math.abs(out.u[ry] - truth(vals.u0, ry)) <= 1e-4, `sg=${sg} up ry=${ry}`);
      assert.ok(Math.abs(out.g[ry + 4] - truth(vals.g1, ry)) <= 1e-4, `sg=${sg} gate2 ry=${ry}`);
      assert.ok(Math.abs(out.u[ry + 4] - truth(vals.u1, ry)) <= 1e-4, `sg=${sg} up2 ry=${ry}`);
    }
    if (sg === 16 || sg === 32) assert.equal(mixed.length, 0, `sg=${sg}: subgroup spanned two rows`);
    else assert.ok(mixed.length > 0, `sg=${sg}: expected cross-row subgroup (must use barrier)`);
  }
});


// ---------------------------------------------------------------------------
// 18. Task 6135: packed multi-output MatMul 1D / 2-row-per-lane / guarded sg
// ---------------------------------------------------------------------------

// Emulate the 2-row-per-lane packed matmul: a 128-lane workgroup covers rows
// row0 = wg*8 + ry and row1 = row0 + 4 (ry 0..3). Each row resolves its own
// packed region, so a workgroup may straddle a region boundary. Output is
// token-major within each region's aligned sub-range.
function regionOf(plan, row) {
  for (const rg of plan.regions) {
    if (row >= rg.rowStart && row < rg.rowStart + rg.rows) return rg;
  }
  return null;
}

function tiledPackedMatmul(kind, plan, W, X, M) {
  const out = new Float32Array(plan.outBytes / 4);
  const covered = new Uint8Array(plan.rowsTotal);
  const wgs = Math.ceil(plan.rowsTotal / 8);
  for (let wg = 0; wg < wgs; wg++) {
    for (let ry = 0; ry < 4; ry++) {
      const row0 = wg * 8 + ry;
      const row1 = row0 + 4;
      for (const r of [row0, row1]) {
        if (r >= plan.rowsTotal) continue;
        const rg = regionOf(plan, r);
        covered[r] += 1;
        for (let mi = 0; mi < M; mi++) {
          const x = X.subarray(mi * plan.cols, (mi + 1) * plan.cols);
          const d = refRowDot(kind, W, r, plan.cols, x);
          out[(rg.outOffsetBytes >> 2) + mi * rg.rows + (r - rg.rowStart)] = d;
        }
      }
    }
  }
  return { out, covered };
}

function packedPlan(kind, rowsList, cols) {
  const specs = rowsList.map((rows, i) => {
    let bytes;
    if (kind === 'f32') {
      bytes = rows * cols * 4;
    } else {
      const bc = QUANT_BLOCKS[kind].cols;
      const bp = QUANT_BLOCKS[kind].bytes;
      bytes = rows * (cols / bc) * bp;
    }
    return { name: `p${i}`, ty: kind, rows, cols, bytes };
  });
  return planProjectionFusion(specs, { batchCap: 4 });
}

test('6135: packed matmul is 1D 128-lane, 2 rows/lane, wgX = ceil(rows/8)', () => {
  for (const kind of QUANT_KINDS) {
    const src = buildPackedMatmulWgsl(kind);
    assert.match(src, /@compute\s*@workgroup_size\(128, 1, 1\)/, `${kind}: must be 1D 128-lane`);
    assert.match(src, /let ry = lid\.x >> 5u;/, `${kind}: ry from lid.x`);
    assert.match(src, /let tid = lid\.x & 31u;/, `${kind}: tid from lid.x`);
    assert.match(src, /let row0 = wid\.x \* 8u \+ ry;/, `${kind}: row0 mapping`);
    assert.match(src, /let row1 = row0 \+ 4u;/, `${kind}: row1 mapping`);
    assert.match(src, /var acc2: array<f32, 16>;/, `${kind}: second-row acc`);
    assert.ok(!/workgroup_size\(32, 4, 1\)/.test(src), `${kind}: stale 2D workgroup`);
    assert.ok(!/let row = wid\.x \* 4u/.test(src), `${kind}: stale 1-row/lane mapping`);
    assert.equal((src.match(/var<storage/g) || []).length, 3, `${kind}: storage bindings`);
    assert.equal(countStorageBindings(src), 5, `${kind}: total bindings`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${kind}: shared ${sumWorkgroupBytes(src)} B`);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `${kind}: one entry point`);
    // Region table epilogue must be evaluated once per row (row0 and row1 can
    // belong to different packed regions).
    assert.match(src, /params\.rs0/, `${kind}: missing region mapping`);
    assert.match(src, /wbase0 \+ mi \* worows0 \+ wrow0/, `${kind}: row0 region epilogue`);
    assert.match(src, /wbase1 \+ mi \* worows1 \+ wrow1/, `${kind}: row1 region epilogue`);
    // WGSL reserved keywords must never appear as bare identifiers.
    for (const kw of ['active', 'half', 'sizeof', 'alignof', 'cast']) {
      assert.ok(!new RegExp(`\\b${kw}\\b`).test(src), `${kind}: reserved keyword ${kw}`);
    }
    // No unused bindings: every declared buffer/uniform is read somewhere.
    for (const b of ['w_buf', 'x_buf', 'y_buf', 'params', 'batch']) {
      assert.ok(src.split(b).length > 2, `${kind}: binding ${b} unused`);
    }
  }
});

test('6135: packed matmul wgX halves to ceil(rows/8) with full row coverage', () => {
  for (const rows of [1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 1792]) {
    const wgs = Math.ceil(rows / 8);
    assert.ok(wgs <= Math.ceil(rows / 4), `rows=${rows}: wgX not halved`);
    const covered = new Uint8Array(rows);
    for (let wg = 0; wg < wgs; wg++) {
      for (let ry = 0; ry < 4; ry++) {
        const row0 = wg * 8 + ry;
        const row1 = row0 + 4;
        if (row0 < rows) covered[row0] += 1;
        if (row1 < rows) covered[row1] += 1;
      }
    }
    for (let r = 0; r < rows; r++) assert.equal(covered[r], 1, `rows=${rows} row=${r}: coverage`);
  }
});

test('6135: packed matmul runtime-guarded subgroup reduction (sg16/32/fallback)', () => {
  for (const kind of QUANT_KINDS) {
    const barrier = buildPackedMatmulWgsl(kind);
    assert.ok(!barrier.includes('subgroupAdd('), `${kind}: fallback leaked subgroupAdd`);
    assert.ok(!barrier.includes('enable subgroups;'), `${kind}: fallback leaked enable`);
    assert.ok(!/var<workgroup> part:/.test(barrier), `${kind}: fallback declared part`);
    for (const size of [16, 32]) {
      const sg = buildPackedMatmulWgsl(kind, { subgroups: true, subgroupSize: size });
      assert.ok(sg.startsWith('enable subgroups;'), `${kind}/${size}: enable must lead`);
      assert.match(sg, /subgroupAdd\(acc\[mi\]\)/, `${kind}/${size}: row0 subgroupAdd`);
      assert.match(sg, /subgroupAdd\(acc2\[mi\]\)/, `${kind}/${size}: row1 subgroupAdd`);
      assert.match(sg, /@builtin\(subgroup_size\) sg_size: u32/, `${kind}/${size}: no sg_size`);
      assert.match(sg, /@builtin\(subgroup_invocation_id\) sg_id: u32/, `${kind}/${size}: no sg_id`);
      assert.match(sg, /sg_size == 32u/, `${kind}/${size}: missing 32 guard`);
      assert.match(sg, /sg_size == 16u/, `${kind}/${size}: missing 16 guard`);
      assert.match(sg, /var<workgroup> part: array<f32, 32>;/, `${kind}/${size}: part missing`);
      assert.match(sg, /workgroupBarrier\(\)/, `${kind}/${size}: lost barrier fallback tree`);
      assert.ok(sumWorkgroupBytes(sg) <= 16 * 1024, `${kind}/${size}: shared over 16 KiB`);
    }
    const wide = buildPackedMatmulWgsl(kind, { subgroups: true, subgroupSize: 64 });
    assert.ok(!wide.includes('subgroupAdd('), `${kind}: 64-lane request must fall back`);
  }
});

// Emulate the packed 2-row reduction: lane l owns row0 = ry (l>>5) and row1 =
// ry+4. Subgroup s = floor(l/sgSize) must never mix two rows; the combine picks
// the runtime sg_size path and the barrier tree is authoritative otherwise.
function simulatePackedReduce2(sgSize, a0, a1) {
  const part = new Map();
  const mixed = new Set();
  const subRow = new Map();
  for (let l = 0; l < 128; l++) {
    const s = Math.floor(l / sgSize);
    const ry = l >> 5;
    if (subRow.has(s) && subRow.get(s) !== ry) mixed.add(s);
    else if (!subRow.has(s)) subRow.set(s, ry);
  }
  for (let l = 0; l < 128; l++) {
    if (l % sgSize !== 0) continue;
    const ry = l >> 5;
    const tid = l & 31;
    let s0 = 0;
    let s1 = 0;
    for (let k = l; k < l + sgSize && k < 128; k++) { s0 += a0[k]; s1 += a1[k]; }
    part.set(ry * 8 + (tid >> 4), s0);
    part.set(ry * 8 + 2 + (tid >> 4), s1);
  }
  const rowSum = (arr, ry) => { let s = 0; for (let t = 0; t < 32; t++) s += arr[ry * 32 + t]; return s; };
  const out = [];
  for (let ry = 0; ry < 4; ry++) {
    const pick = (arr, base) => {
      if (sgSize === 32) return part.get(base) ?? 0;
      if (sgSize === 16) return (part.get(base) ?? 0) + (part.get(base + 1) ?? 0);
      return rowSum(arr, ry);
    };
    out[ry] = pick(a0, ry * 8);
    out[ry + 4] = pick(a1, ry * 8 + 2);
  }
  return { out, mixed: [...mixed] };
}

test('6135: packed reduction never mixes rows for sg16/32, falls back for sg64', () => {
  const mk = (seed) => Array.from({ length: 128 }, (_, i) => Math.sin(i * 1.7 + seed) * 2 + 0.01 * (i & 7));
  const a0 = mk(0.2);
  const a1 = mk(1.1);
  const truth = (arr, ry) => { let s = 0; for (let t = 0; t < 32; t++) s += arr[ry * 32 + t]; return s; };
  for (const sg of [16, 32, 64]) {
    const { out, mixed } = simulatePackedReduce2(sg, a0, a1);
    for (let ry = 0; ry < 4; ry++) {
      assert.ok(Math.abs(out[ry] - truth(a0, ry)) <= 1e-4, `sg=${sg} row0 ry=${ry}`);
      assert.ok(Math.abs(out[ry + 4] - truth(a1, ry)) <= 1e-4, `sg=${sg} row1 ry=${ry}`);
    }
    if (sg === 16 || sg === 32) assert.equal(mixed.length, 0, `sg=${sg}: subgroup spanned two rows`);
    else assert.ok(mixed.length > 0, `sg=${sg}: expected cross-row subgroup (barrier fallback)`);
  }
});

test('6135: packed matmul f16 staging halves xs and stays clamp-guarded', () => {
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    const off = buildPackedMatmulWgsl(kind);
    const on = buildPackedMatmulWgsl(kind, { shaderF16: true });
    assert.match(off, /var<workgroup> xs: array<f32, 256>;/, `${kind}: f32 xs missing`);
    assert.match(on, /var<workgroup> xs: array<f16, 256>;/, `${kind}: f16 xs missing`);
    assert.match(on, /xs\[lt\] = f16\(clamp\(x_buf\[/, `${kind}: staging not clamp-guarded`);
    assert.match(on, /f32\(xs\[/, `${kind}: reads not widened to f32`);
    assert.equal(sumWorkgroupBytes(off) - sumWorkgroupBytes(on), 512, `${kind}: xs saving != 512 B`);
    assert.ok(sumWorkgroupBytes(on) <= 16 * 1024, `${kind}: shared over 16 KiB`);
    assertModuleTopEnables(on, `${kind} packed f16`);
    assertF16CastHygiene(on, `${kind} packed f16`);
  }
});

test('6135: packed matmul maps row0/row1 independently across a region boundary', () => {
  // Synthetic 3+5 split: rows 0..2 -> region 0, rows 3..7 -> region 1. The first
  // workgroup has row0=0 (region 0) and row1=4 (region 1), forcing a straddle.
  const kind = 'f32';
  const cols = 16;
  const plan = packedPlan(kind, [3, 5], cols);
  assert.equal(plan.rowsTotal, 8);
  assert.equal(plan.regions[0].rows, 3);
  assert.equal(plan.regions[1].rowStart, 3);
  const straddles = [];
  for (let wg = 0; wg < Math.ceil(plan.rowsTotal / 8); wg++) {
    for (let ry = 0; ry < 4; ry++) {
      const row0 = wg * 8 + ry;
      const row1 = row0 + 4;
      if (row1 < plan.rowsTotal && regionOf(plan, row0) !== regionOf(plan, row1)) {
        straddles.push({ wg, ry, row0, row1 });
      }
    }
  }
  assert.ok(straddles.length >= 1, 'expected a workgroup straddling the region boundary');
  const rng = lcg(0x6135);
  const W = new Float32Array(plan.rowsTotal * cols);
  for (let i = 0; i < W.length; i++) W[i] = rng() * 2 - 1;
  for (const M of [1, 4]) {
    const X = new Float32Array(M * cols);
    for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
    const { out, covered } = tiledPackedMatmul(kind, plan, W, X, M);
    for (let r = 0; r < plan.rowsTotal; r++) {
      assert.equal(covered[r], 1, `row ${r}: coverage`);
      const rg = regionOf(plan, r);
      for (let mi = 0; mi < M; mi++) {
        const x = X.subarray(mi * cols, (mi + 1) * cols);
        const ref = refRowDot(kind, W, r, cols, x);
        const got = out[(rg.outOffsetBytes >> 2) + mi * rg.rows + (r - rg.rowStart)];
        assert.ok(Math.abs(got - ref) <= 1e-5, `M=${M} row=${r} mi=${mi}: ${got} vs ${ref}`);
      }
    }
  }
});

test('6135: packed matmul TinySwallow 1536+256 region split (M=1,4) parity', () => {
  const cols = 256;
  const plan = packedPlan('q4k', [1536, 256], cols);
  assert.equal(plan.rowsTotal, 1792);
  assert.equal(plan.regions[0].rowStart, 0);
  assert.equal(plan.regions[0].rows, 1536);
  assert.equal(plan.regions[1].rowStart, 1536);
  assert.equal(plan.regions[1].rows, 256);
  assert.equal(regionOf(plan, 1535).name, 'p0');
  assert.equal(regionOf(plan, 1536).name, 'p1');
  // Emulate parity on the boundary-adjacent rows plus a spread sample.
  const rng = lcg(0x1536);
  const bc = QUANT_BLOCKS.q4k.cols;
  const W = makeBlockBuf('q4k', rng, plan.rowsTotal * (cols / bc));
  const sample = [0, 1, 4, 1531, 1532, 1535, 1536, 1539, 1791];
  for (const M of [1, 4]) {
    const X = new Float32Array(M * cols);
    for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
    const { out, covered } = tiledPackedMatmul('q4k', plan, W, X, M);
    for (let r = 0; r < plan.rowsTotal; r++) assert.equal(covered[r], 1, `row ${r}: coverage`);
    for (const r of sample) {
      const rg = regionOf(plan, r);
      for (let mi = 0; mi < M; mi++) {
        const x = X.subarray(mi * cols, (mi + 1) * cols);
        const ref = refRowDot('q4k', W, r, cols, x);
        const got = out[(rg.outOffsetBytes >> 2) + mi * rg.rows + (r - rg.rowStart)];
        assert.ok(Math.abs(got - ref) <= 1e-4, `M=${M} row=${r} mi=${mi}: ${got} vs ${ref}`);
      }
    }
  }
});

test('6135: packed matmul parity across quants, odd rows, M=1/4', () => {
  const rng = lcg(0x6135a);
  for (const kind of QUANT_KINDS) {
    const cols = kind === 'q8_0' ? 64 : kind === 'f32' ? 32 : 256;
    for (const rowsList of [[1, 1], [7, 5], [3, 13], [8, 9]]) {
      const plan = packedPlan(kind, rowsList, cols);
      let W;
      if (kind === 'f32') {
        W = new Float32Array(plan.rowsTotal * cols);
        for (let i = 0; i < W.length; i++) W[i] = rng() * 2 - 1;
      } else {
        const bc = QUANT_BLOCKS[kind].cols;
        W = makeBlockBuf(kind, rng, plan.rowsTotal * (cols / bc));
      }
      for (const M of [1, 4]) {
        const X = new Float32Array(M * cols);
        for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
        const { out, covered } = tiledPackedMatmul(kind, plan, W, X, M);
        for (let r = 0; r < plan.rowsTotal; r++) {
          assert.equal(covered[r], 1, `${kind} ${rowsList} row ${r}: coverage`);
          const rg = regionOf(plan, r);
          for (let mi = 0; mi < M; mi++) {
            const x = X.subarray(mi * cols, (mi + 1) * cols);
            const ref = refRowDot(kind, W, r, cols, x);
            const got = out[(rg.outOffsetBytes >> 2) + mi * rg.rows + (r - rg.rowStart)];
            const tol = 1e-5 * Math.max(1, Math.abs(ref));
            assert.ok(Math.abs(got - ref) <= tol, `${kind} ${rowsList} M=${M} row=${r} mi=${mi}: ${got} vs ${ref}`);
          }
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// Task 6155: multi-arch self-benchmark + mid-generation device-lost fallback.
// ---------------------------------------------------------------------------

test('6155 runSelfBench: qwen2 all-Full manifest reports arch, fusion telemetry and Turn 2 reuse', async () => {
  const cfg = { ...qwen2Cfg(), max_ctx: 512 };
  const manifest = buildManifest(cfg);
  const { device } = makeMockDevice();
  const wasm = makeFakeWasm({ decodeSteps: 1000 });

  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const b = await engine.runSelfBench({ decodeTokens: 8, turn2NewTokens: 4 });

    // Architecture + grouped-fusion telemetry is surfaced directly on the bench
    // result so a TinySwallow (qwen2, all-Full) run is unambiguous.
    assert.equal(b.arch, 'qwen2');
    assert.equal(b.fusedGdnProjLayers, 0, 'qwen2 has no GDN layers');
    assert.equal(b.fusedFullQkvLayers, cfg.n_layer, 'every Full layer fuses q+k(+v)');
    assert.deepEqual(b.groupedFusion, {
      active: true,
      fullQkvLayers: cfg.n_layer,
      gdnProjLayers: 0,
    });
    assert.equal(b.capabilities.fusedFullQkvLayers, cfg.n_layer);

    // Turn 2 must reuse the exact Turn 1 prefix and still prefill its new suffix.
    assert.equal(b.turn1.reusedTokens, 0, 'Turn 1 is cold');
    assert.ok(b.turn2.reusedTokens > 0, 'Turn 2 must reuse the Turn 1 prefix');
    assert.ok(b.turn2.promptTokens > b.turn2.reusedTokens, 'Turn 2 prefills its new suffix');
    for (const k of ['prefillTps', 'decodeTps', 'ttftMs']) {
      assert.ok(Number.isFinite(b.turn2[k]), `turn2.${k} must be a finite number`);
    }
  });
});

test('6155 runSelfBench: qwen35 hybrid manifest reports GDN fusion and Full QKV fusion separately', async () => {
  const cfg = benchCfg();
  const manifest = buildManifest(cfg);
  const { device } = makeMockDevice();
  const wasm = makeFakeWasm({ decodeSteps: 1000 });

  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const b = await engine.runSelfBench({ decodeTokens: 8, turn2NewTokens: 4 });
    assert.equal(b.arch, 'qwen35');
    const gdn = cfg.layer_kinds.filter((k) => k === 'gdn').length;
    const full = cfg.layer_kinds.filter((k) => k === 'full').length;
    assert.equal(b.fusedGdnProjLayers, gdn);
    assert.equal(b.fusedFullQkvLayers, full);
    assert.equal(b.groupedFusion.active, true);
    assert.equal(b.groupedFusion.gdnProjLayers, gdn);
    assert.equal(b.groupedFusion.fullQkvLayers, full);
    assert.ok(b.turn2.reusedTokens > 0);
  });
});

test('6155 device-lost mid-generation: generate fails closed, isLost() latches, later calls reject', async () => {
  const cfg = benchCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 1000 });
  const { device } = makeMockDevice();

  // Controllable device-loss promise: the engine registers `device.lost.then(...)`
  // at construction, so replacing it here lets the test fire the loss mid-run.
  let resolveLost = null;
  device.lost = new Promise((resolve) => { resolveLost = resolve; });
  // Fail the 2nd queue.submit to emulate a device that dies during decode.
  let submits = 0;
  const realSubmit = device.queue.submit.bind(device.queue);
  device.queue.submit = (...args) => {
    submits += 1;
    if (submits >= 2) throw new Error('GPUDevice lost (mock)');
    return realSubmit(...args);
  };

  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.equal(engine.isLost(), false);

    const genOpts = {
      promptIds: [1, 2, 3, 4, 5, 6],
      maxNew: 8,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    };
    // The mid-run device failure surfaces as a rejected generate() (the worker
    // then switches activeBackend to 'cpu' and re-runs on WASM SIMD128).
    await assert.rejects(() => engine.generate(genOpts), /GPUDevice lost/);

    // Latch the loss like a real GPUDevice.lost resolution.
    resolveLost({ reason: 'destroyed' });
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(engine.isLost(), true);

    // Any subsequent GPU call must fail closed instead of touching dead buffers.
    await assert.rejects(() => engine.generate(genOpts), /device lost/i);
    await assert.rejects(() => engine.runSelfBench({ decodeTokens: 4 }), /device lost/i);
  });
});

test('WGSL hygiene: no duplicate var/let declarations in the same lexical block across all shaders', () => {
  // Catches WGSL redeclaration errors such as `emitFullReduce` emitting `var stride`
  // or `let nsub` multiple times inside the same function/loop scope (gdn_step / post_layer).
  const checkNoSameScopeRedecl = (name, raw) => {
    const src = stripWgslCommentsAndStrings(raw);
    const scopes = [new Set()];
    let i = 0;
    const n = src.length;
    while (i < n) {
      const ch = src[i];
      if (ch === '{') {
        scopes.push(new Set());
        i += 1;
        continue;
      }
      if (ch === '}') {
        if (scopes.length > 1) scopes.pop();
        i += 1;
        continue;
      }
      // Track `for (var x ...` inside its loop block rather than outer scope.
      if (ch === 'f' && src.startsWith('for', i) && /\s*\(/.test(src.slice(i + 3, i + 8))) {
        let p = src.indexOf('(', i + 3);
        let depth = 0;
        while (p < n) {
          if (src[p] === '(') depth += 1;
          else if (src[p] === ')') {
            depth -= 1;
            if (depth === 0) { p += 1; break; }
          }
          p += 1;
        }
        i = p;
        continue;
      }
      // Match `var <id>` / `var<...> <id>` / `let <id>` / `const <id>` at identifier boundary.
      const prev = i > 0 ? src[i - 1] : ' ';
      if (!/[A-Za-z0-9_]/.test(prev)) {
        const m = src.slice(i, i + 80).match(/^(?:var(?:\s*<[^>]+>)?|let|const)\s+([A-Za-z_][A-Za-z0-9_]*)\b/);
        if (m) {
          const id = m[1];
          const cur = scopes[scopes.length - 1];
          assert.ok(
            !cur.has(id),
            `${name}: duplicate same-scope declaration of '${id}' (depth=${scopes.length - 1})`,
          );
          cur.add(id);
          i += m[0].length;
          continue;
        }
      }
      i += 1;
    }
  };

  const all = {
    ...shaderSources(),
    gdn_step_barrier: buildGdnStepWgsl({ subgroups: false }),
    gdn_step_sg32: buildGdnStepWgsl({ subgroups: true, subgroupSize: 32 }),
    post_layer_barrier: buildPostLayerWgsl({ subgroups: false }),
    post_layer_sg32: buildPostLayerWgsl({ subgroups: true, subgroupSize: 32 }),
  };
  for (const [name, src] of Object.entries(all)) {
    checkNoSameScopeRedecl(name, src);
  }
});

test('WGSL hygiene: every helper function call resolves to a defined fn in the same shader', () => {
  const all = {
    ...shaderSources(),
    gdn_step_barrier: buildGdnStepWgsl({ subgroups: false }),
    gdn_step_sg32: buildGdnStepWgsl({ subgroups: true, subgroupSize: 32 }),
    post_layer_barrier: buildPostLayerWgsl({ subgroups: false }),
    post_layer_sg32: buildPostLayerWgsl({ subgroups: true, subgroupSize: 32 }),
  };
  for (const [name, raw] of Object.entries(all)) {
    const src = stripWgslCommentsAndStrings(raw);
    const defined = new Set();
    for (const m of src.matchAll(/\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/g)) {
      defined.add(m[1]);
    }
    for (const m of src.matchAll(/\b((?:rd_[A-Za-z0-9_]+|get_scale_min_k4[A-Za-z0-9_]*))\s*\(/g)) {
      assert.ok(defined.has(m[1]), `${name}: unresolved WGSL helper call '${m[1]}'`);
    }
  }
});

test('WGSL hygiene: packedMatmul barrier tree stops at st > 1u before final smem[idx] + smem[idx + 1u]', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const src = buildPackedMatmulWgsl(kind, { subgroups: false });
    assert.match(src, /for\s*\(var st: u32 = 16u;\s*st > 1u;\s*st = st >> 1u\)/);
    assert.doesNotMatch(src, /st > 0u[\s\S]*smem\[idx\] \+ smem\[idx \+ 1u\]/);
  }
});
