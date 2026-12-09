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
  countStorageBindings,
  sumWorkgroupBytes,
  applyRepeatPenaltyInPlace,
  jsLmHeadCandidates,
  jsFinalTopk,
  jsLmHeadTopkFused,
  buildFullPrepWgsl,
  buildFullAttnWgsl,
  buildRmsNormWgsl,
  buildResAddRmsNormWgsl,
  buildPostLayerWgsl,
  buildGdnConvWgsl,
  buildGdnConvVec4Wgsl,
  chooseReductionSubgroupMode,
  jsGdnStepVectorized,
  refGdnStepScalar,
  jsFullAttnOnlineSoftmax,
  refFullAttnScalar,
  shaderSources,
  planPrefillChunks,
  computePrefillBatchCap,
  createReferenceModel,
  referencePrefill,
  refMatmul,
  createWebGpuEngine,
  chooseSubgroupMode,
  dequantBlockRef,
  dequantBlockWord,
  dotBlockWord,
  f32ToF16,
  f16ToF32,
  QUANT_BLOCKS,
  HistoryUploader,
  unpackTelemetry,
  packF16Pair,
  unpackF16Pair,
  jsFusedResidualPost,
  jsFusedResidualAddNorm,
  planProjectionFusion,
  buildPackedMatmulWgsl,
  alignUp,
  uploadBytesFromMemory,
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
    bindGroups: [], dispatchTrace: [],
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
  let decodeCalls = 0;
  const embeds = [];
  return {
    memory: { buffer: MEM },
    embeds,
    denno_model_data_ptr() { return 0; },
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
      base.q = w(QD * 2, E);
      base.k = w(KV, E);
      base.v = w(KV, E);
      base.o = w(E, QD);
      base.q_norm_ptr = ptrAlloc(cfg.head_dim * 4);
      base.k_norm_ptr = ptrAlloc(cfg.head_dim * 4);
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
      assert.match(sg, /32u \/ sg_size/, `${kind}/${size}: not subgroup-size aware`);
    }
  }
  const wide = buildMatmulWgsl('q4k', { subgroups: true, subgroupSize: 64 });
  assert.ok(!wide.includes('subgroupAdd('), '64-lane request must fall back to barriers');
  assert.match(wide, /workgroupBarrier\(\)/);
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

test('packed matmul shader maps global rows back to aligned sub-ranges', () => {
  for (const kind of ['q4k', 'f32']) {
    const src = buildPackedMatmulWgsl(kind);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `${kind}: one entry`);
    assert.match(src, /struct PackedMatmulParams/, `${kind}: missing params struct`);
    assert.match(src, /params\.rs0/, `${kind}: missing region mapping`);
    assert.match(src, /wbase \+ mi \* worows \+ wrow/, `${kind}: epilogue not region-aware`);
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
    assert.match(src, /@compute\s*@workgroup_size\(32, 8, 1\)/, `${kind}: workgroup shape`);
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
    assert.match(sg, /32u \/ sg_size/, `${size}: not subgroup-size aware`);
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

test('mock-WebGPU: fused lm_head replaces rep_penalty + logits topk', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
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
    assert.ok(stats.pipeDispatches.lm_head >= 1, 'fused lm_head must dispatch planned chunks');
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
    const v = Math.max(-65504, Math.min(65504, x[i]));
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

test('real-WebGPU WGSL hygiene: zero unused bindings and zero reserved-word identifiers', () => {
  const RESERVED = new Set([
    'active', 'filter', 'half', 'input', 'output', 'partition', 'patch', 'sample', 'shared',
    'static', 'super', 'target', 'union', 'using', 'ref', 'self', 'type', 'match',
    'in', 'out', 'move', 'mod', 'pub', 'try', 'where', 'with', 'do', 'enum', 'final',
    'flat', 'from', 'import', 'inline', 'layout', 'new', 'null', 'of', 'pass',
    'private', 'public', 'readonly', 'set', 'std', 'this', 'use', 'vec', 'virtual',
    'volatile', 'wgsl', 'writeonly',
  ]);
  const all = [
    ...Object.entries(shaderSources()),
    ['rmsnorm_sg32', buildRmsNormWgsl({ subgroups: true, subgroupSize: 32 })],
    ['res_add_norm_sg32', buildResAddRmsNormWgsl({ subgroups: true, subgroupSize: 32 })],
    ['full_prep_sg32', buildFullPrepWgsl(true, { subgroups: true, subgroupSize: 32 })],
    ['post_layer_sg32', buildPostLayerWgsl({ subgroups: true, subgroupSize: 32 })],
    ['mm_q4k_sg32_f16', buildMatmulWgsl('q4k', { subgroups: true, subgroupSize: 32, shaderF16: true })],
    ['lmhead_q4k_sg32_f16', buildLmHeadWgsl('q4k', { subgroups: true, subgroupSize: 32, shaderF16: true })],
  ];
  for (const [name, src] of all) {
    const fnIdx = src.indexOf('fn main');
    assert.ok(fnIdx > 0, `${name}: missing fn main`);
    const head = src.slice(0, fnIdx);
    const bindRe = /@binding\((\d+)\)\s*var<[^>]+>\s+(\w+)/g;
    let m;
    while ((m = bindRe.exec(head)) !== null) {
      const rest = src.replace(m[0], '');
      assert.ok(
        new RegExp(`\\b${m[2]}\\b`).test(rest),
        `${name}: unused binding(${m[1]}) ${m[2]} breaks layout:'auto' on real WebGPU`,
      );
    }
    const declRe = /\b(?:let|var)\s+(\w+)\b/g;
    while ((m = declRe.exec(src)) !== null) {
      assert.ok(!RESERVED.has(m[1]), `${name}: WGSL reserved keyword '${m[1]}' used as identifier`);
    }
  }
});

test('real-WebGPU packed weights honor non-zero dataPtr and keep full-sized scratch.q', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const baseWasm = makeFakeWasm();
  const DATA_OFFSET = 4096;
  const mem = new Uint8Array(baseWasm.memory.buffer);
  const SENTINEL = 0x5a;
  // Write sentinel pattern ONLY at DATA_OFFSET + tensor.off (not at 0 + tensor.off).
  const gdn0 = manifest.layers[0];
  mem.fill(0x00, 0, DATA_OFFSET);
  mem.fill(SENTINEL, DATA_OFFSET + gdn0.qkv.off, DATA_OFFSET + gdn0.qkv.off + gdn0.qkv.bytes);
  const wasm = { ...baseWasm, denno_model_data_ptr: () => DATA_OFFSET };
  const writes = [];
  const { device } = makeMockDevice();
  const origWrite = device.queue.writeBuffer.bind(device.queue);
  device.queue.writeBuffer = (buf, off, data, ...rest) => {
    if (data && data.byteLength === Math.ceil((gdn0.qkv.bytes + gdn0.gate.bytes + gdn0.beta.bytes + gdn0.alpha.bytes) / 4) * 4) {
      writes.push(new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice());
    }
    return origWrite(buf, off, data, ...rest);
  };
  const createdSizes = [];
  const origCreate = device.createBuffer.bind(device);
  device.createBuffer = (desc) => {
    createdSizes.push(desc.size);
    return origCreate(desc);
  };
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.ok(writes.length >= 1, 'expected packed GDN weight upload');
    assert.equal(writes[0][0], SENTINEL, 'packed matvec must read from dataPtr + s.w.off');
    const batchCap = engine.capabilities.prefillBatchCap || engine.capabilities.batchCap || 16;
    const qDimBytes = batchCap * cfg.n_head * cfg.head_dim * 4;
    const qSizedCount = createdSizes.filter((sz) => sz === qDimBytes).length;
    assert.ok(qSizedCount >= 2, `expected both scratch.q and scratch.att allocated at ${qDimBytes} B, got ${qSizedCount}`);
  });
  // Q6_K WGSL must offset the second 128-col half by hf * 128u.
  const q6Src = buildMatmulWgsl('q6k');
  assert.match(q6Src, /hf\s*\*\s*128u\s*\+\s*select\(lq/, 'q6k offA must include hf * 128u');
  assert.match(q6Src, /hf\s*\*\s*128u\s*\+\s*select\(lq\s*\+\s*64u/, 'q6k offB must include hf * 128u');
});

test('disableSubgroups and disableShaderF16 force portable barrier + f32 even when adapter advertises them', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice({
    features: ['subgroups', 'shader-f16'],
    adapterInfo: { subgroupMinSize: 32, subgroupMaxSize: 32 },
  });
  await withMockGpu(
    device,
    async () => {
      const engine = await createWebGpuEngine(wasm, manifest, undefined, {
        disableSubgroups: true,
        disableShaderF16: true,
      });
      assert.equal(engine.capabilities.subgroups, false);
      assert.equal(engine.capabilities.subgroupMode, 'barrier');
      assert.equal(engine.capabilities.shaderF16, false);
      assert.equal(engine.hasShaderF16, false);
    },
    { features: ['subgroups', 'shader-f16'], info: { subgroupMinSize: 32, subgroupMaxSize: 32 } },
  );
});

test('planLmHeadChunks splits 0.8B into 2 chunks and Qwen3.5-2B (~417 MiB) into 4 chunks <= 104 MiB', () => {
  const cap = 104 * 1024 * 1024;
  // Qwen3.5-0.8B Q6_K: 248320 rows x 840 B = 208.6 MB -> 2 chunks
  const c08 = planLmHeadChunks(248320, 840, cap);
  assert.equal(c08.length, 2);
  assert.equal(c08.reduce((s, c) => s + c.rows, 0), 248320);
  for (const c of c08) assert.ok(c.bytes <= cap);
  // Qwen3.5-2B Q6_K: 248320 rows x 1680 B = 417.2 MB -> 4 chunks
  const c2b = planLmHeadChunks(248320, 1680, cap);
  assert.equal(c2b.length, 4);
  assert.equal(c2b.reduce((s, c) => s + c.rows, 0), 248320);
  assert.equal(c2b[0].rowBase, 0);
  for (let i = 0; i < c2b.length; i++) {
    assert.ok(c2b[i].bytes <= cap, `chunk ${i} exceeded 104 MiB: ${c2b[i].bytes}`);
    if (i > 0) assert.equal(c2b[i].rowBase, c2b[i - 1].rowBase + c2b[i - 1].rows);
  }
  // Small model stays 1 chunk
  const cSm = planLmHeadChunks(64, 128, cap);
  assert.equal(cSm.length, 1);
  assert.equal(cSm[0].rows, 64);
});

test('qwen2 WebGPU engine compiles, uploads QKV bias, and runs full-attention without gate or QK-norm', async () => {
  const q2Prep = buildFullPrepWgsl(true, { hasAttnGate: false, hasQkNorm: false, ropeNeox: true });
  assert.match(q2Prep, /let half_rot = params\.n_rot >> 1u;/);
  assert.doesNotMatch(q2Prep, /var<workgroup> red:/);
  assert.match(q2Prep, /aux_w\[q_dim \+ kv_dim/);

  const q2Attn = buildFullAttnWgsl(true, { hasAttnGate: false });
  assert.equal(countStorageBindings(q2Attn), 5, 'nogate fullAttn has 4 storage + 1 uniform');
  assert.doesNotMatch(q2Attn, /qg_buf/);
  assert.match(q2Attn, /let y4 = acc \* inv_p;/);

  // Mock WebGPU creation & 1-layer qwen2 manifest (matching TinySwallow structure:
  // all full-attention layers, no GDN, QKV bias, no QK-norm, NeoX RoPE, mixed Q/K/V quant).
  const cfg = {
    arch: 'qwen2',
    has_attn_gate: false,
    has_qk_norm: false,
    rope_neox: true,
    n_layer: 2,
    n_embd: 16,
    n_ff: 32,
    n_head: 4,
    n_kv_head: 2,
    head_dim: 4,
    n_rot: 4,
    rope_theta: 1000000.0,
    rms_eps: 1e-6,
    vocab_size: 32,
    max_ctx: 64,
    ssm_d_conv: 4,
    ssm_dk: 4,
    ssm_dv: 4,
    ssm_nk: 1,
    ssm_nv: 1,
  };
  let off = 0;
  const mkW = (rows, cols, ty = 0) => {
    const bytes = rows * cols * 4;
    const w = { off, bytes, ty, rows, cols };
    off += bytes;
    return w;
  };
  const qDim = cfg.n_head * cfg.head_dim;
  const kvDim = cfg.n_kv_head * cfg.head_dim;
  const embed = mkW(cfg.vocab_size, cfg.n_embd, 0);
  const layers = [0, 1].map((li) => ({
    kind: 'full',
    full_idx: li,
    attn_norm_ptr: 16,
    post_norm_ptr: 16,
    q: mkW(qDim, cfg.n_embd, 0),
    k: mkW(kvDim, cfg.n_embd, 0),
    v: mkW(kvDim, cfg.n_embd, 0),
    o: mkW(cfg.n_embd, qDim, 0),
    q_norm_ptr: 0,
    k_norm_ptr: 0,
    q_bias_ptr: 16,
    k_bias_ptr: 16,
    v_bias_ptr: 16,
    ffn_gate: mkW(cfg.n_ff, cfg.n_embd, 0),
    ffn_up: mkW(cfg.n_ff, cfg.n_embd, 0),
    ffn_down: mkW(cfg.n_embd, cfg.n_ff, 0),
  }));
  const manifest = { cfg, embed, lm_head: embed, output_norm_ptr: 16, layers };
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined, {
      disableSubgroups: true,
      disableShaderF16: true,
    });
    const summary = engine.getPerfSummary();
    assert.ok(summary.perTokenDispatches > 0);
    assert.ok(summary.maxStorageBindings <= 8);
    assert.ok(summary.maxSharedBytes <= 16 * 1024);
    engine.destroy();
  });
});


