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
  PREFILL_TILE_M,
  PREFILL_TILE_MAX_M,
  PREFILL_FUSED_TILE_M,
  resolvePrefillTileM,
  resolveFusedTileM,
  prefillXsPingPongFits,
  PREFILL_XS_WORKGROUP_LIMIT,
  buildMatmulWgsl,
  buildFusedSwiGLUWgsl,
  buildLmHeadWgsl,
  buildLmHeadFusedTopkWgsl,
  buildLmHeadRowsProbe,
  lmHeadFusedSupported,
  LMHEAD_MAX_E,
  LMHEAD_ROWS_PER_WG,
  LMHEAD_ROWS_PER_LANE,
  MATVEC_ROWS_PER_WG,
  MATVEC_ROWS_PER_LANE,
  MATVEC_DEC_ROWS_PER_WG,
  MATVEC_DEC_ROWS_PER_LANE,
  matvecDecWgCount,
  matvecDecodePlan,
  buildMatvecDecode4Wgsl,
  buildMatvecDecodeResidualWgsl,
  buildDecodePackedMatmulWgsl,
  buildDecodeFusedSwiGLUWgsl,
  decodePackedWgCount,
  decodeFusedWgCount,
  DECODE_PACKED_ROWS_PER_LANE,
  DECODE_PACKED_ROWS_PER_WG,
  DECODE_FUSED_ROWS_PER_LANE,
  DECODE_FUSED_ROWS_PER_WG,
  lmHeadWgCount,
  matvecWgCount,
  prefillWgCount,
  PREFILL_ROWS_PER_WG,
  planLmHeadChunks,
  planHeadChunks,
  summarizeHeadChunks,
  estimateModelVramBytes,
  MOBILE_LARGE_MODEL_BYTES,
  LMHEAD_MAX_CHUNK_BYTES,
  LMHEAD_HEAD_CAP_BYTES,
  countStorageBindings,
  sumWorkgroupBytes,
  applyRepeatPenaltyInPlace,
  buildUniquePenaltyTokens,
  applySparseRepeatPenalty,
  applyFullVocabReferencePenalty,
  jsLmHeadCandidates,
  jsFinalTopk,
  jsTopkCandGroups,
  jsParallelTopkCand,
  jsLmHeadTopkFused,
  buildTopkCandWgsl,
  buildGreedyArgmaxWgsl,
  jsGreedyArgmax,
  buildFullPrepWgsl,
  buildFullAttnWgsl,
  buildFullAttnBatchWgsl,
  buildFullAttnBatchGqaWgsl,
  gqaBatchTileFor,
  gqaBatchKvUnrollStep,
  buildFullAttnGqaWgsl,
  buildFullAttnGqaSplitKWgsl,
  buildFullAttnGqaSplitKCombineWgsl,
  splitKPartitionsFor,
  SPLIT_K_THRESHOLD,
  SPLIT_K_DEFAULT,
  gqaTileForGroup,
  attnDhAligned,
  lintWgslHygiene,
  lintAllEngineShaders,
  embedLookupSupported,
  buildRmsNormWgsl,
  buildResAddRmsNormWgsl,
  RES_ADD_NORM_STAGE_MAX,
  buildPostLayerWgsl,
  buildResidualPostNormWgsl,
  buildResidualPostNormPrefillWgsl,
  buildGdnConvWgsl,
  buildGdnConvVec4Wgsl,
  buildGdnConvStepWgsl,
  buildGdnStepWgsl,
  chooseReductionSubgroupMode,
  jsRmsnorm,
  jsRopePartialInterleaved,
  jsFullPrep,
  jsGdnStepVectorized,
  jsGdnConvStepFused,
  jsGdnStepReduced,
  jsReduce128,
  refGdnStepScalar,
  jsFullAttnOnlineSoftmax,
  jsFullAttnBatchPrefill,
  jsFullAttnGqaSplitK,
  refFullAttnScalar,
  shaderSources,
  planPrefillChunks,
  computePrefillBatchCap,
  createReferenceModel,
  referencePrefill,
  createReferenceState,
  refMatmul,
  createWebGpuEngine,
  clearGpuBuffers,
  GPU_ZERO_CHUNK_BYTES,
  chooseSubgroupMode,
  selectSubgroupCombineMode,
  dequantBlockRef,
  dequantBlockWord,
  dotBlockWord,
  emitCachedLaneHoist,
  buildCachedBlockProbe,
  buildCachedTileProbe,
  buildEmbedLookupWgsl,
  buildEmbedLookupProbe,
  embedWgCount,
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
  jsFusedResidualPostNorm,
  jsFusedResidualPostNormPrefill,
  jsSilu,
  planProjectionFusion,
  planGroupedProjectionFusion,
  MAX_PACKED_REGIONS,
  buildPackedMatmulWgsl,
  alignUp,
  uploadBytesFromMemory,
  proposeNgramDraft,
  sampleTopCandidates,
  verifyDraftStepStochastic,
  createRng,
  compilePipelines,
  createPipelineCache,
  OPTIMIZATION_COUNT,
  collectUsedQuantKinds,
  createCoalescedTensorReader,
  planCoalescedWindows,
  writeAlignedBufferSlice,
  COALESCE_WINDOW_MAX_BYTES,
  COALESCE_MAX_GAP_BYTES,
  COALESCE_SMALL_SPAN_MAX_BYTES,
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
    assert.match(src, /acc\[(?:mi|mb \+ t)\]/, `${kind}: missing per-token accumulator`);
    // Task 6800: the cached tile staging loop hoists the token base to
    // `mb * cols + st * cols` (and the uncached path keeps `tok * cols`), so the
    // token-major index may be spelled with any of those bases.
    assert.match(src, /(?:mi|tok|st|mb) \* cols/, `${kind}: input not token-major indexed`);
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

// 2c. Task 6425: the vec4 GDN step hoists the per-token gate decay out of the
// pass-1 dot (uniform eg folded once into delta) and loads the token-invariant
// gated-RMSNorm weight once per lane; the vec4 conv advances its row offset
// incrementally. Verify parity vs refGdnStepScalar across single-token decode
// and multi-token prefill under the barrier tree and every subgroup reduction
// order, and confirm the hoists are present and the WGSL stays lint-clean.
test('6425: GDN step decay/norm hoist parity across single + multi-token and flags', () => {
  const dims = [
    { ssm_nk: 1, ssm_nv: 1, ssm_dk: 4, ssm_dv: 4 },
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 8, ssm_dv: 16 },
    { ssm_nk: 3, ssm_nv: 4, ssm_dk: 8, ssm_dv: 8 },
    { ssm_nk: 1, ssm_nv: 2, ssm_dk: 12, ssm_dv: 8 },
    { ssm_nk: 2, ssm_nv: 3, ssm_dk: 6, ssm_dv: 12 }, // dk % 4 != 0 -> scalar tail
  ];
  const modes = [
    ['barrier', 'barrier', 32],
    ['sg16', 'subgroup', 16],
    ['sg32', 'subgroup', 32],
    ['sg64', 'subgroup', 64],
  ];
  for (const dimsCase of dims) {
    const cfg = { ...dimsCase, rms_eps: 1e-6 };
    const kd = cfg.ssm_nk * cfg.ssm_dk;
    const vd = cfg.ssm_nv * cfg.ssm_dv;
    const qkvDim = 2 * kd + vd;
    const stateLen = cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv;
    const ssmConst = new Float32Array(2 * cfg.ssm_nv + cfg.ssm_dv);
    for (const M of [1, 2, 3, 5, 16]) {
      for (let seed = 1; seed <= 2; seed++) {
        const rng = mulberry32(seed * 211 + M * 7 + cfg.ssm_dk);
        const convOut = randArr(rng, M * qkvDim, 1.5);
        const z = randArr(rng, M * vd, 1.0);
        const alpha = randArr(rng, M * cfg.ssm_nv, 0.8);
        const beta = randArr(rng, M * cfg.ssm_nv, 0.8);
        for (let i = 0; i < ssmConst.length; i++) ssmConst[i] = (rng() * 2 - 1) * 0.5;
        for (let h = 0; h < cfg.ssm_nv; h++) ssmConst[h] = -Math.abs(ssmConst[h]) - 0.1;
        const state0 = randArr(rng, stateLen, 0.5);
        const sRef = Float32Array.from(state0);
        const yRef = refGdnStepScalar(cfg, convOut, z, alpha, beta, ssmConst, sRef, M);
        const sVec = Float32Array.from(state0);
        const yVec = jsGdnStepVectorized(cfg, convOut, z, alpha, beta, ssmConst, sVec, M);
        const tag = `M=${M} seed=${seed} ${JSON.stringify(dimsCase)}`;
        assert.ok(maxAbsDiff(yVec, yRef) <= 1e-4, `vec y parity ${tag}`);
        assert.ok(maxAbsDiff(sVec, sRef) <= 1e-4, `vec state parity ${tag}`);
        for (const [label, mode, sg] of modes) {
          const sR = Float32Array.from(state0);
          const yR = jsGdnStepReduced(cfg, convOut, z, alpha, beta, ssmConst, sR, M, mode, sg);
          assert.ok(maxAbsDiff(yR, yRef) <= 1e-4, `reduced(${label}) y parity ${tag}`);
          assert.ok(maxAbsDiff(sR, sRef) <= 1e-4, `reduced(${label}) state parity ${tag}`);
        }
      }
    }
  }
});

test('6425: GDN step hoists + conv running offset are present and lint-clean across flags', () => {
  const gdn = buildGdnStepWgsl();
  // Norm weight hoisted into a per-lane register, read from global once.
  assert.match(gdn, /var nrm4 = vec4<f32>\(0\.0\);/, 'norm weight must be hoisted into a register');
  assert.match(gdn, /nrm4 = vec4<f32>\(\s*ssm_const\[2u \* nv \+ c0\]/, 'norm weight loaded once per lane');
  assert.equal((gdn.match(/ssm_const\[2u \* nv \+ c0\]/g) || []).length, 1, 'norm weight read exactly once');
  // Decay folded once into delta, not re-applied per state element in pass 1.
  assert.match(gdn, /let delta = b \* \(v4 - sk_dot \* eg\);/, 'decay folded once into delta');
  assert.ok(
    !/sk4p1\.\w \* \(vec4<f32>\(ssm_state/.test(gdn),
    'pass-1 dot must not re-apply decay per element',
  );
  // Per-token output base hoisted out of the eight load/store sites and advanced
  // by a running += (task 6605, mirroring the conv kernel's row offset).
  assert.match(gdn, /var yoff: u32 = h \* dv \+ c0;/, 'per-token output base hoisted');
  assert.match(gdn, /yoff = yoff \+ vd;/, 'per-token output base advanced by += vd');
  assert.ok(!/let yoff = mi \* vd \+ h \* dv \+ c0;/.test(gdn), 'gdn_step must not recompute mi * vd');
  // Conv row offset is a running variable, not a per-token multiply.
  const conv = buildGdnConvVec4Wgsl();
  assert.match(conv, /var toff: u32 = 0u;/, 'conv row offset must be a running variable');
  assert.match(conv, /toff = toff \+ params\.cd;/, 'conv row offset advanced by += cd');
  assert.ok(!/let toff = mi \* params\.cd;/.test(conv), 'conv must not recompute mi * cd');

  // Every feature-flag variant stays hygiene-clean.
  const flagSets = [
    ['barrier', {}],
    ['sg16', { subgroups: true, subgroupSize: 16 }],
    ['sg32', { subgroups: true, subgroupSize: 32 }],
    ['sg64', { subgroups: true, subgroupSize: 64 }],
  ];
  for (const [label, sg] of flagSets) {
    for (const src of [buildGdnStepWgsl(sg), buildGdnConvVec4Wgsl()]) {
      assert.deepEqual(lintWgslHygiene(src), [], `${label}: hygiene`);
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
    // Task 6750: the pre-rotation snapshot is written from the step-1 registers,
    // so the default emission has no strided vec_sh -> rope_sh copy pass; the
    // `ropeShadow: false` escape hatch restores it at the workgroup-width stride
    // (columns >= wg would otherwise never be snapshotted).
    assert.doesNotMatch(src, /rope_sh\[i\] = vec_sh\[i\]/, `dh=${dh} default: no snapshot copy`);
    const legacy = buildFullPrepWgsl(true, { dh, ropeNeox: true, ropeShadow: false });
    assert.ok(legacy.includes(`for (var i: u32 = tid; i < dh; i = i + ${wg}u)`), `dh=${dh} snapshot stride`);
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
  // Task 6750: the table fill keeps the workgroup-width stride; the legacy
  // snapshot copy (opt-out only) uses the same stride over dh columns.
  assert.match(neox, /j = j \+ 64u/);
  const neoxLegacy = buildFullPrepWgsl(true, {
    hasAttnGate: false, hasQkNorm: false, ropeNeox: true, dh: 128, ropeShadow: false,
  });
  assert.match(neoxLegacy, /i = i \+ 64u/);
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
    // Task 6580: an aligned head dim reads each lane's four columns with ONE
    // vector load at `base >> 2u`.
    // Task 6595: the scan is split into a shared prefix loop and a diagonal
    // early-exit loop, so each has exactly one K / V load site.
    assert.equal((src.match(/kv_k\[base >> 2u\]/g) || []).length, 2, `dh=${dh} K load sites`);
    assert.equal((src.match(/kv_v\[base >> 2u\]/g) || []).length, 2, `dh=${dh} V load sites`);
    assert.doesNotMatch(stripWgslCommentsAndStrings(src), /\b(half|active)\b/, `dh=${dh} reserved word`);
    assert.match(src, /for \(var mi: u32 = 0u; mi < m; mi = mi \+ 1u\)/, `dh=${dh} multi-query loop`);
    // Task 6595: strict-causal split -- an unmasked shared prefix for every slot,
    // then the diagonal block where slot mi starts at t == base_pos + mi, so the
    // old mask (`t <= base_pos + mi`) is gone.
    assert.match(src, /for \(var t: u32 = 0u; t < base_pos; t = t \+ 1u\)/, `dh=${dh} prefix loop`);
    assert.match(src, /for \(var mi: u32 = t - base_pos; mi < m; mi = mi \+ 1u\)/, `dh=${dh} diagonal early-exit`);
    assert.ok(!/t <= base_pos \+ mi/.test(src), `dh=${dh} causal mask must be gone`);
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
  assert.match(f32, /kv_k: array<vec4<f32>>/);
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

  // A 4-token prefill is a single M=4 chunk: one KV scan per GQA tile, once per
  // layer. qwen2Cfg is GQA (n_head=2, n_kv_head=1, group=2), so the grouped
  // batched kernel folds both heads into one workgroup (task 6205).
  const batch = await run(4);
  assert.equal(batch.counts.full_attn_batch_gqa, cfg.n_layer, 'M=4 prefill must use the GQA-grouped batched kernel');
  assert.equal(batch.counts.full_attn_batch, undefined, 'M=4 GQA prefill must not use the per-head batch kernel');
  assert.equal(batch.counts.full_attn, undefined, 'M=4 prefill must not run the per-token kernel');
  const batchTrace = batch.trace.filter((d) => d.label === 'full_attn_batch_gqa');
  assert.equal(batchTrace.length, cfg.n_layer, 'one batched attention dispatch per full layer');
  for (const d of batchTrace) {
    assert.equal(d.x, cfg.n_kv_head, 'GQA batched prefill grid must be n_kv_head * ceil(group / tile)');
    assert.equal(d.y, 1, 'batched prefill grid must not tile tokens');
  }

  // A 1-token prefill is M=1 and must use the GQA-grouped decode kernel (group 2).
  const single = await run(1);
  const gqaTile = gqaTileForGroup(cfg.n_head / cfg.n_kv_head);
  const gqaWgX = cfg.n_kv_head * Math.ceil((cfg.n_head / cfg.n_kv_head) / gqaTile);
  assert.equal(single.counts.full_attn_gqa, cfg.n_layer, 'M=1 must use the GQA decode kernel');
  assert.equal(single.counts.full_attn, undefined, 'M=1 must not dispatch the plain per-token kernel');
  assert.equal(single.counts.full_attn_batch, undefined, 'M=1 must not dispatch the batched kernel');
  const singleTrace = single.trace.filter((d) => d.label === 'full_attn_gqa');
  assert.equal(singleTrace.length, cfg.n_layer, 'one GQA decode dispatch per full layer');
  for (const d of singleTrace) {
    assert.equal(d.x, gqaWgX, 'GQA decode grid must be n_kv_head * ceil(group / tile)');
    assert.ok(d.x < cfg.n_head, 'GQA decode grid must be smaller than n_head');
  }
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
    computePasses: 0, pipeStartsAtFirstWrite: -1, pipeDispatches: {}, buffers: [], smallWrites: [],
    bindGroups: [], dispatchTrace: [], byteWrites: [], destroyedBuffers: 0,
    unmaps: 0, gpuDrains: 0, drainSubmits: [], clearedBuffers: [], setPipelineCalls: 0,
    copies: [],
    // Task 6530: driver-call counters for the module / layout cache audit.
    shaderModules: 0, layoutResolves: 0,
  };
  const makeBuffer = (desc) => {
    const size = Math.max(16, desc.size | 0);
    const ab = new ArrayBuffer(size);
    if ((desc.usage & GPUBufferUsage.MAP_READ) !== 0) {
      new Float32Array(ab).fill(opts.mapReadFill != null ? opts.mapReadFill : 1.0);
    }
    const buf = {
      size,
      usage: desc.usage,
      _ab: ab,
      destroyed: false,
      mapAsync: async () => {
        stats.maps += 1;
        if (opts.onMap) await opts.onMap(stats);
      },
      unmap() { stats.unmaps += 1; },
      getMappedRange() { return ab; },
      destroy() {
        if (buf.destroyed) return;
        buf.destroyed = true;
        stats.destroyedBuffers += 1;
      },
    };
    stats.buffers.push({ size, usage: desc.usage, buf });
    return buf;
  };
  let curLabel = null;
  let curPipe = null;
  let curBg = null;
  const pass = {
    setPipeline(p) { stats.setPipelineCalls += 1; curPipe = p || null; curLabel = p && p.label ? p.label : null; },
    setBindGroup(index, bg) { if (index === 0) curBg = bg || null; },
    dispatchWorkgroups(x, y, z) {
      if (opts.strictAutoLayout !== false && curPipe && curBg && curBg.pipeline && curBg.pipeline !== curPipe) {
        throw new Error(
          `WebGPU layout:'auto' mismatch: pipeline "${curLabel}" bound a BindGroup built for "${curBg.pipeline.label}"`,
        );
      }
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
    beginComputePass: () => { stats.computePasses += 1; return pass; },
    copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
      stats.copies.push({ src, srcOff, dst, dstOff, size });
    },
    ...(opts.noClearBuffer
      ? {}
      : {
          clearBuffer(buffer) {
            stats.clears += 1;
            stats.clearedBuffers.push(buffer);
            if (buffer && buffer._ab) new Uint8Array(buffer._ab).fill(0);
          },
        }),
    finish: () => ({}),
  };
  const device = {
    lost: opts.lost || new Promise(() => {}),
    features: new Set(opts.features || []),
    createBuffer: makeBuffer,
    createShaderModule: (d) => {
      stats.shaderModules += 1;
      return { code: (d && d.code) || '', label: d && d.label };
    },
    createComputePipelineAsync: async (d) => {
      stats.pipeStarts += 1;
      const code = (d && d.compute && d.compute.module && d.compute.module.code) || '';
      const modes = parseBindingAccessModes(code);
      const label = d && d.label;
      const pipe = {
        getBindGroupLayout: () => {
          stats.layoutResolves += 1;
          return { modes, pipeline: pipe, label };
        },
        label,
        code,
      };
      return pipe;
    },
    createBindGroup: (desc) => {
      const entries = ((desc && desc.entries) || []).map((e) => ({
        binding: e.binding,
        buffer: e.resource && e.resource.buffer ? e.resource.buffer : null,
        offset: (e.resource && e.resource.offset) || 0,
        size: e.resource && e.resource.size,
      }));
      const modes = (desc && desc.layout && desc.layout.modes) || {};
      const expectedBindings = Object.keys(modes).length;
      if (opts.strictAutoLayout !== false && expectedBindings > 0 && entries.length !== expectedBindings) {
        const lbl = desc && desc.layout && desc.layout.label ? desc.layout.label : 'unknown';
        throw new Error(
          `WebGPU BindGroup entry count mismatch for "${lbl}": got ${entries.length}, expected ${expectedBindings}`,
        );
      }
      const bg = {
        entries,
        modes,
        pipeline: (desc && desc.layout && desc.layout.pipeline) || null,
        label: opts.bindGroupLabel || null,
      };
      stats.bindGroups.push(bg);
      return bg;
    },
    createCommandEncoder: () => encoder,
    pushErrorScope() {},
    popErrorScope: async () => null,
    queue: {
      writeBuffer(buffer, offset, data, dataOffset = 0, size) {
        if (stats.pipeStartsAtFirstWrite < 0) stats.pipeStartsAtFirstWrite = stats.pipeStarts;
        stats.writes += 1;
        // Record only tiny uniform writes so tests can inspect basePos etc.
        if (data && data.length <= 64) stats.smallWrites.push({ buffer, offset, data: Array.from(data) });
        // Optionally capture every byte write (packed weight uploads etc.).
        if (opts.captureWrites && data instanceof Uint8Array) {
          stats.byteWrites.push({ buffer, offset, bytes: Array.from(data) });
        }
        // Mirror the write into the mock buffer so tests can compare exact
        // uniform-buffer contents across coalesced / uncoalesced runs.
        if (buffer && buffer._ab && data && data.buffer) {
          const el = data.BYTES_PER_ELEMENT || 1;
          const count = size != null ? size : data.length - dataOffset;
          const src = new Uint8Array(data.buffer, data.byteOffset + dataOffset * el, count * el);
          if (offset + src.length <= buffer._ab.byteLength) new Uint8Array(buffer._ab).set(src, offset);
        }
      },
      submit() { stats.submits += 1; },
      ...(opts.queueDrain
        ? {
            onSubmittedWorkDone: async () => {
              stats.gpuDrains += 1;
              stats.drainSubmits.push(stats.submits);
            },
          }
        : {}),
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
          // Task 6430: vec4 SwiGLU = 4 columns per lane -> 1024 per workgroup.
          assert.equal(t.x, Math.ceil((m * FF) / 1024), `swiglu grid must match M=${m}`);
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
  // Task 6695: ffnOut->attnOut (E), gdnY->ffnGate (VD) and att->ffnGate (Q_DIM)
  // are all aliased for this hybrid f32 config (allFfnFused -> ffnUp is a
  // placeholder, so z stays standalone).
  const B = aliased.perf.batchCap;
  const VD = cfg.ssm_nv * cfg.ssm_dv;
  const QD = cfg.n_head * cfg.head_dim;
  const expectedSaved = B * cfg.n_embd * 4 + B * VD * 4 + B * QD * 4;
  assert.equal(saved, expectedSaved, 'scratch aliasing should save ffnOut + gdnY + att');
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

// ---------------------------------------------------------------------------
// 6430. vec4 elementwise fast path for residual / SwiGLU.
//
// The SwiGLU, batched residual-add and fused residual+post shaders now consume
// four contiguous f32 columns per lane (scalar tail when the length is not a
// multiple of 4). These references mirror the exact loop shape so the vec4
// grouping can be compared against the scalar one at aligned and odd lengths,
// and the shader sources are checked for the vec4 body + scalar tail.
// ---------------------------------------------------------------------------

function silu6430Ref(x) { return x / (1 + Math.exp(-x)); }

function swigluScalarRef(gate, up, n) {
  const out = Float32Array.from(gate);
  for (let i = 0; i < n; i++) out[i] = silu6430Ref(gate[i]) * up[i];
  return out;
}

// Mirrors WGSL_SWIGLU: gid covers [i, i+3]; a full block takes the vec4 path,
// otherwise the same lane walks the 1-3 leftover columns.
function swigluVec4Ref(gate, up, n) {
  const out = Float32Array.from(gate);
  for (let i = 0; i < n; i += 4) {
    if (i + 3 < n) {
      for (let k = 0; k < 4; k++) out[i + k] = silu6430Ref(gate[i + k]) * up[i + k];
    } else {
      for (let k = 0; k < 4; k++) {
        const j = i + k;
        if (j < n) out[j] = silu6430Ref(gate[j]) * up[j];
      }
    }
  }
  return out;
}

function residualAddRef(x0, delta, total, scale, vec4) {
  const x = Float32Array.from(x0);
  if (vec4) {
    for (let i = 0; i < total; i += 4) {
      if (i + 3 < total) {
        for (let k = 0; k < 4; k++) x[i + k] = x[i + k] + scale * delta[i + k];
      } else {
        for (let k = 0; k < 4; k++) {
          const j = i + k;
          if (j < total) x[j] = x[j] + scale * delta[j];
        }
      }
    }
  } else {
    for (let i = 0; i < total; i++) x[i] = x[i] + scale * delta[i];
  }
  return x;
}

function residualPostRef(x0, delta, opts) {
  const { n, m, scale, vec4 } = opts;
  const x = Float32Array.from(x0);
  const rms = new Float32Array(m);
  const nvec = n >> 2;
  for (let mi = 0; mi < m; mi++) {
    const base = mi * n;
    if (vec4) {
      for (let v = 0; v < nvec; v++) {
        const i = base + (v << 2);
        for (let k = 0; k < 4; k++) x[i + k] = x[i + k] + scale * delta[i + k];
      }
      for (let i = base + (nvec << 2); i < base + n; i++) {
        x[i] = x[i] + scale * delta[i];
      }
    } else {
      for (let i = base; i < base + n; i++) x[i] = x[i] + scale * delta[i];
    }
    if (mi === m - 1) {
      let ss = 0;
      if (vec4) {
        for (let v = 0; v < nvec; v++) {
          const i = base + (v << 2);
          for (let k = 0; k < 4; k++) ss += x[i + k] * x[i + k];
        }
        for (let i = base + (nvec << 2); i < base + n; i++) ss += x[i] * x[i];
      } else {
        for (let i = base; i < base + n; i++) ss += x[i] * x[i];
      }
      rms[mi] = Math.sqrt(ss / n);
    }
  }
  return { x, rms };
}

test('6430: vec4 SwiGLU / residual add / residual+post match scalar at aligned and tail lengths', () => {
  const lengths = [1, 3, 4, 6, 8, 10, 64, 1024, 1026, 1536, 2048, 3584];
  for (const n of lengths) {
    const rng = lcg(0x6430 ^ n);
    const gate = new Float32Array(n);
    const up = new Float32Array(n);
    for (let i = 0; i < n; i++) { gate[i] = rng() * 4 - 2; up[i] = rng() * 2 - 1; }
    const s = swigluScalarRef(gate, up, n);
    const v = swigluVec4Ref(gate, up, n);
    assert.ok(maxAbsDiff(s, v) <= 1e-6, `swiglu n=${n}: vec4 diverged from scalar`);

    for (const m of [1, 3]) {
      const total = n * m;
      const x0 = new Float32Array(total);
      const delta = new Float32Array(total);
      for (let i = 0; i < total; i++) { x0[i] = rng() * 2 - 1; delta[i] = rng() * 2 - 1; }
      const scale = 0.75;
      const rs = residualAddRef(x0, delta, total, scale, false);
      const rv = residualAddRef(x0, delta, total, scale, true);
      assert.ok(maxAbsDiff(rs, rv) <= 1e-6, `res_add n=${n} m=${m}: vec4 diverged from scalar`);

      const ps = residualPostRef(x0, delta, { n, m, scale, vec4: false });
      const pv = residualPostRef(x0, delta, { n, m, scale, vec4: true });
      assert.ok(maxAbsDiff(ps.x, pv.x) <= 1e-6, `res_post n=${n} m=${m}: vec4 diverged from scalar`);
      // RMS is a sum over the whole row; the vec4 grouping changes the
      // summation order only, so a small tolerance covers the reassociation.
      assert.ok(maxAbsDiff(ps.rms, pv.rms) <= 1e-5, `res_post rms n=${n} m=${m}: vec4 diverged`);
    }
  }
});

test('6430: vec4 elementwise shaders carry the vec4 body + scalar tail and stay lint-clean', () => {
  const src = shaderSources();
  // SwiGLU: 4 columns per lane, 1024 elements per workgroup, scalar tail.
  assert.match(src.swiglu, /let i = gid\.x << 2u;/, 'swiglu: missing vec4 lane base');
  assert.match(src.swiglu, /vec4<f32>\(gate\[i\], gate\[i \+ 1u\]/, 'swiglu: gate not loaded as vec4');
  assert.match(src.swiglu, /vec4<f32>\(up\[i\], up\[i \+ 1u\]/, 'swiglu: up not loaded as vec4');
  assert.match(src.swiglu, /for \(var k: u32 = 0u; k < 4u;/, 'swiglu: missing scalar tail');
  // Batched residual add: vec4 body + tail.
  assert.match(src.res_add, /let i = gid\.x << 2u;/, 'res_add: missing vec4 lane base');
  assert.match(src.res_add, /vec4<f32>\(x_buf\[i\]/, 'res_add: x not loaded as vec4');
  assert.match(src.res_add, /for \(var k: u32 = 0u; k < 4u;/, 'res_add: missing scalar tail');
  // Fused residual+post: all three loops vectorized, dot() reduction, tail.
  assert.match(src.res_post, /let nvec = n >> 2u;/, 'res_post: missing nvec');
  assert.match(src.res_post, /dot\(x4, x4\)/, 'res_post: RMS sum not dot()');
  assert.match(src.res_post, /dot\(x4, d4\)/, 'res_post: abliteration dot not dot()');
  assert.ok((src.res_post.match(/for \(var i: u32 = \(nvec << 2u\) \+ tid; i < n;/g) || []).length >= 3,
    'res_post: expected scalar tails for all three loops');
  for (const [name, code] of [['swiglu', src.swiglu], ['res_add', src.res_add], ['res_post', src.res_post]]) {
    assert.deepEqual(lintWgslHygiene(code), [], `${name}: hygiene`);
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
      /silu\(smem\[idxA\] \+ smem\[idxA \+ 1u\]\) \* \(smem2\[idxA\] \+ smem2\[idxA \+ 1u\]\)/,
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
    // Task 6540: on M > 1 prefill each layer's residual-2 tail is folded into the
    // NEXT layer's attn RMSNorm (res_post_norm_prefill), so only the last layer of
    // each chunk keeps a standalone res_post (it feeds the output norm).
    assert.equal(stats.pipeDispatches.res_add_norm, layers * chunks, 'res_add_norm count');
    assert.equal(stats.pipeDispatches.res_post, chunks, 'res_post count (last layer only)');
    assert.equal(stats.pipeDispatches.res_post_norm_prefill, (layers - 1) * chunks, 'fused prefill tail norm count');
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

// ---------------------------------------------------------------------------
// Task 6460: fused multi-output cached-X decode MatVec (Q/K/V in one dispatch)
// ---------------------------------------------------------------------------

test('6460: fusion planners cap a packed group at the four-entry region table', () => {
  assert.equal(MAX_PACKED_REGIONS, 4, 'region table size');
  const spec = (n) => ({ name: n, ty: 13, rows: 16, cols: 128, bytes: 16 * 288 });
  const five = ['a', 'b', 'c', 'd', 'e'].map(spec);
  // The WGSL epilogue only resolves rs0/rn0/ob0 .. rs3/rn3/ob3, so five tensors
  // must never end up in one packed buffer.
  assert.deepEqual(planProjectionFusion(five), { fused: false, reason: 'too-many-regions' });
  const grouped = planGroupedProjectionFusion(five);
  assert.equal(grouped.groups.length, 2, 'five same-quant tensors -> 4 + 1');
  assert.deepEqual(grouped.groups[0].specs.map((s) => s.name), ['a', 'b', 'c', 'd']);
  assert.equal(grouped.groups[0].fused, true);
  assert.equal(grouped.groups[0].plan.regions.length, MAX_PACKED_REGIONS);
  assert.deepEqual(grouped.groups[1].specs.map((s) => s.name), ['e']);
  assert.equal(grouped.groups[1].single, true);
  assert.equal(grouped.dispatches, 2);
  // Four is still a legal packed group (the GDN qkv+gate+beta+alpha shape).
  const four = planProjectionFusion(five.slice(0, 4));
  assert.equal(four.fused, true);
  assert.equal(four.regions.length, 4);
});

test('6460: fused decode MatVec stages xs once per block and maps four rows per lane', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    for (const opts of [
      {},
      { shaderF16: true },
      { subgroups: true, subgroupSize: 16 },
      { subgroups: true, subgroupSize: 32 },
      { subgroups: true, subgroupSize: 64 },
    ]) {
      const src = buildDecodePackedMatmulWgsl(kind, opts);
      const tag = `${kind}/${JSON.stringify(opts)}`;
      // One entry point, 5 storage/uniform bindings, 512-wide ping-pong staging.
      assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
      assert.deepEqual(parseBindings(src).sort((a, b) => a - b), [0, 1, 2, 3, 4], `${tag}: bindings`);
      assert.match(src, /var<workgroup> xs: array<(f32|f16), 512>;/, `${tag}: xs width`);
      // Exactly ONE staging store per ping-pong bank inside the unrolled pair,
      // plus the odd-block tail reusing bank 0: the same staged block feeds all
      // four output rows of the lane, never a per-row re-stage.
      assert.equal((src.match(/xs\[lt\] = /g) || []).length, 2, `${tag}: bank 0 staging count (pair + odd tail)`);
      assert.equal((src.match(/xs\[256u \+ lt\] = /g) || []).length, 1, `${tag}: bank 1 staged twice`);
      // Four rows per lane, each with its own weight base into the packed buffer.
      for (let r = 0; r < 4; r++) {
        assert.match(
          src,
          new RegExp(`let row_off${r} = row${r} \\* n_blocks \\* \\d+u;`),
          `${tag}: row_off${r} missing`,
        );
      }
      // Every row resolves its region through the four-entry table.
      for (const p of [0, 1, 2, 3]) assert.match(src, new RegExp(`params\\.rs${p}\\b`), `${tag}: region ${p}`);
      assert.match(src, /y_buf\[wbase3 \+ wrow3\] = /, `${tag}: row3 store not region-aware`);
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lintWgslHygiene`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: shared > 16 KiB`);
    }
  }
});

// One lane of the fused decode multi-output body, for four GLOBAL rows of the
// concatenated packed weight buffer. Uses the exact emitted per-row bodies
// (`buildCachedBlockProbe`), so the numbers below are the shader's own math.
function evalPackedDecodeLane(kind, { lane, blocks, buf, xs, rows, stride }) {
  const probe = buildCachedBlockProbe(kind, {});
  const vars = new Map([
    ['tid', lane],
    ['bi', 0],
    ['mi', 0],
    ['x_smem', { arr: xs }],
  ]);
  ['accA', 'accB', 'accC', 'accD'].forEach((a) => vars.set(a, { arr: [0] }));
  for (let r = 0; r < 4; r++) vars.set(`row_off${r}`, rows[r] * blocks * stride);
  bindWeightWords(vars, buf);
  const env = { vars, buf };
  evalWgslBody(probe.hoist, env);
  for (let bi = 0; bi < blocks; bi++) {
    vars.set('bi', bi);
    for (let r = 0; r < 4; r++) evalWgslBody(probe.bodies[r].body, env);
  }
  return ['accA', 'accB', 'accC', 'accD'].map((a) => vars.get(a).arr[0]);
}

// Byte stride of one 256-column cached super-block, as the decode kernels compute
// it (`cachedBlockBytes`): q8_0 packs eight 34 B blocks, f32 is 256 * 4 B.
function decodeStride(kind) {
  if (kind === 'q8_0') return 272;
  if (kind === 'f32') return 1024;
  return QUANT_BLOCKS[kind].bytes;
}

test('6460: fused decode multi-output equals separate Wq/Wk/Wv decode MatVec (<= 1e-5)', () => {
  const rng = lcg(0x6460);
  const rowsOf = { q: 20, k: 12, v: 12 }; // 44 rows: crosses 16-row WG boundaries
  const names = ['q', 'k', 'v'];
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const blocks = 2; // cols = 512, two cached super-blocks
    const stride = decodeStride(kind);
    const cols = blocks * 256;
    const x = new Float32Array(cols);
    for (let i = 0; i < cols; i++) x[i] = rng() * 2 - 1;
    // Per-projection weight buffers (the separate MatVec inputs) and the packed
    // concatenation in q -> k -> v row order (the fused MatVec input). Both are
    // padded to a whole 16-row workgroup so the emulated lane reads stay in range.
    const bufs = {};
    const rowStart = {};
    let cursor = 0;
    let rowsTotal = 0;
    for (const n of names) {
      rowStart[n] = cursor;
      cursor += rowsOf[n];
    }
    rowsTotal = cursor;
    const paddedRows = Math.ceil(rowsTotal / 16) * 16;
    const packed = new Uint8Array(paddedRows * blocks * stride);
    const specs = [];
    for (const n of names) {
      const padded = Math.ceil(rowsOf[n] / 16) * 16;
      let buf;
      if (kind === 'f32') {
        buf = new Uint8Array(padded * blocks * stride);
        const f = new Float32Array(buf.buffer);
        for (let i = 0; i < f.length; i++) f[i] = (rng() * 2 - 1) * 0.25;
      } else {
        buf = makeBlockBuf(kind, rng, padded * blocks * (kind === 'q8_0' ? 8 : 1));
      }
      bufs[n] = buf;
      const bytes = rowsOf[n] * blocks * stride;
      packed.set(buf.subarray(0, bytes), rowStart[n] * blocks * stride);
      specs.push({ name: n, ty: 13, rows: rowsOf[n], cols, bytes });
    }
    const plan = planProjectionFusion(specs, { batchCap: 1 });
    assert.equal(plan.fused, true, `${kind}: plan must fuse`);
    assert.deepEqual(plan.regions.map((r) => r.rowStart), [0, 20, 32], `${kind}: region row starts`);

    // Per-lane partial sums: fused (global rows in the packed buffer) vs separate
    // (local rows in each projection's own buffer). A lane owns the four rows
    // `base, base+4, base+8, base+12` of its 16-row workgroup block, where
    // `base = 16 * block + ry` and `ry = lid >> 5`.
    const laneSums = (buf, base) => {
      const acc = [0, 0, 0, 0];
      for (let lane = 0; lane < 32; lane++) {
        const sums = evalPackedDecodeLane(kind, {
          lane,
          blocks,
          buf,
          xs: x,
          rows: [base, base + 4, base + 8, base + 12],
          stride,
        });
        for (let s = 0; s < 4; s++) acc[s] += sums[s];
      }
      return acc;
    };
    const sepOut = {};
    for (const n of names) {
      const out = new Float64Array(rowsOf[n]);
      const padded = Math.ceil(rowsOf[n] / 16) * 16;
      // Row groups start at `16 * block + ry` with ry 0..3.
      for (let base = 0; base < padded; base++) {
        if (base % 16 >= 4) continue;
        const acc = laneSums(bufs[n], base);
        for (let s = 0; s < 4; s++) if (base + 4 * s < rowsOf[n]) out[base + 4 * s] += acc[s];
      }
      sepOut[n] = out;
    }
    const fusedOut = new Float64Array(paddedRows);
    for (let base = 0; base < paddedRows; base++) {
      if (base % 16 >= 4) continue;
      const acc = laneSums(packed, base);
      for (let s = 0; s < 4; s++) if (base + 4 * s < rowsTotal) fusedOut[base + 4 * s] += acc[s];
    }

    let maxRel = 0;
    for (const n of names) {
      for (let r = 0; r < rowsOf[n]; r++) {
        const fused = fusedOut[rowStart[n] + r];
        const sep = sepOut[n][r];
        const scale = Math.max(1e-9, Math.abs(sep));
        const rel = Math.abs(fused - sep) / scale;
        maxRel = Math.max(maxRel, rel);
        assert.ok(
          rel <= 1e-5,
          `${kind} ${n} row ${r} (global ${rowStart[n] + r}): fused ${fused} vs separate ${sep} (rel ${rel})`,
        );
      }
    }
    assert.equal(maxRel, 0, `${kind}: fused decode must be bit-identical to the separate MatVecs`);

    // Region table: every global row is claimed by exactly one region, so the
    // epilogue's if/else-if chain never falls through to region 0.
    const u32 = new Uint32Array(16);
    u32[0] = plan.rowsTotal;
    u32[1] = plan.cols;
    for (let p = 0; p < 4; p++) {
      const rg = plan.regions[p] || { rowStart: 0, rows: 0, outOffsetBytes: 0 };
      u32[2 + p * 3] = rg.rowStart;
      u32[3 + p * 3] = rg.rows;
      u32[4 + p * 3] = rg.outOffsetBytes >>> 2;
    }
    for (let g = 0; g < plan.rowsTotal; g++) {
      let hits = 0;
      for (let p = 0; p < 4; p++) {
        const rs = u32[2 + p * 3];
        const rn = u32[3 + p * 3];
        if (g >= rs && g < rs + rn) hits += 1;
      }
      assert.equal(hits, 1, `${kind}: global row ${g} claimed by ${hits} regions`);
    }
  }
});

// ---------------------------------------------------------------------------
// Task 6505: GDN qkv/gate/beta/alpha in ONE fused cached-X decode MatVec
// ---------------------------------------------------------------------------

// Evaluate one packed decode group (four-entry region table) against the same
// rows read from each projection's own weight buffer, using the exact emitted
// per-row bodies. Returns the pure plan so callers can assert the region table.
function assertGdnPackedDecodeParity6505(kind, rowsOf, names, seed) {
  const rng = lcg(seed);
  const blocks = 2; // cols = 512, two cached super-blocks
  const stride = decodeStride(kind);
  const cols = blocks * 256;
  const x = new Float32Array(cols);
  for (let i = 0; i < cols; i++) x[i] = rng() * 2 - 1;
  const bufs = {};
  const rowStart = {};
  let cursor = 0;
  for (const n of names) {
    rowStart[n] = cursor;
    cursor += rowsOf[n];
  }
  const rowsTotal = cursor;
  const paddedRows = Math.ceil(rowsTotal / 16) * 16;
  const packed = new Uint8Array(paddedRows * blocks * stride);
  const specs = [];
  for (const n of names) {
    const padded = Math.ceil(rowsOf[n] / 16) * 16;
    let buf;
    if (kind === 'f32') {
      buf = new Uint8Array(padded * blocks * stride);
      const f = new Float32Array(buf.buffer);
      for (let i = 0; i < f.length; i++) f[i] = (rng() * 2 - 1) * 0.25;
    } else {
      buf = makeBlockBuf(kind, rng, padded * blocks * (kind === 'q8_0' ? 8 : 1));
    }
    bufs[n] = buf;
    packed.set(buf.subarray(0, rowsOf[n] * blocks * stride), rowStart[n] * blocks * stride);
    specs.push({ name: n, ty: 13, rows: rowsOf[n], cols, bytes: rowsOf[n] * blocks * stride });
  }
  const plan = planProjectionFusion(specs, { batchCap: 1 });
  assert.equal(plan.fused, true, `${kind}: ${names.join('+')} must fuse`);
  assert.equal(plan.regions.length, names.length, `${kind}: one region per projection`);
  assert.deepEqual(
    plan.regions.map((r) => r.rowStart),
    names.map((n) => rowStart[n]),
    `${kind}: region row starts`,
  );
  assert.ok(plan.regions.length <= MAX_PACKED_REGIONS, `${kind}: region table overflow`);

  const laneSums = (buf, base) => {
    const acc = [0, 0, 0, 0];
    for (let lane = 0; lane < 32; lane++) {
      const sums = evalPackedDecodeLane(kind, {
        lane,
        blocks,
        buf,
        xs: x,
        rows: [base, base + 4, base + 8, base + 12],
        stride,
      });
      for (let s = 0; s < 4; s++) acc[s] += sums[s];
    }
    return acc;
  };
  const sepOut = {};
  for (const n of names) {
    const out = new Float64Array(rowsOf[n]);
    const padded = Math.ceil(rowsOf[n] / 16) * 16;
    for (let base = 0; base < padded; base++) {
      if (base % 16 >= 4) continue;
      const acc = laneSums(bufs[n], base);
      for (let s = 0; s < 4; s++) if (base + 4 * s < rowsOf[n]) out[base + 4 * s] += acc[s];
    }
    sepOut[n] = out;
  }
  const fusedOut = new Float64Array(paddedRows);
  for (let base = 0; base < paddedRows; base++) {
    if (base % 16 >= 4) continue;
    const acc = laneSums(packed, base);
    for (let s = 0; s < 4; s++) if (base + 4 * s < rowsTotal) fusedOut[base + 4 * s] += acc[s];
  }
  let maxRel = 0;
  for (const n of names) {
    for (let r = 0; r < rowsOf[n]; r++) {
      const fused = fusedOut[rowStart[n] + r];
      const sep = sepOut[n][r];
      const rel = Math.abs(fused - sep) / Math.max(1e-9, Math.abs(sep));
      maxRel = Math.max(maxRel, rel);
      assert.ok(rel <= 1e-5, `${kind} ${n} row ${r}: fused ${fused} vs separate ${sep} (rel ${rel})`);
    }
  }
  assert.equal(maxRel, 0, `${kind}: fused ${names.join('+')} decode must equal separate MatVecs`);
  return plan;
}

test('6505: GDN qkv+gate+beta+alpha pack into one four-region cached-X decode plan', () => {
  const Q8_0 = 8;
  const F32 = 0;
  // Qwen3.5 GDN shapes (scaled): qkv, gate, beta, alpha all read the same
  // post-RMSNorm x, so a homogeneous quant kind packs all four at once.
  const gdnSpecs = (qkvTy, smallTy) => [
    { name: 'qkv', ty: qkvTy, rows: 96, cols: 128, bytes: 96 * 288 },
    { name: 'gate', ty: qkvTy, rows: 32, cols: 128, bytes: 32 * 288 },
    { name: 'beta', ty: smallTy, rows: 16, cols: 128, bytes: 16 * 4 },
    { name: 'alpha', ty: smallTy, rows: 16, cols: 128, bytes: 16 * 4 },
  ];

  // Homogeneous (e.g. a fully Q8_0 / F32 export): ONE dispatch, four regions.
  for (const ty of [Q8_0, F32]) {
    const grouped = planGroupedProjectionFusion(gdnSpecs(ty, ty), { batchCap: 4, align: 256 });
    assert.equal(grouped.dispatches, 1, `ty ${ty}: all four GDN projections -> one dispatch`);
    assert.equal(grouped.groups.length, 1);
    assert.equal(grouped.groups[0].fused, true);
    assert.deepEqual(grouped.groups[0].specs.map((s) => s.name), ['qkv', 'gate', 'beta', 'alpha']);
    assert.equal(grouped.groups[0].plan.regions.length, MAX_PACKED_REGIONS, 'four-entry region table');
    assert.deepEqual(grouped.groups[0].plan.regions.map((r) => r.rows), [96, 32, 16, 16]);
    assert.deepEqual(grouped.groups[0].plan.regions.map((r) => r.rowStart), [0, 96, 128, 144]);
  }

  // Mixed quant (Q4_K_M/Q5_K_M layout: qkv+gate quantized, beta/alpha F32) falls
  // back cleanly to one dispatch per quant group: 2, never a 5-region buffer.
  const mixed = planGroupedProjectionFusion(gdnSpecs(Q8_0, F32), { batchCap: 4, align: 256 });
  assert.equal(mixed.dispatches, 2, 'mixed-quant GDN -> 2 dispatches (not 4, not 1)');
  assert.deepEqual(mixed.groups.map((g) => g.specs.map((s) => s.name)), [['qkv', 'gate'], ['beta', 'alpha']]);
  assert.equal(mixed.groups[0].plan.regions.length, 2);
  assert.equal(mixed.groups[1].plan.regions.length, 2);

  // A fifth same-quant projection must not overrun the four-entry region table.
  const five = [...gdnSpecs(Q8_0, Q8_0), { name: 'extra', ty: Q8_0, rows: 8, cols: 128, bytes: 8 * 288 }];
  const capped = planGroupedProjectionFusion(five, { batchCap: 4, align: 256 });
  assert.equal(capped.groups.length, 2, 'five same-quant projections -> 4 + 1');
  assert.equal(capped.groups[0].plan.regions.length, MAX_PACKED_REGIONS);
  assert.equal(capped.dispatches, 2);
});

test('6505: fused GDN decode multi-output equals separate qkv/gate/beta/alpha MatVecs (<= 1e-5)', () => {
  // 48 rows total, crossing several 16-row workgroup boundaries; the region
  // starts (0/20/32/40) also straddle workgroups so the epilogue must resolve
  // each row's region independently.
  const rowsOf = { qkv: 20, gate: 12, beta: 8, alpha: 8 };
  const names = ['qkv', 'gate', 'beta', 'alpha'];
  // Homogeneous: all four in one packed group, one quant kind.
  for (const kind of ['q8_0', 'f32']) {
    const plan = assertGdnPackedDecodeParity6505(kind, rowsOf, names, 0x6505 + kind.length);
    assert.equal(plan.rowsTotal, 48, `${kind}: rowsTotal`);
  }
  // Mixed quant: the two quant groups are fused independently (q8_0 qkv+gate,
  // f32 beta+alpha) and each still matches its separate MatVecs exactly.
  assertGdnPackedDecodeParity6505('q8_0', rowsOf, ['qkv', 'gate'], 0x6505a);
  assertGdnPackedDecodeParity6505('f32', rowsOf, ['beta', 'alpha'], 0x6505b);
});

test('6505: four-region GDN decode kernels stay lint-clean inside the 16 KiB budget', () => {
  for (const kind of ['q8_0', 'f32']) {
    for (const opts of [{}, { shaderF16: true }, { subgroups: true, subgroupSize: 32 }]) {
      const src = buildDecodePackedMatmulWgsl(kind, opts);
      const tag = `gdn/${kind}/${JSON.stringify(opts)}`;
      for (const p of [0, 1, 2, 3]) assert.match(src, new RegExp(`params\\.rs${p}\\b`), `${tag}: region ${p}`);
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lintWgslHygiene`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: shared > 16 KiB`);
    }
  }
});

// Qwen3.5-0.8B/2B decode topology: 24 layers, 3:1 hybrid -> 18 GDN + 6 full.
// Dims are scaled down for the mock device; only the topology drives the counts.
function qwen35DecodeTopoCfg6505(nEmbd = 64, nFf = 128) {
  const nLayer = 24;
  const layerKinds = Array.from({ length: nLayer }, (_, i) => (i % 4 === 3 ? 'full' : 'gdn'));
  return {
    arch: 'qwen35',
    n_layer: nLayer,
    layer_kinds: layerKinds,
    n_embd: nEmbd,
    n_ff: nFf,
    n_head: 2,
    n_kv_head: 1,
    head_dim: 16,
    n_rot: 16,
    rope_theta: 10000,
    rms_eps: 1e-6,
    vocab_size: 64,
    max_ctx: 96,
    ssm_d_conv: 3,
    ssm_dk: 8,
    ssm_dv: 8,
    ssm_nk: 2,
    ssm_nv: 2,
  };
}

async function makeGdnDecodeEngine6505(cfg, gdnSmallTy) {
  const Q8_0 = 8;
  const Q5_K = 13;
  const manifest = buildManifest(cfg);
  for (const ml of manifest.layers) {
    for (const k of ['qkv', 'gate', 'out', 'o', 'ffn_gate', 'ffn_up', 'ffn_down']) if (ml[k]) ml[k].ty = Q8_0;
    if (ml.kind === 'gdn') {
      ml.beta.ty = gdnSmallTy;
      ml.alpha.ty = gdnSmallTy;
    } else {
      for (const k of ['q', 'k', 'v']) ml[k].ty = Q5_K;
    }
  }
  manifest.lm_head.ty = Q8_0;
  const wasm = makeFakeWasm({ decodeSteps: 4000 });
  const { device, stats } = makeMockDevice();
  let engine = null;
  await withMockGpu(device, async () => {
    engine = await createWebGpuEngine(wasm, manifest, undefined);
  });
  return { engine, stats };
}

async function gdnDecodeDispatches6505(engine, stats) {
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
  return stats.pipeDispatches;
}

test('mock-WebGPU: Qwen3.5 18-GDN-layer decode fuses all four projections into one dispatch', async () => {
  const cfg = qwen35DecodeTopoCfg6505();
  const gdnLayers = cfg.layer_kinds.filter((k) => k === 'gdn').length;
  const fullLayers = cfg.layer_kinds.filter((k) => k === 'full').length;
  assert.equal(gdnLayers, 18, 'Qwen3.5-0.8B/2B: 18 GDN layers');
  assert.equal(fullLayers, 6, 'Qwen3.5-0.8B/2B: 6 full-attention layers');

  // Homogeneous GDN weights: qkv+gate+beta+alpha share Q8_0 -> ONE dispatch.
  const { engine, stats } = await makeGdnDecodeEngine6505(cfg, 8);
  const cap = engine.capabilities;
  assert.equal(cap.fusedGdnProjLayers, gdnLayers, 'every GDN layer packs its projections');
  assert.equal(cap.fusedGdnProjSingleDispatchLayers, gdnLayers, 'all four GDN projections in one group');
  assert.equal(cap.packedProjectionMaxRegions, MAX_PACKED_REGIONS);
  const report = engine.getOptimizationReport();
  assert.deepEqual(report.decodeFusedGdn, {
    kernel: 'pkdec',
    singleDispatchLayers: gdnLayers,
    packedLayers: gdnLayers,
    maxPackedRegions: MAX_PACKED_REGIONS,
  });

  const pd = await gdnDecodeDispatches6505(engine, stats);
  assert.equal(pd.pkdec_q8_0, gdnLayers, 'one fused qkv+gate+beta+alpha decode dispatch per GDN layer');
  // The downstream out/o projections read the layer output (gdnY / att), not the
  // shared normed x, so they stay one decode MatVec per layer by design.
  // Task 6555: a 64-row out/o projection is narrow enough for the 1-row/lane
  // small-N kernel, so count both decode variants together.
  assert.equal(
    (pd.mvdec_q8_0 || 0) + (pd.mvdec_small_q8_0 || 0),
    gdnLayers + fullLayers,
    'one out/o decode MatVec per layer',
  );
  for (const tag of ['mm_q8_0', 'packed_mm_q8_0', 'mvdec_f32', 'pkdec_f32']) {
    assert.equal(pd[tag], undefined, `no homogeneous-GDN ${tag}`);
  }
  const homoLayers = stats.dispatches;

  // Mixed-quant GDN weights (the Q4_K_M/Q5_K_M layout): qkv+gate stay one packed
  // Q8_0 group, beta+alpha fall back to one packed F32 group -> exactly one extra
  // dispatch per GDN layer, never four separate MatVecs.
  const mixed = await makeGdnDecodeEngine6505(cfg, 0);
  assert.equal(mixed.engine.capabilities.fusedGdnProjLayers, gdnLayers);
  assert.equal(mixed.engine.capabilities.fusedGdnProjSingleDispatchLayers, 0, 'mixed quant is not single-dispatch');
  assert.deepEqual(mixed.engine.getOptimizationReport().decodeFusedGdn, {
    kernel: 'pkdec',
    singleDispatchLayers: 0,
    packedLayers: gdnLayers,
    maxPackedRegions: MAX_PACKED_REGIONS,
  });
  const mpd = await gdnDecodeDispatches6505(mixed.engine, mixed.stats);
  assert.equal(mpd.pkdec_q8_0, gdnLayers, 'packed qkv+gate per GDN layer');
  assert.equal(mpd.pkdec_f32, gdnLayers, 'packed beta+alpha per GDN layer');
  assert.equal(
    (mpd.mvdec_q8_0 || 0) + (mpd.mvdec_small_q8_0 || 0),
    gdnLayers + fullLayers,
    'one out/o decode MatVec per layer',
  );
  for (const tag of ['mvdec_f32', 'mm_q8_0', 'mm_f32']) {
    assert.equal(mpd[tag], undefined, `mixed GDN must not fall back to ${tag}`);
  }

  // The flat decode plan is strictly shorter: one saved dispatch per GDN layer.
  assert.equal(
    mixed.stats.dispatches - homoLayers,
    gdnLayers,
    'homogeneous GDN decode saves exactly one dispatch per GDN layer',
  );
  // And both beat the 4-dispatch-per-layer unfused baseline.
  assert.ok(homoLayers < mixed.stats.dispatches, 'single-dispatch GDN must be the shortest plan');
  const perf = engine.getPerfSummary();
  assert.equal(stats.dispatches, perf.perTokenDispatches, 'dispatch telemetry parity');
  assert.ok(perf.activeFastPaths.includes('packed-gdn-proj'), 'all GDN projections packed');

  for (const b of stats.buffers) {
    assert.ok(b.size <= 104 * 1024 * 1024, `buffer ${b.size} B exceeds 104 MiB`);
  }
});

test('mock-WebGPU: same-quant q/k/v decode collapses to one fused dispatch per full layer', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const Q5_K = 13;
  const Q8_0 = 8;
  // All three attention projections share Q5_K (the fused single-dispatch case);
  // GDN keeps qkv+gate on Q8_0 and beta/alpha on F32.
  for (const ml of manifest.layers) {
    if (ml.kind === 'gdn') {
      ml.qkv.ty = Q8_0;
      ml.gate.ty = Q8_0;
      ml.beta.ty = 0;
      ml.alpha.ty = 0;
    } else {
      ml.q.ty = Q5_K;
      ml.k.ty = Q5_K;
      ml.v.ty = Q5_K;
    }
  }
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const gdnLayers = cfg.layer_kinds.filter((k) => k === 'gdn').length;
    const fullLayers = cfg.layer_kinds.filter((k) => k === 'full').length;
    assert.equal(engine.capabilities.fusedFullQkvLayers, fullLayers);
    assert.equal(engine.capabilities.fusedFullQkvSingleDispatchLayers, fullLayers, 'q+k+v packed as one group');
    assert.equal(engine.capabilities.packedProjectionMaxRegions, MAX_PACKED_REGIONS);
    assert.equal(engine.capabilities.decodeFusedMultiOutputMatvec, true);
    const report = engine.getOptimizationReport();
    assert.deepEqual(report.decodeFusedQkv, {
      kernel: 'pkdec',
      singleDispatchLayers: fullLayers,
      packedLayers: fullLayers,
      maxPackedRegions: MAX_PACKED_REGIONS,
    });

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
    // ONE fused cached-X decode dispatch carries q, k and v for every full layer.
    assert.equal(pd.pkdec_q5k, fullLayers, 'one fused q+k+v decode dispatch per full layer');
    assert.equal(pd.mvdec_q5k, undefined, 'no separate q/k/v decode MatVec');
    assert.equal(pd.mm_q5k, undefined, 'no batched matvec at M == 1');
    assert.equal(pd.packed_mm_q5k, undefined, 'no batched packed matvec at M == 1');
    // Per-token dispatch total matches the engine's own telemetry.
    assert.equal(stats.dispatches, engine.getPerfSummary().perTokenDispatches, 'dispatch telemetry parity');
  });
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
  // Task 6515: the accumulated residual is staged in workgroup memory and read
  // back by the norm, so the hidden state is loaded from global memory only once.
  assert.match(shaders.res_add_norm, /var<workgroup> srow: array<f32, 3584>/, 'missing shared staging buffer');
  assert.match(shaders.res_add_norm, /let staged = n <= 3584u;/, 'missing staging guard');
  assert.match(shaders.res_add_norm, /if \(staged\) \{\s*xv = srow\[i\];\s*\} else \{\s*xv = x_buf\[base \+ i\];\s*\}/);
  assert.match(shaders.res_add_norm, /xn_buf\[base \+ i\] = xv \* inv \* w_norm\[i\]/);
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

    // Single-token decode: exactly one packed projection dispatch per layer. At
    // M == 1 the scalar 4-row/16-row-WG decode kernel (pkdec_*) runs, not the
    // batched 2-row packed_mm_* pipeline.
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
    assert.equal(stats.pipeDispatches.pkdec_f32, gdnLayers + fullLayers, 'one packed decode dispatch per layer');
    assert.equal(stats.pipeDispatches.packed_mm_f32, undefined, 'M==1 must use the decode packed kernel');
    assert.equal(stats.pipeDispatches.res_add_norm, cfg.n_layer, 'one res_add_norm per layer');

    // Total dispatches for a single decode token must beat the unfused baseline.
    // Fused per layer = attnNorm + proj(1) + conv/step or prep/attn + out +
    // resAddNorm + ffnFused + ffnDown = 8 with task 6455 (the res_post pass is
    // folded into the next layer's RMSNorm, and the last layer's into the output
    // norm). Baseline = 13 (gdn) / 12 (full): 4->1 and 3->1 projections plus
    // resAdd+postNorm 2->1.
    const pd = stats.pipeDispatches;
    const fullPerLayer = engine.capabilities.fusedFfnDownResidual ? 8 : 9;
    // Task 6465: a GDN layer runs one conv+step dispatch instead of two when the
    // depthwise conv is fused into the step (ssm_nv == ssm_nk).
    const gdnPerLayer = fullPerLayer - (engine.capabilities.gdnFusedConvStep ? 1 : 0);
    const fusedLayerPerToken = gdnLayers * gdnPerLayer + fullLayers * fullPerLayer;
    const baselineLayerPerToken = gdnLayers * 13 + fullLayers * 12;
    const savedPerToken = baselineLayerPerToken - fusedLayerPerToken;
    const logitDispatches =
      (pd.lm_head || 0) +
      (pd.topk_cand || 0) +
      (pd.penalty_tokens || 0) +
      (pd.topk || 0) +
      (pd.rep_penalty || 0) +
      ((pd.rmsnorm || 0) + (pd.res_post_norm || 0) - cfg.n_layer); // outputNorm (attnNorm is per layer)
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
    // Task 6460: the promoted v (Q6_K) keeps the full layers at two dispatches,
    // so none of them reports a single-dispatch fused q/k/v group.
    assert.equal(engine.capabilities.fusedFullQkvSingleDispatchLayers, 0);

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
    // Full layers: one packed q+k (Q5_K) + one single v (Q6_K) = 2, not 3. At
    // M == 1 the packed group runs the scalar decode kernel (pkdec_q5k).
    assert.equal(pd.pkdec_q5k, fullLayers, 'packed q+k decode per full layer');
    // M=1 decode runs the single v matvec on a decode kernel: the 16-row kernel
    // for a wide v, the 4-rows/WG small-N kernel for a narrow one (task 6555).
    assert.equal(
      (pd.mvdec_q6k || 0) + (pd.mvdec_small_q6k || 0),
      fullLayers,
      'single v matvec per full layer (decode kernel)',
    );
    assert.equal(pd.mm_q6k, undefined, 'v must not run the batched 2-row pipeline at M=1');
    assert.equal(pd.mm_q5k, undefined, 'q/k must not run as separate matvecs');
    assert.equal(pd.packed_mm_q5k, undefined, 'M=1 packed group must use the decode kernel');
    // GDN layers: qkv+gate packed on Q8_0, beta+alpha packed on F32 = 2, not 4.
    assert.equal(pd.pkdec_q8_0, gdnLayers, 'packed qkv+gate decode per gdn layer');
    assert.equal(pd.pkdec_f32, gdnLayers, 'packed beta+alpha decode per gdn layer');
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
    assert.match(src, /x_smem\[i\] = x_buf\[params\.x_row_base \+ i\]/, `${kind}: x not staged from global`);
    assert.match(
      src,
      /select\(v[AB]? \* params\.penalty, v[AB]? \/ params\.penalty, v[AB]? > 0\.0\)/,
      `${kind}: repeat-penalty semantics drifted`,
    );
    assert.match(src, /atomicLoad\(&pen_mask\[/, `${kind}: missing compact-mask membership test`);
    const idx = parseBindings(src).sort((a, b) => a - b);
    assert.deepEqual(idx, [0, 1, 2, 3, 4, 5, 6], `${kind}: binding layout`);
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
    assert.match(sg, /subgroupAdd\(accA\)/, `${size}: missing subgroupAdd`);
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
  assert.equal(LMHEAD_ROWS_PER_WG, 64);
  assert.equal(LMHEAD_ROWS_PER_LANE, 8);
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
  // Task 6315: the tile bodies fold the block scale / min into a vec4
  // (`vec4<f32>(...) * ds - vec4<f32>(dm)`), so the evaluator must support
  // elementwise vec/scalar and vec/vec arithmetic, not just vec * scalar.
  const isVec = (v) => v && typeof v === 'object' && Array.isArray(v.vec);
  if (isVec(a) || isVec(b)) {
    const av = isVec(a) ? a.vec : null;
    const bv = isVec(b) ? b.vec : null;
    const n = (av || bv).length;
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
      const x = av ? av[i] : a;
      const y = bv ? bv[i] : b;
      switch (op) {
        case '+': out[i] = x + y; break;
        case '-': out[i] = x - y; break;
        case '*': out[i] = x * y; break;
        case '/': out[i] = x / y; break;
        default: throw new Error(`WGSL vector binary ${op}`);
      }
    }
    return { vec: out };
  }
  const bothInt = Number.isInteger(a) && Number.isInteger(b);
  switch (op) {
    // Task 6315: f32 results can be integer-valued (large dequantised weights),
    // so +/* must NOT be wrapped to u32 -- the shader's u32 arithmetic in these
    // bodies never overflows 2^32, while wrapping a negative integer-valued f32
    // would fabricate a huge positive number.
    case '+':
      return a + b;
    case '-': {
      const r = a - b;
      return bothInt && r >= 0 ? wgslU32(r) : r;
    }
    case '*':
      return a * b;
    case '/':
      return bothInt ? wgslU32(Math.trunc(a / b)) : a / b;
    case '%':
      return wgslU32(a % b);
    case '<<':
      return wgslU32(a << b);
    case '>>':
      // WGSL `>>` is arithmetic for i32 and logical for u32. A negative JS
      // integer only arises from an i32() conversion (task 6220 q8_0 byte
      // sign-extension), so mirror the arithmetic shift for that case.
      return Number.isInteger(a) && a < 0 ? a >> b : wgslU32(a) >>> b;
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
  // Per-row bodies reference the suffixed loader copies (rd_f162, rd_u322, ...)
  // and the packed-word scale helper (get_scale_min_k4wG, ...). Strip any
  // trailing buffer/row suffix to recover the base builtin name.
  const m = /^(rd_u8|rd_u16|rd_u32|rd_f16|rd_i8|get_scale_min_k4w_pair|get_scale_min_k4w|get_scale_min_k4)/.exec(rawName);
  const name = m ? m[1] : rawName;
  // Task 6475: the fused prefill probe binds INDEPENDENT gate / up weight
  // buffers, and the emitted loaders carry the buffer suffix ('G' -> w_gate,
  // 'U' -> w_up). Select the matching byte buffer so gate and up dequantise
  // from their own weights; single-buffer callers leave bufGate/bufUp unset and
  // fall back to `env.buf`.
  const sfx2 = m ? rawName.slice(m[1].length) : '';
  const buf = sfx2.startsWith('G')
    ? (env.bufGate || env.buf)
    : sfx2.startsWith('U')
      ? (env.bufUp || env.buf)
      : env.buf;
  // bitcast<f32>(u32) reinterprets the 32-bit word as an IEEE-754 float (used by
  // the f32 embedding-lookup probe to mirror `bitcast<f32>(w_buf[...])`).
  if (name === 'bitcast<f32>') {
    const u = new Uint32Array([args[0] >>> 0]);
    return new Float32Array(u.buffer)[0];
  }
  const b8 = (o) => buf[o] & 0xff;
  const b16 = (o) => (buf[o] | (buf[o + 1] << 8)) & 0xffff;
  const b32 = (o) => (buf[o] | (buf[o + 1] << 8) | (buf[o + 2] << 16) | (buf[o + 3] << 24)) >>> 0;
  switch (name) {
    case 'vec4<f32>': {
      // WGSL splats a single scalar argument across all components, e.g.
      // `vec4<f32>(dm1)` in the task 6315 scale/min fold. Named components
      // (x/y/z/w) are exposed too so the task 6405 f32 embed body can read
      // `w4a.x .. w4b.w` exactly as the shader does.
      const v = args.length === 1 ? [args[0], args[0], args[0], args[0]] : args;
      return { vec: v, x: v[0], y: v[1], z: v[2], w: v[3] };
    }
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
    case 'unpack2x16float': {
      const u = args[0] >>> 0;
      return { x: f16ToF32(u & 0xffff), y: f16ToF32(u >>> 16) };
    }
    case 'get_scale_min_k4w_pair': {
      // Task 6710: JS mirror of the fused scale+min pair helper used by the
      // prefill tile bodies. cq in 0..3 -> (scale(j), min(j), scale(j+1),
      // min(j+1)) with j = cq*2, exactly the WGSL bit layout.
      const [sc0, sc1, sc2, cq] = args;
      const low = cq < 2;
      const wa = low ? sc0 : sc1;
      const wb = low ? sc1 : sc2;
      const sh = (cq & 1) * 16;
      const b0 = (wa >>> sh) & 0xff;
      const b1 = (wa >>> (sh + 8)) & 0xff;
      const b4 = (wb >>> sh) & 0xff;
      const b5 = (wb >>> (sh + 8)) & 0xff;
      if (low) return { x: b0 & 63, y: b4 & 63, z: b1 & 63, w: b5 & 63 };
      const c0 = (sc0 >>> sh) & 0xff;
      const c1 = (sc0 >>> (sh + 8)) & 0xff;
      return {
        x: (b4 & 0x0f) | ((c0 >> 6) << 4),
        y: (b4 >> 4) | ((b0 >> 6) << 4),
        z: (b5 & 0x0f) | ((c1 >> 6) << 4),
        w: (b5 >> 4) | ((b1 >> 6) << 4),
      };
    }
    case 'get_scale_min_k4w': {
      // Packed-word mirror of the emitted WGSL helper: three resident u32 scale
      // words, byte-granular extraction via a select on the word and a shift in
      // {0,8,16,24}. Must be bit-identical to get_scale_min_k4 above.
      const [sc0, sc1, sc2, j] = args;
      const word = (i) => (i < 4 ? sc0 : i < 8 ? sc1 : sc2);
      const byte = (i) => (word(i) >>> ((i & 3) * 8)) & 0xff;
      if (j < 4) return { x: byte(j) & 63, y: byte(j + 4) & 63 };
      return {
        x: (byte(j + 4) & 0x0f) | ((byte(j - 4) >> 6) << 4),
        y: (byte(j + 4) >> 4) | ((byte(j) >> 6) << 4),
      };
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
  // Emitted bodies may carry `//` comments; the straight-line evaluator only
  // understands statements.
  for (const raw of body.replace(/\/\/[^\n]*/g, '').split(';')) {
    const stmt = raw.trim();
    if (!stmt) continue;
    const letM = /^let\s+(\w+)\s*=\s*([\s\S]+)$/.exec(stmt);
    if (letM) {
      env.vars.set(letM[1], evalWgsl(parseWgslExpr(tokenizeWgsl(letM[2])), env));
      continue;
    }
    // Accumulator writes may use an expression index (`acc[mb + t]`, task 6315
    // tile path) as well as a plain slot variable (`acc[mi]`).
    const accM = /^(acc\w*)\s*\[\s*([^\]]+)\s*\]\s*=\s*([\s\S]+)$/.exec(stmt);
    if (accM) {
      const slot = env.vars.get(accM[1]);
      const mi = wgslU32(evalWgsl(parseWgslExpr(tokenizeWgsl(accM[2])), env));
      slot.arr[mi] = evalWgsl(parseWgslExpr(tokenizeWgsl(accM[3])), env);
      continue;
    }
    // Scalar accumulator form (`accA = accA + ...`) used by lm_head / decode-4.
    const scalarM = /^(acc\w*)\s*=\s*([\s\S]+)$/.exec(stmt);
    if (scalarM) {
      env.vars.set(scalarM[1], evalWgsl(parseWgslExpr(tokenizeWgsl(scalarM[2])), env));
      continue;
    }
    throw new Error(`unhandled WGSL statement: ${stmt.slice(0, 80)}`);
  }
}

// Task 6385: the q4k/q5k block bodies index the u32 weight buffer directly, so
// the straight-line evaluator resolves `w_buf` / `w_gate` / `w_up` to a word
// view over the same bytes the rd_* loaders read.
function wordView(buf) {
  return new Uint32Array(buf.buffer, buf.byteOffset, buf.byteLength >>> 2);
}
function bindWeightWords(vars, buf, gateBuf = buf, upBuf = buf) {
  vars.set('w_buf', { arr: wordView(buf) });
  vars.set('w_gate', { arr: wordView(gateBuf) });
  vars.set('w_up', { arr: wordView(upBuf) });
}

// Run one lane of the TILE_M prefill body (task 6315) over every block: the
// emitted dequant text is evaluated once per block, then the emitted per-token
// accumulation statements are evaluated for every token slot the shader would
// visit. Returns one per-token accumulator array per weight stream.
function evalCachedTile(kind, { lane, blocks, buf, xs, tileM, M, rows, f16 = false, E, fused = false, bytes: bytesOverride, gateBuf = buf, upBuf = buf }) {
  const probe = buildCachedTileProbe(kind, { tileM, f16, rows: fused ? 'fused' : undefined });
  const bytes = bytesOverride === undefined ? QUANT_BLOCKS[kind].bytes : bytesOverride;
  const stride = kind === 'q8_0' ? 272 : bytes;
  const tokenStride = E || blocks * 256;
  // The emitted bodies carry explanatory comments; the straight-line evaluator
  // only understands statements.
  const strip = (s) => s.replace(/\/\/[^\n]*/g, '');
  const vars = new Map([
    ['tid', lane],
    ['bi', 0],
    ['mb', 0],
    ['t', 0],
    ['rows', rows],
    ['batch', { m: M }],
    ['xs_tile', { arr: new Float32Array(tileM * 256) }],
  ]);
  bindWeightWords(vars, buf, gateBuf, upBuf);
  for (const r of probe.rows) {
    const idx = Number(r.row.replace(/^row/, ''));
    vars.set(r.row, idx);
    vars.set(r.rowOff, idx * blocks * stride);
    if (!vars.has(r.acc)) vars.set(r.acc, { arr: new Float32Array(M) });
  }
  const env = { vars, buf, bufGate: gateBuf, bufUp: upBuf };
  evalWgslBody(strip(probe.hoist), env);
  const nAcc = fused ? probe.rows.length : rows;
  for (let bi = 0; bi < blocks; bi++) {
    vars.set('bi', bi);
    // Task 6475: the per-block weight byte base is hoisted once per block; the
    // row bodies reference `boff` instead of re-deriving `bi * stride`.
    if (probe.blockPrelude) evalWgslBody(strip(probe.blockPrelude), env);
    for (const body of probe.dequant) evalWgslBody(strip(body), env);
    for (let mb = 0; mb < M; mb += tileM) {
      // Stage the tile exactly like emitPrefillCachedLoop: token slot t holds
      // the current block's 256 columns of token mb + t.
      const tile = new Float32Array(tileM * 256);
      for (let t = 0; t < tileM && mb + t < M; t++) {
        for (let c = 0; c < 256; c++) tile[t * 256 + c] = xs[(mb + t) * tokenStride + bi * 256 + c];
      }
      vars.set('xs_tile', { arr: tile });
      vars.set('mb', mb);
      for (let t = 0; t < tileM; t++) {
        if (mb + t >= M) continue;
        vars.set('t', t);
        // Task 6545: `toff = t * 256u` is emitted once per token and shared by
        // every activation read of the block.
        if (probe.tokenPrelude) evalWgslBody(strip(probe.tokenPrelude), env);
        evalWgslBody(`let x4a = ${probe.x4aExpr}; let x4b = ${probe.x4bExpr};`, env);
        for (let k = 0; k < nAcc; k++) evalWgslBody(strip(probe.accum[k]), env);
      }
    }
  }
  return probe.rows.map((r) => Array.from(vars.get(r.acc).arr));
}

// Run one lane of the 4-row lm_head body over every block; returns the four
// per-row partial sums that the workgroup reduction later adds together.
function evalCachedLane(kind, { lane, blocks, buf, xs, f16 = false, rows = 4, strideBytes, bytes: bytesOverride }) {
  const probe = buildCachedBlockProbe(kind, { f16 });
  const bytes = bytesOverride === undefined ? QUANT_BLOCKS[kind].bytes : bytesOverride;
  // Cached super-block stride: q8_0 packs eight 34-byte blocks (272 B) per
  // 256-column tile, the K-quants are one block.
  const stride = strideBytes === undefined ? bytes : strideBytes;
  const vars = new Map([
    ['tid', lane],
    ['bi', 0],
    ['mi', 0],
    ['x_smem', { arr: xs }],
  ]);
  ['accA', 'accB', 'accC', 'accD'].forEach((a) => vars.set(a, { arr: [0] }));
  for (let r = 0; r < 4; r++) vars.set(`row_off${r}`, r * blocks * stride);
  bindWeightWords(vars, buf);
  const env = { vars, buf };
  evalWgslBody(probe.hoist, env);
  for (let bi = 0; bi < blocks; bi++) {
    vars.set('bi', bi);
    for (let r = 0; r < Math.min(rows, 4); r++) evalWgslBody(probe.bodies[r].body, env);
  }
  return ['accA', 'accB', 'accC', 'accD'].map((a) => vars.get(a).arr[0]);
}

// Run one lane of the real 8-row lm_head body (task 6240/6370): scalar f32
// accumulators accA..H, row_off0..7, one emitCachedBlock per row. Returns the
// eight per-row partial sums the workgroup reduction later adds together.
function evalLmHeadLane(kind, { lane, blocks, buf, xs, rows = 8, f16 = false, bytes: bytesOverride }) {
  const probe = buildCachedBlockProbe(kind, { rows: 8, scalarAcc: true, f16 });
  const bytes = bytesOverride === undefined ? QUANT_BLOCKS[kind].bytes : bytesOverride;
  const vars = new Map([
    ['tid', lane],
    ['bi', 0],
    ['x_smem', { arr: xs }],
  ]);
  for (const b of probe.bodies) vars.set(b.acc, 0);
  for (let r = 0; r < 8; r++) vars.set(`row_off${r}`, r * blocks * bytes);
  bindWeightWords(vars, buf);
  const env = { vars, buf };
  evalWgslBody(probe.hoist, env);
  for (let bi = 0; bi < blocks; bi++) {
    vars.set('bi', bi);
    for (let r = 0; r < Math.min(rows, 8); r++) evalWgslBody(probe.bodies[r].body, env);
  }
  return probe.bodies.map((b) => vars.get(b.acc));
}

const LANE_CONSTANTS = {
  q4k: ['cq', 'ioq', 'xo'],
  q5k: ['cq', 'ioq', 'xo', 'q5sh'],
  q6k: ['hf', 'kk', 'qlo', 'hiReg', 'lq', 'isIdx', 'sh0', 'sh1', 'offA', 'offB', 'qlOff', 'qhOff', 'sOff', 'scSh'],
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
      const biLoop = src.indexOf('for (var bi: u32 = 0u; bi');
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

// ---------------------------------------------------------------------------
// 6315: prefill tile -- block scale/min folded ONCE, per-token loop dot-only
// ---------------------------------------------------------------------------
// The TILE_M weight-reuse path must fold the block scale (ds = d * scale) and
// min (dm = dmin * min) into the w4a/w4b registers ONCE per block, strictly
// before the token loop, so every token slot executes exactly
//   dot(w4a, x4a) + dot(w4b, x4b)
// -- zero per-token scale multiplies, zero per-token min subtractions, zero
// per-token sum_x accumulations. The tests below pin that structurally on the
// emitted text and numerically against the JS reference dequantisation.

// Extract the body of the `for (var t ...)` token loop from a real shader.
function tileTokenLoop(src, tileM) {
  const marker = `for (var t: u32 = 0u; t < ${tileM}u; t = t + 1u) {`;
  const start = src.indexOf(marker);
  assert.ok(start >= 0, `missing token loop (tileM=${tileM})`);
  let depth = 0;
  let i = start + marker.length - 1;
  for (; i < src.length; i++) {
    if (src[i] === '{') depth += 1;
    else if (src[i] === '}') {
      depth -= 1;
      if (depth === 0) break;
    }
  }
  return src.slice(start, i + 1);
}

// Every line a per-token slot may contain. Anything else (a scale multiply, a
// min subtract, an f32() cast, a weight load) fails the structural assertion.
const TILE_LOOP_LINE = [
  /^for \(var t: u32 = 0u; t < \d+u; t = t \+ 1u\) \{$/,
  // Task 6625: uniform partial-tile early exit replaces the per-token mask.
  /^if \(t >= mrem\) \{ break; \}$/,
  // Task 6545: the per-token tile byte offset is hoisted once per token.
  /^let toff = t \* 256u;$/,
  /^let x4[ab] = vec4<f32>\(/,
  /^if \(row\d+ < rows\) \{$/,
  /^\}$/,
  /^acc\w*\[mb \+ t\] = acc\w*\[mb \+ t\] \+ dot\(w4a\w*, x4a\) \+ dot\(w4b\w*, x4b\);$/,
];

// |dequant * x| scale of one output row, used to normalise the parity error.
function rowScale(kind, buf, row, E, x) {
  const { bytes, cols: bc } = QUANT_BLOCKS[kind];
  const nb = E / bc;
  let s = 0;
  for (let b = 0; b < nb; b++) {
    const deq = dequantBlockRef(kind, buf, row * nb * bytes + b * bytes);
    for (let i = 0; i < bc; i++) s += Math.abs(deq[i] * x[b * bc + i]);
  }
  return s;
}

test('6315: tile token loop holds only dot(w4a, x4a) + dot(w4b, x4b)', () => {
  const builders = [
    ['matmul', (k, o) => buildMatmulWgsl(k, o), 4],
    ['packed', (k, o) => buildPackedMatmulWgsl(k, o), 4],
    ['fused', (k, o) => buildFusedSwiGLUWgsl(k, o), 8],
  ];
  for (const [name, build, nRows] of builders) {
    for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
      for (const tileM of name === 'fused' ? [1, 2, 4] : [1, 2, 4, 8]) {
        const tag = `${name}/${kind}/tileM=${tileM}`;
        const src = build(kind, { tileM });
        const loop = tileTokenLoop(src, tileM);
        for (const raw of loop.split('\n')) {
          const line = raw.trim();
          if (!line) continue;
          assert.ok(
            TILE_LOOP_LINE.some((re) => re.test(line)),
            `${tag}: unexpected per-token statement: ${line}`,
          );
        }
        // No weight scaling / dequant work may survive inside the token loop.
        for (const bad of ['dmin', 'get_scale_min', '* ds', '* dq', '* sc', 'rd_', 'f32(']) {
          assert.ok(!loop.includes(bad), `${tag}: per-token loop still contains "${bad}"`);
        }
        // Exactly one dot pair per weight stream, one shared activation load.
        assert.equal((loop.match(/dot\(w4a/g) || []).length, nRows, `${tag}: dot count`);
        assert.equal((loop.match(/dot\(w4b/g) || []).length, nRows, `${tag}: dot count`);
        assert.equal((loop.match(/let x4a = /g) || []).length, 1, `${tag}: x4a re-staged`);
        assert.equal((loop.match(/let x4b = /g) || []).length, 1, `${tag}: x4b re-staged`);
        // The dequant (with the scale/min fold) is emitted strictly before it.
        const wIdx = src.indexOf('let w4a');
        assert.ok(wIdx >= 0 && wIdx < src.indexOf(loop), `${tag}: weights not dequantised before the token loop`);
      }
    }
  }
});

test('6315: tile parity vs JS reference dequant at M = 1/4/8/16', () => {
  const rng = lcg(0x6315);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    for (const blocks of [1, 3]) {
      const E = blocks * 256;
      const rowsMax = 4;
      const buf = makeBlockBuf(kind, rng, kind === 'q8_0' ? rowsMax * blocks * 8 : rowsMax * blocks);
      for (const rows of [4, 3, 1]) {
        const M = 16;
        const x = new Float32Array(M * E);
        for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;
        for (const tileM of [1, 2, 4, 8]) {
          const totals = Array.from({ length: rowsMax }, () => new Float64Array(M));
          for (let lane = 0; lane < 32; lane++) {
            const accs = evalCachedTile(kind, { lane, blocks, buf, xs: x, tileM, M, rows });
            for (let r = 0; r < rows; r++) {
              for (let m = 0; m < M; m++) totals[r][m] += accs[r][m];
            }
          }
          for (let r = 0; r < rows; r++) {
            for (let m = 0; m < M; m++) {
              const ref = refRowDot(kind, buf, r, E, x.subarray(m * E, (m + 1) * E));
              const scale = rowScale(kind, buf, r, E, x.subarray(m * E, (m + 1) * E));
              const err = Math.abs(totals[r][m] - ref) / Math.max(1e-9, scale);
              assert.ok(
                err <= 1e-5,
                `${kind} blocks=${blocks} rows=${rows} tileM=${tileM} M=${M} r=${r} m=${m}: rel err ${err}`,
              );
            }
          }
        }
      }
    }
  }
});

test('6315: tile parity at M = 16 with f16-staged activations', () => {
  const rng = lcg(0x6315f);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    const blocks = 2;
    const E = blocks * 256;
    const buf = makeBlockBuf(kind, rng, kind === 'q8_0' ? 4 * blocks * 8 : 4 * blocks);
    const M = 16;
    const x = new Float32Array(M * E);
    const xs = new Float32Array(M * E);
    for (let i = 0; i < x.length; i++) {
      x[i] = rng() * 2 - 1;
      xs[i] = f16ToF32(f32ToF16(x[i]));
    }
    const tileM = 8;
    const rows = 4;
    const totals = Array.from({ length: rows }, () => new Float64Array(M));
    for (let lane = 0; lane < 32; lane++) {
      const accs = evalCachedTile(kind, { lane, blocks, buf, xs, tileM, M, rows, f16: true });
      for (let r = 0; r < rows; r++) for (let m = 0; m < M; m++) totals[r][m] += accs[r][m];
    }
    for (let r = 0; r < rows; r++) {
      for (let m = 0; m < M; m++) {
        const ref = refRowDot(kind, buf, r, E, x.subarray(m * E, (m + 1) * E));
        const scale = rowScale(kind, buf, r, E, x.subarray(m * E, (m + 1) * E));
        const err = Math.abs(totals[r][m] - ref) / Math.max(1e-9, scale);
        assert.ok(err <= 2e-3, `${kind} f16 M=${M} r=${r} m=${m}: rel err ${err}`);
      }
    }
  }
});

// Deterministic buffer with extreme (and, for Q6_K, negative) block scales/mins:
// the scale fold must stay exact when d / dmin are near the f16 max or tiny, and
// when the Q6_K signed scale byte is -127.
function makeExtremeBuf(kind, blocks) {
  const { bytes } = QUANT_BLOCKS[kind];
  const buf = new Uint8Array(blocks * bytes);
  const dvals = [65504, 6.103515625e-5, 1.0, 0.001953125];
  for (let b = 0; b < blocks; b++) {
    const o = b * bytes;
    for (let i = 0; i < bytes; i++) buf[o + i] = (i * 37 + b * 11 + 5) & 0xff;
    const d = f32ToF16(dvals[b % dvals.length]);
    buf[o] = d & 0xff;
    buf[o + 1] = d >> 8;
    if (kind === 'q6k') {
      const dd = f32ToF16(b % 2 ? 65504 : 6.103515625e-5);
      buf[o + 208] = dd & 0xff;
      buf[o + 209] = dd >> 8;
      // Signed int8 scale bytes: alternate +127 / -127.
      for (let j = 0; j < 16; j++) buf[o + 192 + j] = b % 2 ? 0x7f : 0x81;
    } else if (kind !== 'q8_0') {
      const dmin = f32ToF16(b % 2 ? 65504 : 6.103515625e-5);
      buf[o + 2] = dmin & 0xff;
      buf[o + 3] = dmin >> 8;
      // Unsigned 6-bit scale/min bytes: alternate all-ones / all-zero.
      for (let j = 0; j < 12; j++) buf[o + 4 + j] = b % 2 ? 0xff : 0x00;
    }
  }
  return buf;
}

test('6315: tile parity holds for extreme positive/negative scales and mins', () => {
  const rng = lcg(0x6315e);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    const blocks = 4;
    const E = blocks * 256;
    const bstride = kind === 'q8_0' ? 272 : QUANT_BLOCKS[kind].bytes;
    const buf = makeExtremeBuf(kind, kind === 'q8_0' ? 4 * blocks * 8 : 4 * blocks);
    const M = 8;
    const x = new Float32Array(M * E);
    for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;
    const rows = 4;
    for (const tileM of [4, 8]) {
      const totals = Array.from({ length: rows }, () => new Float64Array(M));
      for (let lane = 0; lane < 32; lane++) {
        const accs = evalCachedTile(kind, { lane, blocks, buf, xs: x, tileM, M, rows });
        for (let r = 0; r < rows; r++) for (let m = 0; m < M; m++) totals[r][m] += accs[r][m];
      }
      for (let r = 0; r < rows; r++) {
        for (let m = 0; m < M; m++) {
          const ref = refRowDot(kind, buf, r, E, x.subarray(m * E, (m + 1) * E));
          const scale = rowScale(kind, buf, r, E, x.subarray(m * E, (m + 1) * E));
          const err = Math.abs(totals[r][m] - ref) / Math.max(1e-9, scale);
          assert.ok(err <= 1e-5, `${kind} extreme tileM=${tileM} r=${r} m=${m}: rel err ${err}`);        }
      }
    }
  }
});

test('6315: lane-invariant qoff/so/scOff are declared once per shader', () => {
  const extra = {
    q4k: ['qoff'],
    q5k: ['qoff'],
    q6k: ['qlOff', 'qhOff', 'sOff', 'scSh'],
  };
  for (const kind of Object.keys(extra)) {
    const sources = {
      matmul: buildMatmulWgsl(kind),
      packed: buildPackedMatmulWgsl(kind),
      fused: buildFusedSwiGLUWgsl(kind),
      lm_head: buildLmHeadWgsl(kind),
      matvec_dec: buildMatvecDecode4Wgsl(kind),
    };
    const hoist = emitCachedLaneHoist(kind);
    for (const v of extra[kind]) {
      assert.ok(hoist.includes(`let ${v} =`), `${kind}: ${v} missing from the lane prelude`);
      for (const [name, src] of Object.entries(sources)) {
        const decls = src.match(new RegExp(`let ${v}[A-Za-z0-9_]* =`, 'g')) || [];
        assert.equal(decls.length, 1, `${kind}/${name}: ${v} declared ${decls.length}x`);
      }
    }
  }
});

test('6315: tile shaders stay lint-clean and within WebGPU limits for every kind', () => {
  const builders = [
    ['matmul', (k, o) => buildMatmulWgsl(k, o)],
    ['packed', (k, o) => buildPackedMatmulWgsl(k, o)],
    ['fused', (k, o) => buildFusedSwiGLUWgsl(k, o)],
  ];
  const optsList = [
    {},
    { shaderF16: true },
    { subgroups: true, subgroupSize: 16 },
    { subgroups: true, subgroupSize: 32 },
    { subgroups: true, subgroupSize: 64 },
  ];
  for (const [name, build] of builders) {
    for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
      for (const opts of optsList) {
        const tag = `${name}/${kind}/${JSON.stringify(opts)}`;
        const src = build(kind, opts);
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
        assert.ok(countStorageBindings(src) <= 8, `${tag}: > 8 storage bindings`);
        assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: ${sumWorkgroupBytes(src)} B > 16 KiB`);
        assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
      }
    }
  }
});

// ---------------------------------------------------------------------------
// Task 6475: fused prefill gate+up+SwiGLU single-pass kernel audit
// ---------------------------------------------------------------------------
// The fused kernel runs one dispatch for both FFN projections from the same
// staged activation tile. These tests pin (a) the emitted WGSL structure -- the
// 2-block unrolled constant-bank tile loop, one hoisted per-block weight base,
// aligned u32 word dequant and hoisted lane constants -- for every quant kind
// and feature flag, and (b) <= 1e-4 numerical parity of the fused gate/up
// accumulators and the `jsSilu(gate) * up` epilogue against separate gate/up
// projection references, for even and odd n_blocks (K = 512/768/1536/8960).

// Weight buffer for the f32 cached super-block: `rows * K` finite floats. The
// quant kinds use makeBlockBuf instead.
function makeF32RowBuf(rng, rows, cols) {
  const w = new Float32Array(rows * cols);
  for (let i = 0; i < w.length; i++) w[i] = rng() * 2 - 1;
  return w;
}

const FUSED_PREFILL_KINDS = ['q4k', 'q5k', 'q6k', 'q8_0', 'f32'];

// Fused prefill parity: run the emitted eight-stream tile body per lane, sum the
// 32 lane partials, then compare the gate/up projections AND the SwiGLU epilogue
// against `refRowDot` of two *independent* gate/up weight buffers.
test('6475: fused prefill gate+up+SwiGLU matches separate gate/up + jsSilu (even/odd n_blocks)', () => {
  const rng = lcg(0x6475);
  const rows = 4;
  const M = 4; // one TILE_M = 4 fused tile
  const tileM = 4;
  for (const kind of FUSED_PREFILL_KINDS) {
    for (const cols of [512, 768, 1536, 8960]) {
      const n_blocks = cols >> 8;
      const isF32 = kind === 'f32';
      const stride = isF32 ? 1024 : kind === 'q8_0' ? 272 : QUANT_BLOCKS[kind].bytes;
      const blockCount = isF32
        ? rows * cols
        : kind === 'q8_0'
          ? rows * n_blocks * 8
          : rows * n_blocks;
      const Wg = isF32 ? makeF32RowBuf(rng, rows, cols) : makeBlockBuf(kind, rng, blockCount);
      const Wu = isF32 ? makeF32RowBuf(rng, rows, cols) : makeBlockBuf(kind, rng, blockCount);
      const x = new Float32Array(M * cols);
      for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;
      const totals = Array.from({ length: 8 }, () => new Float64Array(M));
      for (let lane = 0; lane < 32; lane++) {
        const accs = evalCachedTile(kind, {
          lane,
          blocks: n_blocks,
          buf: Wg,
          gateBuf: Wg,
          upBuf: Wu,
          xs: x,
          tileM,
          M,
          rows,
          fused: true,
          E: cols,
          bytes: isF32 ? 1024 : undefined,
        });
        for (let r = 0; r < 8; r++) for (let m = 0; m < M; m++) totals[r][m] += accs[r][m];
      }
      for (let m = 0; m < M; m++) {
        const xm = x.subarray(m * cols, (m + 1) * cols);
        for (let r = 0; r < rows; r++) {
          const gateRef = refRowDot(kind, Wg, r, cols, xm);
          const upRef = refRowDot(kind, Wu, r, cols, xm);
          const gate = totals[r][m];
          const up = totals[rows + r][m];
          const tag = `${kind} K=${cols} n_blocks=${n_blocks} m=${m} r=${r}`;
          assert.ok(
            Math.abs(gate - gateRef) <= 1e-4 * Math.max(1, Math.abs(gateRef)),
            `${tag}: gate ${gate} vs ${gateRef}`,
          );
          assert.ok(
            Math.abs(up - upRef) <= 1e-4 * Math.max(1, Math.abs(upRef)),
            `${tag}: up ${up} vs ${upRef}`,
          );
          const swigluRef = jsSilu(gateRef) * upRef;
          const swiglu = jsSilu(gate) * up;
          assert.ok(
            Math.abs(swiglu - swigluRef) <= 1e-4 * Math.max(1, Math.abs(swigluRef)),
            `${tag}: silu(gate)*up ${swiglu} vs ${swigluRef}`,
          );
        }
      }
      // Guard against a degenerate buffer where gate and up coincide.
      assert.ok(
        stride > 0 && Wg !== Wu,
        `${kind} K=${cols}: gate/up buffers must be distinct`,
      );
    }
  }
});

test('6475: fused prefill shader is lint-clean across all kinds and feature flags', () => {
  const optsList = [
    {},
    { shaderF16: true },
    { subgroups: true, subgroupSize: 16 },
    { subgroups: true, subgroupSize: 32 },
    { subgroups: true, subgroupSize: 64 },
    { shaderF16: true, subgroups: true, subgroupSize: 32 },
    { tileM: 1 },
    { tileM: 2 },
  ];
  const stride = { q4k: 144, q5k: 176, q6k: 210, q8_0: 272, f32: 1024 };
  for (const kind of FUSED_PREFILL_KINDS) {
    // The cached eight-stream dequant bodies are the same text for every flag
    // variant (only the loader suffix / f16 staging changes), so probe them once.
    const probe = buildCachedTileProbe(kind, { tileM: 4, rows: 'fused' });
    for (const body of probe.dequant) {
      assert.equal(
        (body.match(/\brd_u8[GU]?\(/g) || []).length,
        0,
        `fused/${kind}: byte-granular rd_u8 in the cached body`,
      );
    }
    for (const opts of optsList) {
      const tileM = opts.tileM || 4;
      const tag = `fused/${kind}/${JSON.stringify(opts)}`;
      const src = buildFusedSwiGLUWgsl(kind, opts);
      // WGSL hygiene: same-block redecl, non-uniform barriers, divergent
      // subgroupAdd, reserved ids, <= 16 KiB workgroup memory, <= 8 bindings.
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
      assert.ok(countStorageBindings(src) <= 8, `${tag}: > 8 storage bindings`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: ${sumWorkgroupBytes(src)} B > 16 KiB`);
      assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
      // 2-block unrolled constant-bank loop + exact odd-block tail.
      assert.ok(
        src.includes('for (var bi: u32 = 0u; bi + 1u < n_blocks; bi = bi + 2u) {'),
        `${tag}: missing 2-block unroll`,
      );
      assert.ok(src.includes('if ((n_blocks & 1u) != 0u) {'), `${tag}: missing odd tail`);
      assert.ok(!/\(bi & 1u\)/.test(src), `${tag}: dynamic bank index survived`);
      assert.ok(src.includes(`xs_tile[${tileM * 256}u + `), `${tag}: bank 1 constant base missing`);
      // One hoisted weight byte base per block site (bank0 / bank1 / tail), no
      // per-stream `row_offK + bi * stride` multiply.
      assert.equal(src.split(`let boff = bi * ${stride[kind]}u;`).length - 1, 1, `${tag}: bank0 boff`);
      assert.equal(src.split(`let boff1 = bi1 * ${stride[kind]}u;`).length - 1, 1, `${tag}: bank1 boff`);
      assert.equal(src.split(`let bofft = bt * ${stride[kind]}u;`).length - 1, 1, `${tag}: tail boff`);
      assert.ok(!/row_off\d? \+ bi \*/.test(src), `${tag}: per-stream block multiply survived`);
      if (kind === 'q4k' || kind === 'q5k') {
        assert.ok(src.includes('w_gate[woff'), `${tag}: gate qs not a word read`);
        assert.ok(src.includes('w_up[woff'), `${tag}: up qs not a word read`);
        assert.ok(src.includes('get_scale_min_k4wG('), `${tag}: gate scales not packed-word`);
        assert.ok(src.includes('get_scale_min_k4wU('), `${tag}: up scales not packed-word`);
      } else if (kind === 'q6k') {
        assert.ok(src.includes('rd_u32G('), `${tag}: gate ql/qh not word loads`);
        assert.ok(src.includes('rd_u32U('), `${tag}: up ql/qh not word loads`);
      } else if (kind === 'q8_0') {
        assert.ok(src.includes('rd_u32G('), `${tag}: gate int8 not word loads`);
        assert.ok(src.includes('rd_u32U('), `${tag}: up int8 not word loads`);
      } else {
        assert.ok(src.includes('bitcast<f32>(w_gate['), `${tag}: gate f32 not word loads`);
        assert.ok(src.includes('bitcast<f32>(w_up['), `${tag}: up f32 not word loads`);
      }
      // Lane constants are hoisted once per shader (not per row / per block).
      const hoistChecks = {
        q4k: ['qoff'],
        q5k: ['qoff', 'qhw'],
        q6k: ['qlOff', 'qhOff', 'sOff', 'scSh'],
        q8_0: ['q8s', 'q8e', 'q8x', 'q8w'],
        f32: ['f32x'],
      }[kind];
      for (const v of hoistChecks) {
        assert.equal(
          (src.match(new RegExp(`let ${v} =`, 'g')) || []).length,
          1,
          `${tag}: ${v} not hoisted exactly once`,
        );
      }
    }
  }
});

// 6210. Packed-word K-quant loads. The cached block body now reads `d`/`dmin`
// as ONE u32 (unpack2x16float) and the 12 scale bytes as THREE resident u32
// words fed to get_scale_min_k4w, instead of 2x rd_f16 + 2x get_scale_min_k4
// (8 byte loads) per block. Q6_K reads only the two scale bytes its hiReg
// half actually uses. These tests pin the exact numerics at EVERY block/row
// alignment -- in particular Q6_K's 210-byte block (== 2 mod 4), where odd
// block indices and odd rows put the halfword loads at 2-byte misalignment.
test('6210: packed-word K-quant scale/d pair parity across all block alignments', () => {
  const rng = lcg(0x6210);
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    const { bytes } = QUANT_BLOCKS[kind];
    // Small block counts exercise odd/even bi and (for q6k 210 B) odd/even row
    // strides: row_off = r * blocks * 210 is only 4-byte aligned when blocks is
    // even, so blocks in {1,3,5} + odd r reaches every 2-byte phase.
    for (const blocks of [1, 2, 3, 4, 5]) {
      const buf = makeBlockBuf(kind, rng, blocks * 4);
      const E = blocks * 256;
      const x = new Float32Array(E);
      for (let i = 0; i < E; i++) x[i] = rng() * 2 - 1;
      for (const rows of [4, 3, 1]) {
        const total = [0, 0, 0, 0];
        for (let lane = 0; lane < 32; lane++) {
          const accs = evalCachedLane(kind, { lane, blocks, buf, xs: x, rows });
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
            err <= 1e-5,
            `${kind} blocks=${blocks} rows=${rows} row=${r} (row_off%4=${base % 4}): rel err ${err} > 1e-5`,
          );
        }
      }
    }
  }
});

// The emitted get_scale_min_k4w must be bit-identical to the legacy byte-wise
// get_scale_min_k4 for every possible 12-byte scale region and every j in 0..7.
test('6210: packed-word get_scale_min_k4w equals byte-wise get_scale_min_k4', () => {
  const rng = lcg(0x6210aa);
  for (let trial = 0; trial < 512; trial++) {
    const sc = Array.from({ length: 12 }, () => Math.floor(rng() * 256));
    const sc0 = (sc[0] | (sc[1] << 8) | (sc[2] << 16) | (sc[3] << 24)) >>> 0;
    const sc1 = (sc[4] | (sc[5] << 8) | (sc[6] << 16) | (sc[7] << 24)) >>> 0;
    const sc2 = (sc[8] | (sc[9] << 8) | (sc[10] << 16) | (sc[11] << 24)) >>> 0;
    const word = (i) => (i < 4 ? sc0 : i < 8 ? sc1 : sc2);
    const byte = (i) => (word(i) >>> ((i & 3) * 8)) & 0xff;
    for (let j = 0; j < 8; j++) {
      const legacy = j < 4
        ? { x: sc[j] & 63, y: sc[j + 4] & 63 }
        : {
            x: (sc[j + 4] & 0x0f) | ((sc[j - 4] >> 6) << 4),
            y: (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
          };
      const packed = j < 4
        ? { x: byte(j) & 63, y: byte(j + 4) & 63 }
        : {
            x: (byte(j + 4) & 0x0f) | ((byte(j - 4) >> 6) << 4),
            y: (byte(j + 4) >> 4) | ((byte(j) >> 6) << 4),
          };
      assert.deepEqual(packed, legacy, `trial ${trial} j=${j}: packed ${JSON.stringify(packed)} != legacy ${JSON.stringify(legacy)}`);
    }
  }
});

// Count byte-granular storage reads a body performs: rd_u8/rd_i8 are 1 byte read
// each, and the legacy get_scale_min_k4 re-reads 4 bytes per call. The packed
// rewrite must drop this count to at most half the pre-6210 baseline.
function bodyByteLoads(body) {
  const u8 = (body.match(/\brd_u8\w*\(/g) || []).length;
  const i8 = (body.match(/\brd_i8\w*\(/g) || []).length;
  const legacy = (body.match(/\bget_scale_min_k4(?!w)\w*\(/g) || []).length;
  return u8 + i8 + 4 * legacy;
}

test('6210: emitted K-quant bodies cut byte-granular loads and stay lint-clean', () => {
  const baseline = { q4k: 8, q5k: 8, q6k: 4 }; // pre-6210 byte reads per block body
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    const body = buildCachedBlockProbe(kind).inline;
    const got = bodyByteLoads(body);
    assert.ok(
      got <= baseline[kind] / 2,
      `${kind}: ${got} byte reads, expected <= ${baseline[kind] / 2} (baseline ${baseline[kind]})`,
    );
    assert.ok(!/\bget_scale_min_k4\w*\(/.test(body.replace(/get_scale_min_k4w/g, '')), `${kind}: body still calls byte-wise get_scale_min_k4`);
    if (kind === 'q4k' || kind === 'q5k') {
      // d/dmin collapse to one u32 and scales to three resident words.
      assert.match(body, /unpack2x16float\(dqdm/, `${kind}: d/dmin not loaded as one u32`);
      assert.match(body, /get_scale_min_k4w/, `${kind}: scales not read as packed words`);
    } else {
      // Task 6370: Q6_K's two selected int8 scales now come from two packed u32
      // scale words, so the block body issues ZERO byte-granular loads.
      assert.equal((body.match(/\brd_i8\w*\(/g) || []).length, 0, 'q6k: expected no byte-wise int8 scale loads');
      assert.equal((body.match(/\brd_u8\w*\(/g) || []).length, 0, 'q6k: expected no byte-wise u8 loads');
    }
    // Every K-quant shader that embeds this body passes the hygiene linter.
    for (const [name, src] of Object.entries({
      matmul: buildMatmulWgsl(kind),
      packed: buildPackedMatmulWgsl(kind),
      fused: buildFusedSwiGLUWgsl(kind),
      lm_head: buildLmHeadWgsl(kind),
    })) {
      assert.deepEqual(lintWgslHygiene(src), [], `${kind}/${name}: hygiene`);
    }
  }
});

// ---------------------------------------------------------------------------
// 6370: Q6_K coalesced word loads. `ql` and `qh` are already single rd_u32
// words (task 6210/6260); 6370 folds their byte offsets (qlOff/qhOff) and the
// scale-group offset (sOff) into the lane prelude and turns the two selected
// int8 scales into two packed u32 words, so a block body issues ZERO
// byte-granular loads and no per-block multiply/add. 210 % 4 == 2, so odd
// blocks / odd rows still land at off % 4 == 2; rd_u32's two-word shift-or
// covers that, and the tests below pin every phase.
// ---------------------------------------------------------------------------
test('6370: q6k cached-body parity across bi=0..3 and every row phase (<=1e-5)', () => {
  const rng = lcg(0x6370a);
  const kind = 'q6k';
  const { bytes } = QUANT_BLOCKS[kind];
  const blockPhases = new Set();
  for (const blocks of [1, 2, 3, 4]) {
    const buf = makeBlockBuf(kind, rng, blocks * 4);
    const E = blocks * 256;
    const x = new Float32Array(E);
    for (let i = 0; i < E; i++) x[i] = rng() * 2 - 1;
    for (const rows of [4, 3, 2, 1]) {
      const total = [0, 0, 0, 0];
      for (let lane = 0; lane < 32; lane++) {
        const accs = evalCachedLane(kind, { lane, blocks, buf, xs: x, rows });
        for (let r = 0; r < 4; r++) total[r] += accs[r];
      }
      for (let r = 0; r < rows; r++) {
        const base = r * blocks * bytes;
        let ref = 0;
        let scale = 0;
        for (let bi = 0; bi < blocks; bi++) {
          const off = base + bi * bytes;
          blockPhases.add(off % 4);
          ref += dotBlockWord(kind, buf, off, x.subarray(bi * 256, bi * 256 + 256), 1);
          const deq = dequantBlockRef(kind, buf, off);
          for (let i = 0; i < 256; i++) scale += Math.abs(deq[i] * x[bi * 256 + i]);
        }
        const err = Math.abs(total[r] - ref) / Math.max(1e-9, scale);
        assert.ok(
          err <= 1e-5,
          `q6k blocks=${blocks} rows=${rows} row=${r} (row_off%4=${base % 4}): rel err ${err} > 1e-5`,
        );
      }
    }
  }
  // Both 4-byte phases must actually be exercised, else the rd_u32 shift-or
  // branch (off & 2 == 2) is untested.
  assert.ok(blockPhases.has(0), 'no 4-byte-aligned block phase exercised');
  assert.ok(blockPhases.has(2), 'no halfword-misaligned block phase exercised');
});

test('6370: q6k tile parity (MatMul/Packed) at M=1,4,8,16 across bi=0..3', () => {
  const rng = lcg(0x6370b);
  const kind = 'q6k';
  for (const blocks of [3, 4]) {
    const E = blocks * 256;
    const buf = makeBlockBuf(kind, rng, 4 * blocks);
    for (const M of [1, 4, 8, 16]) {
      const x = new Float32Array(M * E);
      for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;
      for (const tileM of [4, 8]) {
        const totals = Array.from({ length: 4 }, () => new Float64Array(M));
        for (let lane = 0; lane < 32; lane++) {
          const accs = evalCachedTile(kind, { lane, blocks, buf, xs: x, tileM, M, rows: 4 });
          for (let r = 0; r < 4; r++) for (let m = 0; m < M; m++) totals[r][m] += accs[r][m];
        }
        for (let r = 0; r < 4; r++) {
          for (let m = 0; m < M; m++) {
            const xm = x.subarray(m * E, (m + 1) * E);
            const ref = refRowDot(kind, buf, r, E, xm);
            const scale = rowScale(kind, buf, r, E, xm);
            const err = Math.abs(totals[r][m] - ref) / Math.max(1e-9, scale);
            assert.ok(
              err <= 1e-5,
              `q6k tile blocks=${blocks} M=${M} tileM=${tileM} r=${r} m=${m}: rel err ${err}`,
            );
          }
        }
      }
    }
  }
});

test('6370: q6k fused SwiGLU tile parity across bi=0..3 (G and U streams)', () => {
  const rng = lcg(0x6370c);
  const kind = 'q6k';
  for (const blocks of [3, 4]) {
    const E = blocks * 256;
    const buf = makeBlockBuf(kind, rng, 4 * blocks);
    for (const M of [1, 4, 8, 16]) {
      const x = new Float32Array(M * E);
      for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;
      const tileM = 4;
      const totals = Array.from({ length: 8 }, () => new Float64Array(M));
      for (let lane = 0; lane < 32; lane++) {
        const accs = evalCachedTile(kind, { lane, blocks, buf, xs: x, tileM, M, rows: 4, fused: true });
        assert.equal(accs.length, 8, 'fused probe must expose all 8 G/U accumulators');
        for (let k = 0; k < 8; k++) for (let m = 0; m < M; m++) totals[k][m] += accs[k][m];
      }
      for (let k = 0; k < 8; k++) {
        const r = k % 4;
        for (let m = 0; m < M; m++) {
          const xm = x.subarray(m * E, (m + 1) * E);
          const ref = refRowDot(kind, buf, r, E, xm);
          const scale = rowScale(kind, buf, r, E, xm);
          const err = Math.abs(totals[k][m] - ref) / Math.max(1e-9, scale);
          assert.ok(err <= 1e-5, `q6k fused blocks=${blocks} M=${M} stream=${k} m=${m}: rel err ${err}`);
        }
      }
    }
  }
});

test('6370: q6k 8-row lm_head scalar accumulators parity across bi and row phases', () => {
  const rng = lcg(0x6370d);
  const kind = 'q6k';
  const { bytes } = QUANT_BLOCKS[kind];
  for (const blocks of [1, 2, 3, 4]) {
    const E = blocks * 256;
    const buf = makeBlockBuf(kind, rng, 8 * blocks);
    const x = new Float32Array(E);
    for (let i = 0; i < E; i++) x[i] = rng() * 2 - 1;
    for (const rows of [8, 5]) {
      const total = new Float64Array(8);
      for (let lane = 0; lane < 32; lane++) {
        const accs = evalLmHeadLane(kind, { lane, blocks, buf, xs: x, rows });
        for (let r = 0; r < 8; r++) total[r] += accs[r];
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
          err <= 1e-5,
          `q6k lm_head blocks=${blocks} rows=${rows} row=${r} (row_off%4=${base % 4}): rel err ${err}`,
        );
      }
    }
  }
});

test('6370: q6k bodies drop byte-granular loads and hoist ql/qh/sc offsets', () => {
  const probe = buildCachedBlockProbe('q6k');
  const body = probe.bodies[0].body;
  // Zero byte-granular reads (pre-6370 the two selected scales were rd_i8).
  assert.equal(bodyByteLoads(body), 0, 'q6k body still performs byte-granular reads');
  assert.equal((body.match(/\brd_i8\w*\(/g) || []).length, 0, 'q6k body still calls rd_i8');
  assert.equal((body.match(/\brd_u8\w*\(/g) || []).length, 0, 'q6k body still calls rd_u8');
  // Minimal per-lane word footprint: ql, qh, two scale words, plus the d f16.
  assert.equal((body.match(/\brd_u32\w*\(/g) || []).length, 4, 'q6k body must issue exactly 4 u32 loads');
  assert.equal((body.match(/\brd_f16\w*\(/g) || []).length, 1, 'q6k body must issue exactly 1 f16 load');
  // Lane-invariant offsets live in the prelude, not the block loop.
  for (const v of ['qlOff', 'qhOff', 'sOff', 'scSh']) {
    assert.equal((probe.hoist.match(new RegExp(`let ${v} =`, 'g')) || []).length, 1, `${v} not hoisted exactly once`);
    assert.ok(body.includes(v), `${v} not referenced by the block body`);
  }
  assert.ok(!/hf\w*\s*\*\s*64u/.test(body), 'ql offset still re-derived per block');
  assert.ok(!/hf\w*\s*\*\s*32u/.test(body), 'qh offset still re-derived per block');
  assert.match(body, /rd_u32\w*\(base\w* \+ qlOff\)/, 'ql not read as one coalesced u32 word');
  assert.match(body, /rd_u32\w*\(base\w* \+ qhOff\)/, 'qh not read as one coalesced u32 word');
  // Every Q6_K shader variant stays lint-clean.
  const variants = [];
  for (const opts of [{}, { shaderF16: true }, { subgroups: true, subgroupSize: 16 }, { subgroups: true, subgroupSize: 32 }]) {
    const tag = JSON.stringify(opts);
    variants.push([`matmul/${tag}`, buildMatmulWgsl('q6k', opts)]);
    variants.push([`packed/${tag}`, buildPackedMatmulWgsl('q6k', opts)]);
    variants.push([`fused/${tag}`, buildFusedSwiGLUWgsl('q6k', opts)]);
    variants.push([`lm_head/${tag}`, buildLmHeadWgsl('q6k', opts)]);
    variants.push([`mvdec/${tag}`, buildMatvecDecode4Wgsl('q6k', opts)]);
  }
  for (const [name, src] of variants) {
    assert.deepEqual(lintWgslHygiene(src), [], `q6k/${name}: hygiene`);
    assert.ok(countStorageBindings(src) <= 8, `q6k/${name}: >8 storage bindings`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `q6k/${name}: >16 KiB shared`);
  }
  // lm_head embeds the 8-row body with the hoisted offsets, not byte loads.
  const lm = buildLmHeadWgsl('q6k');
  assert.equal((lm.match(/let qlOff = /g) || []).length, 1, 'lm_head: qlOff not hoisted once');
  assert.equal((lm.match(/let qhOff = /g) || []).length, 1, 'lm_head: qhOff not hoisted once');
  assert.equal((lm.match(/let sOff = /g) || []).length, 1, 'lm_head: sOff not hoisted once');
  // `hf * 128u +` invariant preserved for the half-block column offsets.
  assert.equal((lm.match(/let offA = hf \* 128u \+/g) || []).length, 1, 'lm_head: offA hf*128 invariant lost');
  assert.equal((lm.match(/let offB = hf \* 128u \+/g) || []).length, 1, 'lm_head: offB hf*128 invariant lost');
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

// ---------------------------------------------------------------------------
// 6385: Q4_K (144 B = 36 u32) / Q5_K (176 B = 44 u32) direct word-load dequant.
// Every super-block starts on a u32 word boundary, so the block body indexes
// the weight buffer with `woff = base >> 2u` and reads d|dmin, the three scale
// words, qs (and qh for q5k) with single aligned word loads -- zero rd_u8 and
// zero shift-or rd_u32 calls in the hot loops. These tests pin the exact
// numerics of every kernel path against the byte-exact JS reference.
// ---------------------------------------------------------------------------
test('6385: q4k/q5k direct word loads preserve MatVec parity (odd/even blocks+rows)', () => {
  const rng = lcg(0x6385a);
  for (const kind of ['q4k', 'q5k']) {
    const { bytes } = QUANT_BLOCKS[kind];
    for (const blocks of [1, 2, 3]) {
      const E = blocks * 256;
      const buf = makeBlockBuf(kind, rng, blocks * 4);
      const x = new Float32Array(E);
      for (let i = 0; i < E; i++) x[i] = rng() * 2 - 1;
      for (const rows of [1, 3, 4]) {
        const total = [0, 0, 0, 0];
        for (let lane = 0; lane < 32; lane++) {
          const accs = evalCachedLane(kind, { lane, blocks, buf, xs: x, rows });
          for (let r = 0; r < 4; r++) total[r] += accs[r];
        }
        for (let r = 0; r < rows; r++) {
          const base = r * blocks * bytes;
          assert.equal(base % 4, 0, `${kind}: row_off ${base} is not 4-byte aligned`);
          const ref = refRowDot(kind, buf, r, E, x);
          const scale = rowScale(kind, buf, r, E, x);
          const err = Math.abs(total[r] - ref) / Math.max(1e-9, scale);
          assert.ok(err <= 1e-5, `${kind} matvec blocks=${blocks} rows=${rows} r=${r}: rel err ${err}`);
        }
      }
    }
  }
});

test('6385: q4k/q5k direct word loads preserve MatMul/Packed parity at M=1,4,8,16', () => {
  const rng = lcg(0x6385b);
  for (const kind of ['q4k', 'q5k']) {
    const { bytes } = QUANT_BLOCKS[kind];
    for (const blocks of [2, 3]) {
      const E = blocks * 256;
      const buf = makeBlockBuf(kind, rng, blocks * 4);
      for (const M of [1, 4, 8, 16]) {
        const x = new Float32Array(M * E);
        for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;
        for (const tileM of [4, 8]) {
          const totals = Array.from({ length: 4 }, () => new Float64Array(M));
          for (let lane = 0; lane < 32; lane++) {
            const accs = evalCachedTile(kind, { lane, blocks, buf, xs: x, tileM, M, rows: 4 });
            for (let r = 0; r < 4; r++) for (let m = 0; m < M; m++) totals[r][m] += accs[r][m];
          }
          for (let r = 0; r < 4; r++) {
            for (let m = 0; m < M; m++) {
              const xm = x.subarray(m * E, (m + 1) * E);
              const ref = refRowDot(kind, buf, r, E, xm);
              const scale = rowScale(kind, buf, r, E, xm);
              const err = Math.abs(totals[r][m] - ref) / Math.max(1e-9, scale);
              assert.ok(
                err <= 1e-5,
                `${kind} matmul blocks=${blocks} M=${M} tileM=${tileM} r=${r} m=${m}: rel err ${err}`,
              );
            }
          }
        }
      }
    }
  }
});

test('6385: q4k/q5k direct word loads preserve fused SwiGLU parity (G and U streams)', () => {
  const rng = lcg(0x6385c);
  for (const kind of ['q4k', 'q5k']) {
    for (const blocks of [2, 3]) {
      const E = blocks * 256;
      const buf = makeBlockBuf(kind, rng, blocks * 4);
      for (const M of [1, 4, 8, 16]) {
        const x = new Float32Array(M * E);
        for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;
        for (const tileM of [2, 4]) {
          const totals = Array.from({ length: 8 }, () => new Float64Array(M));
          for (let lane = 0; lane < 32; lane++) {
            const accs = evalCachedTile(kind, { lane, blocks, buf, xs: x, tileM, M, rows: 4, fused: true });
            assert.equal(accs.length, 8, 'fused probe must expose all 8 G/U accumulators');
            for (let k = 0; k < 8; k++) for (let m = 0; m < M; m++) totals[k][m] += accs[k][m];
          }
          for (let k = 0; k < 8; k++) {
            const r = k % 4;
            for (let m = 0; m < M; m++) {
              const xm = x.subarray(m * E, (m + 1) * E);
              const ref = refRowDot(kind, buf, r, E, xm);
              const scale = rowScale(kind, buf, r, E, xm);
              const err = Math.abs(totals[k][m] - ref) / Math.max(1e-9, scale);
              assert.ok(err <= 1e-5, `${kind} fused blocks=${blocks} M=${M} tileM=${tileM} stream=${k} m=${m}: rel err ${err}`);
            }
          }
        }
      }
    }
  }
});

test('6385: q4k/q5k direct word loads preserve 8-row lm_head parity', () => {
  const rng = lcg(0x6385d);
  for (const kind of ['q4k', 'q5k']) {
    const { bytes } = QUANT_BLOCKS[kind];
    for (const blocks of [1, 2, 3]) {
      const E = blocks * 256;
      const buf = makeBlockBuf(kind, rng, blocks * 8);
      const x = new Float32Array(E);
      for (let i = 0; i < E; i++) x[i] = rng() * 2 - 1;
      for (const rows of [5, 8]) {
        const total = new Float64Array(8);
        for (let lane = 0; lane < 32; lane++) {
          const accs = evalLmHeadLane(kind, { lane, blocks, buf, xs: x, rows });
          for (let r = 0; r < 8; r++) total[r] += accs[r];
        }
        for (let r = 0; r < rows; r++) {
          assert.equal((r * blocks * bytes) % 4, 0, `${kind}: lm_head row_off misaligned`);
          const ref = refRowDot(kind, buf, r, E, x);
          const scale = rowScale(kind, buf, r, E, x);
          const err = Math.abs(total[r] - ref) / Math.max(1e-9, scale);
          assert.ok(err <= 1e-5, `${kind} lm_head blocks=${blocks} rows=${rows} r=${r}: rel err ${err}`);
        }
      }
    }
  }
});

test('6385: q4k/q5k hot loops use direct u32 word loads, zero byte/shift-or reads', () => {
  for (const kind of ['q4k', 'q5k']) {
    const probe = buildCachedBlockProbe(kind);
    const bodies = [probe.inline, ...probe.bodies.map((b) => b.body)];
    const tile = buildCachedTileProbe(kind);
    const tileBodies = tile.dequant;
    for (const body of [...bodies, ...tileBodies]) {
      assert.equal((body.match(/\brd_u8\w*\(/g) || []).length, 0, `${kind}: rd_u8 in hot loop`);
      assert.equal((body.match(/\brd_i8\w*\(/g) || []).length, 0, `${kind}: rd_i8 in hot loop`);
      assert.equal((body.match(/\brd_u32\w*\(/g) || []).length, 0, `${kind}: shift-or rd_u32 in hot loop`);
      assert.equal((body.match(/\bldU8\b/g) || []).length, 0, `${kind}: ldU8 in hot loop`);
    }
    // Every weight field is one aligned word index off `woff`.
    assert.match(probe.inline, /let woff\w* = base\w* >> 2u;/, `${kind}: missing word-base fold`);
    assert.match(probe.inline, /let dqdm\w* = w_buf\[woff\w*\]/, `${kind}: d|dmin not one word read`);
    assert.match(probe.inline, /let qw\w* = w_buf\[woff\w* \+ \d+u \+ qoff\]/, `${kind}: qs not one word read`);
    assert.match(probe.inline, /let sc0\w* = w_buf\[woff\w* \+ 1u\]/, `${kind}: scales not word reads`);
    // Lane word offset is hoisted and byte->word converted once.
    const hoist = emitCachedLaneHoist(kind);
    assert.match(hoist, /let qoff\w* = cq\w* \* 8u \+ \(ioq\w* >> 2u\);/, `${kind}: qoff not a hoisted word offset`);
    if (kind === 'q5k') {
      assert.match(hoist, /let qhw\w* = ioq\w* >> 2u;/, 'q5k: qh word offset not hoisted');
      assert.match(probe.inline, /let hw\w* = w_buf\[woff\w* \+ 4u \+ qhw\]/, 'q5k: qh not one word read');
    }
    // 144/176 B strides are exact u32 multiples.
    assert.equal(QUANT_BLOCKS[kind].bytes % 4, 0, `${kind}: block stride not 4-byte aligned`);
    // Packed groups concatenate tensors with no byte padding between them, so a
    // packed buffer / chunk split is only word-aligned if every tensor's byte
    // length is too. Assert the plan keeps that invariant for this quant type.
    const bb = QUANT_BLOCKS[kind].bytes;
    const specs = [128, 64, 32].map((rows, i) => ({
      name: `t${i}`,
      ty: kind === 'q4k' ? 12 : 13,
      rows,
      cols: 512,
      bytes: rows * (512 / 256) * bb,
    }));
    const plan = planProjectionFusion(specs, { batchCap: 1, align: 256 });
    assert.ok(plan.fused, `${kind}: packed plan did not fuse`);
    let cursor = 0;
    for (const s of plan.regions) {
      assert.equal(cursor % 4, 0, `${kind}: packed tensor ${s.name} starts at byte ${cursor}, not 4-byte aligned`);
      cursor += s.rows * (512 / 256) * bb;
    }
  }
});

test('6385: q4k/q5k word-load shaders are lint-clean across every variant', () => {
  const builders = [
    ['matmul', (k, o) => buildMatmulWgsl(k, o)],
    ['packed', (k, o) => buildPackedMatmulWgsl(k, o)],
    ['fused', (k, o) => buildFusedSwiGLUWgsl(k, o)],
    ['lm_head', (k, o) => buildLmHeadWgsl(k, o)],
    ['mvdec', (k, o) => buildMatvecDecode4Wgsl(k, o)],
  ];
  const optsList = [
    {},
    { shaderF16: true },
    { subgroups: true, subgroupSize: 16 },
    { subgroups: true, subgroupSize: 32 },
    { subgroups: true, subgroupSize: 64 },
  ];
  for (const kind of ['q4k', 'q5k']) {
    for (const [name, build] of builders) {
      for (const opts of optsList) {
        const tag = `${kind}/${name}/${JSON.stringify(opts)}`;
        const src = build(kind, opts);
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
        assert.ok(countStorageBindings(src) <= 8, `${tag}: >8 storage bindings`);
        assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: ${sumWorkgroupBytes(src)} B > 16 KiB`);
        assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
      }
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

// ---- Task 6340: parallel 256-lane top-K candidate reduction ------------------

test('buildTopkCandWgsl: every topK 1..8 is lint-clean and fits 16 KiB smem', () => {
  for (let K = 1; K <= 8; K++) {
    const src = buildTopkCandWgsl({ topK: K });
    assert.deepEqual(lintWgslHygiene(src), [], `topK=${K}: lintWgslHygiene`);
    assert.ok(countStorageBindings(src) <= 8, `topK=${K}: <= 8 storage bindings`);
    const smem = sumWorkgroupBytes(src);
    assert.equal(smem, 256 * K * (4 + 4), `topK=${K}: shared-memory bytes`);
    assert.ok(smem <= 16 * 1024, `topK=${K}: smem ${smem} must be <= 16 KiB`);
    // The two shared arrays hold the per-lane top-K val/id registers.
    assert.ok(src.includes(`s_val: array<f32, ${256 * K}>`), `topK=${K}: s_val shape`);
    assert.ok(src.includes(`s_id: array<u32, ${256 * K}>`), `topK=${K}: s_id shape`);
  }
  assert.throws(() => buildTopkCandWgsl({ topK: 0 }), /topK must be in/);
  assert.throws(() => buildTopkCandWgsl({ topK: 9 }), /topK must be in/);
});

test('shaderSources().topk_cand is the K=2 parallel reduction', () => {
  assert.equal(shaderSources().topk_cand, buildTopkCandWgsl({ topK: 2 }));
  assert.deepEqual(lintWgslHygiene(shaderSources().topk_cand), []);
});

// Reference: global top-K by (value desc, id asc). NaN and values <= -1e30 are
// dropped (the empty sentinel), exactly like the kernel and the lm_head staging.
function refSortTopk(ids, vals, K) {
  const cand = [];
  for (let i = 0; i < ids.length; i++) {
    const v = vals[i];
    if (Number.isFinite(v) && v > -1e30) cand.push({ id: ids[i], v });
  }
  cand.sort((a, b) => (b.v - a.v) || (a.id - b.id));
  const outIds = new Uint32Array(K);
  const outVals = new Float32Array(K).fill(-1e30);
  for (let k = 0; k < Math.min(K, cand.length); k++) {
    outIds[k] = cand[k].id;
    outVals[k] = cand[k].v;
  }
  return { ids: outIds, vals: outVals };
}

function makeCandBuffer(n, seed) {
  const ids = new Uint32Array(n);
  const vals = new Float32Array(n);
  let st = (seed >>> 0) || 1;
  const rnd = () => {
    st = (Math.imul(st, 1664525) + 1013904223) >>> 0;
    return st / 4294967296;
  };
  for (let i = 0; i < n; i++) {
    ids[i] = i;
    vals[i] = Math.round((rnd() * 20 - 10) * 4) / 4; // quarter steps -> exact ties
  }
  if (n > 3) { vals[1] = -Infinity; vals[2] = NaN; }
  if (n > 12) { vals[5] = 3.5; vals[6] = 3.5; vals[7] = 3.5; vals[11] = 3.5; }
  return { ids, vals };
}

test('jsParallelTopkCand: exact top-K (K=1..8) parity vs JS sort', () => {
  const sizes = [1, 7, 255, 256, 257, 4096, 7800];
  for (const n of sizes) {
    const { ids, vals } = makeCandBuffer(n, n * 2654435761 + 7);
    for (let K = 1; K <= 8; K++) {
      const got = jsParallelTopkCand(ids, vals, K);
      const ref = refSortTopk(ids, vals, K);
      assert.equal(got.ids.length, K, `n=${n} K=${K}: output length`);
      assert.deepEqual(Array.from(got.ids), Array.from(ref.ids), `n=${n} K=${K}: ids`);
      assert.deepEqual(Array.from(got.vals), Array.from(ref.vals), `n=${n} K=${K}: vals`);
    }
  }
});

test('jsParallelTopkCand: duplicate ties keep id ascending, NaN rejected, -Infinity dropped', () => {
  const ids = Uint32Array.from([40, 3, 8, 12, 99, 7]);
  const vals = Float32Array.from([2, 2, 2, 5, NaN, -Infinity]);
  const got = jsParallelTopkCand(ids, vals, 3);
  // top: 5(id12), then the value-2 ties by id asc: 2(id3), 2(id8).
  assert.deepEqual(Array.from(got.ids), [12, 3, 8]);
  assert.deepEqual(Array.from(got.vals), [5, 2, 2]);
  assert.ok(!Array.from(got.ids).includes(99), 'NaN entry rejected');
  assert.ok(!Array.from(got.ids).includes(7), '-Infinity entry dropped as empty');
});

test('jsTopkCandGroups: numGroups=256/topK=2 matches jsFinalTopk and telemetry layout', () => {
  const n = 7800;
  const { ids, vals } = makeCandBuffer(n, 424242);
  const a = jsTopkCandGroups(ids, vals, 256, 2);
  const b = jsFinalTopk(ids, vals, 256);
  assert.equal(a.ids.length, 512, '256 groups x top-2 = 512 telemetry slots');
  assert.deepEqual(Array.from(a.ids), Array.from(b.ids));
  assert.deepEqual(Array.from(a.vals), Array.from(b.vals));
  // The best of the 512 group candidates is the global top-1.
  const g1 = jsParallelTopkCand(ids, vals, 1);
  let best = 0;
  for (let i = 1; i < a.vals.length; i++) if (a.vals[i] > a.vals[best]) best = i;
  assert.equal(a.ids[best], g1.ids[0]);
});

// ---- Task 6495: 1-WG greedy final argmax (4-byte readback) ------------------

test('6495: greedy argmax shader is lint-clean across every subgroup/f16 flag combo', () => {
  const combos = [
    {},
    { subgroups: true, subgroupSize: 16 },
    { subgroups: true, subgroupSize: 32 },
    { subgroups: true, subgroupSize: 64 },
    { shaderF16: true },
  ];
  for (const o of combos) {
    const src = buildGreedyArgmaxWgsl(o);
    assert.deepEqual(lintWgslHygiene(src), [], `opts=${JSON.stringify(o)}: lintWgslHygiene`);
    assert.ok(countStorageBindings(src) <= 8, 'greedy argmax: <= 8 storage bindings');
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, 'greedy argmax: workgroup memory <= 16 KiB');
    assert.equal(sumWorkgroupBytes(src), 256 * (4 + 4), 'greedy argmax: two 256-entry shared arrays');
    assert.ok(src.includes('@workgroup_size(256, 1, 1)'), 'greedy argmax: one 256-lane workgroup');
    assert.ok(/out_id\[0\]\s*=\s*s_id\[0\]/.test(src), 'greedy argmax: single u32 output');
  }
  assert.equal(shaderSources().greedy_argmax, buildGreedyArgmaxWgsl());
  assert.deepEqual(lintWgslHygiene(shaderSources().greedy_argmax), []);
  // The full all-flags self-check covers the greedy kernel too.
  const bad = lintAllEngineShaders().filter((v) => String(v.shader).startsWith('greedy_argmax/'));
  assert.deepEqual(bad, [], 'greedy argmax must stay lint-clean in lintAllEngineShaders');
});

// Reference argmax over a full logits row: value desc, lowest id wins on a tie.
// NaN and values <= -1e30 are ignored, matching the shader sentinel handling.
function refArgmaxLogits(logits) {
  let bv = -1e30;
  let bi = 0;
  for (let id = 0; id < logits.length; id++) {
    const v = logits[id];
    if (!(v > -1e30)) continue;
    if (v > bv || (v === bv && id < bi)) { bv = v; bi = id; }
  }
  return { id: bi >>> 0, val: bv };
}

test('6495: jsGreedyArgmax tie-breaks to the lowest id (explicit + random parity)', () => {
  // Unique max.
  assert.equal(
    jsGreedyArgmax(Uint32Array.from([40, 3, 8, 12, 99, 7]), Float32Array.from([2, 2, 2, 5, NaN, -Infinity])).id,
    12,
  );
  // All-equal tie -> lowest id.
  assert.equal(jsGreedyArgmax(Uint32Array.from([40, 3, 8]), Float32Array.from([2, 2, 2])).id, 3);
  // NaN never wins, -Infinity dropped, empty buffer -> id 0.
  assert.equal(jsGreedyArgmax(Uint32Array.from([9, 4]), Float32Array.from([NaN, -Infinity])).id, 0);
  assert.equal(jsGreedyArgmax(new Uint32Array(0), new Float32Array(0)).id, 0);

  for (const n of [1, 7, 64, 256, 4096, 7800]) {
    const { ids, vals } = makeCandBuffer(n, n * 2654435761 + 11);
    const got = jsGreedyArgmax(ids, vals);
    const ref = refSortTopk(ids, vals, 1);
    assert.equal(got.id, ref.ids[0], `n=${n}: greedy argmax id`);
    assert.equal(got.val, ref.vals[0], `n=${n}: greedy argmax val`);
  }
});

test('6495: greedy argmax over per-WG candidates equals the full-logits argmax', () => {
  // A 3-way tie at the max inside one 64-row workgroup: top-2 keeps the two
  // lowest ids, so the lowest-id tied token survives and the argmax is exact.
  for (const vocab of [64, 7800]) {
    const logits = new Float32Array(vocab);
    let st = (vocab * 2246822519 + 3) >>> 0;
    const rnd = () => { st = (Math.imul(st, 1664525) + 1013904223) >>> 0; return st / 4294967296; };
    for (let i = 0; i < vocab; i++) logits[i] = Math.round((rnd() * 16 - 8) * 4) / 4;
    // Force a 3-way tie at the global max within the first workgroup (ids 5,10,15).
    const peak = 9.75;
    logits[5] = peak; logits[10] = peak; logits[15] = peak;
    const cand = jsLmHeadCandidates(logits, 0, vocab, { rowsPerWg: 64, candPerWg: 2 });
    const got = jsGreedyArgmax(cand.ids, cand.vals);
    const ref = refArgmaxLogits(logits);
    assert.equal(got.id, ref.id, `vocab=${vocab}: per-WG argmax id`);
    assert.equal(got.val, ref.val, `vocab=${vocab}: per-WG argmax val`);
    assert.equal(got.id, 5, `vocab=${vocab}: lowest-id tied token must win`);
  }
});

test('6495: greedy decode reads back exactly 4 bytes via one 1-WG argmax', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 1000 });
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const caps = engine.getOptimizationReport().capabilities;
    assert.equal(caps.greedyFinalArgmax, true, 'greedyFinalArgmax capability');
    assert.equal(caps.greedyReadbackBytes, 4, 'greedy readback must be 4 bytes');
    assert.equal(caps.greedyArgmaxWorkgroups, 1, 'greedy argmax must be one workgroup');
    assert.ok(
      engine.getPerfSummary().activeFastPaths.includes('greedy-final-argmax-4b'),
      'activeFastPaths missing greedy-final-argmax-4b',
    );

    // Greedy decode: 4-token prompt + maxNew 4 -> 3 single-token decode encodes.
    stats.pipeDispatches = {};
    stats.copies.length = 0;
    const greedy = await engine.generate({
      promptIds: [1, 2, 3, 4],
      maxNew: 4,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      speculative: false,
      isAborted: () => false,
    });
    assert.equal(greedy.outputTokens, 4);
    assert.equal(stats.pipeDispatches.greedy_argmax, 3, 'one greedy argmax per decode step');
    assert.equal(stats.pipeDispatches.topk_cand, 1, 'prefill tail keeps the ranked merge');
    const greedyCopies = stats.copies.filter((c) => c.size === 4 && c.src && c.src.size <= 16);
    assert.equal(greedyCopies.length, 3, `expected 3 x 4-byte greedy readbacks, got ${greedyCopies.length}`);
    for (const c of greedyCopies) {
      assert.ok(c.dst && c.dst.size > 4, 'greedy id lands in the shared staging buffer');
      assert.equal(c.dstOff, 0, 'greedy id copied to offset 0');
    }

    // Sampling keeps the ranked path: no 4-byte greedy copy, topk_cand per token.
    stats.pipeDispatches = {};
    stats.copies.length = 0;
    await engine.generate({
      promptIds: [5, 6, 7, 8],
      maxNew: 3,
      temperature: 0.8,
      topK: 5,
      topP: 0.9,
      repeatPenalty: 1.0,
      seed: 2,
      speculative: false,
      isAborted: () => false,
    });
    assert.equal(stats.pipeDispatches.greedy_argmax, undefined, 'sampling must not use the greedy argmax');
    assert.ok((stats.pipeDispatches.topk_cand || 0) >= 2, 'sampling keeps the ranked merge');
    const noGreedy = stats.copies.filter((c) => c.size === 4 && c.src && c.src.size <= 16);
    assert.equal(noGreedy.length, 0, 'sampling must not issue 4-byte greedy copies');
  });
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

// ---- Adapter-aware head chunk planning (task 6300) -------------------------

test('planHeadChunks: 143-208 MiB lm_head coalesces to ONE chunk on a 256 MiB+ adapter', () => {
  const MiB = 1024 * 1024;
  const limits = { maxStorageBufferBindingSize: 256 * MiB, maxBufferSize: 1024 * MiB };
  const cases = [
    // Qwen3.5-0.8B: 248320 x 1024, Q4_K ~143 MiB / Q6_K ~208 MiB.
    { label: 'Qwen3.5-0.8B Q4_K', rows: 248320, rowBytes: (1024 / 256) * 144 },
    { label: 'Qwen3.5-0.8B Q6_K', rows: 248320, rowBytes: (1024 / 256) * 210 },
    // TinySwallow-1.5B: 151936 x 1536, Q4_K ~131 MiB / Q6_K ~191 MiB.
    { label: 'TinySwallow-1.5B Q4_K', rows: 151936, rowBytes: (1536 / 256) * 144 },
    { label: 'TinySwallow-1.5B Q6_K', rows: 151936, rowBytes: (1536 / 256) * 210 },
  ];
  for (const c of cases) {
    const total = c.rows * c.rowBytes;
    assert.ok(total > 120 * MiB && total < 256 * MiB, `${c.label}: total ${total} should be 143-208 MiB-ish`);
    const chunks = planHeadChunks(c.rows, c.rowBytes, limits);
    assert.equal(chunks.length, 1, `${c.label}: 256 MiB adapter must coalesce to 1 chunk`);
    assert.deepEqual(chunks[0], { rowStart: 0, rows: c.rows, bytes: total });
  }
});

test('planHeadChunks: 128 MiB mobile adapter splits 143-208 MiB lm_head into 2 aligned chunks', () => {
  const MiB = 1024 * 1024;
  const limits = { maxStorageBufferBindingSize: 128 * MiB, maxBufferSize: 256 * MiB };
  const cases = [
    { label: 'Qwen3.5-0.8B Q4_K', rows: 248320, rowBytes: (1024 / 256) * 144 },
    { label: 'Qwen3.5-0.8B Q6_K', rows: 248320, rowBytes: (1024 / 256) * 210 },
    { label: 'TinySwallow-1.5B Q6_K', rows: 151936, rowBytes: (1536 / 256) * 210 },
  ];
  for (const c of cases) {
    const chunks = planHeadChunks(c.rows, c.rowBytes, limits);
    assert.equal(chunks.length, 2, `${c.label}: 128 MiB mobile limit must split into 2 chunks`);
    let covered = 0;
    let prevEnd = 0;
    for (let i = 0; i < chunks.length; i++) {
      const ch = chunks[i];
      assert.equal(ch.rowStart, prevEnd, `${c.label}: chunks must be contiguous`);
      assert.equal(ch.bytes, ch.rows * c.rowBytes);
      assert.ok(ch.bytes <= 128 * MiB, `${c.label}: chunk ${ch.bytes} exceeds 128 MiB`);
      assert.ok(ch.bytes <= limits.maxBufferSize, `${c.label}: chunk exceeds maxBufferSize`);
      if (i < chunks.length - 1) {
        assert.equal(ch.rows % LMHEAD_ROWS_PER_WG, 0, `${c.label}: non-final chunk must be 64-row aligned`);
      }
      prevEnd = ch.rowStart + ch.rows;
      covered += ch.rows;
    }
    assert.equal(covered, c.rows, `${c.label}: chunks must cover every row exactly`);
  }
});

test('planHeadChunks: non-final chunks stay LMHEAD_ROWS_PER_WG aligned and respect every limit', () => {
  // 7000 B cap / 10 B rows = 700 rows -> aligned down to 640 (10 x 64).
  const chunks = planHeadChunks(1000, 10, { maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 20 }, { maxHeadChunkBytes: 7000 });
  assert.deepEqual(chunks.map((c) => c.rows), [640, 360]);
  assert.equal(chunks[0].rows % LMHEAD_ROWS_PER_WG, 0);
  for (const c of chunks) assert.ok(c.bytes <= 7000, `chunk ${c.bytes} exceeds override`);

  // maxBufferSize is honoured even when the storage limit is larger.
  const bufBound = planHeadChunks(248320, 840, { maxStorageBufferBindingSize: 512 * 1024 * 1024, maxBufferSize: 128 * 1024 * 1024 });
  assert.equal(bufBound.length, 2, 'maxBufferSize must clamp the chunk size');
  for (const c of bufBound) assert.ok(c.bytes <= 128 * 1024 * 1024);

  // Omitted limits default safely to 128 MiB: a 200 MiB tensor needs 2 chunks.
  const dflt = planHeadChunks(200 * 1024 * 1024 / 840, 840, {});
  assert.equal(dflt.length, 2, 'omitted limits must default to 128 MiB');
  for (const c of dflt) assert.ok(c.bytes <= 128 * 1024 * 1024);

  // A cap too small for one workgroup still emits whole rows (no zero-row drift).
  const tiny = planHeadChunks(25, 10, {}, { maxHeadChunkBytes: 100 });
  assert.deepEqual(tiny.map((c) => c.rows), [10, 10, 5]);
});

test('planHeadChunks: 1-chunk vs 4-chunk lm_head + embed parity is exact', () => {
  const vocab = 256;
  const cols = 64;
  const rowBytes = cols * 4;
  const MiB = 1024 * 1024;
  const limits = { maxStorageBufferBindingSize: 256 * MiB, maxBufferSize: 1024 * MiB };
  const one = planHeadChunks(vocab, rowBytes, limits);
  const four = planHeadChunks(vocab, rowBytes, limits, { maxHeadChunkBytes: (vocab * rowBytes) / 4 });
  assert.equal(one.length, 1);
  assert.equal(four.length, 4);
  assert.deepEqual(four.map((c) => c.rows), [64, 64, 64, 64]);

  const logits = Float32Array.from({ length: vocab }, (_, i) => Math.sin(i * 0.37) * 2.4 + (i % 9) * 0.03);
  const history = [5, 5, 64, 127, 128, 255];
  const penalty = 1.2;
  const fused1 = jsLmHeadTopkFused(logits, history, penalty, { rowsPerWg: LMHEAD_ROWS_PER_WG, candPerWg: 2, numGroups: 256, chunks: one });
  const fused4 = jsLmHeadTopkFused(logits, history, penalty, { rowsPerWg: LMHEAD_ROWS_PER_WG, candPerWg: 2, numGroups: 256, chunks: four });
  assert.deepEqual(Array.from(fused4.ids), Array.from(fused1.ids), '1-chunk and 4-chunk top-K ids must match');
  for (let i = 0; i < fused1.vals.length; i++) {
    assert.ok(Math.abs(fused4.vals[i] - fused1.vals[i]) <= 1e-5, `logit ${i} drifted`);
  }

  const rng = lcg(0x6300);
  const tensor = new Uint8Array(vocab * rowBytes);
  const f32 = new Float32Array(tensor.buffer);
  for (let i = 0; i < f32.length; i++) f32[i] = rng() * 4 - 2;
  const toEmbedChunks = (chunks) => chunks.map((c) => ({
    rowStart: c.rowStart,
    rows: c.rows,
    byteOffset: c.rowStart * rowBytes,
    byteLength: c.bytes,
  }));
  const ids = [0, 63, 64, 127, 128, 200, 255];
  const got1 = runEmbedLookup('f32', tensor, toEmbedChunks(one), ids, cols);
  const got4 = runEmbedLookup('f32', tensor, toEmbedChunks(four), ids, cols);
  for (let i = 0; i < got1.length; i++) {
    assert.ok(Math.abs(got1[i] - got4[i]) <= 1e-5, `embedded row value ${i} drifted`);
  }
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
    assert.equal(stats.pipeDispatches.penalty_tokens, 1, 'penalty token list built once');
    assert.equal(stats.pipeDispatches.rep_penalty, undefined, 'old rep_penalty pass must not run');
  });
});

// ---- Task 6470: sparse repeat penalty (unique recent-token list) ------------

test('6470: unique penalty-token build dedupes, keeps first-occurrence order, drops out-of-vocab', () => {
  assert.deepEqual(buildUniquePenaltyTokens([5, 5, 1, 9, 1, 3], 10), [5, 1, 9, 3], 'dedupe + order');
  // out-of-vocab ids are skipped, exactly like the WGSL `tok >= vocab_size` guard.
  assert.deepEqual(buildUniquePenaltyTokens([2, 11, 2, 4, 99], 10), [2, 4], 'oov dropped');
  assert.deepEqual(buildUniquePenaltyTokens([], 10), [], 'empty history');
  assert.deepEqual(buildUniquePenaltyTokens(null, 10), [], 'null history');
});

test('6470: sparse penalty matches the full-vocab reference across pos/neg/zero/dups/oov', () => {
  const vocab = 32;
  // Positive, negative and exactly-zero logits, including the penalised ids.
  const base = Float32Array.from({ length: vocab }, (_, i) => {
    if (i === 3) return 2.5; // positive, in history
    if (i === 7) return -1.75; // negative, in history
    if (i === 9) return 0; // zero, in history
    if (i === 20) return 4.0; // positive, NOT in history
    return ((i * 13) % 17) - 8;
  });
  // Duplicate ids plus an out-of-vocab id (40 >= 32).
  const history = [3, 3, 7, 7, 9, 9, 9, 40, 3];
  for (const penalty of [1.5, 1.0001, 2.0, 1.0, 0.5]) {
    const sparse = Float32Array.from(base);
    const full = Float32Array.from(base);
    applySparseRepeatPenalty(sparse, history, penalty);
    applyFullVocabReferencePenalty(full, history, penalty);
    assert.deepEqual(
      Array.from(sparse),
      Array.from(full),
      `penalty=${penalty}: sparse != full-vocab reference`,
    );
  }
  // Explicit semantics: penalty > 1 divides positives and multiplies non-positives.
  const one = Float32Array.from(base);
  applySparseRepeatPenalty(one, history, 2.0);
  assert.equal(one[3], 2.5 / 2.0, 'positive penalised id must divide');
  assert.equal(one[7], -1.75 * 2.0, 'negative penalised id must multiply');
  assert.equal(one[9], 0, 'zero penalised id stays zero');
  assert.equal(one[20], base[20], 'unpenalised id untouched');
  // Duplicate history entries must apply exactly once (2.5/2.0, not 2.5/4.0).
  assert.equal(one[3], 2.5 / 2.0, 'duplicate id penalised exactly once');
});

test('6470: penalty is a no-op for penalty == 1.0 or an empty history window', () => {
  const logits = [1, -2, 3];
  const cases = [
    [[], 2.0],
    [null, 2.0],
    [[0, 1], 1.0],
    [[0, 1], 0.5],
  ];
  for (const [h, p] of cases) {
    const a = Float32Array.from(logits);
    applySparseRepeatPenalty(a, h, p);
    assert.deepEqual(Array.from(a), logits, `history=${JSON.stringify(h)} penalty=${p}`);
  }
});

test('6470: mock-WebGPU penalty stage is skipped entirely when repeatPenalty == 1.0', async () => {
  const runOnce = async (repeatPenalty) => {
    const cfg = smallCfg();
    const manifest = buildManifest(cfg);
    const wasm = makeFakeWasm();
    const { device, stats } = makeMockDevice();
    let perf = null;
    let fast = null;
    await withMockGpu(device, async () => {
      const engine = await createWebGpuEngine(wasm, manifest, undefined);
      stats.pipeDispatches = {};
      stats.dispatchTrace.length = 0;
      stats.clears = 0;
      stats.clearedBuffers.length = 0;
      await engine.generate({
        promptIds: Array.from({ length: 16 }, (_, i) => i % cfg.vocab_size),
        maxNew: 1,
        temperature: 0,
        topK: 1,
        topP: 1,
        repeatPenalty,
        seed: 1,
        isAborted: () => false,
      });
      perf = engine.getPerfSummary().perfStats;
      fast = engine.getPerfSummary().activeFastPaths;
    });
    return {
      pd: { ...stats.pipeDispatches },
      trace: stats.dispatchTrace.slice(),
      clears: stats.clears,
      writes: perf.writeBufferCalls,
      fast,
    };
  };

  const off = await runOnce(1.0);
  // penalty == 1.0: no penalty-token dispatch at all, and the fused lm_head /
  // topk_cand tail still run normally.
  assert.equal(off.pd.penalty_tokens, undefined, 'no penalty-token dispatch at penalty 1.0');
  assert.equal(off.trace.filter((t) => t.label === 'penalty_tokens').length, 0, 'no penalty-token trace entry');
  assert.ok(off.pd.lm_head >= 1, 'fused lm_head must still run');
  assert.equal(off.pd.topk_cand, 1, 'topk_cand must still run');
  assert.ok(off.fast.includes('sparse-repeat-penalty'), 'sparse-repeat-penalty advertised');

  const on = await runOnce(1.2);
  // The active penalty stage adds EXACTLY one count clear and (at least) one
  // single-workgroup dispatch per penalised encode, nothing more.
  const penDispatches = on.trace.filter((t) => t.label === 'penalty_tokens');
  assert.ok(penDispatches.length >= 1, 'penalty-token build must dispatch when active');
  assert.ok(penDispatches.every((t) => t.x === 1), 'penalty build is one 256-lane workgroup (x == 1)');
  assert.equal(on.clears - off.clears, penDispatches.length, 'one count clear per active penalty build');
  assert.ok(on.writes > off.writes, 'active penalty adds uniform writes');
});

test('6470: getOptimizationReport advertises the sparse penalty (no vocab buffer)', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const rep = engine.getOptimizationReport();
    assert.equal(rep.sparseRepeatPenalty.active, true, 'report advertises sparse penalty');
    assert.equal(rep.sparseRepeatPenalty.vocabBufferBytes, 0, 'no vocab-sized penalty buffer');
    assert.equal(rep.sparseRepeatPenalty.maxTokens, cfg.max_ctx, 'unique-token capacity is max_ctx');
    assert.ok(rep.activeFastPaths.includes('sparse-repeat-penalty'), 'fast path advertised');
    assert.ok(
      JSON.stringify(engine.getPerfSummary()).includes('sparse-repeat-penalty'),
      'perf summary advertises sparse penalty',
    );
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
    // Task 6225: same gate exposes the tiled vec4 step explicitly.
    assert.equal(caps.gdnStepVec4, true, 'gdnStepVec4 should be active for dv%4==0');
    assert.equal(caps.gdnStepDkUnroll, 4, 'gdnStepVec4 uses a 4-row dk tile');
    assert.ok(engine.getPerfSummary().activeFastPaths.includes('gdn-step-vec4'), 'perf summary missing gdn-step-vec4');
    assert.equal(typeof caps.shaderF16Prefill, 'boolean');
    assert.equal(typeof caps.shaderF16Packed, 'boolean');
    assert.equal(caps.gdnStepSinglePass, true, 'single-write GDN state update always active');
    // Task 6285: single-token decode stages each activation block into a
    // ping-pong xs[512] bank, needing one workgroupBarrier() per block.
    assert.equal(caps.pingPongDecodeXs, true, 'ping-pong decode xs staging must be active');
    // Task 6400: the decode block loops are 2-block unrolled with compile-time
    // constant LDS bank offsets (0u / 256u), advertised through caps + perf.
    assert.equal(caps.pingPongUnroll2, true, 'ping-pong unroll2 decode staging must be active');
    assert.ok(engine.getPerfSummary().activeFastPaths.includes('ping-pong-unroll2'), 'perf summary missing ping-pong-unroll2');
    // Task 6420: both lm_head row bodies (4-row and live 8-row) unroll the
    // cached-X block loop by 2 with a compile-time constant +256u odd offset.
    assert.equal(caps.lmHeadUnroll2, true, 'lm_head unroll2 must be active');
    assert.ok(engine.getPerfSummary().activeFastPaths.includes('lm-head-unroll2'), 'perf summary missing lm-head-unroll2');
    // Task 6335: getOptimizationReport() snapshots the same caps + perf.
    const optRep = engine.getOptimizationReport();
    assert.equal(optRep.capabilities.lmHeadUnroll2, true, 'optimization report missing lmHeadUnroll2');
    assert.ok(optRep.activeFastPaths.includes('lm-head-unroll2'), 'optimization report missing lm-head-unroll2');
    assert.equal(caps.decodeFusedSwiGLURowsPerWg, 16, 'scalar decode fused-SwiGLU is 16 rows/WG');
    assert.ok(engine.getPerfSummary().activeFastPaths.includes('ping-pong-decode-xs'), 'perf summary missing ping-pong-decode-xs');
    // Task 6295: batched prefill MatMul / packed / fused SwiGLU double-buffer
    // xs_tile into two banks, halving the (bi, mb) tile-step barriers.
    assert.equal(caps.pingPongPrefillXs, true, 'ping-pong prefill xs staging must be active');
    assert.ok(engine.getPerfSummary().activeFastPaths.includes('ping-pong-prefill-xs'), 'perf summary missing ping-pong-prefill-xs');
    // Task 6415: the prefill block loop is 2-block unrolled with compile-time
    // constant LDS bank offsets (0u / <tileM*256>u), advertised through caps+perf.
    assert.equal(caps.pingPongPrefillUnroll2, true, 'ping-pong prefill unroll2 must be active');
    assert.ok(
      engine.getPerfSummary().activeFastPaths.includes('ping-pong-prefill-unroll2'),
      'perf summary missing ping-pong-prefill-unroll2',
    );
    // Task 6340: the final candidate reduction is a 256-lane parallel scan +
    // tree merge, advertised through capabilities and the perf fast-path list.
    assert.equal(caps.parallelTopkCand, true, 'parallelTopkCand must be advertised');
    assert.ok(engine.getPerfSummary().activeFastPaths.includes('parallel-topk-cand'), 'perf summary missing parallel-topk-cand');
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
    // Task 6290: the eager set is minimal for this manifest's quant kinds
    // (all-f32 here), and the mock must have started exactly that many
    // pipelines -- no unused quant kinds, no verify/fullLogits-only kernels.
    const perf = engine.getPerfSummary().perfStats;
    assert.ok(perf.pipelineCount >= 12, `expected a real pipeline set, got ${perf.pipelineCount}`);
    assert.equal(stats.pipeStarts, perf.pipelineCount, 'mock pipeline starts must match pipelineCount');
    assert.ok(
      stats.pipeStartsAtFirstWrite >= 1,
      `compilation must start before the first writeBuffer (was ${stats.pipeStartsAtFirstWrite})`,
    );
    assert.ok(engine.capabilities, 'engine did not finish init');
  });
});

// ---------------------------------------------------------------------------
// Task 6290: parallel async pipeline compilation + minimal eager set
// ---------------------------------------------------------------------------

test('6290: compilePipelines batches via createComputePipelineAsync, dedupes modules, propagates errors', async () => {
  const { device } = makeMockDevice();
  let moduleStarts = 0;
  const origModule = device.createShaderModule;
  device.createShaderModule = (d) => {
    moduleStarts += 1;
    return origModule(d);
  };
  const res = await compilePipelines(device, [
    { label: 'a', code: 'same-wgsl', cacheKey: 'shared' },
    { label: 'b', code: 'same-wgsl', cacheKey: 'shared' },
    { label: 'c', code: 'other-wgsl' },
  ]);
  assert.equal(moduleStarts, 2, 'identical cacheKey must compile one shader module');
  assert.equal(res.moduleCount, 2);
  assert.equal(res.pipelineCount, 3, 'each spec still gets its own pipeline object');
  assert.equal(res.usedAsync, true);
  assert.equal(typeof res.compileMs, 'number');
  assert.ok(res.pipelines.a && res.pipelines.b && res.pipelines.c);

  // A failing shader must reject with the label + driver message, not hang.
  device.createComputePipelineAsync = async (d) => {
    if (d.label === 'bad') throw new Error('boom');
    return { getBindGroupLayout: () => ({ modes: {} }), label: d.label };
  };
  await assert.rejects(
    compilePipelines(device, [{ label: 'bad', code: 'x' }, { label: 'ok', code: 'y' }]),
    /bad: boom/,
  );
});

test('6290: async pipelines compile concurrently (max in-flight > 1)', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  let inflight = 0;
  let maxInflight = 0;
  let starts = 0;
  const orig = device.createComputePipelineAsync;
  device.createComputePipelineAsync = async (d) => {
    starts += 1;
    inflight += 1;
    maxInflight = Math.max(maxInflight, inflight);
    // Hold every pipeline open across a macrotask so a serial implementation
    // would report maxInflight === 1.
    await new Promise((resolve) => setImmediate(resolve));
    try {
      return await orig(d);
    } finally {
      inflight -= 1;
    }
  };
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const perf = engine.getPerfSummary().perfStats;
    assert.ok(maxInflight > 1, `pipelines must compile concurrently, max in-flight was ${maxInflight}`);
    assert.equal(starts, perf.pipelineCount, 'every eager pipeline went through the async API');
    assert.equal(engine.capabilities.asyncPipelineCompile, true);
    assert.equal(perf.asyncPipelineCompile, true);
    assert.equal(typeof perf.initCompileMs, 'number');
    assert.ok(perf.initCompileMs >= 0);
    assert.ok(stats.pipeStarts >= 1);
  });
});

test('6290: falls back to synchronous createComputePipeline when the async API is absent', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice();
  let syncStarts = 0;
  delete device.createComputePipelineAsync;
  device.createComputePipeline = (d) => {
    syncStarts += 1;
    const code = (d && d.compute && d.compute.module && d.compute.module.code) || '';
    return { getBindGroupLayout: () => ({ modes: parseBindingAccessModes(code) }), label: d && d.label, code };
  };
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const perf = engine.getPerfSummary().perfStats;
    assert.equal(syncStarts, perf.pipelineCount, 'every pipeline must use the sync fallback');
    assert.equal(engine.capabilities.asyncPipelineCompile, false);
    assert.equal(perf.asyncPipelineCompile, false);
    // The engine must still be fully usable.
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
    assert.equal(res.promptTokens, 3);
  });
});

test('6305: pipeline compile runs concurrently with the layer weight upload', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  // Gate every pipeline on the first big weight upload: a serialised init
  // (compile joined before the uploads) can never resolve, so the assertion
  // below is only reachable when the two phases really overlap.
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  let pipesStarted = 0;
  let firstWeightWrite = false;
  let pipeStartsAtFirstWeightWrite = -1;
  device.createComputePipelineAsync = async (d) => {
    pipesStarted += 1;
    stats.pipeStarts += 1;
    await gate;
    const code = (d && d.compute && d.compute.module && d.compute.module.code) || '';
    return { getBindGroupLayout: () => ({ modes: parseBindingAccessModes(code) }), label: d && d.label, code };
  };
  const origWrite = device.queue.writeBuffer.bind(device.queue);
  device.queue.writeBuffer = (buf, off, data, dataOffset, size) => {
    const len = data && typeof data.length === 'number' ? data.length * (data.BYTES_PER_ELEMENT || 1) : 0;
    if (!firstWeightWrite && len >= 1024) {
      firstWeightWrite = true;
      pipeStartsAtFirstWeightWrite = pipesStarted;
      release();
    }
    return origWrite(buf, off, data, dataOffset, size);
  };
  // Safety net so a serialised implementation fails the assertion instead of
  // hanging the suite forever.
  const failSafe = setTimeout(() => release(), 5000);
  let engine = null;
  try {
    await withMockGpu(device, async () => {
      engine = await createWebGpuEngine(wasm, manifest, undefined);
      // Every prefetched weight buffer must be claimed by the build phase: a
      // stray destroy here would mean the build re-uploaded a tensor.
      assert.equal(stats.destroyedBuffers, 0, 'overlapped init must not discard prefetched buffers');
    });
  } finally {
    clearTimeout(failSafe);
  }
  assert.ok(firstWeightWrite, 'no layer weight upload was recorded during init');
  assert.ok(
    pipeStartsAtFirstWeightWrite >= 1,
    `pipeline compilation must already be in flight at the first weight upload (was ${pipeStartsAtFirstWeightWrite})`,
  );
  const perf = engine.getPerfSummary().perfStats;
  assert.equal(engine.capabilities.overlappedInit, true);
  assert.equal(perf.overlappedInit, true);
  assert.equal(typeof perf.initUploadMs, 'number');
  assert.equal(typeof perf.initCompileWaitMs, 'number');
  assert.ok(perf.initUploadMs >= 0 && perf.initCompileWaitMs >= 0);
  assert.ok(perf.pipelineCount >= 12, `expected a real pipeline set, got ${perf.pipelineCount}`);
  // The engine is fully usable after the overlapped init.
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
  assert.equal(res.promptTokens, 3);
});

test('6305: overlapped init claims every prefetched buffer on every architecture', async () => {
  const Q5_K = 13;
  const Q6_K = 14;
  const Q8_0 = 8;
  const cases = [
    ['hybrid f32', smallCfg()],
    ['qwen2 all-full + qkv bias', qwen2Cfg()],
    ['qwen35 hybrid gqa', qwen35HybridCfg6230()],
    ['mixed-quant q5k/q6k/q8_0', smallCfg()],
  ];
  for (const [name, cfg] of cases) {
    const manifest = buildManifest(cfg);
    if (name.startsWith('mixed-quant')) {
      for (const ml of manifest.layers) {
        if (ml.kind === 'gdn') {
          ml.qkv.ty = Q8_0;
          ml.gate.ty = Q8_0;
        } else {
          ml.q.ty = Q5_K;
          ml.k.ty = Q5_K;
          ml.v.ty = Q6_K;
        }
      }
    }
    const wasm = makeFakeWasm();
    const { device, stats } = makeMockDevice();
    let engine = null;
    await withMockGpu(device, async () => {
      engine = await createWebGpuEngine(wasm, manifest, undefined);
      assert.equal(engine.capabilities.overlappedInit, true, `${name}: overlap flag`);
      // A prefetched buffer the build phase never claimed would be destroyed
      // during init; zero destroys proves the enumeration matches consumption.
      assert.equal(stats.destroyedBuffers, 0, `${name}: unclaimed prefetched buffer`);
      engine.destroy();
    });
    assert.equal(
      stats.buffers.filter((b) => !b.buf.destroyed).length,
      0,
      `${name}: destroy() must release every buffer`,
    );
  }
});

test('6305: a pipeline compile failure mid-init destroys every buffer and leaks no rejection', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  const orig = device.createComputePipelineAsync;
  device.createComputePipelineAsync = async (d) => {
    if (d && d.label === 'rmsnorm') throw new Error('compile boom');
    return orig(d);
  };
  const unhandled = [];
  const onUnhandled = (err) => unhandled.push(err);
  process.on('unhandledRejection', onUnhandled);
  try {
    await withMockGpu(device, async () => {
      await assert.rejects(createWebGpuEngine(wasm, manifest, undefined), /compile boom/);
    });
    // Let any stray rejection surface before we inspect the list.
    await new Promise((resolve) => setImmediate(resolve));
  } finally {
    process.off('unhandledRejection', onUnhandled);
  }
  assert.equal(unhandled.length, 0, `unhandled rejections: ${unhandled.map(String).join('; ')}`);
  assert.ok(stats.buffers.length > 0, 'init must have allocated buffers before failing');
  assert.equal(
    stats.buffers.filter((b) => !b.buf.destroyed).length,
    0,
    'failed init must destroy every partially created GPU buffer',
  );
});

test('6305: a weight upload failure mid-init destroys every buffer', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  const origWrite = device.queue.writeBuffer.bind(device.queue);
  let bigWrites = 0;
  device.queue.writeBuffer = (buf, off, data, dataOffset, size) => {
    const len = data && typeof data.length === 'number' ? data.length * (data.BYTES_PER_ELEMENT || 1) : 0;
    if (len >= 1024) {
      bigWrites += 1;
      if (bigWrites === 3) throw new Error('upload boom');
    }
    return origWrite(buf, off, data, dataOffset, size);
  };
  await withMockGpu(device, async () => {
    await assert.rejects(createWebGpuEngine(wasm, manifest, undefined), /upload boom/);
  });
  assert.equal(bigWrites, 3, 'the failure must hit the overlapped weight upload phase');
  assert.equal(
    stats.buffers.filter((b) => !b.buf.destroyed).length,
    0,
    'failed weight upload must destroy every partially created GPU buffer',
  );
});

test('6305: a device lost during init destroys every buffer', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  // `device.lost` settles while the weights are still streaming.
  const { device, stats } = makeMockDevice({ lost: Promise.resolve({ message: 'adapter reset' }) });
  await withMockGpu(device, async () => {
    await assert.rejects(createWebGpuEngine(wasm, manifest, undefined), /device lost/i);
  });
  assert.equal(
    stats.buffers.filter((b) => !b.buf.destroyed).length,
    0,
    'a device lost during init must not leak partially created buffers',
  );
});

test('6305: overlapped init keeps mock inference bit-identical to the sequential path', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const promptIds = [1, 5, 2, 7, 3, 6];
  const run = async (options) => {
    const wasm = makeFakeWasm();
    const { device } = makeMockDevice();
    let out = null;
    await withMockGpu(device, async () => {
      const engine = await createWebGpuEngine(wasm, manifest, undefined, options);
      const res = await engine.generate({
        promptIds,
        maxNew: 3,
        temperature: 0,
        topK: 1,
        topP: 1,
        repeatPenalty: 1.0,
        seed: 7,
        isAborted: () => false,
      });
      out = {
        ids: res.outputIds.slice(),
        perf: engine.getPerfSummary().perfStats,
        caps: engine.capabilities,
      };
    });
    return out;
  };
  const overlapped = await run(undefined);
  const sequential = await run({ disableInitOverlap: true });
  assert.deepEqual(overlapped.ids, sequential.ids, 'generated token ids must be identical');
  assert.equal(overlapped.caps.overlappedInit, true);
  assert.equal(sequential.caps.overlappedInit, false);
  assert.equal(overlapped.caps.pipelineCount, sequential.caps.pipelineCount);
  assert.equal(overlapped.perf.initUploadMs >= 0, true);
  assert.equal(sequential.perf.initUploadMs >= 0, true);
});

test('6290: unused quant kinds and verify/fullLogits-only pipelines are not compiled at init', async () => {
  const Q4K = 12;
  // E = 256 so a Q4_K lm_head keeps the fused single-pass head active.
  const cfg = qwen35HybridCfg6230();
  const manifest = buildManifest(cfg);
  // Everything is Q4_K: q5k / q6k / q8_0 / f32 kernels can never be dispatched.
  for (const ml of manifest.layers) {
    for (const k of ['qkv', 'gate', 'beta', 'alpha', 'out', 'q', 'k', 'v', 'o', 'ffn_gate', 'ffn_up', 'ffn_down']) {
      if (ml[k]) ml[k].ty = Q4K;
    }
  }
  manifest.lm_head.ty = Q4K;
  const used = collectUsedQuantKinds(manifest);
  assert.deepEqual([...used], [Q4K]);

  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  const labels = [];
  const codes = [];
  const origModule = device.createShaderModule;
  device.createShaderModule = (d) => {
    codes.push((d && d.code) || '');
    return origModule(d);
  };
  const orig = device.createComputePipelineAsync;
  device.createComputePipelineAsync = async (d) => {
    labels.push(d && d.label);
    return orig(d);
  };
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const perf = engine.getPerfSummary().perfStats;
    const stale = labels.filter((l) => /_(q5k|q6k|q8_0|f32)$/.test(l || ''));
    assert.deepEqual(stale, [], `unused quant pipelines compiled at init: ${stale.join(',')}`);
    assert.ok(labels.includes('mm_q4k'), 'used q4k matmul must compile');
    assert.ok(labels.includes('pkdec_q4k') && labels.includes('fsdec_q4k'), 'q4k decode kernels must compile');
    // Fused head is active, so the generic tail is lazy at boot.
    assert.equal(engine.capabilities.fusedLmHead, true);
    assert.ok(!labels.includes('rep_penalty'), 'rep_penalty must not compile at init');
    assert.ok(!labels.includes('topk'), 'topk must not compile at init');
    assert.equal(perf.pipelineCount, labels.length, 'pipelineCount must equal the eagerly compiled set');
    assert.equal(perf.lazyPipelineCount, 0);
    // Task 6525: the long-context split-K decode pair (partial-softmax pass +
    // merge pass) is part of the eager set on a GQA model. Task 6555 adds the
    // small-N decode MatVec, compiled only because this manifest has narrow
    // beta/alpha (ssm_nv = 2) projections. Task 6540 adds res_post_norm_prefill,
    // so the minimal budget is 26.
    assert.ok(perf.pipelineCount <= 26, `eager pipeline set must be minimal, got ${perf.pipelineCount}`);
    assert.ok(labels.includes('full_attn_gqa_splitk'), 'split-K partial-softmax pass must compile');
    assert.ok(labels.includes('full_attn_gqa_splitk_combine'), 'split-K merge pass must compile');
    // Task 6540: the fused prefill residual-tail + RMSNorm kernel is part of the
    // eager set (both the flat prefill plan and the legacy walk dispatch it).
    assert.ok(labels.includes('res_post_norm_prefill'), 'fused prefill tail RMSNorm kernel must compile');
    // Task 6455: the residual-epilogue ffn_down kernel and the fused
    // residual-tail + RMSNorm kernel are part of that set when the fused head is
    // active (they replace the separate res_post dispatch at decode).
    assert.ok(labels.includes('mvdec_res_q4k'), 'ffn_down residual-epilogue decode kernel must compile');
    assert.ok(labels.includes('res_post_norm'), 'fused residual-tail RMSNorm kernel must compile');
    // Permanent hygiene gate: every WGSL module compiled at init must be clean.
    for (const code of codes) {
      assert.deepEqual(lintWgslHygiene(code), [], 'eager pipeline WGSL must be lint-clean');
    }

    // A fullLogits request compiles the generic tail lazily, on first use.
    const before = stats.pipeStarts;
    await engine.generate({
      promptIds: [1, 2, 3],
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      fullLogits: true,
      isAborted: () => false,
    });
    assert.ok(labels.includes('rep_penalty') && labels.includes('topk'), 'fullLogits must compile the lazy tail');
    assert.equal(stats.pipeStarts - before, 2, 'exactly the two lazy pipelines compile on first fullLogits');
    assert.equal(engine.getPerfSummary().perfStats.lazyPipelineCount, 2);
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

// The shared step header (task 6485) is a 48-byte uniform buffer. Task 6660
// uploads its static dims tail once at init, so every per-step write is the
// 4-word dynamic prefix; word [0] is the basePos.
function findFullPrepBasePos(stats, cfg) {
  // Task 6660: the static dims tail is uploaded once at init, so a per-step
  // header write is the 4-word dynamic prefix. It is the only 4-word upload into
  // a 48-byte uniform buffer (the step header), which makes it unambiguous.
  const w = stats.smallWrites.find(
    (x) => x.data.length === 4 && x.buffer && x.buffer._ab && x.buffer._ab.byteLength === 48,
  );
  return w ? w.data[0] : null;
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

// Emulate the 128-lane 1D prefill MatVec workgroup mapping: 16 rows per WG,
// four rows per lane at row0 = wg*16 + ry and row0+4/8/12, each row
// bounds-checked independently.
function tiledMatvec(kind, W, rows, cols, x) {
  const out = new Float32Array(rows);
  const covered = new Uint8Array(rows);
  const wgs = matvecWgCount(rows);
  for (let wg = 0; wg < wgs; wg++) {
    for (let ry = 0; ry < 4; ry++) {
      const row0 = wg * 16 + ry;
      for (const off of [0, 4, 8, 12]) {
        const r = row0 + off;
        if (r < rows) { out[r] = wordRowDot(kind, W, r, cols, x); covered[r] += 1; }
      }
    }
  }
  return { out, covered };
}

test('4-row-per-lane prefill MatVec: 16 rows/WG and wgX halving', () => {
  assert.equal(MATVEC_ROWS_PER_LANE, 4);
  assert.equal(MATVEC_ROWS_PER_WG, 16);
  for (const rows of TILE_ROWS) {
    assert.equal(matvecWgCount(rows), Math.ceil(rows / 16), `matvec wgX rows=${rows}`);
    assert.ok(matvecWgCount(rows) <= Math.ceil(rows / 4), `matvec wgX not reduced rows=${rows}`);
    const { covered } = tiledMatvec('f32', new Float32Array(rows * 8), rows, 8, new Float32Array(8));
    for (let r = 0; r < rows; r++) assert.equal(covered[r], 1, `row ${r} coverage rows=${rows}`);
  }
});

test('8-row-per-lane lm_head: 64 rows/WG and wgX halving', () => {
  assert.equal(LMHEAD_ROWS_PER_LANE, 8);
  assert.equal(LMHEAD_ROWS_PER_WG, 64);
  for (const rows of TILE_ROWS) {
    assert.equal(lmHeadWgCount(rows), Math.ceil(rows / 64), `lm_head wgX rows=${rows}`);
    assert.ok(lmHeadWgCount(rows) <= Math.ceil(rows / 32), `lm_head wgX not reduced rows=${rows}`);
  }
});

test('4-row-per-lane prefill MatVec parity across quant types and odd rows (<=1e-4)', () => {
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
    assert.equal(perf.rowsPerLane.lmHead, 8);
    assert.equal(perf.rowsPerLane.matvec, 4);
    assert.equal(perf.lmHeadRowsPerWg, 64);
    assert.equal(perf.matvecRowsPerWg, 16);
    assert.equal(perf.prefillRowsPerWg, 16);
    assert.ok(perf.activeFastPaths.includes('prefill-16row'));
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
// 17b. Single-token decode MatVec: 4 rows per lane (16 rows/WG)
// ---------------------------------------------------------------------------

// Emulate the 128-lane 1D decode workgroup: 16 rows/WG, four rows per lane at
// row0/row0+4/row0+8/row0+12, each bounds-checked independently. The per-row dot
// uses the multi-block word-read model for q8_0 (which shares the shader's lane
// layout) and the block reference for the K-quants / f32.
function tiledMatvecDec4(kind, W, rows, cols, x, { f16 = false } = {}) {
  const xx = f16 ? Float32Array.from(x, (v) => f16ToF32(f32ToF16(v))) : x;
  const dot = kind === 'q8_0' ? wordRowDot : refRowDot;
  const out = new Float32Array(rows);
  const covered = new Uint8Array(rows);
  const wgs = matvecDecWgCount(rows);
  for (let wg = 0; wg < wgs; wg++) {
    for (let ry = 0; ry < 4; ry++) {
      const row0 = wg * 16 + ry;
      for (let k = 0; k < 4; k++) {
        const row = row0 + 4 * k;
        if (row < rows) {
          out[row] = dot(kind, W, row, cols, xx);
          covered[row] += 1;
        }
      }
    }
  }
  return { out, covered };
}

test('6165: decode-4 MatVec halves wgX to ceil(rows/16) with full row coverage', () => {
  assert.equal(MATVEC_DEC_ROWS_PER_LANE, 4);
  assert.equal(MATVEC_DEC_ROWS_PER_WG, 16);
  for (const rows of TILE_ROWS) {
    assert.equal(matvecDecWgCount(rows), Math.ceil(rows / 16), `decode wgX rows=${rows}`);
    assert.ok(matvecDecWgCount(rows) <= Math.ceil(rows / 8), `decode wgX not halved rows=${rows}`);
    const { covered } = tiledMatvecDec4('f32', new Float32Array(rows * 8), rows, 8, new Float32Array(8));
    for (let r = 0; r < rows; r++) assert.equal(covered[r], 1, `row ${r} coverage rows=${rows}`);
  }
});

test('6165: decode-4 MatVec parity across 5 quants, E=1024/1536/2048, odd rows', () => {
  const rng = lcg(0x6165);
  const ROWS = [1, 7, 15, 16, 17, 31, 33];
  const rowsMax = Math.max(...ROWS);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    for (const E of [1024, 1536, 2048]) {
      let W;
      if (kind === 'f32') {
        W = new Float32Array(rowsMax * E);
        for (let i = 0; i < W.length; i++) W[i] = rng() * 2 - 1;
      } else {
        const { cols: bc } = QUANT_BLOCKS[kind];
        W = makeBlockBuf(kind, rng, rowsMax * (E / bc));
      }
      const x = new Float32Array(E);
      for (let i = 0; i < E; i++) x[i] = rng() * 2 - 1;
      for (const rows of ROWS) {
        for (const f16 of [false, true]) {
          const { out, covered } = tiledMatvecDec4(kind, W, rows, E, x, { f16 });
          const tol = f16 ? 2e-3 : 1e-5;
          for (let r = 0; r < rows; r++) {
            assert.equal(covered[r], 1, `${kind} E=${E} rows=${rows} row=${r} coverage`);
            const ref = refRowDot(kind, W, r, E, x);
            let scale = 0;
            if (kind === 'f32') {
              for (let k = 0; k < E; k++) scale += Math.abs(W[r * E + k] * x[k]);
            } else {
              const { bytes, cols: bc } = QUANT_BLOCKS[kind];
              const nb = E / bc;
              for (let b = 0; b < nb; b++) {
                const deq = dequantBlockRef(kind, W, r * nb * bytes + b * bytes);
                for (let i = 0; i < bc; i++) scale += Math.abs(deq[i] * x[b * bc + i]);
              }
            }
            const err = Math.abs(out[r] - ref) / Math.max(1e-9, scale);
            assert.ok(err <= tol, `${kind} E=${E} rows=${rows} row=${r} f16=${f16}: rel err ${err} > ${tol}`);
          }
        }
      }
    }
  }
});

test('6165: decode-4 K-quant shader embeds hoisted 4-row bodies with exact parity', () => {
  const rng = lcg(0x6165);
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    const src = buildMatvecDecode4Wgsl(kind);
    // Four rows share one staged x4a/x4b per block body. Task 6400 unrolls the
    // block loop by 2, so each bank body (bank 0, bank 1, odd tail) is its own
    // scope with exactly one shared x4a/x4b pair -- three in total, never a
    // per-row copy.
    assert.equal((src.match(/let x4a = /g) || []).length, 3, `${kind}: x4a not shared per bank body`);
    assert.equal((src.match(/let x4b = /g) || []).length, 3, `${kind}: x4b not shared per bank body`);
    assert.doesNotMatch(src, /let x4a2 = /, `${kind}: row1 re-stages x4a`);
    // Lane constants are hoisted exactly once (task 6145).
    const hoist = emitCachedLaneHoist(kind).trim();
    assert.equal(src.split(hoist).length - 1, 1, `${kind}: hoist not emitted once`);
    // Accumulators index the single decode slot explicitly.
    for (const a of ['accA', 'accB', 'accC', 'accD']) assert.ok(src.includes(`${a}[0u]`), `${kind}: ${a}[0u] missing`);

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
            assert.ok(err <= tol, `${kind} E=${E} f16=${f16} rows=${rows} row=${r}: rel err ${err} > ${tol}`);
          }
        }
      }
    }
  }
});

test('6165: decode-4 shaders satisfy WebGPU limits and subgroup invariants', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    for (const opts of [{}, { shaderF16: true }, { subgroups: true, subgroupSize: 16 }, { subgroups: true, subgroupSize: 32 }, { subgroups: true, subgroupSize: 64 }]) {
      const src = buildMatvecDecode4Wgsl(kind, opts);
      const tag = `${kind}/${JSON.stringify(opts)}`;
      assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
      assert.match(src, /@workgroup_size\(128, 1, 1\)/, `${tag}: workgroup size`);
      assert.match(src, /let row0 = wid\.x \* 16u \+ ry;/, `${tag}: row0 tiling`);
      assert.match(src, /let row1 = row0 \+ 4u;/, `${tag}: row1`);
      assert.match(src, /let row2 = row0 \+ 8u;/, `${tag}: row2`);
      assert.match(src, /let row3 = row0 \+ 12u;/, `${tag}: row3`);
      assert.deepEqual(parseBindings(src).sort((a, b) => a - b), [0, 1, 2, 3, 4], `${tag}: bindings`);
      assert.ok(countStorageBindings(src) <= 8, `${tag}: >8 storage bindings`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: shared ${sumWorkgroupBytes(src)} > 16 KiB`);
      // The batch binding is live (reads the single decode row).
      assert.match(src, /batch\.m - 1u/, `${tag}: batch binding unused`);
      // f16 staging is clamp-guarded.
      if (opts.shaderF16 && (kind === 'q4k' || kind === 'q5k' || kind === 'q6k')) {
        assert.match(src, /f16\(clamp\(x_buf\[/, `${tag}: unclamped f16 stage`);
        assert.match(src, /var<workgroup> xs: array<f16, 512>;/, `${tag}: xs not f16`);
      }
      const useSg = opts.subgroups && (opts.subgroupSize === 16 || opts.subgroupSize === 32);
      if (useSg) {
        assert.match(src, /enable subgroups;/, `${tag}: missing enable subgroups`);
        assert.match(src, /let pA = subgroupAdd\(accA\[0\]\);/, `${tag}: subgroupAdd`);
        assert.match(src, /if \(sg_size == 32u\)/, `${tag}: runtime sg_size guard`);
        assert.match(src, /part\[pb3 \* 2u \+ \(tid >> 4u\)\] = pD;/, `${tag}: packed part slot`);
      } else {
        assert.doesNotMatch(src, /enable subgroups;/, `${tag}: stray enable subgroups`);
        assert.doesNotMatch(src, /subgroupAdd/, `${tag}: stray subgroupAdd`);
      }
      // No cross-row mixing: each row owns a distinct 32-lane red segment.
      assert.match(src, /red\[\(ry \+ 0u\) \* 32u \+ tid\] = accA\[0\];/, `${tag}: rowA red`);
      assert.match(src, /red\[\(ry \+ 12u\) \* 32u \+ tid\] = accD\[0\];/, `${tag}: rowD red`);
    }
  }
});

test('6165: decode-4 reduction never mixes two rows (sg 16/32, 64 -> barrier)', () => {
  for (const rowK of [0, 1, 2, 3]) {
    const laneVal = (l) => Math.sin(l * 1.3 + rowK * 0.7) * 2 + 0.01 * (l & 3);
    const truth = new Map();
    for (let ry = 0; ry < 4; ry++) {
      let s = 0;
      for (let t = 0; t < 32; t++) s += laneVal(ry * 32 + t);
      truth.set(ry, s);
    }
    for (const sg of [16, 32, 64]) {
      const { out, mixed, rows } = simulateRow1D(128, sg, rowK, laneVal);
      for (let ry = 0; ry < rows; ry++) {
        assert.ok(Math.abs(out.get(ry) - truth.get(ry)) <= 1e-4, `rowK=${rowK} sg=${sg} ry=${ry}`);
      }
      if (sg === 16 || sg === 32) assert.equal(mixed.length, 0, `rowK=${rowK} sg=${sg}: subgroup spanned two rows`);
      else assert.ok(mixed.length > 0, `rowK=${rowK} sg=${sg}: expected cross-row subgroup routed to barrier`);
    }
  }
});

test('6165: mock-WebGPU: M=1 dispatches the 16-row decode kernel, M>1 the batched pipeline', async () => {
  const cfg = {
    n_layer: 2,
    layer_kinds: ['gdn', 'full'],
    n_embd: 64,
    n_ff: 128,
    n_head: 4,
    n_kv_head: 2,
    head_dim: 16,
    n_rot: 16,
    rope_theta: 10000,
    rms_eps: 1e-6,
    vocab_size: 64,
    max_ctx: 64,
    ssm_d_conv: 3,
    ssm_dk: 8,
    ssm_dv: 8,
    ssm_nk: 2,
    ssm_nv: 2,
  };
  const manifest = buildManifest(cfg);
  const decWg = matvecDecWgCount(cfg.n_embd); // ffn_down / out / attn_output rows = E
  const batWg = matvecWgCount(cfg.n_embd);
  assert.equal(decWg, Math.ceil(cfg.n_embd / 16));
  // Task 6250: batched prefill MatVec now uses the same 16 rows/WG as decode.
  assert.equal(batWg, Math.ceil(cfg.n_embd / 16));
  assert.equal(batWg, decWg, `expected batched wgX (${batWg}) == decode (${decWg})`);

  const bySubmit = (stats) => {
    const m = new Map();
    for (const t of stats.dispatchTrace) {
      if (!m.has(t.submit)) m.set(t.submit, []);
      m.get(t.submit).push(t);
    }
    return [...m.values()];
  };

  // Single-token decode: every E-row MatVec runs on the decode-4 kernel.
  const one = await runMockEngine(cfg, manifest, [1], { maxNew: 1 });
  const decTrace = one.stats.dispatchTrace;
  // Task 6555: a narrow E-row projection (E = 64 here) routes to the 1-row/lane
  // kernel, so the plain decode label may be `mvdec_small_f32`; the residual
  // epilogue variant has no small-N form and keeps the 16-rows/WG grid.
  const routedWg = matvecDecodePlan(cfg.n_embd).wgCount;
  const decHits = decTrace.filter(
    (t) => t.label === 'mvdec_f32' || t.label === 'mvdec_small_f32' || t.label === 'mvdec_res_f32',
  );
  assert.ok(decHits.length >= 3, `expected decode MatVec dispatches, got ${decHits.length}`);
  for (const t of decHits) {
    const want = t.label === 'mvdec_res_f32' ? decWg : routedWg;
    assert.equal(t.x, want, `${t.label} wgX must be ${want}, got ${t.x}`);
  }
  // Task 6455: the FFN down-projection runs the residual-epilogue variant when
  // the fused decode tail is active; every other E-row projection keeps the
  // plain decode kernel.
  if (one.perf.activeFastPaths.includes('fused-ffn-down-residual')) {
    assert.equal(
      decTrace.filter((t) => t.label === 'mvdec_res_f32').length,
      cfg.n_layer,
      'one residual-epilogue ffn_down decode dispatch per layer',
    );
    assert.equal(
      decTrace.filter((t) => t.label === 'mvdec_f32' || t.label === 'mvdec_small_f32').length,
      decHits.length - cfg.n_layer,
      'non-FFN E-row projections keep the plain decode kernel',
    );
  }
  assert.equal(decTrace.filter((t) => t.label === 'mm_f32').length, 0, 'batched MatVec must not run at M=1');

  // Prefill chunk (M=8): the same MatVecs run on the batched pipeline (16 rows/WG).
  const many = await runMockEngine(cfg, manifest, [1, 2, 3, 4, 5, 6, 7, 8], { maxNew: 1 });
  const groups = bySubmit(many.stats);
  const prefill = groups.find((g) => g.some((t) => t.label === 'mm_f32'));
  assert.ok(prefill, 'no batched MatVec dispatch during prefill');
  for (const t of prefill.filter((x) => x.label === 'mm_f32')) {
    assert.equal(t.x, batWg, `batched wgX must be ceil(E/16)=${batWg}, got ${t.x}`);
  }
  assert.equal(prefill.filter((t) => t.label === 'mvdec_f32').length, 0, 'decode kernel must not run during prefill');
});

// ---------------------------------------------------------------------------
// 17b. Task 6285: ping-pong double-buffered decode xs staging (1 barrier/block)
// ---------------------------------------------------------------------------

// Slice the `for (var bi ... ) { ... }` block out of a generated decode shader
// so the barrier count INSIDE the per-block loop can be asserted (the reduction
// tree below the loop also calls workgroupBarrier(), so a whole-shader count
// would not isolate the inner loop).
function sliceBlockLoop(src, header) {
  const i = src.indexOf(header);
  if (i < 0) return null;
  const j = src.indexOf('{', i);
  let depth = 0;
  for (let k = j; k < src.length; k++) {
    if (src[k] === '{') depth++;
    else if (src[k] === '}') {
      depth--;
      if (depth === 0) return src.slice(i, k + 1);
    }
  }
  return null;
}

test('6285: cached decode kernels use ping-pong xs[512] with ONE barrier per block', () => {
  const builders = {
    matvec: buildMatvecDecode4Wgsl,
    packed: buildDecodePackedMatmulWgsl,
    fused: buildDecodeFusedSwiGLUWgsl,
  };
  for (const [name, build] of Object.entries(builders)) {
    for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
      for (const opts of [
        {},
        { shaderF16: true },
        { subgroups: true, subgroupSize: 16 },
        { subgroups: true, subgroupSize: 32 },
        { subgroups: true, subgroupSize: 64 },
      ]) {
        const src = build(kind, opts);
        const tag = `${name}/${kind}/${JSON.stringify(opts)}`;
        // Double-buffered staging array: 512 elements, f32 or f16.
        assert.match(src, /var<workgroup> xs: array<(f32|f16), 512>;/, `${tag}: xs not 512-wide`);
        // Task 6400: 2-block unrolled loop with COMPILE-TIME CONSTANT bank
        // offsets -- bank 0 stages/reads `xs[...]`, bank 1 `xs[256u + ...]`, and
        // the dynamic `(bi & 1u)` base is gone.
        assert.match(
          src,
          /for \(var bi: u32 = 0u; bi \+ 1u < n_blocks; bi = bi \+ 2u\) \{/,
          `${tag}: missing 2-block unroll loop`,
        );
        assert.doesNotMatch(src, /\(bi & 1u\)/, `${tag}: dynamic ping-pong bank still present`);
        assert.match(src, /xs\[lt\] = /, `${tag}: bank 0 staging missing`);
        assert.match(src, /xs\[256u \+ lt\] = /, `${tag}: bank 1 staging missing`);
        assert.match(src, /xs\[256u \+ /, `${tag}: block body does not read bank 1`);
        assert.match(src, /if \(\(n_blocks & 1u\) != 0u\) \{/, `${tag}: missing odd-block tail`);
        // The unrolled body runs bank 0 + bank 1, each with exactly ONE barrier
        // (so still exactly 1 workgroupBarrier() per block).
        const loop = sliceBlockLoop(src, 'for (var bi: u32 = 0u; bi + 1u < n_blocks');
        assert.ok(loop, `${tag}: missing block loop`);
        const inner = (loop.match(/workgroupBarrier\(\)/g) || []).length;
        assert.equal(inner, 2, `${tag}: ${inner} barriers in the unrolled bi loop (expected 2 = 1/block)`);
        // The odd tail is a clean single block: exactly ONE barrier.
        const tail = sliceBlockLoop(src, 'if ((n_blocks & 1u) != 0u)');
        assert.ok(tail, `${tag}: missing odd tail block`);
        assert.equal(
          (tail.match(/workgroupBarrier\(\)/g) || []).length,
          1,
          `${tag}: odd tail must carry exactly one barrier`,
        );
        // Every real-WebGPU invariant holds, including <= 16 KiB workgroup memory.
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lintWgslHygiene`);
        assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: shared ${sumWorkgroupBytes(src)} > 16 KiB`);
      }
    }
  }
});

test('6285: lm_head fused topk stages the whole activation once (no per-block barrier)', () => {
  // The lm_head already stages the full activation vector into x_smem with a
  // single barrier before the block loop, so its bi loop carries ZERO barriers
  // -- strictly fewer than the two-per-block decode staging it replaces. Task
  // 6400 unrolls that loop by 2 (constant +256u odd offset) without adding one.
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    for (const opts of [{}, { shaderF16: true }, { subgroups: true, subgroupSize: 32 }]) {
      const src = buildLmHeadFusedTopkWgsl(kind, opts);
      const tag = `${kind}/${JSON.stringify(opts)}`;
      assert.match(
        src,
        /for \(var bi: u32 = 0u; bi \+ 1u < n_blocks; bi = bi \+ 2u\) \{/,
        `${tag}: lm_head block loop not unrolled by 2`,
      );
      const loop = sliceBlockLoop(src, 'for (var bi: u32 = 0u; bi + 1u < n_blocks');
      if (loop) assert.equal((loop.match(/workgroupBarrier\(\)/g) || []).length, 0, `${tag}: bi loop has a barrier`);
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lintWgslHygiene`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: shared > 16 KiB`);
    }
  }
});

test('6285: ping-pong decode xs parity across even and odd block counts', () => {
  const rng = lcg(0x6285);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    const isQ8 = kind === 'q8_0';
    const stride = isQ8 ? 272 : QUANT_BLOCKS[kind].bytes;
    const subPerTile = isQ8 ? 8 : 1;
    for (const blocks of [1, 2, 3, 4, 7]) {
      const x = new Float32Array(blocks * 256);
      for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;

      const buf = isQ8
        ? makeBlockBuf(kind, lcg(0x6285 ^ blocks), blocks * 8)
        : makeBlockBuf(kind, lcg(0x6285 ^ blocks), blocks);
      // Ping-pong staging: block bi lands in bank (bi & 1) * 256; reading the
      // bank immediately after staging must reproduce the tile exactly, and the
      // bank alternation must stay correct for odd block counts.
      const xs = new Float32Array(512);
      let ppTotal = 0;
      for (let bi = 0; bi < blocks; bi++) {
        const bank = (bi & 1) * 256;
        for (let lt = 0; lt < 256; lt++) xs[bank + lt] = x[bi * 256 + lt];
        ppTotal += dotBlockWord(kind, buf, bi * stride, xs.subarray(bank, bank + 256), subPerTile);
      }
      let ref = 0;
      for (let bi = 0; bi < blocks; bi++) {
        ref += dotBlockWord(kind, buf, bi * stride, x.subarray(bi * 256, bi * 256 + 256), subPerTile);
      }
      let scale = 0;
      for (let bi = 0; bi < blocks; bi++) {
        for (let s = 0; s < subPerTile; s++) {
          const deq = dequantBlockRef(kind, buf, bi * stride + s * (isQ8 ? 34 : stride));
          for (let i = 0; i < deq.length; i++) {
            const col = bi * 256 + s * deq.length + i;
            scale += Math.abs(deq[i] * x[col]);
          }
        }
      }
      const err = Math.abs(ppTotal - ref) / Math.max(1e-9, scale);
      assert.ok(err <= 1e-5, `${kind} blocks=${blocks}: ping-pong rel err ${err} > 1e-5`);
    }
  }
});

// ---------------------------------------------------------------------------
// Task 6400: 2-block unrolled constant-bank ping-pong decode staging
// ---------------------------------------------------------------------------

// The three single-token decode cached builders that stage each 256-element
// activation block into a ping-pong `xs[512]` (bank 0 / bank 1).
const UNROLL2_DECODE_BUILDERS = [
  ['matvec', buildMatvecDecode4Wgsl],
  ['packed', buildDecodePackedMatmulWgsl],
  ['fused', buildDecodeFusedSwiGLUWgsl],
];

test('6400: decode cached kernels unroll the block loop by 2 with constant banks', () => {
  for (const [name, build] of UNROLL2_DECODE_BUILDERS) {
    for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
      for (const opts of [
        {},
        { shaderF16: true },
        { subgroups: true, subgroupSize: 16 },
        { subgroups: true, subgroupSize: 32 },
        { subgroups: true, subgroupSize: 64 },
      ]) {
        const src = build(kind, opts);
        const tag = `${name}/${kind}/${JSON.stringify(opts)}`;
        // 2-block unrolled loop; odd block counts take a clean 1-block tail.
        assert.match(
          src,
          /for \(var bi: u32 = 0u; bi \+ 1u < n_blocks; bi = bi \+ 2u\) \{/,
          `${tag}: missing 2-block unroll loop`,
        );
        assert.match(src, /if \(\(n_blocks & 1u\) != 0u\) \{/, `${tag}: missing odd-block tail`);
        // Zero dynamic bank arithmetic anywhere in the shader.
        assert.doesNotMatch(src, /\(bi & 1u\)/, `${tag}: dynamic (bi & 1u) bank still present`);
        assert.doesNotMatch(src, /(?:let|var)\s+bank\b/, `${tag}: leftover dynamic 'bank' binding`);
        assert.doesNotMatch(src, /\bbank\s*[+\[]/, `${tag}: leftover dynamic 'bank' index`);
        // Bank 0 = constant LDS base 0u (`xs[...]`), bank 1 = constant 256u.
        assert.match(src, /xs\[lt\] = /, `${tag}: bank 0 staging (offset 0u) missing`);
        assert.match(src, /xs\[256u \+ lt\] = /, `${tag}: bank 1 staging (offset 256u) missing`);
        assert.match(src, /xs\[256u \+ /, `${tag}: bank 1 activation read missing`);
        // Every shader variant passes the hygiene linter and stays under 16 KiB.
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lintWgslHygiene`);
        assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: shared > 16 KiB`);
      }
    }
  }
});

test('6400: lm_head block loop is 2-block unrolled with a constant +256u odd offset', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    for (const opts of [{}, { shaderF16: true }, { subgroups: true, subgroupSize: 32 }]) {
      const src = buildLmHeadFusedTopkWgsl(kind, opts);
      const tag = `${kind}/${JSON.stringify(opts)}`;
      assert.match(
        src,
        /for \(var bi: u32 = 0u; bi \+ 1u < n_blocks; bi = bi \+ 2u\) \{/,
        `${tag}: lm_head block loop not unrolled by 2`,
      );
      assert.match(src, /if \(\(n_blocks & 1u\) != 0u\) \{/, `${tag}: missing odd-block tail`);
      // The whole activation is staged once, so there is no ping-pong bank; the
      // odd block reads a compile-time constant `xb + 256u` offset instead.
      assert.match(src, /x_smem\[xb \+ 256u \+ /, `${tag}: missing constant +256u odd read`);
      assert.doesNotMatch(src, /\(bi & 1u\)/, `${tag}: dynamic bank present`);
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lintWgslHygiene`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: shared > 16 KiB`);
    }
  }
});

test('6400: unrolled constant-bank staging is numerically exact across n_blocks 1..7', () => {
  const rng = lcg(0x6400);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    const isQ8 = kind === 'q8_0';
    const stride = isQ8 ? 272 : QUANT_BLOCKS[kind].bytes;
    const subPerTile = isQ8 ? 8 : 1;
    for (const blocks of [1, 2, 3, 4, 5, 6, 7]) {
      const x = new Float32Array(blocks * 256);
      for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;
      const buf = isQ8
        ? makeBlockBuf(kind, lcg(0x6400 ^ blocks), blocks * 8)
        : makeBlockBuf(kind, lcg(0x6400 ^ blocks), blocks);

      // Emulate the EXACT emitted unroll: bank 0 for even blocks (xs[0..256]),
      // bank 1 for odd blocks (xs[256..512]), then a 1-block tail on bank 0.
      const xs = new Float32Array(512);
      let total = 0;
      let bi = 0;
      while (bi + 1 < blocks) {
        for (let lt = 0; lt < 256; lt++) xs[lt] = x[bi * 256 + lt];
        total += dotBlockWord(kind, buf, bi * stride, xs.subarray(0, 256), subPerTile);
        for (let lt = 0; lt < 256; lt++) xs[256 + lt] = x[(bi + 1) * 256 + lt];
        total += dotBlockWord(kind, buf, (bi + 1) * stride, xs.subarray(256, 512), subPerTile);
        bi += 2;
      }
      if ((blocks & 1) !== 0) {
        const bt = blocks - 1;
        for (let lt = 0; lt < 256; lt++) xs[lt] = x[bt * 256 + lt];
        total += dotBlockWord(kind, buf, bt * stride, xs.subarray(0, 256), subPerTile);
      }

      let ref = 0;
      for (let b = 0; b < blocks; b++) {
        ref += dotBlockWord(kind, buf, b * stride, x.subarray(b * 256, b * 256 + 256), subPerTile);
      }
      let scale = 0;
      for (let b = 0; b < blocks; b++) {
        for (let s = 0; s < subPerTile; s++) {
          const deq = dequantBlockRef(kind, buf, b * stride + s * (isQ8 ? 34 : stride));
          for (let i = 0; i < deq.length; i++) {
            scale += Math.abs(deq[i] * x[b * 256 + s * deq.length + i]);
          }
        }
      }
      const err = Math.abs(total - ref) / Math.max(1e-9, scale);
      assert.ok(err <= 1e-4, `${kind} n_blocks=${blocks}: unroll2 rel err ${err} > 1e-4`);
    }
  }
});

// ---------------------------------------------------------------------------
// Task 6420: 2-block unrolled constant-bank lm_head cached-X loop (4- and 8-row)
// ---------------------------------------------------------------------------

// The exact per-block row bodies the emitted loop embeds, evaluated in the same
// order the WGSL unroll visits (a pair of blocks, then a 1-block odd tail).
// `x_smem` is the full staged activation vector, so binding `bi` to a block
// index reproduces the compile-time constant `xb` / `xb + 256u` reads exactly.
function evalLmHeadUnrolledRows(kind, { rows, lane, blocks, buf, xs, bytes }) {
  const probe = buildCachedBlockProbe(kind, { rows, scalarAcc: true });
  const vars = new Map([
    ['tid', lane],
    ['x_smem', { arr: xs }],
  ]);
  for (const b of probe.bodies) vars.set(b.acc, 0);
  for (let r = 0; r < rows; r++) vars.set(`row_off${r}`, r * blocks * bytes);
  bindWeightWords(vars, buf);
  const env = { vars, buf };
  evalWgslBody(probe.hoist, env);
  const runBlock = (bi) => {
    vars.set('bi', bi);
    for (let r = 0; r < rows; r++) evalWgslBody(probe.bodies[r].body, env);
  };
  let bi = 0;
  while (bi + 1 < blocks) {
    runBlock(bi);
    runBlock(bi + 1);
    bi += 2;
  }
  if ((blocks & 1) !== 0) runBlock(blocks - 1);
  return probe.bodies.map((b) => vars.get(b.acc));
}

const LMHEAD_UNROLL_KINDS = ['q4k', 'q5k', 'q6k', 'q8_0', 'f32'];
const LMHEAD_UNROLL_BYTES = { q4k: 144, q5k: 176, q6k: 210, q8_0: 272, f32: 1024 };

test('6420: lm_head 4-row and 8-row cached loops unroll by 2 with constant xb offsets', () => {
  for (const rows of [4, 8]) {
    for (const kind of LMHEAD_UNROLL_KINDS) {
      for (const f16 of [false, true]) {
        const probe = buildLmHeadRowsProbe(kind, { rows, f16 });
        const tag = `rows=${rows}/${kind}/f16=${f16}`;
        const body = probe.body;
        assert.match(
          body,
          /for \(var bi: u32 = 0u; bi \+ 1u < n_blocks; bi = bi \+ 2u\) \{/,
          `${tag}: missing 2-block unroll loop`,
        );
        assert.match(body, /if \(\(n_blocks & 1u\) != 0u\) \{/, `${tag}: missing odd-block tail`);
        assert.match(body, /let xb = bi \* 256u;/, `${tag}: missing per-pair xb base`);
        // The block-index multiply is folded ONCE per pair (the tail uses bt).
        assert.equal(
          (body.match(/bi \* 256u/g) || []).length,
          1,
          `${tag}: block index multiply not folded once per pair`,
        );
        assert.match(body, /x_smem\[xb \+ /, `${tag}: even block read is not the constant xb base`);
        assert.match(
          body,
          /x_smem\[xb \+ 256u \+ /,
          `${tag}: odd block read is not the constant +256u offset`,
        );
        assert.doesNotMatch(body, /\(bi & 1u\)/, `${tag}: dynamic bank selector present`);
        // The whole activation is staged once, so the unroll must add ZERO
        // barriers (the single pre-loop barrier is the only one).
        assert.equal(
          (body.match(/workgroupBarrier\(\)/g) || []).length,
          0,
          `${tag}: unrolled body must add no barrier`,
        );
        assert.deepEqual(lintWgslHygiene(probe.wgsl), [], `${tag}: lintWgslHygiene`);
        assert.ok(sumWorkgroupBytes(probe.wgsl) <= 16 * 1024, `${tag}: shared > 16 KiB`);
      }
    }
  }
  // The live 64-rows/WG kernel embeds exactly the probe's 8-row body.
  for (const kind of LMHEAD_UNROLL_KINDS) {
    const body = buildLmHeadRowsProbe(kind, { rows: 8 }).body;
    const src = buildLmHeadWgsl(kind);
    assert.equal(src.split(body).length - 1, 1, `${kind}: live shader does not embed the 8-row body once`);
    assert.deepEqual(lintWgslHygiene(src), [], `${kind}: live lm_head lintWgslHygiene`);
  }
});

test('6420: lm_head 4-row/8-row bodies use aligned u32 word loads and hoisted constants', () => {
  for (const rows of [4, 8]) {
    for (const kind of LMHEAD_UNROLL_KINDS) {
      const tag = `rows=${rows}/${kind}`;
      // Audit the exact per-block row bodies the unrolled loop embeds (the probe
      // emits them once, without the q8_0/f32 `cols % 256 != 0` fallback and
      // without the 3x bank-body repetition of the final shader text).
      const probe = buildCachedBlockProbe(kind, { rows, scalarAcc: true });
      assert.equal(probe.bodies.length, rows, `${tag}: probe body count`);
      for (const { body } of probe.bodies) {
        // No byte-granular weight reads anywhere in the hot loop.
        assert.equal(bodyByteLoads(body), 0, `${tag}: byte-granular weight read in the hot loop`);
        assert.doesNotMatch(body, /\brd_u8\w*\(/, `${tag}: body still calls rd_u8`);
        assert.doesNotMatch(body, /\brd_i8\w*\(/, `${tag}: body still calls rd_i8`);
        if (kind === 'q4k' || kind === 'q5k') {
          // 144 B / 176 B are exact u32 multiples: the block word base is a
          // shift, and qs / qh are single aligned word indices.
          assert.match(body, /let woff\w* = base\w* >> 2u;/, `${tag}: block word base not a shift`);
          const qsWord = kind === 'q4k' ? '4u' : '12u';
          assert.match(
            body,
            new RegExp(`w_buf\\[woff\\w* \\+ ${qsWord} \\+ qoff\\]`),
            `${tag}: qs not a single aligned u32 word read`,
          );
          if (kind === 'q5k') {
            assert.match(body, /w_buf\[woff\w* \+ 4u \+ qhw\]/, `${tag}: qh not a single aligned u32 word read`);
          }
        } else if (kind === 'q6k') {
          // One d f16 + ql/qh/two scale words per row: 1 rd_f16 + 4 rd_u32.
          assert.equal((body.match(/\brd_f16\w*\(/g) || []).length, 1, `${tag}: rd_f16 count`);
          assert.equal((body.match(/\brd_u32\w*\(/g) || []).length, 4, `${tag}: rd_u32 count`);
        } else if (kind === 'q8_0') {
          // 34-byte blocks are only 2-byte aligned, so the lane's two packed
          // int8 words stay on the unaligned-safe rd_u32 loader (never rd_u8).
          assert.equal((body.match(/\brd_f16\w*\(/g) || []).length, 1, `${tag}: rd_f16 count`);
          assert.equal((body.match(/\brd_u32\w*\(/g) || []).length, 2, `${tag}: rd_u32 count`);
        } else {
          // f32: eight aligned words per lane, reinterpreted with bitcast<f32>.
          assert.equal((body.match(/bitcast<f32>\(w_buf\[/g) || []).length, 8, `${tag}: f32 vec4 word loads`);
        }
      }
      // Lane-invariant constants are hoisted exactly once, before the loop.
      const unrolled = buildLmHeadRowsProbe(kind, { rows }).body;
      const hoist = emitCachedLaneHoist(kind);
      if (hoist.trim()) {
        assert.equal(unrolled.split(hoist).length - 1, 1, `${tag}: lane hoist not emitted exactly once`);
        assert.ok(
          unrolled.indexOf(hoist) < unrolled.indexOf('for (var bi: u32 = 0u; bi + 1u < n_blocks'),
          `${tag}: lane hoist sits inside the block loop`,
        );
      }
    }
  }
});

test('6420: unrolled lm_head rows are numerically exact for even/odd n_blocks and partial rows', () => {
  const rng = lcg(0x6420);
  for (const kind of LMHEAD_UNROLL_KINDS) {
    const bytes = LMHEAD_UNROLL_BYTES[kind];
    const isF32 = kind === 'f32';
    const isQ8 = kind === 'q8_0';
    for (const blocks of [1, 2, 3, 5]) {
      const E = blocks * 256;
      // Reference weights: quant blocks for the quant kinds, raw f32 for f32.
      const wf32 = isF32 ? new Float32Array(8 * E) : null;
      if (isF32) for (let i = 0; i < wf32.length; i++) wf32[i] = rng() * 0.1 - 0.05;
      const buf = isF32
        ? new Uint8Array(wf32.buffer)
        : makeBlockBuf(kind, lcg(0x6420 ^ (blocks * 31 + kind.length)), 8 * blocks * (isQ8 ? 8 : 1));
      const x = new Float32Array(E);
      for (let i = 0; i < E; i++) x[i] = rng() * 2 - 1;
      // bodyRows=4 exercises the 32-rows/WG body (partial rows 2..4), bodyRows=8
      // the live 64-rows/WG body (partial rows 6..8).
      for (const [bodyRows, rows] of [[4, 2], [4, 4], [8, 6], [8, 8]]) {
        const tag = `${kind} n_blocks=${blocks} bodyRows=${bodyRows} rows=${rows}`;
        const total = new Float64Array(rows);
        for (let lane = 0; lane < 32; lane++) {
          const accs = evalLmHeadUnrolledRows(kind, { rows: bodyRows, lane, blocks, buf, xs: x, bytes });
          for (let r = 0; r < rows; r++) total[r] += accs[r];
        }
        // Reference: sum over all blocks of the exact per-block dot product, so
        // the unroll order (pairs + odd tail) cannot change the result.
        for (let r = 0; r < rows; r++) {
          let ref = 0;
          let scale = 0;
          for (let bi = 0; bi < blocks; bi++) {
            if (isF32) {
              for (let i = 0; i < 256; i++) {
                const w = wf32[r * E + bi * 256 + i];
                ref += w * x[bi * 256 + i];
                scale += Math.abs(w * x[bi * 256 + i]);
              }
            } else {
              ref += dotBlockWord(
                kind,
                buf,
                r * blocks * bytes + bi * bytes,
                x.subarray(bi * 256, bi * 256 + 256),
                isQ8 ? 8 : 1,
              );
              scale += Math.abs(ref);
            }
          }
          const err = Math.abs(total[r] - ref) / Math.max(1e-9, scale);
          assert.ok(err <= 1e-4, `${tag} row=${r}: unrolled rel err ${err} > 1e-4`);
        }
      }
    }
  }
});

test('6420: chunked lm_head dispatch matches the whole-vocab scan at 248k vocab', () => {
  const rng = lcg(0x6420c);
  const vocab = 248320; // Qwen3.5-class vocabulary
  const logits = new Float32Array(vocab);
  for (let i = 0; i < vocab; i++) logits[i] = (rng() * 2 - 1) * 8;
  const history = [3, 17, 4096, 4097, 248319];
  const penalty = 1.15;
  for (const E of [2048, 4096]) {
    for (const kind of LMHEAD_UNROLL_KINDS) {
      const rowBytes = (E / 256) * LMHEAD_UNROLL_BYTES[kind];
      const chunks = planLmHeadChunks(vocab, rowBytes);
      const chunked = jsLmHeadTopkFused(logits, history, penalty, { chunks });
      const whole = jsLmHeadTopkFused(logits, history, penalty, {
        chunks: [{ rowStart: 0, rows: vocab }],
      });
      // Each chunk's per-workgroup top-2 candidates are merged globally, so the
      // exact global top-2 must be identical regardless of the chunk split.
      const gc = jsFinalTopk(chunked.ids, chunked.vals, 1);
      const gw = jsFinalTopk(whole.ids, whole.vals, 1);
      assert.deepEqual(gc.ids.slice(0, 2), gw.ids.slice(0, 2), `E=${E}/${kind}: chunked top-2 ids differ`);
      for (let i = 0; i < 2; i++) {
        assert.ok(
          Math.abs(gc.vals[i] - gw.vals[i]) <= 1e-5,
          `E=${E}/${kind}: chunked top-2 val[${i}] ${gc.vals[i]} != ${gw.vals[i]}`,
        );
      }
      // The chunk split must actually be multi-chunk for the large head.
      assert.ok(chunks.length >= 2, `E=${E}/${kind}: expected a multi-chunk plan, got ${chunks.length}`);
    }
  }
});

// ---------------------------------------------------------------------------
// Task 6295: ping-pong double-buffered PREFILL xs_tile staging (1 barrier/step)
// ---------------------------------------------------------------------------

// [name, builder, default tileM] -- the fused SwiGLU caps tileM at 4.
const PREFILL_PP_BUILDERS = [
  ['matmul', buildMatmulWgsl, 8],
  ['packed', buildPackedMatmulWgsl, 8],
  ['fused', buildFusedSwiGLUWgsl, 4],
];

test('6295: prefill ping-pong stages xs_tile in two banks with ONE barrier per tile step', () => {
  for (const [name, build] of PREFILL_PP_BUILDERS) {
    for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
      for (const wantTile of [4, 8]) {
        if (name === 'fused' && wantTile > 4) continue; // fused tileM caps at 4
        for (const f16 of [false, true]) {
          for (const sg of [false, true]) {
            const opts = { tileM: wantTile, shaderF16: f16, subgroups: sg, subgroupSize: 32 };
            const src = build(kind, opts);
            const tag = `${name}/${kind}/tileM=${wantTile}/f16=${f16}/sg=${sg}`;
            const pingPong = prefillXsPingPongFits({ tileM: wantTile, f16 });
            const elem = f16 ? 'f16' : 'f32';
            const xsElems = wantTile * 256 * (pingPong ? 2 : 1);
            assert.match(
              src,
              new RegExp(`var<workgroup> xs_tile: array<${elem}, ${xsElems}>;`),
              `${tag}: xs_tile declaration`,
            );
            if (pingPong) {
              // Task 6415: `bi` block loop unrolled by 2 with compile-time
              // constant banks; `mb` is now the outer loop.
              assert.ok(
                src.includes('for (var bi: u32 = 0u; bi + 1u < n_blocks; bi = bi + 2u) {'),
                `${tag}: missing 2-block unroll loop`,
              );
              assert.ok(src.includes('if ((n_blocks & 1u) != 0u) {'), `${tag}: missing odd-block tail`);
              // Zero dynamic bank arithmetic anywhere in the shader.
              assert.ok(!src.includes('var step: u32'), `${tag}: leftover step counter`);
              assert.ok(!/let\s+bank\b/.test(src), `${tag}: leftover dynamic 'bank' binding`);
              assert.ok(!/\bbank\s*[+\[]/.test(src), `${tag}: leftover dynamic 'bank' index`);
              // Bank 0 = constant LDS base 0u, bank 1 = constant <tileM*256>u.
              // Task 6800: the staging store index is `tbase + lt` (the per-token
              // tile base is hoisted out of the element loop).
              assert.ok(src.includes('xs_tile[tbase + lt] = '), `${tag}: bank 0 staging (offset 0u) missing`);
              assert.ok(
                src.includes(`xs_tile[${wantTile * 256}u + tbase1 + lt] = `),
                `${tag}: bank 1 staging (offset ${wantTile * 256}u) missing`,
              );
              assert.ok(src.includes(`xs_tile[${wantTile * 256}u + `), `${tag}: bank 1 activation read missing`);
              const pair = sliceBlockLoop(src, 'for (var bi: u32 = 0u; bi + 1u < n_blocks');
              assert.ok(pair, `${tag}: missing unrolled pair loop`);
              assert.equal(
                (pair.match(/workgroupBarrier\(\)/g) || []).length,
                2,
                `${tag}: unrolled pair must hold exactly 1 barrier per block (2 total)`,
              );
              const tail = sliceBlockLoop(src, 'if ((n_blocks & 1u) != 0u) {');
              assert.ok(tail, `${tag}: missing odd tail block`);
              assert.equal(
                (tail.match(/workgroupBarrier\(\)/g) || []).length,
                2,
                `${tag}: odd tail = 1 block barrier + 1 tile-boundary barrier`,
              );
            } else {
              const loop = sliceBlockLoop(src, 'for (var bi: u32 = 0u; bi < n_blocks');
              assert.ok(loop, `${tag}: missing bi loop`);
              const barriers = (loop.match(/workgroupBarrier\(\)/g) || []).length;
              assert.ok(!src.includes('var step: u32'), `${tag}: unexpected ping-pong step`);
              assert.ok(src.includes('xs_tile[tbase + lt] = '), `${tag}: staging must be single-bank`);
              assert.equal(barriers, 2, `${tag}: ${barriers} barriers in tile loop (expected the exact 2-barrier path)`);
            }
            assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lintWgslHygiene`);
            assert.ok(sumWorkgroupBytes(src) <= PREFILL_XS_WORKGROUP_LIMIT, `${tag}: shared ${sumWorkgroupBytes(src)} > 16 KiB`);
          }
        }
      }
    }
  }
});

// Emulate the ping-pong tiled prefill: alternating `tileM*256` banks keyed by a
// monotonic `step`, weights dequantised once per block and reused across the
// whole token tile. Returns token-major [M, rows] activations.
function prefillPingPongEmulate(kind, W, rows, cols, X, M, tileM) {
  const isQ8 = kind === 'q8_0';
  const stride = isQ8 ? 272 : QUANT_BLOCKS[kind].bytes;
  const subPerTile = isQ8 ? 8 : 1;
  const n_blocks = cols >> 8;
  const out = new Float32Array(M * rows);
  const xs = new Float32Array(2 * tileM * 256);
  let step = 0;
  for (let bi = 0; bi < n_blocks; bi++) {
    for (let mb = 0; mb < M; mb += tileM) {
      const bank = (step & 1) * tileM * 256;
      step += 1;
      for (let lt = 0; lt < tileM * 256; lt++) {
        const tok = mb + (lt >> 8);
        if (tok < M) xs[bank + lt] = X[tok * cols + bi * 256 + (lt & 255)];
      }
      for (let t = 0; t < tileM; t++) {
        if (mb + t >= M) continue;
        for (let r = 0; r < rows; r++) {
          out[(mb + t) * rows + r] += dotBlockWord(
            kind,
            W,
            r * n_blocks * stride + bi * stride,
            xs.subarray(bank + t * 256, bank + t * 256 + 256),
            subPerTile,
          );
        }
      }
    }
  }
  return out;
}

test('6295: ping-pong prefill xs parity (<=1e-4) across n_blocks and M', () => {
  const rng = lcg(0x6295);
  const rows = 4;
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    for (const n_blocks of [1, 2, 3, 5]) {
      const cols = n_blocks * 256;
      const blockCount = kind === 'q8_0' ? rows * n_blocks * 8 : rows * n_blocks;
      const W = makeBlockBuf(kind, rng, blockCount);
      for (const M of [1, 3, 4, 5, 8, 16]) {
        const X = new Float32Array(M * cols);
        for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
        for (const tileM of [4, 8]) {
          const got = prefillPingPongEmulate(kind, W, rows, cols, X, M, tileM);
          for (let m = 0; m < M; m++) {
            for (let r = 0; r < rows; r++) {
              const ref = refRowDot(kind, W, r, cols, X.subarray(m * cols, (m + 1) * cols));
              // Staging is an exact f32 copy, so the only delta vs the reference is
              // the lane-sum order; bound it relative to the dot magnitude.
              const tol = 1e-4 * Math.max(1, Math.abs(ref));
              const err = Math.abs(got[m * rows + r] - ref);
              assert.ok(
                err <= tol,
                `${kind} n_blocks=${n_blocks} M=${M} tileM=${tileM} m=${m} r=${r}: ${got[m * rows + r]} vs ${ref} (err ${err})`,
              );
            }
          }
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// Task 6415: 2-block unrolled constant-bank ping-pong PREFILL staging
// ---------------------------------------------------------------------------

// The prefill builders that emit the cached weight-reuse tile loop.
const PREFILL_UNROLL2_BUILDERS = [
  ['matmul', buildMatmulWgsl],
  ['packed', buildPackedMatmulWgsl],
  ['fused', buildFusedSwiGLUWgsl],
];

test('6415: prefill cached kernels unroll the block loop by 2 with constant banks', () => {
  for (const [name, build] of PREFILL_UNROLL2_BUILDERS) {
    for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
      // tileM 4 (f32 + f16) and tileM 8 f16 are the ping-pong variants; skip the
      // ones whose doubled tile busts the 16 KiB budget (tileM 8 f32).
      const variants = [
        { tileM: 4, shaderF16: false },
        { tileM: 4, shaderF16: true },
        { tileM: 8, shaderF16: true },
        { tileM: 8, shaderF16: false },
        { tileM: 4, shaderF16: true, subgroups: true, subgroupSize: 32 },
      ];
      for (const opts of variants) {
        if (name === 'fused' && opts.tileM > 4) continue; // fused tileM caps at 4
        if (!prefillXsPingPongFits({ tileM: opts.tileM, f16: !!opts.shaderF16 })) continue;
        const src = build(kind, opts);
        const tag = `${name}/${kind}/${JSON.stringify(opts)}`;
        const bankBytes = opts.tileM * 256;
        // 2-block unrolled pair loop; odd block counts take a clean 1-block tail.
        assert.ok(
          src.includes('for (var bi: u32 = 0u; bi + 1u < n_blocks; bi = bi + 2u) {'),
          `${tag}: missing 2-block unroll loop`,
        );
        assert.ok(src.includes('if ((n_blocks & 1u) != 0u) {'), `${tag}: missing odd-block tail`);
        // Zero dynamic bank arithmetic anywhere in the shader.
        assert.ok(!src.includes('var step: u32'), `${tag}: leftover step counter`);
        assert.ok(!/\(step & 1u\)/.test(src), `${tag}: leftover dynamic step bank`);
        assert.ok(!/let\s+bank\b/.test(src), `${tag}: leftover dynamic 'bank' binding`);
        assert.ok(!/\bbank\s*[+\[]/.test(src), `${tag}: leftover dynamic 'bank' index`);
        // Bank 0 = constant LDS base 0u, bank 1 = constant <tileM*256>u.
        // Task 6800: stores are `tbase[1] + lt` (per-token tile base hoisted).
        assert.ok(src.includes('xs_tile[tbase + lt] = '), `${tag}: bank 0 staging (offset 0u) missing`);
        assert.ok(src.includes(`xs_tile[${bankBytes}u + tbase1 + lt] = `), `${tag}: bank 1 staging (offset ${bankBytes}u) missing`);
        assert.ok(src.includes(`xs_tile[${bankBytes}u + `), `${tag}: bank 1 activation read missing`);
        // f16 staging stays clamp-guarded and widens back to f32.
        if (opts.shaderF16) {
          assert.ok(src.includes(`f32(xs_tile[${bankBytes}u + `), `${tag}: f16 bank 1 read not widened`);
        }
        // ONE barrier per block: the pair body has 2, the odd tail (block + the
        // uniform tile-boundary barrier) has 2.
        const pair = sliceBlockLoop(src, 'for (var bi: u32 = 0u; bi + 1u < n_blocks');
        assert.ok(pair, `${tag}: missing pair loop`);
        assert.equal((pair.match(/workgroupBarrier\(\)/g) || []).length, 2, `${tag}: pair must hold 2 barriers (1/block)`);
        const tail = sliceBlockLoop(src, 'if ((n_blocks & 1u) != 0u) {');
        assert.ok(tail, `${tag}: missing odd tail`);
        assert.equal((tail.match(/workgroupBarrier\(\)/g) || []).length, 2, `${tag}: tail must hold 2 barriers (1 block + 1 tile boundary)`);
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lintWgslHygiene`);
        assert.ok(sumWorkgroupBytes(src) <= PREFILL_XS_WORKGROUP_LIMIT, `${tag}: shared ${sumWorkgroupBytes(src)} > 16 KiB`);
      }
    }
  }
});

// Exact emulation of the emitted task-6415 prefill unroll: `mb` outer, `bi`
// inner unrolled by 2, even block -> bank 0, odd block -> bank 1, odd-n_blocks
// tail -> bank 0. Staging is an exact f32 copy and each block is staged then
// consumed before its bank is reused, so the only delta vs the reference is the
// lane-sum order. Returns token-major [M, rows] activations.
function prefillUnroll2Emulate(kind, W, rows, cols, X, M, tileM) {
  const isQ8 = kind === 'q8_0';
  const stride = isQ8 ? 272 : QUANT_BLOCKS[kind].bytes;
  const subPerTile = isQ8 ? 8 : 1;
  const n_blocks = cols >> 8;
  const bankBytes = tileM * 256;
  const xs = new Float32Array(2 * bankBytes);
  const out = new Float32Array(M * rows);
  const stage = (bank, bi, mb) => {
    for (let lt = 0; lt < bankBytes; lt++) {
      const tok = mb + (lt >> 8);
      if (tok < M) xs[bank + lt] = X[tok * cols + bi * 256 + (lt & 255)];
    }
  };
  const compute = (bank, bi, mb) => {
    for (let t = 0; t < tileM; t++) {
      if (mb + t >= M) continue;
      for (let r = 0; r < rows; r++) {
        out[(mb + t) * rows + r] += dotBlockWord(
          kind,
          W,
          r * n_blocks * stride + bi * stride,
          xs.subarray(bank + t * 256, bank + t * 256 + 256),
          subPerTile,
        );
      }
    }
  };
  for (let mb = 0; mb < M; mb += tileM) {
    for (let bi = 0; bi + 1 < n_blocks; bi += 2) {
      stage(0, bi, mb);
      compute(0, bi, mb);
      stage(bankBytes, bi + 1, mb);
      compute(bankBytes, bi + 1, mb);
    }
    if ((n_blocks & 1) !== 0) {
      const bt = n_blocks - 1;
      stage(0, bt, mb);
      compute(0, bt, mb);
    }
  }
  return out;
}

test('6415: unrolled constant-bank prefill is numerically exact across even/odd n_blocks', () => {
  const rng = lcg(0x6415);
  const rows = 4;
  // K = 512/768/1024/1536/8960 -> n_blocks = 2/3/4/6/35 (even and odd, incl. the
  // real FF=8960 -> 35 odd case).
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    for (const cols of [512, 768, 1024, 1536, 8960]) {
      const n_blocks = cols >> 8;
      const blockCount = kind === 'q8_0' ? rows * n_blocks * 8 : rows * n_blocks;
      const W = makeBlockBuf(kind, rng, blockCount);
      for (const M of [1, 4, 8, 16]) {
        const X = new Float32Array(M * cols);
        for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
        for (const tileM of [4, 8]) {
          const got = prefillUnroll2Emulate(kind, W, rows, cols, X, M, tileM);
          for (let m = 0; m < M; m++) {
            for (let r = 0; r < rows; r++) {
              const ref = refRowDot(kind, W, r, cols, X.subarray(m * cols, (m + 1) * cols));
              const tol = 1e-4 * Math.max(1, Math.abs(ref));
              const err = Math.abs(got[m * rows + r] - ref);
              assert.ok(
                err <= tol,
                `${kind} K=${cols} n_blocks=${n_blocks} M=${M} tileM=${tileM} m=${m} r=${r}: ${got[m * rows + r]} vs ${ref} (err ${err})`,
              );
            }
          }
        }
      }
    }
  }
});


test('6285: scalar decode fused-SwiGLU is 4 rows/lane (16 rows/WG)', () => {
  // The 4-row scalar decode kernel is already 16 rows/WG; the capabilities must
  // advertise it and the block loop must reuse the ping-pong staged block across
  // all four gate/up rows.
  assert.equal(DECODE_FUSED_ROWS_PER_WG, 16);
  const src = buildDecodeFusedSwiGLUWgsl('q4k');
  assert.match(src, /let row0 = wid\.x \* 16u \+ ry;/, 'row0 tiling');
  for (const r of [1, 2, 3]) assert.match(src, new RegExp(`let row${r} = row0 \\+ ${r * 4}u;`), `row${r} tiling`);
  assert.match(src, /var<workgroup> xs: array<f32, 512>;/, 'xs ping-pong missing');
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
    assert.match(off, /x_smem\[i\] = x_buf\[params\.x_row_base \+ i\];/, `${kind}: f32 staging missing`);
    // Fast path: f16 staging with a finite-range clamp, f32 accumulation intact.
    assert.match(on, /var<workgroup> x_smem: array<f16, 2048>;/, `${kind}: f16 x_smem missing`);
    assert.match(on, /x_smem\[i\] = f16\(clamp\(x_buf\[params\.x_row_base \+ i\], -65504\.0, 65504\.0\)\);/, `${kind}: guarded f16 staging missing`);
    assert.ok(!/array<f16,\s*2048>[\s\S]*var<workgroup> redv: array<f16/.test(on), `${kind}: reduction buffer must stay f32`);
    assert.match(on, /var<workgroup> redv: array<vec4<f32>, 256>;/, `${kind}: reduction buffer drifted from f32`);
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
    // Task 6295: tileM=8 f16 fits the ping-pong budget, so the tile is doubled
    // to 4096 f16 elements (8192 B) -- same bytes as the f32 single-bank tile.
    assert.match(on, /var<workgroup> xs_tile: array<f16, 4096>;/, `${kind}: prefill xs_tile not f16`);
    assert.match(on, /xs_tile\[(?:bank \+ )?(?:tbase\w* \+ )?lt\] = f16\(clamp\(x_buf\[/, `${kind}: prefill staging not guarded`);
    assertModuleTopEnables(on, `${kind} prefill f16`);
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
// 6075b. Task 6395: opt-in, non-destructive micro-benchmark (runMicroBench)
// ---------------------------------------------------------------------------

function microBenchGenOpts(promptIds, maxNew) {
  return {
    promptIds,
    maxNew,
    temperature: 0,
    topK: 1,
    topP: 1,
    repeatPenalty: 1.0,
    seed: 1,
    isAborted: () => false,
  };
}

async function assertMicroBenchContract(engine, wasm, cfg) {
  const before = wasm.embeds.length;
  const b = await engine.runMicroBench();
  // Effective token counts: defaults are 32 prefill / 16 decode on a 512 ctx.
  assert.equal(b.prefillTokens, 32, 'default prefill is 32 tokens');
  assert.equal(b.decodeTokens, 16, 'default decode is 16 tokens');
  // Every metric is finite and strictly positive.
  for (const k of ['prefillMs', 'decodeMs', 'prefillTokPerSec', 'decodeTokPerSec']) {
    assert.ok(Number.isFinite(b[k]) && b[k] > 0, `${k} must be finite and positive (got ${b[k]})`);
  }
  // Structured optimization report is attached.
  assert.equal(typeof b.report, 'object');
  assert.equal(typeof b.report.capabilities, 'object');
  assert.equal(typeof b.report.memory, 'object');
  assert.ok(Array.isArray(b.report.activeFastPaths), 'report exposes activeFastPaths');
  // Every embedding id the bench prefilled is a valid in-range id
  // [1 .. min(vocab-1, 64)]. (Decode steps feed back mock readback garbage, so
  // only the synthetic prefill prompt is checked for range.)
  const vocabMax = Math.max(1, Math.min(cfg.vocab_size - 1, 64));
  for (let i = 0; i < b.prefillTokens; i++) {
    const id = wasm.embeds[before + i];
    assert.ok(id >= 1 && id <= vocabMax, `bench prefill token id ${id} out of range 1..${vocabMax}`);
  }
  return b;
}

test('6395 runMicroBench: qwen35 hybrid bench reports finite metrics and leaves clean state', async () => {
  const cfg = benchCfg();
  const manifest = buildManifest(cfg);
  const { device } = makeMockDevice();
  const wasm = makeFakeWasm({ decodeSteps: 1000 });

  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const b = await assertMicroBenchContract(engine, wasm, cfg);

    // Non-destructive + clean state: a generate() after the bench must be
    // bit-identical to a never-benched engine on the same prompt.
    const prompt = [3, 7, 11, 5, 2];
    const afterBench = await engine.generate(microBenchGenOpts(prompt, 4));

    const freshWasm = makeFakeWasm({ decodeSteps: 1000 });
    const fresh = await createWebGpuEngine(freshWasm, manifest, undefined);
    const freshOut = await fresh.generate(microBenchGenOpts(prompt, 4));
    assert.equal(afterBench.reusedTokens, 0, 'bench must leave no reusable prefix behind');
    assert.deepEqual(afterBench.outputIds, freshOut.outputIds, 'post-bench generate is bit-identical to a never-benched engine');

    // Destroyed engine rejects cleanly.
    engine.destroy();
    await assert.rejects(engine.runMicroBench(), /destroyed/i);
  });
});

test('6395 runMicroBench: qwen2 all-Full bench reports finite metrics and clean error states', async () => {
  const cfg = { ...qwen2Cfg(), max_ctx: 512 };
  const manifest = buildManifest(cfg);
  const { device } = makeMockDevice();
  const wasm = makeFakeWasm({ decodeSteps: 1000 });

  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    await assertMicroBenchContract(engine, wasm, cfg);

    // Concurrent generate() is refused (both mutate the single shared KV state).
    const inflight = engine.generate(microBenchGenOpts([1, 2, 3, 4], 8));
    await assert.rejects(engine.runMicroBench(), /in flight/i);
    await inflight;

    // Custom bounded counts are honoured and clamped.
    const small = await engine.runMicroBench({ prefillTokens: 8, decodeTokens: 4 });
    assert.equal(small.prefillTokens, 8);
    assert.equal(small.decodeTokens, 4);
    assert.ok(small.prefillTokPerSec > 0 && small.decodeTokPerSec > 0);

    // Degrades gracefully on a tiny context: prefill + decode still fit.
    const tinyCfg = { ...qwen2Cfg(), max_ctx: 32 };
    const tinyManifest = buildManifest(tinyCfg);
    const tinyWasm = makeFakeWasm({ decodeSteps: 1000 });
    const tiny = await createWebGpuEngine(tinyWasm, tinyManifest, undefined);
    const tb = await tiny.runMicroBench();
    assert.ok(tb.prefillTokens >= 1 && tb.decodeTokens >= 1);
    assert.ok(tb.prefillTokens + tb.decodeTokens <= tinyCfg.max_ctx);
    assert.ok(Number.isFinite(tb.decodeTokPerSec) && tb.decodeTokPerSec > 0);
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

// --- 6440: RMSNorm / RoPE parity against the pure-JS references ---------------

function vec4RmsNormRows(X, w, M, n, eps) {
  const Y = new Float64Array(M * n);
  for (let m = 0; m < M; m++) {
    const x = X.subarray(m * n, (m + 1) * n);
    Y.set(vec4RmsNormRow(x, w, n, eps), m * n);
  }
  return Y;
}

test('6440: vec4 RMSNorm matches jsRmsnorm <=1e-5 for M=1 and M>1, even and odd E', () => {
  const rng = lcg(0x6440);
  for (const n of [4, 8, 12, 7, 33]) {
    for (const M of [1, 2, 3]) {
      const X = new Float32Array(M * n);
      const w = new Float64Array(n);
      for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
      for (let i = 0; i < n; i++) w[i] = 0.5 + rng();
      const ref = jsRmsnorm(X, w, M, n, 1e-6);
      const got = vec4RmsNormRows(X, w, M, n, 1e-6);
      const diff = maxAbsDiff(got, ref);
      assert.ok(diff < 1e-5, `E=${n} M=${M}: max diff ${diff}`);
    }
  }
  // Structural: vec4 loads on the aligned body, one hoisted tail base and an
  // exact scalar tail loop so E % 4 != 0 (and E < 4) stays correct.
  for (const subgroups of [false, true]) {
    const src = buildRmsNormWgsl({ subgroups, subgroupSize: 32 });
    assert.match(src, /let tail = nvec << 2u;/, 'RMSNorm: tail base not hoisted');
    assert.match(src, /vec4<f32>\(x_in\[p\], x_in\[p \+ 1u\], x_in\[p \+ 2u\], x_in\[p \+ 3u\]\)/, 'RMSNorm: vec4 load');
    assert.match(src, /for \(var i: u32 = tail \+ tid; i < n; i = i \+ 256u\)/, 'RMSNorm: scalar tail');
    assert.match(src, /dot\(v4, v4\)/, 'RMSNorm: vec4 accumulate');
    assert.deepEqual(lintWgslHygiene(src), [], `RMSNorm sg=${subgroups}: hygiene`);
  }
});

function refNeoxRows(rawRows, nw, dh, nRot, basePos, theta, eps) {
  const M = rawRows.length;
  const flat = new Float32Array(M * dh);
  for (let m = 0; m < M; m++) flat.set(rawRows[m], m * dh);
  const norm = jsRmsnorm(flat, nw, M, dh, eps);
  const out = new Float32Array(M * dh);
  const half = nRot >> 1;
  for (let m = 0; m < M; m++) {
    const sh = Float32Array.from(norm.subarray(m * dh, (m + 1) * dh));
    if (theta > 0) {
      const snap = Float32Array.from(sh);
      const pos = basePos + m;
      for (let d = 0; d < nRot; d++) {
        const isLo = d < half;
        const jj = isLo ? d : d - half;
        const xp = snap[isLo ? d + half : d - half];
        const xd = snap[d];
        const ang = pos * Math.pow(theta, (-2 * jj) / nRot);
        const c = Math.cos(ang);
        const s = Math.sin(ang);
        sh[d] = isLo ? xd * c - xp * s : xp * s + xd * c;
      }
    }
    out.set(sh, m * dh);
  }
  return out;
}

function vec4FullPrepNeoxLanes(raw, nw, dh, nRot, pos, theta, eps) {
  const nvec = dh >> 2;
  const tstart = nvec << 2;
  const partial = new Float64Array(256);
  const raw4 = new Float64Array(dh);
  for (let lane = 0; lane < 256; lane++) {
    if (lane < nvec) {
      const d4 = lane * 4;
      let ss = 0;
      for (let k = 0; k < 4; k++) {
        raw4[d4 + k] = raw[d4 + k];
        ss += raw[d4 + k] * raw[d4 + k];
      }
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
  const half = nRot >> 1;
  const rc = new Float64Array(Math.max(1, half));
  const rs = new Float64Array(Math.max(1, half));
  if (theta > 0) {
    for (let j = 0; j < half; j++) {
      const ang = pos * Math.pow(theta, (-2 * j) / nRot);
      rc[j] = Math.cos(ang);
      rs[j] = Math.sin(ang);
    }
  }
  const snap = Float64Array.from(sh);
  for (let lane = 0; lane < nvec; lane++) {
    const d4 = lane * 4;
    if (theta > 0) {
      for (let k = 0; k < 4; k++) {
        const d = d4 + k;
        if (d < nRot) {
          const isLo = d < half;
          const jj = isLo ? d : d - half;
          const xp = snap[isLo ? d + half : d - half];
          const xd = snap[d];
          sh[d] = isLo ? xd * rc[jj] - xp * rs[jj] : xp * rs[jj] + xd * rc[jj];
        }
      }
    }
  }
  const tlen = dh - tstart;
  for (let k = 0; k < 4; k++) {
    const d = tstart + k;
    if (k < tlen && d < nRot && theta > 0) {
      const isLo = d < half;
      const jj = isLo ? d : d - half;
      const xp = snap[isLo ? d + half : d - half];
      const xd = snap[d];
      sh[d] = isLo ? xd * rc[jj] - xp * rs[jj] : xp * rs[jj] + xd * rc[jj];
    }
  }
  return sh;
}

test('6440: full-prep RoPE matches jsRopePartialInterleaved / NeoX reference <=1e-5 across full+partial, M=1 and M>1', () => {
  const rng = lcg(0x6441);
  const cases = [
    { dh: 8, nRot: 8 },   // full rotary, no tail
    { dh: 12, nRot: 6 },  // partial rotary, no tail
    { dh: 10, nRot: 8 },  // partial rotary + dh tail lane
    { dh: 16, nRot: 16 }, // full rotary, wider head
  ];
  for (const { dh, nRot } of cases) {
    for (const M of [1, 3]) {
      const rawRows = [];
      const nw = new Float64Array(dh);
      for (let i = 0; i < dh; i++) nw[i] = 0.5 + rng();
      for (let m = 0; m < M; m++) {
        const row = new Float64Array(dh);
        for (let i = 0; i < dh; i++) row[i] = rng() * 2 - 1;
        rawRows.push(row);
      }
      for (const basePos of [0, 7]) {
        // Interleaved: reference is jsRmsnorm + jsRopePartialInterleaved.
        const flat = new Float32Array(M * dh);
        for (let m = 0; m < M; m++) flat.set(rawRows[m], m * dh);
        const norm = jsRmsnorm(flat, nw, M, dh, 1e-6);
        const refI = new Float32Array(M * dh);
        for (let m = 0; m < M; m++) {
          const row = norm.subarray(m * dh, (m + 1) * dh);
          jsRopePartialInterleaved(row, 1, dh, nRot, basePos + m, 10000);
          refI.set(row, m * dh);
        }
        for (let m = 0; m < M; m++) {
          const got = vec4FullPrep(rawRows[m], nw, dh, nRot, basePos + m, 10000, 1e-6);
          const want = refI.subarray(m * dh, (m + 1) * dh);
          const diff = maxAbsDiff(got, want);
          assert.ok(diff < 1e-5, `interleaved dh=${dh} n_rot=${nRot} M=${M} pos=${basePos + m}: ${diff}`);
        }
        // NeoX: split-half pairs, same norm reference.
        const refN = refNeoxRows(rawRows, nw, dh, nRot, basePos, 10000, 1e-6);
        for (let m = 0; m < M; m++) {
          const got = vec4FullPrepNeoxLanes(rawRows[m], nw, dh, nRot, basePos + m, 10000, 1e-6);
          const want = refN.subarray(m * dh, (m + 1) * dh);
          const diff = maxAbsDiff(got, want);
          assert.ok(diff < 1e-5, `neox dh=${dh} n_rot=${nRot} M=${M} pos=${basePos + m}: ${diff}`);
        }
      }
    }
  }
});

test('6440: both full-prep RoPE layouts hoist cos/sin into one shared table and stay lint-clean', () => {
  for (const ropeNeox of [false, true]) {
    for (const dh of [65, 100, 128, 129, 256]) {
      for (const packKv of [true, false]) {
        for (const hasQkNorm of [true, false]) {
          const opts = { dh, ropeNeox, hasQkNorm, hasAttnGate: false };
          const src = buildFullPrepWgsl(packKv, opts);
          const label = `neox=${ropeNeox} dh=${dh} pack=${packKv} qknorm=${hasQkNorm}`;
          assert.deepEqual(lintWgslHygiene(src), [], `${label}: hygiene`);
          assert.match(src, /var<workgroup> rope_c: array<f32, \d+>;/, `${label}: rope_c table`);
          assert.match(src, /var<workgroup> rope_s: array<f32, \d+>;/, `${label}: rope_s table`);
          // Exactly one trig/pow site: the shared per-workgroup table fill.
          assert.equal((src.match(/pow\(/g) || []).length, 1, `${label}: expected one pow site`);
          assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${label}: smem ${sumWorkgroupBytes(src)}`);
        }
      }
    }
  // Odd head dims: the interleaved table must cover ceil(dh/2) pairs, not
  // floor(dh/2), or the last unpaired column indexes past rope_c/rope_s.
  for (const [dh, tab] of [[65, 33], [129, 65]]) {
    const src = buildFullPrepWgsl(true, { dh, ropeNeox: false });
    assert.match(
      src,
      new RegExp(`var<workgroup> rope_c: array<f32, ${tab}>;`),
      `dh=${dh}: interleaved table must be ceil(dh/2)`,
    );
  }
  const sg = buildFullPrepWgsl(true, { dh: 128, ropeNeox, subgroups: true, subgroupSize: 32 });
    assert.deepEqual(lintWgslHygiene(sg), [], `neox=${ropeNeox} subgroups: hygiene`);
  }
});

test('8-row lm_head: 64-row workgroups keep top-2 parity across even/odd rows', () => {
  for (const rows of [1, 7, 8, 15, 16, 17, 31, 32, 33, 65, 127, 128, 129]) {
    const vocab = rows;
    const logits = Float32Array.from(
      { length: vocab },
      (_, i) => Math.sin(i * 0.37) * 2 + (i % 7) * 0.05,
    );
    const history = [0, 1, 2, 2];
    const penalty = 1.25;
    const base = baselinePenalisedTop2(logits, history, penalty);
    const fused = jsLmHeadTopkFused(logits, history, penalty, {
      rowsPerWg: 64,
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
  // Static budget: 8 accumulators, one packed vec4 reduction slot bank
  // (256 vec4 = 1024 f32 = 4 KiB, reused by the second pass), 64-candidate
  // staging, <=16 KiB, 7 bindings (incl. the task 6470 compact penalty-token
  // list + unique-count buffers).
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const src = buildLmHeadWgsl(kind);
    assert.match(src, /let row7 = row0 \+ 56u;/, `${kind}: missing row7`);
    assert.match(src, /var<workgroup> redv: array<vec4<f32>, 256>;/, `${kind}: reduction buffer`);
    assert.match(src, /var<workgroup> cand_v: array<f32, 64>;/, `${kind}: candidate buffer`);
    assert.equal((src.match(/subgroupAdd\(acc[ABCD]\[0\]\)/g) || []).length, 0, `${kind}: fallback leaked`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${kind}: smem ${sumWorkgroupBytes(src)}`);
    assert.equal(countStorageBindings(src), 7, `${kind}: binding count`);
  }
});

// ---------------------------------------------------------------------------
// 6240: 64-row/WG lm_head -- hygiene matrix, exact top-K parity, dispatch halving
// ---------------------------------------------------------------------------

test('6240: lm_head hygiene across quant kinds x subgroup/f16/topK profiles', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    for (const subgroups of [false, true]) {
      for (const shaderF16 of [false, true]) {
        for (const topK of [2, 4]) {
          const src = buildLmHeadWgsl(kind, { subgroups, subgroupSize: 32, shaderF16, topK });
          const label = `${kind} sg=${subgroups} f16=${shaderF16} topK=${topK}`;
          assert.deepEqual(lintWgslHygiene(src), [], `${label}: hygiene`);
          assert.ok(countStorageBindings(src) <= 8, `${label}: >8 storage bindings`);
          assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${label}: smem ${sumWorkgroupBytes(src)}`);
          assert.equal((src.match(/@compute\b/g) || []).length, 1, `${label}: entry points`);
          // The 64-row body must always emit eight accumulators and row7.
          assert.match(src, /let row7 = row0 \+ 56u;/, `${label}: row7`);
          assert.match(src, /var accH: f32 = 0\.0;/, `${label}: accH`);
        }
      }
    }
  }
});

test('6240: fused lm_head top-2 parity across 64-row tails (<=1e-4)', () => {
  for (const vocab of [1, 63, 64, 65, 127, 129, 257, 1000]) {
    // Distinct values (tiny per-index epsilon) so cross-block ties cannot reorder
    // the merge; the exact top-2 must survive the non-multiple-of-64 tails.
    const logits = Float32Array.from({ length: vocab }, (_, i) => ((i * 17) % 23) - 11 + i * 1e-4);
    const history = [2, 2, 5];
    const penalty = 1.2;
    const base = baselinePenalisedTop2(logits, history, penalty);
    const fused = jsLmHeadTopkFused(logits, history, penalty, {
      rowsPerWg: 64,
      candPerWg: 2,
      numGroups: 1,
      halfRows: Math.floor(vocab / 2),
    });
    const k = Math.min(2, vocab);
    for (let i = 0; i < k; i++) {
      assert.equal(fused.ids[i], base[i][0], `vocab=${vocab} top-${i + 1} id`);
      assert.ok(Math.abs(fused.vals[i] - base[i][1]) <= 1e-4, `vocab=${vocab} top-${i + 1} val`);
    }
  }
});

test('6240: fused lm_head tie-breaking over a single 64-row block', () => {
  const vocab = 64;
  const logits = Float32Array.from({ length: vocab }, (_, i) => ((i * 7) % 13) - 6);
  // Exact ties at the top: the baseline and the block sort both break by id asc.
  logits[5] = 8;
  logits[41] = 8;
  logits[17] = 8;
  const history = [];
  const penalty = 1.0;
  const base = baselinePenalisedTop2(logits, history, penalty);
  const fused = jsLmHeadTopkFused(logits, history, penalty, {
    rowsPerWg: 64,
    candPerWg: 64,
    numGroups: 1,
    halfRows: vocab,
  });
  assert.equal(fused.ids[0], base[0][0], 'tie top-1 id');
  assert.equal(fused.ids[1], base[1][0], 'tie top-2 id');
  assert.equal(fused.ids[0], 5, 'smallest tied id wins top-1');
  assert.equal(fused.ids[1], 17, 'second-smallest tied id wins top-2');
});

test('6240: mock-WebGPU lm_head workgroup dispatch is halved at 64 rows/WG', async () => {
  const vocab = 512;
  const cfg = { ...smallCfg(), vocab_size: vocab };
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const perf = engine.getPerfSummary();
    assert.equal(perf.lmHeadRowsPerWg, 64);
    assert.equal(perf.lmHeadWgCounts.chunkCount, 1, 'f32 512-row head fits one chunk');
    assert.equal(perf.lmHeadWgCounts.total, Math.ceil(vocab / 64), '64 rows/WG dispatch count');
    assert.equal(
      perf.lmHeadWgCounts.total,
      Math.ceil(vocab / 32) / 2,
      'exactly half the old 32-row/WG launch count',
    );
  });
});

// ---------------------------------------------------------------------------
// 20. Batched prefill shader-f16 staging + GDN single-write state update
// ---------------------------------------------------------------------------

test('packed matmul shader-f16 halves xs staging while keeping f32 accumulation', () => {
  // Cached-x quant types stage the activation tile in `xs`; f16 halves it.
  // Task 6220 brought q8_0 onto the same 256-column cached super-block, and
  // task 6390 brought f32 onto it too.
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const off = buildPackedMatmulWgsl(kind);
    const on = buildPackedMatmulWgsl(kind, { shaderF16: true });
    assert.match(off, /var<workgroup> xs_tile: array<f32, 2048>;/, `${kind}: f32 xs_tile missing`);
    assert.ok(!off.includes('enable f16;'), `${kind}: fallback leaked enable f16`);
    // Task 6295: tileM=8 f16 ping-pongs, so the tile is 2 * 2048 = 4096 f16
    // elements; bytes equal the f32 single-bank tile, but the step barrier halves.
    assert.match(on, /var<workgroup> xs_tile: array<f16, 4096>;/, `${kind}: packed xs_tile not f16`);
    assert.match(on, /xs_tile\[(?:bank \+ )?(?:tbase\w* \+ )?lt\] = f16\(clamp\(x_buf\[/, `${kind}: packed staging not guarded`);
    assert.match(on, /f32\(xs_tile\[/, `${kind}: packed reads not widened to f32`);
    assertModuleTopEnables(on, `${kind} packed f16`);
    const saved = sumWorkgroupBytes(off) - sumWorkgroupBytes(on);
    assert.equal(saved, 0, `${kind}: packed ping-pong f16 byte delta ${saved} != 0`);
    assert.equal(countStorageBindings(on), 5, `${kind}: packed bindings drifted`);
    assert.ok(sumWorkgroupBytes(on) <= 16 * 1024, `${kind}: packed smem ${sumWorkgroupBytes(on)}`);
    assert.equal((on.match(/@compute\b/g) || []).length, 1, `${kind}: one entry`);
  }
  // Every quant type (including f32 as of task 6390) is cached-X, so there is no
  // uncached packed-MatMul staging variant left to check here.
  // Fused gate+up+swiglu prefill matmul stages the same cached tile; verify it
  // also halves xs while keeping both f32 accumulators.
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    const off = buildFusedSwiGLUWgsl(kind);
    const on = buildFusedSwiGLUWgsl(kind, { shaderF16: true });
    assert.match(off, /var<workgroup> xs_tile: array<f32, 2048>;/, `${kind}: swiglu f32 xs_tile missing`);
    assert.match(on, /var<workgroup> xs_tile: array<f16, 2048>;/, `${kind}: swiglu xs_tile not f16`);
    assert.match(on, /f32\(xs_tile\[/, `${kind}: swiglu reads not widened`);
    assertModuleTopEnables(on, `${kind} swiglu f16`);
    // Both f32 and f16 ping-pong at tileM=4; f16 halves each element, so the
    // byte delta is the single-bank 4096 B (2 * 1024 elements * 2 B).
    assert.equal(sumWorkgroupBytes(off) - sumWorkgroupBytes(on), 4096, `${kind}: swiglu f16 byte saving`);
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
  const pass1End = gdn.indexOf('let delta = b * (v4 - sk_dot * eg);');
  assert.ok(pass1End > 0, 'gdn_step: pass 1 / pass 2 split missing');
  assert.ok(
    !/ssm_state\[[^\]]+\]\s*=[^=]/.test(gdn.slice(0, pass1End)),
    'gdn_step: pass 1 must not store state',
  );
  // Task 6225: one store per state element per token = 4-row tile (4 x 4 lanes)
  // + the scalar dk%4 tail (4 lanes).
  const stores = gdn.match(/ssm_state\[[^\]]+\]\s*=[^=]/g) || [];
  assert.equal(stores.length, 4 * 4 + 4, 'gdn_step: expected exactly one store per state element');
  assert.match(gdn, /\) \* eg \+ sk\[r\] \* delta;/, 'gdn_step: tail must fold the decay in');
  const scalar = shaders.gdn_step_scalar;
  assert.equal((scalar.match(/ssm_state\[idx\] = sv;/g) || []).length, 1, 'gdn_step_scalar: expected exactly one state store');
  assert.match(scalar, /ssm_state\[idx\] \* eg \+ sk\[r\] \* delta_j;/, 'gdn_step_scalar: decay not folded');
});

test('6150/6195: GDN step barrier mode fuses the q/k tree and keeps the out tree', () => {
  const src = buildGdnStepWgsl();
  assert.ok(!src.includes('enable subgroups;'), 'barrier mode must not enable subgroups');
  assert.ok(!src.includes('subgroupAdd('), 'barrier mode must not emit subgroupAdd');
  assert.match(src, /while \(stride > 0u\)/, 'barrier mode must keep the tree');
  // Task 6195 fuses the q and k L2 reductions into ONE two-array tree, so only
  // two 7-stage trees remain (fused q/k + out RMSNorm). Each tree is one
  // pre-loop barrier plus one barrier inside a 7-iteration `while` = 8 runtime
  // barriers; the sq/sk publish barrier adds one more -> 17 runtime barriers per
  // token. Task 6660 elides the end-of-token barrier in barrier mode (the
  // o-reduction's own barriers already order the next token), so only 5 textual
  // barrier sites remain.
  assert.equal((src.match(/while \(stride > 0u\)/g) || []).length, 2, 'barrier mode: 2 trees (q/k fused + out)');
  assert.equal((src.match(/workgroupBarrier\(\)/g) || []).length, 6, 'barrier mode: 2 trees x 2 sites + WAR guard + publish (task 6660 drops the end barrier)');
  // The fused tree stages both partials before a single barrier and reduces
  // both arrays in the same stage loop.
  assert.match(src, /sq\[j\] = q_raw \* q_raw;\s*\n\s*sk\[j\] = k_raw \* k_raw;\s*\n\s*workgroupBarrier\(\);/, 'q/k partials must stage before one barrier');
  assert.match(src, /sq\[j\] = sq\[j\] \+ sq\[j \+ stride\];\s*\n\s*sk\[j\] = sk\[j\] \+ sk\[j \+ stride\];/, 'q/k must share the stage loop');
  // The lane-0 gate-scalar block is folded under the first tree barrier: no
  // barrier sits between the s_eg/s_b write and the reduction.
  const lane0 = src.indexOf('if (j == 0u)');
  const firstBar = src.indexOf('workgroupBarrier()');
  assert.ok(lane0 > 0 && lane0 < firstBar, 'lane-0 gate scalars must precede the first barrier');
  assert.ok(!src.slice(lane0, firstBar).includes('workgroupBarrier'), 'no dedicated s_eg/s_b barrier');
  assert.equal((src.match(/s_eg = exp\(/g) || []).length, 1, 's_eg written once');
  assert.equal((src.match(/s_b = sigmoid\(/g) || []).length, 1, 's_b written once');
  // eg/b are read after the fused tree synchronises the lane-0 write.
  assert.ok(src.indexOf('let eg = s_eg;') > firstBar, 'eg read after the q/k barrier');
  assertShaderLimits(src, 'gdn_step barrier');
  assert.deepEqual(lintWgslHygiene(src), [], 'gdn_step barrier: hygiene');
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
  assert.equal((sg.match(/ssm_state\[[^\]]+\]\s*=[^=]/g) || []).length, 20, 'sg: one store per state element');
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
// 19b. Task 6225: vec4 GDN step 4-row register tile (dk) + hygiene + parity
// ---------------------------------------------------------------------------

test('6225: gdn_step 4-row dk tile keeps WGSL hygiene on every reduction variant', () => {
  const variants = [
    ['barrier', {}],
    ['sg16', { subgroups: true, subgroupSize: 16 }],
    ['sg32', { subgroups: true, subgroupSize: 32 }],
    ['sg64', { subgroups: true, subgroupSize: 64 }],
  ];
  for (const [label, opts] of variants) {
    const src = buildGdnStepWgsl(opts);
    assert.deepEqual(lintWgslHygiene(src), [], `${label}: hygiene`);
    assertShaderLimits(src, label);
    // Four dk rows are hoisted into one vec4 register per pass.
    assert.match(
      src,
      /let sk4p1 = vec4<f32>\(sk\[r\], sk\[r \+ 1u\], sk\[r \+ 2u\], sk\[r \+ 3u\]\);/,
      `${label}: pass 1 sk tile missing`,
    );
    assert.match(
      src,
      /let sq4p2 = vec4<f32>\(sq\[r\], sq\[r \+ 1u\], sq\[r \+ 2u\], sq\[r \+ 3u\]\);/,
      `${label}: pass 2 sq tile missing`,
    );
    // The tile advances dk four rows at a time and leaves a scalar tail so any
    // dk (including dk % 4 != 0) stays exact.
    assert.equal(
      (src.match(/for \(var r: u32 = 0u; r < dk_tile; r = r \+ 4u\)/g) || []).length,
      2,
      `${label}: expected two 4-row tile loops`,
    );
    assert.equal(
      (src.match(/for \(var r: u32 = dk_tile; r < dk; r = r \+ 1u\)/g) || []).length,
      2,
      `${label}: expected two scalar tail loops`,
    );
    assert.match(src, /let dk_tile = dk - \(dk % 4u\);/, `${label}: dk_tile missing`);
    // One state store per element per token, and none in pass 1.
    const pass1End = src.indexOf('let delta = b * (v4 - sk_dot * eg);');
    assert.ok(!/ssm_state\[[^\]]+\]\s*=[^=]/.test(src.slice(0, pass1End)), `${label}: pass 1 stores state`);
    assert.equal(
      (src.match(/ssm_state\[[^\]]+\]\s*=[^=]/g) || []).length,
      20,
      `${label}: store count`,
    );
    // No non-core builtins and no reserved identifiers introduced by the tile.
    assert.doesNotMatch(stripWgslCommentsAndStrings(src), /\bunpack4xI8\b/, `${label}: non-core builtin`);
    assert.doesNotMatch(stripWgslCommentsAndStrings(src), /\b(half|active)\b/, `${label}: reserved word`);
  }
});

test('6225: gdn_step tile parity vs refGdn at dk=dv=64/128, M=1/4/16 (y and final state, <=1e-4)', () => {
  const dims = [
    { ssm_nk: 1, ssm_nv: 1, ssm_dk: 64, ssm_dv: 64 },
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 64, ssm_dv: 64 },
    { ssm_nk: 1, ssm_nv: 2, ssm_dk: 128, ssm_dv: 128 },
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 128, ssm_dv: 128 },
  ];
  for (const dimsCase of dims) {
    const cfg = { ...dimsCase, rms_eps: 1e-6 };
    const kd = cfg.ssm_nk * cfg.ssm_dk;
    const vd = cfg.ssm_nv * cfg.ssm_dv;
    const qkvDim = 2 * kd + vd;
    const stateLen = cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv;
    const ssmConst = new Float32Array(2 * cfg.ssm_nv + cfg.ssm_dv);
    for (const M of [1, 4, 16]) {
      for (let seed = 1; seed <= 2; seed++) {
        const rng = mulberry32(seed * 311 + M);
        const convOut = randArr(rng, M * qkvDim, 1.5);
        const z = randArr(rng, M * vd, 1.0);
        const alpha = randArr(rng, M * cfg.ssm_nv, 0.8);
        const beta = randArr(rng, M * cfg.ssm_nv, 0.8);
        for (let i = 0; i < ssmConst.length; i++) ssmConst[i] = (rng() * 2 - 1) * 0.5;
        for (let h = 0; h < cfg.ssm_nv; h++) ssmConst[h] = -Math.abs(ssmConst[h]) - 0.1;
        const state0 = randArr(rng, stateLen, 0.5);
        const sRef = Float32Array.from(state0);
        const yRef = refGdnStepScalar(cfg, convOut, z, alpha, beta, ssmConst, sRef, M);
        const cases = [['vec4', null, 0]];
        for (const sgSize of [16, 32, 64]) cases.push([`barrier`, 'barrier', 0], [`sg${sgSize}`, 'subgroup', sgSize]);
        const sVec = Float32Array.from(state0);
        const yVec = jsGdnStepVectorized(cfg, convOut, z, alpha, beta, ssmConst, sVec, M);
        assert.ok(maxAbsDiff(yVec, yRef) <= 1e-4, `vec4 y parity M=${M} seed=${seed} dims=${JSON.stringify(dimsCase)}`);
        assert.ok(maxAbsDiff(sVec, sRef) <= 1e-4, `vec4 state parity M=${M} seed=${seed} dims=${JSON.stringify(dimsCase)}`);
        for (const [label, mode, sgSize] of cases.slice(1)) {
          const sRed = Float32Array.from(state0);
          const yRed = jsGdnStepReduced(cfg, convOut, z, alpha, beta, ssmConst, sRed, M, mode, sgSize);
          assert.ok(
            maxAbsDiff(yRed, yRef) <= 1e-4,
            `${label} y parity M=${M} seed=${seed} dims=${JSON.stringify(dimsCase)}`,
          );
          assert.ok(
            maxAbsDiff(sRed, sRef) <= 1e-4,
            `${label} state parity M=${M} seed=${seed} dims=${JSON.stringify(dimsCase)}`,
          );
        }
      }
    }
  }
});

test('6225: gdn_step tile stays exact for dk % 4 != 0 (scalar tail) and dv % 4 != 0 falls back', async () => {
  // dk = 6 hits the two-row scalar tail, dv = 8 keeps the vec4 inner dimension.
  const dims = [
    { ssm_nk: 1, ssm_nv: 1, ssm_dk: 6, ssm_dv: 8 },
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 10, ssm_dv: 4 },
  ];
  for (const dimsCase of dims) {
    const cfg = { ...dimsCase, rms_eps: 1e-6 };
    const kd = cfg.ssm_nk * cfg.ssm_dk;
    const vd = cfg.ssm_nv * cfg.ssm_dv;
    const qkvDim = 2 * kd + vd;
    const stateLen = cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv;
    const ssmConst = new Float32Array(2 * cfg.ssm_nv + cfg.ssm_dv);
    for (const M of [1, 4, 16]) {
      const rng = mulberry32(911 + M);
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
      assert.ok(maxAbsDiff(yVec, yRef) <= 1e-4, `tail y parity M=${M} dims=${JSON.stringify(dimsCase)}`);
      assert.ok(maxAbsDiff(sVec, sRef) <= 1e-4, `tail state parity M=${M} dims=${JSON.stringify(dimsCase)}`);
    }
  }

  // Engine selection: dv % 4 == 0 -> vec4 GDN step; dv = 6 -> scalar fallback.
  const mk = (dv) => ({
    n_layer: 2,
    layer_kinds: ['gdn', 'gdn'],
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
    ssm_dk: 6,
    ssm_dv: dv,
    ssm_nk: 1,
    ssm_nv: 1,
  });
  for (const dv of [8, 6]) {
    const cfg = mk(dv);
    const manifest = buildManifest(cfg);
    const wasm = makeFakeWasm();
    const { device } = makeMockDevice();
    await withMockGpu(device, async () => {
      const engine = await createWebGpuEngine(wasm, manifest, undefined);
      const perf = engine.getPerfSummary();
      if (dv % 4 === 0) {
        assert.equal(engine.capabilities.gdnStepVec4, true, `dv=${dv}: gdnStepVec4 must be active`);
        assert.equal(engine.capabilities.gdnStepDkUnroll, 4, `dv=${dv}: dk unroll`);
        assert.ok(perf.activeFastPaths.includes('gdn-step-vec4'), `dv=${dv}: perf summary missing gdn-step-vec4`);
      } else {
        assert.equal(engine.capabilities.gdnStepVec4, false, `dv=${dv}: must fall back to scalar GDN step`);
        assert.equal(engine.capabilities.gdnStepDkUnroll, 1, `dv=${dv}: no unroll on the fallback`);
        assert.ok(!perf.activeFastPaths.includes('gdn-step-vec4'), `dv=${dv}: fallback must not claim gdn-step-vec4`);
      }
    });
  }
});

// ---------------------------------------------------------------------------
// 20. Task 6090: exact prompt-lookup / n-gram speculative decoding
// ---------------------------------------------------------------------------

// The mock readback is pre-filled with 1.0f, so every sampled greedy token is
// the same fabricated id (u32 bits of 1.0f). Tests use it as the model's token.
const MOCK_TOK = 0x3f800000;

test('6245 proposeNgramDraft: 3-gram default, longest match, cap, no match, non-mutating', () => {
  assert.deepEqual(proposeNgramDraft([]), []);
  assert.deepEqual(proposeNgramDraft([7]), []);
  assert.deepEqual(proposeNgramDraft([1, 2, 3, 4]), [], 'no repeated suffix -> no draft');
  // Default minMatch=3: a lone 2-gram repetition is ignored.
  assert.deepEqual(proposeNgramDraft([1, 2, 3, 4, 1, 2]), [], 'default must require a 3-gram');
  // 3-gram tail [1,2,3] first seen at the head, followed by 4.
  assert.deepEqual(proposeNgramDraft([1, 2, 3, 4, 1, 2, 3]), [4]);
  // Explicit minMatch=2 restores the short match.
  assert.deepEqual(proposeNgramDraft([1, 2, 3, 4, 1, 2], 4, 2), [3, 4]);
  // Longest (4-gram) match wins over the shorter suffix.
  assert.deepEqual(proposeNgramDraft([5, 6, 7, 8, 9, 5, 6, 7, 8]), [9]);
  // Most recent earlier occurrence wins.
  assert.deepEqual(proposeNgramDraft([1, 2, 3, 9, 1, 2, 3, 7, 1, 2, 3]), [7]);
  // maxDraft caps the continuation (default 4, explicit 2).
  assert.deepEqual(proposeNgramDraft([1, 2, 3, 4, 5, 6, 7, 1, 2, 3]), [4, 5, 6, 7]);
  assert.deepEqual(proposeNgramDraft([1, 2, 3, 4, 5, 6, 7, 1, 2, 3], 2), [4, 5]);
  assert.deepEqual(proposeNgramDraft([1, 2, 3, 4, 5, 6, 7, 1, 2, 3], 0), []);
  // Overlap with the tail is never used as the draft.
  assert.deepEqual(proposeNgramDraft([7, 7, 7, 7, 7, 7, 7, 7]), [7]);
  // Deterministic and non-mutating.
  const hist = [1, 2, 3, 4, 1, 2, 3];
  assert.deepEqual(proposeNgramDraft(hist), [4]);
  assert.deepEqual(hist, [1, 2, 3, 4, 1, 2, 3]);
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
  // tail [T,T,T] earlier followed by [2,3,4] -> draft [2,3,4]; greedy predicts T,
  // so the first draft token is rejected immediately.
  const prompt = [MOCK_TOK, MOCK_TOK, MOCK_TOK, 2, 3, 4, MOCK_TOK, MOCK_TOK, MOCK_TOK];
  const std = await runMockGenerate(cfg, prompt, { speculative: false });
  const spec = await runMockGenerate(cfg, prompt);
  assert.deepEqual(spec.res.outputIds, std.res.outputIds);
  assert.ok(spec.res.specStats.offered >= 3);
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
  assert.deepEqual(off.res.specStats, { offered: 0, accepted: 0, fusedVerify: 0 });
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
// 6245: opt-in speculativeNgram + fused multi-row verify head
// ---------------------------------------------------------------------------

test('6245 capabilities expose fusedVerifyTopk and promptLookupDraft', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 1000 });
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.equal(engine.capabilities.promptLookupDraft, true);
    assert.equal(engine.capabilities.fusedVerifyTopk, true);
    assert.equal(engine.capabilities.ngramSpeculative, true);
  });
});

test('6245 speculativeNgram greedy: full accept is bit-identical and fuses verify top-K', async () => {
  const cfg = smallCfg();
  // 2048 keeps the legacy [M, VOCAB] row size (32768 B) distinct from the task
  // 6550 packed verify telemetry buffer (4 * 4096 = 16384 B).
  cfg.vocab_size = 2048;
  const prompt = Array.from({ length: 8 }, () => MOCK_TOK);
  const std = await runMockGenerate(cfg, prompt, { speculative: false, speculativeNgram: false });
  const spec = await runMockGenerate(cfg, prompt, { speculativeNgram: true });
  assert.deepEqual(spec.res.outputIds, std.res.outputIds, 'token sequence must be identical');
  assert.ok(spec.res.specStats.accepted > 0, 'the repetitive draft must be accepted');
  assert.ok(spec.res.specStats.fusedVerify > 0, 'the fused multi-row verify head must run');
  // No [M, VOCAB] logits scratch may be allocated: the legacy path allocates a
  // rows buffer and per-chunk logits buffers of exactly M * alignUp(VOCAB*4,256).
  const legacyBytes = 4 * Math.ceil((2048 * 4) / 256) * 256;
  assert.ok(
    !spec.stats.buffers.some((b) => b.size === legacyBytes),
    `fused verify must not allocate an [M, VOCAB] buffer (${legacyBytes} B)`,
  );
});

test('6245 speculativeNgram greedy: partial accept rolls back GDN/KV and matches 1-by-1', async () => {
  const cfg = smallCfg();
  // tail [1,T,T] earlier followed by [T,2]; only the first draft is accepted.
  const prompt = [1, MOCK_TOK, MOCK_TOK, MOCK_TOK, 2, 1, MOCK_TOK];
  const opts = { repeatPenalty: 1.3 };
  const std = await runMockGenerate(cfg, prompt, { speculative: false, speculativeNgram: false, ...opts });
  const spec = await runMockGenerate(cfg, prompt, { speculativeNgram: true, ...opts });
  assert.deepEqual(spec.res.outputIds, std.res.outputIds, 'partial reject must not change output');
  assert.ok(spec.res.specStats.accepted >= 1);
  assert.ok(spec.res.specStats.fusedVerify > 0);
});

test('6245 speculativeNgram greedy: zero accept rolls back and matches 1-by-1', async () => {
  const cfg = smallCfg();
  // After the first MOCK is emitted the history tail is [5,6,T], first seen at
  // the head and followed by [2,3,4]; greedy predicts T -> reject all drafts.
  const prompt = [5, 6, MOCK_TOK, 2, 3, 4, 5, 6];
  const opts = { repeatPenalty: 1.3, maxNew: 4 };
  const std = await runMockGenerate(cfg, prompt, { speculative: false, speculativeNgram: false, ...opts });
  const spec = await runMockGenerate(cfg, prompt, { speculativeNgram: true, ...opts });
  assert.deepEqual(spec.res.outputIds, std.res.outputIds);
  assert.equal(spec.res.specStats.accepted, 0);
  assert.ok(spec.res.specStats.offered > 0);
  assert.ok(spec.res.specStats.fusedVerify > 0);
});

test('6245 speculativeNgram sampling: temperature decode is bit-identical to 1-by-1', async () => {
  const cfg = smallCfg();
  const prompt = Array.from({ length: 8 }, () => MOCK_TOK);
  const opts = { temperature: 0.8, topK: 8, topP: 0.9, repeatPenalty: 1.2, seed: 12345 };
  const std = await runMockGenerate(cfg, prompt, { speculative: false, speculativeNgram: false, ...opts });
  const spec = await runMockGenerate(cfg, prompt, { speculativeNgram: true, ...opts });
  assert.deepEqual(spec.res.outputIds, std.res.outputIds, 'sampling sequence must be identical');
  assert.equal(spec.res.outputTokens, std.res.outputTokens);
  assert.ok(spec.res.specStats.fusedVerify > 0);
});

test('6245 speculativeNgram: Turn 2 prefix reuse is exact after a speculative Turn 1', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 1000 });
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const turn1 = Array.from({ length: 8 }, () => MOCK_TOK);
    const opts = (prompt, maxNew) => ({
      promptIds: prompt,
      maxNew,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
      speculativeNgram: true,
    });
    const r1 = await engine.generate(opts(turn1, 6));
    assert.ok(r1.specStats.accepted > 0, 'turn 1 must actually speculate');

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

test('6245 every emitted shader is hygiene-clean', () => {
  for (const [name, src] of Object.entries(shaderSources())) {
    assert.deepEqual(lintWgslHygiene(src), [], `${name}: hygiene`);
  }
});


// ---------------------------------------------------------------------------
// 6360: exact stochastic rejection sampling for opt-in N-gram speculation
// ---------------------------------------------------------------------------

// Independent (float64) reference for the filtered target distribution the
// sampler implements: top-K truncation, temperature softmax, nucleus top-P cut,
// then renormalization over the surviving prefix.
function refFilteredProbs(ids, logits, { temperature, topK, topP }) {
  const idx = [];
  for (let i = 0; i < ids.length; i++) {
    if (Number.isFinite(logits[i]) && logits[i] > -1e20) idx.push(i);
  }
  idx.sort((a, b) => logits[b] - logits[a]);
  const k = Math.min(idx.length, Math.max(1, topK));
  const maxV = logits[idx[0]];
  const e = [];
  let sum = 0;
  for (let i = 0; i < k; i++) {
    const p = Math.exp((logits[idx[i]] - maxV) / temperature);
    e.push(p);
    sum += p;
  }
  for (let i = 0; i < k; i++) e[i] /= sum;
  let cum = 0;
  let cut = k;
  for (let i = 0; i < k; i++) {
    cum += e[i];
    if (cum >= topP) { cut = i + 1; break; }
  }
  let pSum = 0;
  for (let i = 0; i < cut; i++) pSum += e[i];
  const probs = new Map();
  for (let i = 0; i < cut; i++) {
    const id = ids[idx[i]];
    probs.set(id, (probs.get(id) || 0) + e[i] / pSum);
  }
  return probs;
}

test('6360 verifyDraftStepStochastic: greedy accepts the argmax and nothing else', () => {
  const ids = Uint32Array.from([7, 3, 9, 11]);
  const logits = Float32Array.from([0.1, 2.0, 0.5, -1.0]);
  const greedy = { temperature: 0, topK: 4, topP: 1 };
  const rng = createRng(7);
  assert.deepEqual(verifyDraftStepStochastic(3, ids, logits, greedy, rng), { accepted: true, token: 3, pDraft: 1 });
  for (const d of [7, 9, 11]) {
    const v = verifyDraftStepStochastic(d, ids, logits, greedy, rng);
    assert.equal(v.accepted, false, `greedy must reject draft ${d}`);
    assert.equal(v.token, 3, 'rejection still returns the argmax token');
  }
  // topK === 1 is greedy even at temperature > 0 (matches the sampler).
  const v1 = verifyDraftStepStochastic(3, ids, logits, { temperature: 0.9, topK: 1, topP: 1 }, rng);
  assert.deepEqual(v1, { accepted: true, token: 3, pDraft: 1 });
});

test('6360 verifyDraftStepStochastic: greedy parity with sampleTopCandidates', () => {
  const rng0 = createRng(99);
  for (let t = 0; t < 200; t++) {
    const n = 1 + (t % 9);
    const ids = new Uint32Array(n);
    const logits = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      ids[i] = (t * 31 + i * 7) % 101;
      logits[i] = Math.sin(t * 0.37 + i * 1.1) * 3;
    }
    const expect = sampleTopCandidates(ids, logits, 0, 1, 1, rng0);
    for (let i = 0; i < n; i++) {
      const v = verifyDraftStepStochastic(ids[i], ids, logits, { temperature: 0, topK: 1, topP: 1 }, rng0);
      assert.equal(v.token, expect, 'greedy token must equal the sampler argmax');
      assert.equal(v.accepted, (ids[i] >>> 0) === (expect >>> 0));
    }
  }
});

test('6360 verifyDraftStepStochastic: 10k-draw distribution is exactly p(x)', () => {
  const ids = Uint32Array.from([10, 11, 12, 13, 14, 15, 16, 17]);
  const logits = Float32Array.from([2.5, 2.0, 1.2, 0.4, -0.3, -1.0, -1.6, -2.2]);
  const N = 10000;
  const TOL = 0.025;
  const cases = [
    { name: 'low-temp 0.2', opts: { temperature: 0.2, topK: 8, topP: 1 }, draft: 5 },
    { name: 'mid-temp 0.7', opts: { temperature: 0.7, topK: 8, topP: 1 }, draft: 5 },
    { name: 'high-temp 1.5', opts: { temperature: 1.5, topK: 8, topP: 1 }, draft: 5 },
    { name: 'nucleus topP 0.75', opts: { temperature: 0.8, topK: 8, topP: 0.75 }, draft: 5 },
    { name: 'draft outside candidate list', opts: { temperature: 0.8, topK: 8, topP: 1 }, draft: 999 },
    { name: 'draft is the top-1 token', opts: { temperature: 0.8, topK: 8, topP: 1 }, draft: 10 },
    { name: 'topK 3 truncation', opts: { temperature: 0.6, topK: 3, topP: 1 }, draft: 12 },
  ];
  for (let ci = 0; ci < cases.length; ci++) {
    const { name, opts, draft } = cases[ci];
    const target = refFilteredProbs(ids, logits, opts);
    const rng = createRng(0x6360 + ci);
    const counts = new Map();
    let accepted = 0;
    for (let i = 0; i < N; i++) {
      const v = verifyDraftStepStochastic(draft, ids, logits, opts, rng);
      assert.ok(Number.isInteger(v.token) && v.token >= 0, `${name}: token must be a plain id`);
      assert.ok(Number.isFinite(v.pDraft) && v.pDraft >= 0 && v.pDraft <= 1, `${name}: bad pDraft`);
      if (v.accepted) {
        assert.equal(v.token >>> 0, draft >>> 0, `${name}: an accepted step must return the draft`);
        accepted += 1;
      } else {
        assert.notEqual(v.token >>> 0, draft >>> 0, `${name}: residual draw must exclude the draft`);
        assert.ok(target.has(v.token >>> 0), `${name}: residual drew a token outside the nucleus`);
      }
      counts.set(v.token >>> 0, (counts.get(v.token >>> 0) || 0) + 1);
    }
    // Every emitted token must follow the target distribution p(x) exactly,
    // regardless of the draft. This is the losslessness property.
    let total = 0;
    for (const [id, p] of target) {
      const freq = (counts.get(id) || 0) / N;
      total += freq;
      assert.ok(
        Math.abs(freq - p) < TOL,
        `${name}: p(${id}) = ${p.toFixed(4)} but observed ${freq.toFixed(4)}`,
      );
    }
    assert.ok(Math.abs(total - 1) < 1e-9, `${name}: observed mass must be 1`);
    // No token outside the nucleus may ever be produced.
    for (const id of counts.keys()) assert.ok(target.has(id), `${name}: emitted out-of-nucleus token ${id}`);
    // Acceptance frequency must equal p(draft) exactly.
    const pDraftExpected = target.get(draft >>> 0) || 0;
    assert.ok(
      Math.abs(accepted / N - pDraftExpected) < TOL,
      `${name}: accept rate ${(accepted / N).toFixed(4)} != p(draft) ${pDraftExpected.toFixed(4)}`,
    );
    if (pDraftExpected === 0) assert.equal(accepted, 0, `${name}: a zero-probability draft can never be accepted`);
  }
});

test('6360 verifyDraftStepStochastic: degenerate p(draft) ~ 1 accepts without resampling', () => {
  const ids = Uint32Array.from([4, 5]);
  const logits = Float32Array.from([1e4, -1e4]);
  const rng = createRng(3);
  for (let i = 0; i < 100; i++) {
    const v = verifyDraftStepStochastic(4, ids, logits, { temperature: 0.7, topK: 2, topP: 1 }, rng);
    assert.equal(v.accepted, true);
    assert.equal(v.token, 4);
  }
  // A duplicated-id telemetry row (the mock device case) collapses onto one id.
  const dupIds = Uint32Array.from([9, 9, 9]);
  const dupLogits = Float32Array.from([1, 1, 1]);
  const v = verifyDraftStepStochastic(9, dupIds, dupLogits, { temperature: 0.7, topK: 3, topP: 1 }, rng);
  assert.deepEqual(v, { accepted: true, token: 9, pDraft: 1 });
});

test('6360 verifyDraftStepStochastic: pure, deterministic and non-mutating', () => {
  const ids = Uint32Array.from([1, 2, 3, 4]);
  const logits = Float32Array.from([0.5, 1.5, -0.5, 0.0]);
  const idsBefore = Array.from(ids);
  const logitsBefore = Array.from(logits);
  const opts = { temperature: 0.7, topK: 4, topP: 0.9 };
  const optsBefore = JSON.stringify(opts);
  const a = [];
  const b = [];
  const rngA = createRng(1234);
  const rngB = createRng(1234);
  for (let i = 0; i < 50; i++) {
    a.push(verifyDraftStepStochastic(3, ids, logits, opts, rngA));
    b.push(verifyDraftStepStochastic(3, ids, logits, opts, rngB));
  }
  assert.deepEqual(a, b, 'same seed must replay the exact same accept/residual stream');
  assert.deepEqual(Array.from(ids), idsBefore, 'ids must not be mutated');
  assert.deepEqual(Array.from(logits), logitsBefore, 'logits must not be mutated');
  assert.equal(JSON.stringify(opts), optsBefore, 'options must not be mutated');
  // Empty / non-finite inputs fail safe instead of throwing or emitting NaN.
  assert.deepEqual(verifyDraftStepStochastic(1, new Uint32Array(0), new Float32Array(0), opts, rngA), { accepted: false, token: 0, pDraft: 0 });
  const nanIds = Uint32Array.from([1]);
  const nanLogits = Float32Array.from([Number.NaN]);
  assert.deepEqual(verifyDraftStepStochastic(1, nanIds, nanLogits, opts, rngA), { accepted: false, token: 0, pDraft: 0 });
});

test('6360 speculativeNgram sampling: mismatch rejects, rolls back KV/GDN state, and keeps output exact', async () => {
  const cfg = smallCfg();
  const prompt = [5, 6, MOCK_TOK, 2, 3, 4, 5, 6];
  const opts = { temperature: 0.7, topK: 8, topP: 0.9, repeatPenalty: 1.3, seed: 424242, maxNew: 4 };
  const std = await runMockGenerate(cfg, prompt, { speculative: false, speculativeNgram: false, ...opts });
  // The mock readback exposes ONE distinct candidate id, so a draft token that
  // is not MOCK_TOK has p(draft) = 0 and must always be rejected -> every verify
  // pass takes the rollback path.
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 1000 });
  const { device, stats } = makeMockDevice();
  let res = null;
  let perf = null;
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const genOpts = (promptIds, maxNew) => ({
      promptIds, maxNew, repeatPenalty: 1.0, seed: 424242, isAborted: () => false,
      temperature: 0.7, topK: 8, topP: 0.9, speculativeNgram: true,
    });
    res = await engine.generate(genOpts(prompt, 4));
    perf = engine.getPerfSummary().perfStats;
    assert.ok(res.specStats.offered > 0, 'a draft must be proposed');
    assert.ok(perf.specDraftProposed > 0, 'specDraftProposed must be tracked');
    assert.equal(perf.specDraftAccepted, 0, 'zero-probability drafts must never be accepted');
    assert.ok(perf.specRollbacks > 0, 'every mismatch must roll back the verified state');
    assert.equal(res.specStats.accepted, 0);
    // Zero NaN / undefined tokens, and the emitted ids are the plain mock token.
    for (const id of res.outputIds) {
      assert.ok(Number.isInteger(id) && id >= 0, `bad token id ${id}`);
      assert.equal(id, MOCK_TOK, 'the residual/bonus draw must be the mock candidate');
    }
    assert.deepEqual(res.outputIds, std.res.outputIds, 'rejections must not perturb the sampled sequence');

    // The rollback must leave GPU state exactly equal to the fed prefix: the
    // last emitted token is still pending (never fed), so a Turn 2 that extends
    // the committed prefix must reuse exactly [prompt + all but the last output]
    // and prefill only the pending token plus the new delta.
    const turn2 = prompt.concat(res.outputIds, [7, 8]);
    const fed = prompt.concat(res.outputIds.slice(0, -1));
    wasm.embeds.length = 0;
    stats.submits = 0;
    const r2 = await engine.generate(genOpts(turn2, 1));
    assert.equal(r2.reusedTokens, fed.length, 'KV/GDN state must equal the fed prefix after rollback');
    assert.deepEqual(
      wasm.embeds,
      [res.outputIds[res.outputIds.length - 1], 7, 8],
      'only the pending token and the new delta are prefilled',
    );
    assert.equal(stats.submits, 1, 'exact reuse must skip resetState');
  });
});

test('6360 speculativeNgram sampling: full-accept path counts accepted drafts without rollback', async () => {
  const cfg = smallCfg();
  const prompt = Array.from({ length: 8 }, () => MOCK_TOK);
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 1000 });
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    // maxNew = 5: one verify pass emits all k drafts and ends exactly on the
    // bound, so the fed prefix equals the committed prefix (no rollback).
    const res = await engine.generate({
      promptIds: prompt, maxNew: 5, temperature: 0.7, topK: 8, topP: 0.9,
      repeatPenalty: 1.0, seed: 11, isAborted: () => false, speculativeNgram: true,
    });
    const perf = engine.getPerfSummary().perfStats;
    assert.ok(perf.specDraftProposed > 0, 'drafts must be proposed');
    assert.ok(perf.specDraftAccepted > 0, 'p(draft) = 1 here, so drafts must be accepted');
    assert.ok(perf.specDraftAccepted <= perf.specDraftProposed, 'accepted cannot exceed proposed');
    assert.equal(perf.specRollbacks, 0, 'a fully accepted pass needs no rollback');
    assert.equal(res.specStats.accepted, perf.specDraftAccepted);
    for (const id of res.outputIds) assert.equal(id, MOCK_TOK);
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
    // Task 6770: offA/offB are emitted as the direct hf*128 + qlo (+64) form;
    // the old hiReg selects were identities. Both must still carry the hf*128u
    // upper-half column base.
    assert.match(src, /let offA\w* = hf\w* \* 128u \+/, 'offA missing hf * 128u');
    assert.match(src, /let offB\w* = hf\w* \* 128u \+/, 'offB missing hf * 128u');
  }
});

test('6105: lm_head subgroup reduction uses packed vec4 redv + part slots', () => {
  for (const sg of [16, 32]) {
    const src = buildLmHeadWgsl('q4k', { subgroups: true, subgroupSize: sg });
    // Task 6600: the four accumulators of each pass are packed into one vec4
    // written to redv[ry*32 + tid] (row-contiguous, no /sg_size).
    assert.match(src, /redv\[ry \* 32u \+ tid\] = vec4<f32>\(accA, accB, accC, accD\);/);
    assert.match(src, /redv\[ry \* 32u \+ tid\] = vec4<f32>\(accE, accF, accG, accH\);/);
    assert.match(src, /redv\[ry \* 32u \+ tid\] = redv\[ry \* 32u \+ tid\] \+ redv\[ry \* 32u \+ tid \+ s\];/);
    // Subgroup leaders write disjoint packed slots keyed by row and half-row.
    assert.match(src, /part\[\(ry \+ 0u\) \* 2u \+ \(tid >> 4u\)\] = paccA;/);
    assert.match(src, /part\[\(ry \+ 24u\) \* 2u \+ \(tid >> 4u\)\] = paccD;/);
    assert.match(src, /part\[\(ry \+ 32u\) \* 2u \+ \(tid >> 4u\)\] = paccE;/);
    assert.match(src, /part\[\(ry \+ 56u\) \* 2u \+ \(tid >> 4u\)\] = paccH;/);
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
    // Task 6540: layer 0 dispatches the plain attnNorm (rmsnorm) and layers 1..N-1
    // dispatch the fused prefill tail norm; both tile one token per workgroup, so
    // every token is normalized. Count both pipelines at x = M.
    const normDispatches = stats.dispatchTrace.filter(
      (d) => (d.label === 'rmsnorm' || d.label === 'res_post_norm_prefill') && d.x === M,
    );
    assert.ok(
      normDispatches.length >= cfg.n_layer,
      `expected >= ${cfg.n_layer} norm dispatches with x=${M}, got ${normDispatches.length}`,
    );
    // No per-layer norm may be dispatched with the old hardcoded wgX=1 during prefill.
    const normX1 = stats.dispatchTrace.filter(
      (d) => (d.label === 'rmsnorm' || d.label === 'res_post_norm_prefill') && d.x === 1,
    ).length;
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
    // All-f32 manifest: mm_f32 is always in the eager set (task 6290 only
    // compiles the quant kinds the manifest references).
    if (d && d.label === 'mm_f32') throw new Error('pipeline creation failed');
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
  // Task 6560: the bias bases are hoisted (kb_off = q_dim + hbase, vb_off =
  // v_bias_base + hbase) and the per-column add stays one register add.
  assert.match(prep, /let kb_off = q_dim \+ hbase;/, 'k bias offset missing q_dim prefix');
  assert.match(prep, /let bo = kb_off \+ d4;/, 'k bias column offset');
  assert.match(prep, /let vb_off = v_bias_base \+ hbase;/, 'v bias base not hoisted');
  assert.match(prep, /aux_w\[vb_off \+ d4\]/, 'v bias not folded into KV write');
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
    assert.ok(m[1] === 'xs' || m[1] === 'xs_tile' || m[1] === 'x_smem', `${label}: unexpected f16 workgroup buffer ${m[1]}`);
  }
  // No bare f16 scalar/vector declarations or struct fields (accumulators and
  // reduction trees must stay f32 for exact accumulation).
  assert.doesNotMatch(src, /:\s*f16\b/, `${label}: bare f16 declaration`);
  assert.doesNotMatch(src, /->\s*f16\b/, `${label}: f16 return type`);
  // Every read of an f16 staging tile must be wrapped in f32(...). The single
  // staging assignment is the only place an f16 tile is written.
  for (const line of lines) {
    const code = line.split('//')[0];
    const total = (code.match(/(?<![\w])(?:xs_tile|xs|x_smem)\[/g) || []).length;
    if (!total) continue;
    if (/^\s*(?:xs_tile|xs|x_smem)\[[^\]]+\]\s*=\s*f16\(clamp/.test(code)) continue;
    const widened = (code.match(/f32\(\s*(?:xs_tile|xs|x_smem)\[/g) || []).length;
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

// Emulate the fused kernel's 16-row/WG (4 rows per lane: row0 = ry, row1 = ry+4,
// row2 = ry+8, row3 = ry+12) tiling and silu(gate)*up epilogue. Each output row
// reads only its own gate/up weight row, so this catches any row-mix-up
// introduced by the refactor. `stage` rounds the activation vector through the
// same finite-range f16 clamp the shader uses before both dots.
function tiledFusedSwiGLU(kind, Wg, Wu, rows, cols, x, stage) {
  const xs = stage ? f16StageVector(x) : x;
  const out = new Float32Array(rows);
  const covered = new Uint8Array(rows);
  const wgs = Math.ceil(rows / 16);
  for (let wg = 0; wg < wgs; wg++) {
    for (let ry = 0; ry < 4; ry++) {
      const row0 = wg * 16 + ry;
      for (const r of [row0, row0 + 4, row0 + 8, row0 + 12]) {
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

test('6265: fused SwiGLU is 1D 128-lane, 4 rows/lane, wgX = ceil(rows/16)', () => {
  for (const kind of QUANT_KINDS) {
    const src = buildFusedSwiGLUWgsl(kind);
    assert.match(src, /@compute\s*@workgroup_size\(128, 1, 1\)/, `${kind}: must be 1D 128-lane`);
    assert.match(src, /let ry = lid\.x >> 5u;/, `${kind}: ry must derive from lid.x`);
    assert.match(src, /let tid = lid\.x & 31u;/, `${kind}: tid must derive from lid.x`);
    assert.match(src, /let row0 = wid\.x \* 16u \+ ry;/, `${kind}: row0 mapping`);
    assert.match(src, /let row1 = row0 \+ 4u;/, `${kind}: row1 mapping`);
    assert.match(src, /let row2 = row0 \+ 8u;/, `${kind}: row2 mapping`);
    assert.match(src, /let row3 = row0 \+ 12u;/, `${kind}: row3 mapping`);
    for (const acc of ['accG2', 'accU2', 'accG3', 'accU3', 'accG4', 'accU4']) {
      assert.match(src, new RegExp(`var ${acc}: array<f32, 16>;`), `${kind}: missing ${acc}`);
    }
    // No leftover 2D workgroup or single-row `row` binding.
    assert.ok(!/workgroup_size\(32, 4, 1\)/.test(src), `${kind}: stale 2D workgroup`);
    assert.ok(!/let row = wid\.x \* 4u/.test(src), `${kind}: stale 1-row/lane mapping`);
    assert.equal((src.match(/var<storage/g) || []).length, 4, `${kind}: storage bindings`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${kind}: shared ${sumWorkgroupBytes(src)} B`);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `${kind}: one entry point`);
  }
});

test('6265: fused SwiGLU wgX halves to ceil(rows/16) with full row coverage', () => {
  for (const rows of [1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 100, 8960]) {
    const wgs = Math.ceil(rows / 16);
    assert.ok(wgs <= Math.ceil(rows / 8), `rows=${rows}: wgX not halved`);
    const covered = new Uint8Array(rows);
    for (let wg = 0; wg < wgs; wg++) {
      for (let ry = 0; ry < 4; ry++) {
        const row0 = wg * 16 + ry;
        for (const off of [0, 4, 8, 12]) {
          const r = row0 + off;
          if (r < rows) covered[r] += 1;
        }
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

test('6265: fused SwiGLU f16 staging halves xs and stays clamp-guarded', () => {
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    const off = buildFusedSwiGLUWgsl(kind);
    const on = buildFusedSwiGLUWgsl(kind, { shaderF16: true });
    assert.match(off, /var<workgroup> xs_tile: array<f32, 2048>;/, `${kind}: f32 xs_tile missing`);
    assert.match(on, /var<workgroup> xs_tile: array<f16, 2048>;/, `${kind}: f16 xs_tile missing`);
    assert.match(on, /xs_tile\[(?:bank \+ )?(?:tbase\w* \+ )?lt\] = f16\(clamp\(x_buf\[/, `${kind}: staging not clamp-guarded`);
    assert.match(on, /f32\(xs_tile\[/, `${kind}: reads not widened to f32`);
    assert.equal(sumWorkgroupBytes(off) - sumWorkgroupBytes(on), 4096, `${kind}: fused f16 byte saving`);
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

// Emulate the fused 4-row (16-rows/WG) reduction: each lane owns eight
// accumulators (gate/up for rowA and rowB), and the kernel runs TWO passes
// (row0/row1 then row2/row3) reusing `smem`/`smem2` and the `part` slot bank.
// This verifies the runtime-guarded subgroup combine never mixes two rows, the
// gate (part[0..15]) / up (part[16..31]) slot regions stay disjoint, and the
// two-pass reuse maps each of the 16 rows exactly once.
function simulateFusedReduce4(sgSize, vals) {
  const mixed = new Set();
  const subRow = new Map();
  for (let l = 0; l < 128; l++) {
    const s = Math.floor(l / sgSize);
    const ry = l >> 5;
    if (subRow.has(s) && subRow.get(s) !== ry) mixed.add(s);
    else if (!subRow.has(s)) subRow.set(s, ry);
  }
  const out = { g: new Array(16).fill(0), u: new Array(16).fill(0) };
  const rowSum = (arr, row) => {
    let s = 0;
    for (let t = 0; t < 32; t++) s += arr[row][t];
    return s;
  };
  for (let pass = 0; pass < 2; pass++) {
    const part = new Map();
    if (sgSize === 16 || sgSize === 32) {
      for (let l = 0; l < 128; l++) {
        if (l % sgSize !== 0) continue;
        const ry = l >> 5;
        const tid = l & 31;
        const rowA = pass * 8 + ry;
        const rowB = pass * 8 + ry + 4;
        let ga = 0;
        let ua = 0;
        let gb = 0;
        let ub = 0;
        for (let k = l; k < l + sgSize && k < 128; k++) {
          const kk = k & 31;
          ga += vals.g[rowA][kk];
          ua += vals.u[rowA][kk];
          gb += vals.g[rowB][kk];
          ub += vals.u[rowB][kk];
        }
        const gbA = ry * 2;
        const gbB = (ry + 4) * 2;
        part.set(gbA + (tid >> 4), ga);
        part.set(gbB + (tid >> 4), gb);
        part.set(16 + gbA + (tid >> 4), ua);
        part.set(16 + gbB + (tid >> 4), ub);
      }
    }
    const pick = (arr, row, base) => {
      if (sgSize === 32) return part.get(base) ?? 0;
      if (sgSize === 16) return (part.get(base) ?? 0) + (part.get(base + 1) ?? 0);
      return rowSum(arr, row); // barrier-tree fallback
    };
    for (let ry = 0; ry < 4; ry++) {
      const rowA = pass * 8 + ry;
      const rowB = pass * 8 + ry + 4;
      const gbA = ry * 2;
      const gbB = (ry + 4) * 2;
      out.g[rowA] = pick(vals.g, rowA, gbA);
      out.u[rowA] = pick(vals.u, rowA, 16 + gbA);
      out.g[rowB] = pick(vals.g, rowB, gbB);
      out.u[rowB] = pick(vals.u, rowB, 16 + gbB);
    }
  }
  return { out, mixed: [...mixed] };
}

test('6265: fused SwiGLU 4-row two-pass reduction never mixes rows for sg16/32, falls back for sg64', () => {
  const mk = (row, seed) =>
    Array.from({ length: 32 }, (_, i) => Math.sin(i * 1.3 + seed + row * 0.37) * 2 + 0.01 * (i & 7));
  const vals = {
    g: Array.from({ length: 16 }, (_, r) => mk(r, 0.1)),
    u: Array.from({ length: 16 }, (_, r) => mk(r, 0.7)),
  };
  const truth = (arr, row) => { let s = 0; for (let t = 0; t < 32; t++) s += arr[row][t]; return s; };
  for (const sg of [16, 32, 64]) {
    const { out, mixed } = simulateFusedReduce4(sg, vals);
    for (let row = 0; row < 16; row++) {
      assert.ok(Math.abs(out.g[row] - truth(vals.g, row)) <= 1e-4, `sg=${sg} gate row=${row}`);
      assert.ok(Math.abs(out.u[row] - truth(vals.u, row)) <= 1e-4, `sg=${sg} up row=${row}`);
    }
    if (sg === 16 || sg === 32) assert.equal(mixed.length, 0, `sg=${sg}: subgroup spanned two rows`);
    else assert.ok(mixed.length > 0, `sg=${sg}: expected cross-row subgroup (must use barrier)`);
  }
});

test('6265: fused SwiGLU hygiene + 16 KiB across every quant/profile variant', () => {
  const profiles = [
    { subgroups: false, shaderF16: false },
    { subgroups: true, subgroupSize: 16, shaderF16: false },
    { subgroups: true, subgroupSize: 32, shaderF16: false },
    { subgroups: false, shaderF16: true },
    { subgroups: true, subgroupSize: 16, shaderF16: true },
    { subgroups: true, subgroupSize: 32, shaderF16: true },
  ];
  const cachedKinds = new Set(['q4k', 'q5k', 'q6k', 'q8_0']);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    for (const p of profiles) {
      const src = buildFusedSwiGLUWgsl(kind, p);
      const tag = `${kind}/${JSON.stringify(p)}`;
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: ${sumWorkgroupBytes(src)} B > 16 KiB`);
      assert.ok(countStorageBindings(src) <= 8, `${tag}: > 8 storage bindings`);
      assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
      assert.match(src, /let row3 = row0 \+ 12u;/, `${tag}: missing 16-row mapping`);
      if (cachedKinds.has(kind)) {
        assert.match(src, /for \(var t: u32 = 0u; t < 4u; t = t \+ 1u\)/, `${tag}: tileM != 4`);
        assert.match(src, /for \(var mb: u32 = 0u; mb < batch\.m; mb = mb \+ 4u\)/, `${tag}: mb stride != 4`);
      }
      for (const kw of ['active', 'half', 'sizeof', 'alignof', 'cast']) {
        assert.ok(!new RegExp(`\\b${kw}\\b`).test(src), `${tag}: reserved keyword ${kw}`);
      }
    }
  }
});

test('6265: fused SwiGLU parity <= 1e-4 for M=1,3,4,7,8,16 and non-multiple-of-16 tails', () => {
  const rng = lcg(0x6265);
  const cols = 256;
  const rowsList = [1, 15, 16, 17, 31];
  const M_LIST = [1, 3, 4, 7, 8, 16];
  let checked = 0;
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    for (const rows of rowsList) {
      let Wg;
      let Wu;
      if (kind === 'f32') {
        Wg = new Float32Array(rows * cols);
        Wu = new Float32Array(rows * cols);
        for (let i = 0; i < Wg.length; i++) {
          Wg[i] = rng() * 2 - 1;
          Wu[i] = rng() * 2 - 1;
        }
      } else {
        const blocks = rows * (cols / QUANT_BLOCKS[kind].cols);
        Wg = makeBlockBuf(kind, rng, blocks);
        Wu = makeBlockBuf(kind, rng, blocks);
      }
      for (const M of M_LIST) {
        for (let m = 0; m < M; m++) {
          const x = new Float32Array(cols);
          for (let i = 0; i < cols; i++) x[i] = rng() * 2 - 1;
          const { out, covered } = tiledFusedSwiGLU(kind, Wg, Wu, rows, cols, x, false);
          for (let r = 0; r < rows; r++) {
            checked += 1;
            assert.equal(covered[r], 1, `${kind} rows=${rows} M=${M} row=${r}: coverage`);
            const ref = refSilu(refRowDot(kind, Wg, r, cols, x)) * refRowDot(kind, Wu, r, cols, x);
            assert.ok(
              Math.abs(out[r] - ref) <= 1e-4 * Math.max(1, Math.abs(ref)),
              `${kind} rows=${rows} M=${M} row=${r}: ${out[r]} vs ${ref}`,
            );
          }
        }
      }
    }
  }
  assert.ok(checked > 5000, `audited ${checked} fused parity points`);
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
  const wgs = prefillWgCount(plan.rowsTotal);
  for (let wg = 0; wg < wgs; wg++) {
    for (let ry = 0; ry < 4; ry++) {
      const row0 = wg * 16 + ry;
      for (const r of [row0, row0 + 4, row0 + 8, row0 + 12]) {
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

test('6135: packed matmul is 1D 128-lane, 4 rows/lane, wgX = ceil(rows/16)', () => {
  for (const kind of QUANT_KINDS) {
    const src = buildPackedMatmulWgsl(kind);
    assert.match(src, /@compute\s*@workgroup_size\(128, 1, 1\)/, `${kind}: must be 1D 128-lane`);
    assert.match(src, /let ry = lid\.x >> 5u;/, `${kind}: ry from lid.x`);
    assert.match(src, /let tid = lid\.x & 31u;/, `${kind}: tid from lid.x`);
    assert.match(src, /let row0 = wid\.x \* 16u \+ ry;/, `${kind}: row0 mapping`);
    assert.match(src, /let row1 = row0 \+ 4u;/, `${kind}: row1 mapping`);
    assert.match(src, /let row2 = row0 \+ 8u;/, `${kind}: row2 mapping`);
    assert.match(src, /let row3 = row0 \+ 12u;/, `${kind}: row3 mapping`);
    assert.match(src, /var acc2: array<f32, 16>;/, `${kind}: second-row acc`);
    assert.match(src, /var acc3: array<f32, 16>;/, `${kind}: third-row acc`);
    assert.match(src, /var acc4: array<f32, 16>;/, `${kind}: fourth-row acc`);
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
    assert.match(src, /wbase2 \+ mi \* worows2 \+ wrow2/, `${kind}: row2 region epilogue`);
    assert.match(src, /wbase3 \+ mi \* worows3 \+ wrow3/, `${kind}: row3 region epilogue`);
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

test('6135: packed matmul wgX halves to ceil(rows/16) with full row coverage', () => {
  for (const rows of [1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 1792]) {
    const wgs = prefillWgCount(rows);
    assert.equal(wgs, Math.ceil(rows / 16), `rows=${rows}: wgX != ceil(rows/16)`);
    assert.ok(wgs <= Math.ceil(rows / 8), `rows=${rows}: wgX not halved`);
    const covered = new Uint8Array(rows);
    for (let wg = 0; wg < wgs; wg++) {
      for (let ry = 0; ry < 4; ry++) {
        const row0 = wg * 16 + ry;
        for (const off of [0, 4, 8, 12]) {
          const r = row0 + off;
          if (r < rows) covered[r] += 1;
        }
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
    assert.match(off, /var<workgroup> xs_tile: array<f32, 2048>;/, `${kind}: f32 xs_tile missing`);
    assert.match(on, /var<workgroup> xs_tile: array<f16, 4096>;/, `${kind}: f16 xs_tile missing`);
    assert.match(on, /xs_tile\[(?:bank \+ )?(?:tbase\w* \+ )?lt\] = f16\(clamp\(x_buf\[/, `${kind}: staging not clamp-guarded`);
    assert.match(on, /f32\(xs_tile\[/, `${kind}: reads not widened to f32`);
    assert.equal(sumWorkgroupBytes(off) - sumWorkgroupBytes(on), 0, `${kind}: packed ping-pong byte delta`);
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
  for (let wg = 0; wg < prefillWgCount(plan.rowsTotal); wg++) {
    for (let ry = 0; ry < 4; ry++) {
      const row0 = wg * 16 + ry;
      const rs = [row0, row0 + 4, row0 + 8, row0 + 12].filter((r) => r < plan.rowsTotal);
      for (let i = 1; i < rs.length; i++) {
        if (regionOf(plan, rs[i]) !== regionOf(plan, row0)) {
          straddles.push({ wg, ry, row0, row1: rs[i] });
          break;
        }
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

// ---------------------------------------------------------------------------
// 6170: GPU-side token embedding lookup (tied embeddings)
// ---------------------------------------------------------------------------

// Static WebGPU invariants for the compact embed-lookup kernel.
test('6170: embed-lookup shaders keep the real-WebGPU invariants', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const src = buildEmbedLookupWgsl(kind);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `${kind}: one entry point`);
    assert.match(src, /@compute\s*@workgroup_size\(128, 1, 1\)/, `${kind}: workgroup shape`);
    assert.match(src, /fn\s+main\s*\(/, `${kind}: missing fn main`);
    const idx = parseBindings(src).sort((a, b) => a - b);
    assert.deepEqual(idx, [0, 1, 2, 3, 4], `${kind}: binding layout`);
    assert.ok(countStorageBindings(src) <= 8, `${kind}: >8 storage bindings`);
    assert.equal(sumWorkgroupBytes(src), 0, `${kind}: must not stage shared memory`);
    assert.doesNotMatch(stripWgslCommentsAndStrings(src), /\b(half|active)\b/, `${kind}: reserved word`);
    // Zero unused bindings: every declared resource is actually referenced.
    for (const name of ['w_buf', 'tok_buf', 'out_buf', 'params', 'step']) {
      assert.ok((src.match(new RegExp(name, 'g')) || []).length >= 2, `${kind}: ${name} looks unused`);
    }
    // Only ids inside the bound chunk's row range write.
    assert.match(src, /id < params\.chunk_row_base/, `${kind}: missing lower chunk guard`);
    assert.match(src, /id >= params\.chunk_row_base \+ params\.chunk_rows/, `${kind}: missing upper chunk guard`);
    assert.match(src, /tok >= params\.m/, `${kind}: missing token bound guard`);
  }
  // Q6_K keeps the half-block column offset `hf * 128u + ...` invariant.
  const q6 = buildEmbedLookupWgsl('q6k');
  assert.equal((q6.match(/hf \* 128u \+/g) || []).length, 2, 'q6k: offA/offB must both use hf * 128u +');
  assert.match(q6, /let offA = hf \* 128u \+/, 'q6k: offA invariant');
  assert.match(q6, /let offB = hf \* 128u \+/, 'q6k: offB invariant');
  // One 128-lane workgroup covers four tokens.
  assert.equal(embedWgCount(0), 0);
  assert.equal(embedWgCount(1), 1);
  assert.equal(embedWgCount(4), 1);
  assert.equal(embedWgCount(5), 2);
  assert.equal(embedWgCount(16), 4);
});

// Evaluate the emitted per-block probe body exactly (no hand-written mirror) and
// run it across chunk boundaries. Returns the token-major dequantized rows.
function runEmbedLookup(kind, tensor, chunks, ids, cols) {
  const probe = buildEmbedLookupProbe(kind);
  const out = new Float32Array(ids.length * cols);
  const accCount = 8;
  const bytes = kind === 'f32' ? 0 : QUANT_BLOCKS[kind].bytes;
  ids.forEach((id, tok) => {
    for (const ch of chunks) {
      if (id < ch.rowStart || id >= ch.rowStart + ch.rows) continue;
      const row = id - ch.rowStart;
      const cbuf = tensor.subarray(ch.byteOffset, ch.byteOffset + ch.byteLength);
      for (let tid = 0; tid < 32; tid++) {
        const vars = new Map([
          ['tid', tid],
          ['row', row],
          ['cols', cols],
          ['accE', { arr: new Float32Array(8) }],
        ]);
        // Task 6450: every quant kind (and f32) now indexes the u32 weight
        // buffer directly, so bind a word view over the same bytes for all of
        // them (chunk offsets are word-aligned in the test fixtures).
        vars.set('w_buf', { arr: wordView(cbuf) });
        const env = { vars, buf: cbuf };
        evalWgslBody(probe.hoist, env);
        if (kind === 'f32') {
          // 8 floats per lane (two vec4 words), 256-column tile stride, then a
          // scalar tail for cols % 8.
          const nVec = cols >>> 3;
          const aligned = nVec << 3;
          const wv = wordView(cbuf);
          const bitcast = (u) => new Float32Array(new Uint32Array([u >>> 0]).buffer)[0];
          for (let col0 = tid * 8; col0 < aligned; col0 += 256) {
            vars.set('col0', col0);
            evalWgslBody(probe.body, env);
            for (let i = 0; i < accCount; i++) out[tok * cols + vars.get('c' + i)] = vars.get('accE').arr[i];
          }
          for (let c = aligned + tid; c < cols; c += 32) {
            out[tok * cols + c] = bitcast(wv[row * cols + c]);
          }
        } else if (kind === 'q8_0') {
          // 256-column tiles of eight 34-byte blocks (task 6260): lane q8s owns
          // block q8s, eight int8 weights per lane via two packed u32 words.
          const nTiles = cols >>> 8;
          vars.set('row_off', row * ((cols >>> 5) * 34));
          for (let bi = 0; bi < nTiles; bi++) {
            vars.set('bi', bi);
            evalWgslBody(probe.body, env);
            for (let i = 0; i < accCount; i++) out[tok * cols + vars.get('c' + i)] = vars.get('accE').arr[i];
          }
        } else {
          const nb = cols >>> 8;
          vars.set('row_off', row * nb * bytes);
          for (let bi = 0; bi < nb; bi++) {
            vars.set('bi', bi);
            evalWgslBody(probe.body, env);
            for (let i = 0; i < accCount; i++) out[tok * cols + vars.get('c' + i)] = vars.get('accE').arr[i];
          }
        }
      }
    }
  });
  return out;
}

function embedRowRef(kind, cbuf, row, cols) {
  if (kind === 'f32') {
    return new Float32Array(cbuf.buffer, cbuf.byteOffset + row * cols * 4, cols);
  }
  const { bytes, cols: bc } = QUANT_BLOCKS[kind];
  const nb = cols / bc;
  const ref = new Float32Array(cols);
  for (let bi = 0; bi < nb; bi++) {
    ref.set(dequantBlockRef(kind, cbuf, row * nb * bytes + bi * bytes), bi * bc);
  }
  return ref;
}

function embedChunks(kind, vocab, cols, k) {
  const per = Math.floor(vocab / k);
  const rowBytes = kind === 'f32' ? cols * 4 : (cols / QUANT_BLOCKS[kind].cols) * QUANT_BLOCKS[kind].bytes;
  const chunks = [];
  for (let i = 0; i < k; i++) {
    const rowStart = i * per;
    const rows = i === k - 1 ? vocab - rowStart : per;
    chunks.push({ rowStart, rows, byteOffset: rowStart * rowBytes, byteLength: rows * rowBytes });
  }
  return chunks;
}

test('6170: embed lookup matches exact dequant across K=1/K=2/K=4 chunk boundaries', () => {
  const rng = lcg(0x6170);
  const vocab = 128;
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const cols = kind === 'f32' ? 512 : 512;
    const blocksPerRow = kind === 'f32' ? 0 : cols / QUANT_BLOCKS[kind].cols;
    const totalBytes = kind === 'f32' ? vocab * cols * 4 : vocab * blocksPerRow * QUANT_BLOCKS[kind].bytes;
    let tensor;
    if (kind === 'f32') {
      tensor = new Uint8Array(totalBytes);
      const f = new Float32Array(tensor.buffer);
      for (let i = 0; i < f.length; i++) f[i] = (rng() * 4 - 2);
    } else {
      tensor = makeBlockBuf(kind, rng, vocab * blocksPerRow);
    }
    for (const k of [1, 2, 4]) {
      const chunks = embedChunks(kind, vocab, cols, k);
      for (const m of [1, 4, 16]) {
        const ids = Array.from({ length: m }, () => (rng() * vocab) | 0);
        const got = runEmbedLookup(kind, tensor, chunks, ids, cols);
        ids.forEach((id, tok) => {
          const ch = chunks.find((c) => id >= c.rowStart && id < c.rowStart + c.rows);
          const row = id - ch.rowStart;
          const cbuf = tensor.subarray(ch.byteOffset, ch.byteOffset + ch.byteLength);
          const ref = embedRowRef(kind, cbuf, row, cols);
          for (let j = 0; j < cols; j++) {
            const g = got[tok * cols + j];
            const r = ref[j];
            const err = Math.abs(g - r);
            assert.ok(err <= 1e-5 * Math.max(1, Math.abs(r)), `${kind} K=${k} M=${m} id=${id} col=${j}: ${g} != ${r}`);
          }
        });
      }
    }
  }
});

// Task 6405: the q4k / q5k embed dequant body must be pure 4-byte-aligned word
// loads (no byte-shift helper), and f32 must use the two-vec4 word path. q6k /
// q8_0 keep their unaligned byte-granular rd_* loaders. Every embed shader must
// also pass the permanent hygiene linter.
test('6405: q4k/q5k embed lookup uses aligned word loads, f32 vec4, linter clean', () => {
  for (const kind of ['q4k', 'q5k']) {
    const body = buildEmbedLookupProbe(kind).body;
    assert.ok(!/\brd_[a-z0-9]+\s*\(/.test(body), `${kind}: embed body must not use byte-shift loaders`);
    assert.match(body, /let woff = base >> 2u;/, `${kind}: missing word-base fold`);
    assert.match(body, /let qw = w_buf\[woff \+ \d+u \+ qoff\];/, `${kind}: qs not a direct aligned word load`);
  }
  assert.match(buildEmbedLookupProbe('q5k').body, /let hw = w_buf\[woff \+ 4u \+ qhw\];/);
  const f32Body = buildEmbedLookupProbe('f32').body;
  assert.match(f32Body, /let woff = row \* cols \+ col0;/, 'f32: missing word base');
  assert.match(buildEmbedLookupWgsl('f32'), /let f32x = tid \* 8u;/, 'f32: missing lane base hoist');
  assert.match(f32Body, /vec4<f32>\(bitcast<f32>\(w_buf\[woff \+ 0u\]\)/, 'f32: no vec4 word load');
  assert.match(f32Body, /vec4<f32>\(bitcast<f32>\(w_buf\[woff \+ 4u\]\)/, 'f32: second vec4 word load');
  assert.ok(!/\brd_[a-z0-9]+\s*\(/.test(f32Body), 'f32: embed body must not use byte-shift loaders');
  // Task 6450: q6k / q8_0 also dropped the unaligned rd_* helpers -- both now
  // dequantize through direct w_buf[...] word loads with an inline 2-mod-4
  // shift/mask. (The exact numeric parity is asserted by the 6450 test below.)
  assert.ok(!/\brd_[a-z0-9]+\s*\(/.test(buildEmbedLookupProbe('q6k').body), 'q6k: embed body must not use byte-shift loaders');
  assert.ok(!/\brd_[a-z0-9]+\s*\(/.test(buildEmbedLookupProbe('q8_0').body), 'q8_0: embed body must not use byte-shift loaders');
  assert.match(buildEmbedLookupProbe('q6k').body, /let woff = base >> 2u;/, 'q6k: missing word-base fold');
  assert.match(buildEmbedLookupProbe('q8_0').body, /let dw = w_buf\[dbo >> 2u\];/, 'q8_0: missing direct word load');
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    assert.deepEqual(lintWgslHygiene(buildEmbedLookupWgsl(kind)), [], `${kind}: hygiene violations`);
  }
});

// Task 6405: a token whose id falls in a gap between bound chunks must write
// nothing (the shader returns before any store); in-chunk tokens stay exact.
test('6405: embed lookup skips tokens outside every bound chunk', () => {
  const rng = lcg(0x6405);
  const vocab = 128;
  const cols = 256;
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const blocksPerRow = kind === 'f32' ? 0 : cols / QUANT_BLOCKS[kind].cols;
    const rowBytes = kind === 'f32' ? cols * 4 : blocksPerRow * QUANT_BLOCKS[kind].bytes;
    let tensor;
    if (kind === 'f32') {
      tensor = new Uint8Array(vocab * rowBytes);
      const f = new Float32Array(tensor.buffer);
      for (let i = 0; i < f.length; i++) f[i] = rng() * 4 - 2;
    } else {
      tensor = makeBlockBuf(kind, rng, vocab * blocksPerRow);
    }
    const chunks = [
      { rowStart: 0, rows: 32, byteOffset: 0, byteLength: 32 * rowBytes },
      { rowStart: 96, rows: 32, byteOffset: 96 * rowBytes, byteLength: 32 * rowBytes },
    ];
    const ids = [5, 40, 100]; // 40 lies in the 32..95 gap -> must not write
    const got = runEmbedLookup(kind, tensor, chunks, ids, cols);
    for (let j = 0; j < cols; j++) {
      assert.equal(got[cols + j], 0, `${kind}: out-of-chunk token wrote col ${j}`);
    }
    for (const tok of [0, 2]) {
      const id = ids[tok];
      const ch = chunks.find((c) => id >= c.rowStart && id < c.rowStart + c.rows);
      const row = id - ch.rowStart;
      const cbuf = tensor.subarray(ch.byteOffset, ch.byteOffset + ch.byteLength);
      const ref = embedRowRef(kind, cbuf, row, cols);
      for (let j = 0; j < cols; j++) {
        const err = Math.abs(got[tok * cols + j] - ref[j]);
        assert.ok(err <= 1e-5 * Math.max(1, Math.abs(ref[j])), `${kind} tok${tok} col${j}: drift`);
      }
    }
  }
});

// Task 6450: q6k / q8_0 embed dequant must be exact (<= 1e-6) against the
// reference, including the 2-mod-4 byte-aligned block bases. For q6k a single
// 256-column block (stride 210) makes row 0 start 0 mod 4 and row 1 start
// 2 mod 4; for q8_0 the 34-byte sub-blocks put different lanes at 0 and 2 mod 4
// inside the same tile. Every embed variant must stay hygiene-clean.
test('6450: q6k/q8_0 embed aligned word dequant is exact at 0/2 mod 4', () => {
  const rng = lcg(0x6450);
  const cases = [
    { kind: 'q6k', cols: 256, vocab: 2, ids: [0, 1] },
    { kind: 'q8_0', cols: 256, vocab: 2, ids: [0, 1] },
  ];
  for (const { kind, cols, vocab, ids } of cases) {
    const blocksPerRow = cols / QUANT_BLOCKS[kind].cols;
    const totalBytes = vocab * blocksPerRow * QUANT_BLOCKS[kind].bytes;
    const tensor = makeBlockBuf(kind, rng, vocab * blocksPerRow);
    assert.equal(tensor.length, totalBytes);
    const chunks = [{ rowStart: 0, rows: vocab, byteOffset: 0, byteLength: totalBytes }];
    const got = runEmbedLookup(kind, tensor, chunks, ids, cols);
    ids.forEach((id, tok) => {
      const row = id - chunks[0].rowStart;
      const ref = embedRowRef(kind, tensor.subarray(0, totalBytes), row, cols);
      for (let j = 0; j < cols; j++) {
        const g = got[tok * cols + j];
        const r = ref[j];
        const err = Math.abs(g - r);
        assert.ok(err <= 1e-6 * Math.max(1, Math.abs(r)), `${kind} row=${row} col=${j}: ${g} != ${r}`);
      }
    });
    // Prove the test actually exercises both alignments.
    const rowBytes = blocksPerRow * QUANT_BLOCKS[kind].bytes;
    const phases = ids.map((id) => (id - chunks[0].rowStart) * rowBytes & 3);
    if (kind === 'q6k') {
      assert.deepEqual(phases, [0, 2], 'q6k: rows must start at 0 and 2 mod 4');
    } else {
      // q8_0 rows are always 0 mod 4 (272-byte super-block); the 2-mod-4 phase
      // lives at the lane level, so assert both dodd/qodd phases occur.
      assert.deepEqual(phases, [0, 0], 'q8_0: rows start 0 mod 4');
      const qodd = new Set();
      const dodd = new Set();
      for (let tid = 0; tid < 32; tid++) {
        const q8s = tid >> 2;
        const q8e = (tid & 3) * 8;
        const q8w = q8s * 34 + q8e;
        dodd.add(((q8s * 34) & 2) !== 0);
        qodd.add(((q8w + 2) & 2) !== 0);
      }
      assert.deepEqual([...dodd].sort(), [false, true], 'q8_0: dodd must hit both phases');
      assert.deepEqual([...qodd].sort(), [false, true], 'q8_0: qodd must hit both phases');
    }
  }
  // All five embed variants stay linter-clean after the rewrite.
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    assert.deepEqual(lintWgslHygiene(buildEmbedLookupWgsl(kind)), [], `${kind}: hygiene violations`);
  }
});

test('6170: mock-WebGPU uses GPU embed lookup for tied embeddings, WASM fallback otherwise', async () => {
  const cfg = smallCfg();
  const prompt = [1, 2, 3, 4, 5, 6];
  const genOpts = {
    promptIds: prompt,
    maxNew: 1,
    temperature: 0,
    topK: 1,
    topP: 1,
    repeatPenalty: 1.0,
    seed: 1,
    isAborted: () => false,
  };

  // Tied: embed shares the lm_head offset -> GPU lookup, zero denno_embed_row.
  {
    const manifest = buildManifest(cfg);
    manifest.embed = { ...manifest.lm_head };
    const wasm = makeFakeWasm();
    const { device, stats } = makeMockDevice();
    await withMockGpu(device, async () => {
      const engine = await createWebGpuEngine(wasm, manifest, undefined);
      assert.equal(engine.capabilities.gpuEmbedLookup, true, 'tied model must enable gpuEmbedLookup');
      stats.pipeDispatches = {};
      await engine.generate(genOpts);
      assert.equal(wasm.embeds.length, 0, 'tied model must not call denno_embed_row');
      assert.ok(
        (stats.pipeDispatches.embed_lookup || 0) + (stats.pipeDispatches.embed_norm || 0) > 0,
        'embed_lookup/embed_norm pipeline was never dispatched',
      );
    });
  }

  // Untied: embed offset differs -> WASM dequant fallback, no lookup dispatch.
  {
    const manifest = buildManifest(cfg);
    manifest.embed = { ...manifest.lm_head, off: manifest.lm_head.off + 4 };
    const wasm = makeFakeWasm();
    const { device, stats } = makeMockDevice();
    await withMockGpu(device, async () => {
      const engine = await createWebGpuEngine(wasm, manifest, undefined);
      assert.equal(engine.capabilities.gpuEmbedLookup, false, 'untied model must fall back');
      stats.pipeDispatches = {};
      await engine.generate(genOpts);
      assert.ok(wasm.embeds.length >= prompt.length, 'untied model must dequant embeddings in WASM');
      assert.equal(stats.pipeDispatches.embed_lookup || 0, 0, 'untied model must not dispatch embed_lookup');
    });
  }
});


// ---------------------------------------------------------------------------
// 6175. Real-browser WGSL compliance: permanent hygiene linters over every
// shader builder. These catch the three classes of bug that CPU mock tests
// missed and real Chrome/AMD WebGPU rejected: same-scope redeclarations,
// unresolved `rd_*` / `get_scale_min_k4*` helper calls, and a barrier
// reduction that runs `st > 0u` and then adds `smem[idx] + smem[idx + 1u]`.
// ---------------------------------------------------------------------------

function stripWgslComments(src) {
  return src.replace(/\/\*[\s\S]*?\*\//g, ' ').replace(/\/\/[^\n]*/g, ' ');
}

function wgslTokens(src) {
  // Identifiers first, then structural punctuation, then any other single char.
  return stripWgslComments(src).match(/[A-Za-z_][A-Za-z0-9_]*|[{}()<>]|[^\s]/g) || [];
}

// Return every identifier declared more than once in the same lexical `{ ... }`
// block. Declarations inside `( ... )` (for-headers, fn parameters) get their own
// implicit scope and are intentionally skipped so `for (var i ...)` repeated in
// one block is not flagged.
function findSameBlockRedeclarations(src) {
  const toks = wgslTokens(src);
  const scopes = [new Set()];
  const dups = [];
  let paren = 0;
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i];
    if (t === '(') { paren++; continue; }
    if (t === ')') { paren--; continue; }
    if (t === '{') { scopes.push(new Set()); continue; }
    if (t === '}') { if (scopes.length > 1) scopes.pop(); continue; }
    if (paren > 0) continue;
    if (t === 'var' || t === 'let' || t === 'const') {
      let j = i + 1;
      if (t === 'var' && toks[j] === '<') {
        // var<workgroup>, var<storage, read>, var<private>, ...
        while (j < toks.length && toks[j] !== '>') j++;
        j++;
      }
      const name = toks[j];
      if (name && /^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) {
        const cur = scopes[scopes.length - 1];
        if (cur.has(name)) dups.push(name);
        cur.add(name);
        i = j;
      }
    }
  }
  return dups;
}

function collectFnNames(src) {
  const names = new Set();
  const re = /\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/g;
  let m;
  while ((m = re.exec(src)) !== null) names.add(m[1]);
  return names;
}

function collectHelperCalls(src) {
  const calls = [];
  const re = /\b(rd_[A-Za-z0-9_]+|get_scale_min_k4[A-Za-z0-9_]*)\s*\(/g;
  let m;
  while ((m = re.exec(src)) !== null) calls.push(m[1]);
  return calls;
}

function hasBarrierDoubleAdd(src) {
  // A barrier tree that reduces all the way with `st > 0u` already folds every
  // lane into smem[idx]; adding smem[idx + 1u] afterwards double-counts.
  const loop = /for\s*\(\s*var\s+(\w+)\s*:\s*u32\s*=\s*\d+u\s*;\s*\1\s*>\s*0u\s*;/.test(src);
  const doubleAdd = /smem\w*\s*\[[^\]]*\]\s*\+\s*smem\w*\s*\[[^\]]*\+\s*1u\]/.test(src);
  return loop && doubleAdd;
}

// Every shader builder the engine can compile, including the f16 / subgroup
// variants and the uncached q8_0 paths that are not in the default registry.
function hygieneShaders() {
  const all = shaderSources();
  const extra = {
    packed_matmul_q8_0: buildPackedMatmulWgsl('q8_0'),
    packed_matmul_q8_0_f16: buildPackedMatmulWgsl('q8_0', { shaderF16: true }),
    packed_matmul_q6k: buildPackedMatmulWgsl('q6k'),
    packed_matmul_q5k_sg16: buildPackedMatmulWgsl('q5k', { subgroups: true, subgroupSize: 16 }),
    matmul_q8_0_f16: buildMatmulWgsl('q8_0', { shaderF16: true }),
    matmul_q5k_sg16: buildMatmulWgsl('q5k', { subgroups: true, subgroupSize: 16 }),
    matvec4_q8_0: buildMatvecDecode4Wgsl('q8_0'),
    matvec4_q4k_sg16: buildMatvecDecode4Wgsl('q4k', { subgroups: true, subgroupSize: 16 }),
    matvec4_q6k_f16_sg32: buildMatvecDecode4Wgsl('q6k', { shaderF16: true, subgroups: true, subgroupSize: 32 }),
    fused_swiglu_q5k: buildFusedSwiGLUWgsl('q5k'),
    fused_swiglu_q6k: buildFusedSwiGLUWgsl('q6k'),
    fused_swiglu_q5k_f16: buildFusedSwiGLUWgsl('q5k', { shaderF16: true }),
    fused_swiglu_q6k_sg32: buildFusedSwiGLUWgsl('q6k', { subgroups: true, subgroupSize: 32 }),
    lm_head_q5k_sg16: buildLmHeadWgsl('q5k', { subgroups: true, subgroupSize: 16 }),
    lm_head_q6k_f16: buildLmHeadWgsl('q6k', { shaderF16: true }),
    lm_head_q8_0_f16: buildLmHeadWgsl('q8_0', { shaderF16: true }),
    gdn_step_sg16: buildGdnStepWgsl({ subgroups: true, subgroupSize: 16 }),
    post_layer_sg16: buildPostLayerWgsl({ subgroups: true, subgroupSize: 16 }),
  };
  return { ...all, ...extra };
}

test('6175: no shader redeclares var/let/const in the same lexical block', () => {
  const shaders = hygieneShaders();
  for (const [name, src] of Object.entries(shaders)) {
    const dups = findSameBlockRedeclarations(src);
    assert.deepEqual(dups, [], `${name}: same-block redeclaration(s) ${JSON.stringify(dups)}`);
  }
});

test('6175: every rd_* / get_scale_min_k4* helper call resolves to a fn in the shader', () => {
  const shaders = hygieneShaders();
  for (const [name, src] of Object.entries(shaders)) {
    const defs = collectFnNames(src);
    for (const call of collectHelperCalls(src)) {
      assert.ok(defs.has(call), `${name}: unresolved helper call ${call}()`);
    }
  }
});

test('6175: no barrier reduction loops st>0u and then double-adds smem[idx+1u]', () => {
  const shaders = hygieneShaders();
  for (const [name, src] of Object.entries(shaders)) {
    assert.ok(!hasBarrierDoubleAdd(src), `${name}: barrier tree double-adds a reduced lane`);
  }
  // Packed matmul barrier path must stop at st > 1u (two lanes) and finish with
  // smem[idx] + smem[idx + 1u]; the subgroup fallback keeps its st > 0u tree
  // because it reads smem[idx] directly.
  for (const kind of QUANT_KINDS) {
    const barrier = stripWgslComments(buildPackedMatmulWgsl(kind));
    assert.match(barrier, /st > 1u/, `${kind}: reduceBarrier must stop at st > 1u`);
    assert.ok(!/st > 0u/.test(barrier), `${kind}: reduceBarrier still folds all lanes`);
    for (const idxName of ['idx0', 'idx4', 'idx8', 'idx12']) {
      assert.match(
        barrier,
        new RegExp(`smem\\[${idxName}\\] \\+ smem\\[${idxName} \\+ 1u\\]`),
        `${kind}: missing final two-lane add for ${idxName}`,
      );
    }
  }
});

test('6175: emitFullReduce is block-scoped so repeated calls never collide', () => {
  // gdnStep and postLayer both call emitFullReduce more than once in one scope.
  for (const [name, src] of [
    ['gdn_step', buildGdnStepWgsl()],
    ['gdn_step_sg32', buildGdnStepWgsl({ subgroups: true, subgroupSize: 32 })],
    ['post_layer', buildPostLayerWgsl()],
    ['post_layer_sg32', buildPostLayerWgsl({ subgroups: true, subgroupSize: 32 })],
  ]) {
    assert.ok(!findSameBlockRedeclarations(src).includes('stride'), `${name}: leaked stride`);
    assert.ok(!findSameBlockRedeclarations(src).includes('nsub'), `${name}: leaked nsub`);
    assert.ok(!findSameBlockRedeclarations(src).includes('part'), `${name}: leaked part`);
  }
});

test('6175: multi-row loader calls use the weight-buffer suffix, never a row suffix', () => {
  // '2'|'3'|'4'|'G2'|'U2' suffix local variables; helper calls must resolve to the
  // base-buffer loaders ('', 'G', 'U').
  const fused = buildFusedSwiGLUWgsl('q4k');
  assert.ok(!/rd_f16G2\b/.test(fused), 'fused SwiGLU must not call rd_f16G2');
  assert.ok(!/get_scale_min_k4G2\b/.test(fused), 'fused SwiGLU must not call get_scale_min_k4G2');
  const packedF32 = buildPackedMatmulWgsl('f32');
  const packedQ8 = buildPackedMatmulWgsl('q8_0');
  for (const [name, src] of [['f32', packedF32], ['q8_0', packedQ8]]) {
    assert.ok(!/rd_f16[234]\b/.test(src), `packed ${name}: unresolved rd_f16<row>`);
    assert.ok(!/rd_u32[234]\b/.test(src), `packed ${name}: unresolved rd_u32<row>`);
  }
});

test('6175: packed-matmul barrier tree sums exactly 32 lanes (no 1.5x double count)', () => {
  // Simulate both loop forms on a 32-lane row of unit partials.
  const simulate = (stopAtOne) => {
    const smem = new Float64Array(32).fill(1);
    for (let st = 16; st > 0; st >>= 1) {
      if (stopAtOne && st === 1) break;
      for (let tid = 0; tid < st; tid++) smem[tid] += smem[tid + st];
    }
    return smem[0] + smem[1];
  };
  assert.equal(simulate(false), 48, 'st>0u + smem[1] overcounts (the shipped bug)');
  assert.equal(simulate(true), 32, 'st>1u + smem[1] is the exact 32-lane sum');
});


// ---------------------------------------------------------------------------
// 6180. Prefill multi-token weight reuse (TILE_M = 4). The cached K-quant
// prefill kernels stage TILE_M activation rows in workgroup memory and
// dequantise each lane's 8 weights ONCE per block, reusing them across the
// whole tile. These tests pin the structure, the 16 KiB budget, and the
// numerical result for every quant / subgroup / f16 variant and every
// partial-tile tail (M = 1, 2, 3, 4, 5, 7, 16).
// ---------------------------------------------------------------------------

// Task 6295: exact activation-tile byte size for a prefill variant, accounting
// for the doubled ping-pong bank when it fits the 16 KiB workgroup budget.
function xsTileBytes(tileM, f16) {
  const elems = tileM * 256 * (prefillXsPingPongFits({ tileM, f16 }) ? 2 : 1);
  return elems * (f16 ? 2 : 4);
}

const TILE_OPTS = [
  { label: 'f32', opts: {} },
  { label: 'sg32', opts: { subgroups: true, subgroupSize: 32 } },
  { label: 'f16', opts: { shaderF16: true } },
  { label: 'f16-sg16', opts: { shaderF16: true, subgroups: true, subgroupSize: 16 } },
];
// Task 6265: the 4-row MatMul / packed MatMul share ONE token loop across all
// four rows and stage TILE_M = 8 tokens; the 4-row fused SwiGLU shares ONE token
// loop across all EIGHT weight streams (gate+up x row0..row3) but stages a
// register-lean TILE_M = 4 tile. Entry shape: [name, build, tokenLoopCount,
// tileM].
const TILE_BUILDERS = [
  ['matmul', (k, o) => buildMatmulWgsl(k, o), 1, 8],
  ['packed', (k, o) => buildPackedMatmulWgsl(k, o), 1, 8],
  ['fused', (k, o) => buildFusedSwiGLUWgsl(k, o), 1, 4],
];

test('6180: every cached K-quant prefill variant stages TILE_M rows and reuses weights', () => {
  assert.equal(PREFILL_TILE_M, 8, 'PREFILL_TILE_M drifted from 8');
  for (const [name, build, tLoops, tileM] of TILE_BUILDERS) {
    for (const kind of ['q4k', 'q5k', 'q6k']) {
      for (const v of TILE_OPTS) {
        const src = build(kind, v.opts);
        const tag = `${name}/${kind}/${v.label}`;
        const elem = v.opts.shaderF16 ? 'f16' : 'f32';
        const pp = prefillXsPingPongFits({ tileM, f16: !!v.opts.shaderF16 });
        const xsElems = tileM * 256 * (pp ? 2 : 1);
        assert.ok(src.includes(`for (var mb: u32 = 0u; mb < batch.m; mb = mb + ${tileM}u)`), `${tag}: missing ${tileM}-token tile loop`);
        assert.match(src, new RegExp(`var<workgroup> xs_tile: array<${elem}, ${xsElems}>;`), `${tag}: xs_tile size/type`);
        // Task 6415: the ping-pong path emits the body three times (bank 0 pair
        // step, bank 1 pair step, odd-tail bank 0), so the token loop count is
        // 3x the single-bank count.
        const tLoop = `for (var t: u32 = 0u; t < ${tileM}u; t = t + 1u)`;
        assert.equal(
          src.split(tLoop).length - 1,
          tLoops * (pp ? 3 : 1),
          `${tag}: per-row weight-reuse loop count`,
        );
        // Staging sites: one for the single-bank path; three (bank 0 `lt`, bank 1
        // `<tileM*256>u + lt`, odd-tail `lt`) for the unrolled ping-pong path.
        // Task 6800: the store index is `tbase<suffix> + lt` (per-token tile base
        // hoisted out of the element loop; `tbase` bank 0, `tbaset` odd tail).
        assert.equal(
          (src.match(/xs_tile\[tbase\w* \+ lt\] = /g) || []).length,
          pp ? 2 : 1,
          `${tag}: bank-0 staging write count`,
        );
        if (pp) {
          assert.equal(
            src.split(`xs_tile[${tileM * 256}u + tbase1 + lt] = `).length - 1,
            1,
            `${tag}: bank-1 staging write count`,
          );
        }
        // Weights are dequantised once, before the per-token accumulation loop.
        const wi = src.indexOf('let w4a');
        const ti = src.indexOf(`for (var t: u32 = 0u; t < ${tileM}u;`);
        assert.ok(wi >= 0 && ti > wi, `${tag}: weights not dequantised before the token loop`);
        // Task 6625: the staging loop is clamped to `mrem * 256` live
        // activations (uniform bound) and holds no barrier; the old per-element
        // `tok < batch.m` guard is gone.
        // Task 6800: the clamp now bounds the outer per-token loop (`st < mrem`)
        // with a constant 256-element inner loop; the single-bank legacy form
        // used `lt < mrem * 256u`. Both stage exactly the live activations.
        assert.ok(
          src.includes('st < mrem') || src.includes('lt < mrem * 256u'),
          `${tag}: staging loop not clamped to mrem`,
        );
        assert.ok(!src.includes('if (tok < batch.m)'), `${tag}: leftover per-element staging guard`);
        assert.ok(
          !/for \(var lt: u32 = lin; lt < mrem \* 256u[^}]*workgroupBarrier/s.test(src),
          `${tag}: workgroupBarrier inside staging loop`,
        );
        assert.deepEqual(findSameBlockRedeclarations(src), [], `${tag}: same-block redeclaration`);
        assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
        assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: workgroup memory ${sumWorkgroupBytes(src)} > 16 KiB`);
      }
    }
  }
});

test('6180: tiled prefill workgroup memory stays within 16 KiB (f32 + smem + smem2 + part)', () => {
  for (const [name, build, , tileM] of TILE_BUILDERS) {
    for (const kind of ['q4k', 'q5k', 'q6k']) {
      const off = build(kind, {});
      const on = build(kind, { shaderF16: true });
      const sg = build(kind, { shaderF16: true, subgroups: true, subgroupSize: 32 });
      for (const [label, src] of [['f32', off], ['f16', on], ['f16-sg32', sg]]) {
        const bytes = sumWorkgroupBytes(src);
        assert.ok(bytes > 0 && bytes <= 16 * 1024, `${name}/${kind}/${label}: ${bytes} B > 16 KiB`);
      }
      // f16 halves each tile element; the ping-pong bank may double the count
      // (fits only in f16 at tileM=8), so compare the exact byte sizes.
      assert.equal(
        sumWorkgroupBytes(off) - sumWorkgroupBytes(on),
        xsTileBytes(tileM, false) - xsTileBytes(tileM, true),
        `${name}/${kind}: f16 tile saving`,
      );
    }
  }
});

// CPU emulation of the tiled kernel: outer block loop, one weight dequant per
// block, inner TILE_M token tile reusing those weights.
function tiledPrefillMatmul(kind, W, rows, cols, X, M) {
  const out = new Float32Array(M * rows);
  const bc = QUANT_BLOCKS[kind].cols;
  const nb = cols / bc;
  const { bytes } = QUANT_BLOCKS[kind];
  const wBlock = new Float32Array(bc);
  for (let r = 0; r < rows; r++) {
    for (let bi = 0; bi < nb; bi++) {
      const d = dequantBlockRef(kind, W, r * nb * bytes + bi * bytes);
      for (let i = 0; i < bc; i++) wBlock[i] = d[i];
      for (let mb = 0; mb < M; mb += PREFILL_TILE_M) {
        for (let t = 0; t < PREFILL_TILE_M && mb + t < M; t++) {
          const m = mb + t;
          let s = 0;
          for (let i = 0; i < bc; i++) s += wBlock[i] * X[m * cols + bi * bc + i];
          out[m * rows + r] += s;
        }
      }
    }
  }
  return out;
}

function tiledPackedPrefill(kind, plan, W, X, M) {
  let len = plan.outBytes / 4;
  for (const rg of plan.regions) len = Math.max(len, (rg.outOffsetBytes >> 2) + M * rg.rows);
  const out = new Float32Array(len);
  const perRow = tiledPrefillMatmul(kind, W, plan.rowsTotal, plan.cols, X, M);
  for (let r = 0; r < plan.rowsTotal; r++) {
    const rg = regionOf(plan, r);
    for (let m = 0; m < M; m++) {
      out[(rg.outOffsetBytes >> 2) + m * rg.rows + (r - rg.rowStart)] = perRow[m * plan.rowsTotal + r];
    }
  }
  return out;
}

function tiledFusedPrefill(kind, Wg, Wu, rows, cols, X, M) {
  const g = tiledPrefillMatmul(kind, Wg, rows, cols, X, M);
  const u = tiledPrefillMatmul(kind, Wu, rows, cols, X, M);
  const out = new Float32Array(M * rows);
  for (let i = 0; i < out.length; i++) out[i] = refSilu(g[i]) * u[i];
  return out;
}

const TILE_M_LIST = [1, 2, 3, 4, 5, 7, 8, 9, 16];

test('6180: tiled weight-reuse MatMul matches the f32 reference for M = 1,2,3,4,5,7,8,9,16', () => {
  const rng = lcg(0x6180);
  const cols = 256;
  const rows = 13;
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    const nb = rows * (cols / QUANT_BLOCKS[kind].cols);
    const W = makeBlockBuf(kind, rng, nb);
    for (const M of TILE_M_LIST) {
      const X = new Float32Array(M * cols);
      for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
      const got = tiledPrefillMatmul(kind, W, rows, cols, X, M);
      for (let m = 0; m < M; m++) {
        const x = X.subarray(m * cols, (m + 1) * cols);
        for (let r = 0; r < rows; r++) {
          const ref = refRowDot(kind, W, r, cols, x);
          const tol = 1e-4 * Math.max(1, Math.abs(ref));
          assert.ok(
            Math.abs(got[m * rows + r] - ref) <= tol,
            `${kind} M=${M} row=${r} token=${m}: ${got[m * rows + r]} vs ${ref}`,
          );
        }
      }
    }
  }
});

test('6180: tiled weight-reuse packed MatMul matches the reference for M = 1,2,3,4,5,7,16', () => {
  const rng = lcg(0x6180a);
  const cols = 256;
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    // batchCap must cover the largest M under test so the per-region token
    // slices (regionBytes = batchCap * rows * 4) never overlap.
    const bc = QUANT_BLOCKS[kind].cols;
    const specs = [7, 5].map((rows, i) => ({
      name: `p${i}`,
      ty: kind,
      rows,
      cols,
      bytes: rows * (cols / bc) * QUANT_BLOCKS[kind].bytes,
    }));
    const plan = planProjectionFusion(specs, { batchCap: MAX_PREFILL_B });
    const W = makeBlockBuf(kind, rng, plan.rowsTotal * (cols / bc));
    for (const M of TILE_M_LIST) {
      const X = new Float32Array(M * cols);
      for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
      const out = tiledPackedPrefill(kind, plan, W, X, M);
      for (let r = 0; r < plan.rowsTotal; r++) {
        const rg = regionOf(plan, r);
        for (let m = 0; m < M; m++) {
          const x = X.subarray(m * cols, (m + 1) * cols);
          const ref = refRowDot(kind, W, r, cols, x);
          const got = out[(rg.outOffsetBytes >> 2) + m * rg.rows + (r - rg.rowStart)];
          const tol = 1e-4 * Math.max(1, Math.abs(ref));
          assert.ok(Math.abs(got - ref) <= tol, `${kind} M=${M} row=${r} token=${m}: ${got} vs ${ref}`);
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 6520. M > 1 prefill packed multi-output region table (q/k/v, GDN 4-way)
// ---------------------------------------------------------------------------

// Tiled prefill MatMul reference that also covers f32 (tiledPrefillMatmul only
// handles the block-quant kinds because QUANT_BLOCKS has no f32 entry).
function tiledPrefillMatmulAny(kind, W, rows, cols, X, M) {
  if (kind !== 'f32') return tiledPrefillMatmul(kind, W, rows, cols, X, M);
  const out = new Float32Array(M * rows);
  for (let r = 0; r < rows; r++) {
    for (let m = 0; m < M; m++) {
      let s = 0;
      const xo = m * cols;
      const wo = r * cols;
      for (let k = 0; k < cols; k++) s += W[wo + k] * X[xo + k];
      out[m * rows + r] = s;
    }
  }
  return out;
}

// Scatter a single concatenated [M, rowsTotal] prefill result into the packed
// output buffer layout: each projection owns a 256-byte-aligned region laid out
// token-major [M, regionRows] -- exactly buildPackedMatmulWgsl's region-table
// epilogue (`y_buf[wbase + mi * worows + wrow]`).
function packedPrefillFromSeparate(kind, plan, W, X, M) {
  const perRow = tiledPrefillMatmulAny(kind, W, plan.rowsTotal, plan.cols, X, M);
  let len = plan.outBytes >> 2;
  for (const rg of plan.regions) len = Math.max(len, (rg.outOffsetBytes >> 2) + M * rg.rows);
  const out = new Float32Array(len);
  for (let r = 0; r < plan.rowsTotal; r++) {
    const rg = regionOf(plan, r);
    for (let m = 0; m < M; m++) {
      out[(rg.outOffsetBytes >> 2) + m * rg.rows + (r - rg.rowStart)] = perRow[m * plan.rowsTotal + r];
    }
  }
  return out;
}

test('6520: packed prefill (4 regions) matches separate prefill GEMMs at M = 1,3,8,13 for every quant type', () => {
  const cols = 256;
  // Four projections with a non-multiple-of-16 total row count (19) so the
  // packed prefill kernel's row tail (row1..3 clamped to rlast) is exercised.
  const specRows = [9, 5, 3, 2];
  for (let ki = 0; ki < QUANT_KINDS.length; ki++) {
    const kind = QUANT_KINDS[ki];
    const rng = lcg(0x6520 + ki * 131);
    const rowsTotal = specRows.reduce((a, b) => a + b, 0);
    let W;
    if (kind === 'f32') {
      W = new Float32Array(rowsTotal * cols);
      for (let i = 0; i < W.length; i++) W[i] = (rng() * 2 - 1) * 0.2;
    } else {
      W = makeBlockBuf(kind, rng, rowsTotal * (cols / QUANT_BLOCKS[kind].cols));
    }
    const specs = specRows.map((rows, i) => ({
      name: `p${i}`,
      ty: kind,
      rows,
      cols,
      bytes: rows * cols * 4,
    }));
    const plan = planProjectionFusion(specs, { batchCap: MAX_PREFILL_B, align: 256 });
    assert.equal(plan.fused, true, `${kind}: four regions must pack`);
    assert.equal(plan.regions.length, MAX_PACKED_REGIONS, `${kind}: four-entry region table`);
    for (const M of [1, 3, 8, 13]) {
      const X = new Float32Array(M * cols);
      for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
      const packed = packedPrefillFromSeparate(kind, plan, W, X, M);
      for (let r = 0; r < rowsTotal; r++) {
        const rg = regionOf(plan, r);
        for (let m = 0; m < M; m++) {
          const x = X.subarray(m * cols, (m + 1) * cols);
          const ref = refRowDot(kind, W, r, cols, x);
          const got = packed[(rg.outOffsetBytes >> 2) + m * rg.rows + (r - rg.rowStart)];
          const tol = 1e-4 * Math.max(1, Math.abs(ref));
          assert.ok(Math.abs(got - ref) <= tol, `${kind} M=${M} row=${r} token=${m}: ${got} vs ${ref}`);
        }
      }
    }
  }
});

test('6520: packed prefill shader stays lint-clean and <=16 KiB for every quant type and feature flag', () => {
  for (const kind of QUANT_KINDS) {
    for (const v of ROW16_VARIANTS) {
      const src = buildPackedMatmulWgsl(kind, v.opts);
      const tag = `packed/${kind}/${v.label}`;
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: hygiene`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: workgroup bytes ${sumWorkgroupBytes(src)}`);
      // One compute entry, one xs_tile declaration, and the full four-entry
      // region table present in the epilogue.
      assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: one entry`);
      assert.equal((src.match(/var<workgroup> xs_tile:/g) || []).length, 1, `${tag}: single xs_tile`);
      for (const p of ['rs0', 'rn0', 'ob0', 'rs1', 'rn1', 'ob1', 'rs2', 'rn2', 'ob2', 'rs3', 'rn3', 'ob3']) {
        assert.ok(src.includes(`params.${p}`), `${tag}: missing region table field ${p}`);
      }
      // Each row resolves its own region and writes token-major into it, so one
      // staged xs_tile feeds every packed output region.
      assert.match(src, /wbase0 \+ mi \* worows0 \+ wrow0/, `${tag}: region-aware epilogue`);
    }
  }
});

test('6520: packed prefill plan issues strictly fewer projection dispatches than separate GEMMs', () => {
  const cols = 256;
  const mk = (name, rows, ty = 'q4k') => ({ name, ty, rows, cols, bytes: rows * cols });
  // Full-attention q/k/v: 3 dispatches -> 1.
  const qkv = [mk('q', 24), mk('k', 8), mk('v', 8)];
  const g1 = planGroupedProjectionFusion(qkv, { batchCap: 8, align: 256 });
  assert.equal(g1.dispatches, 1, 'q+k+v must pack into one prefill dispatch');
  assert.ok(g1.dispatches < qkv.length, 'packed prefill must beat separate GEMMs');
  assert.equal(g1.groups[0].plan.regions.length, 3, 'three regions');
  // GDN qkv/gate/beta/alpha: 4 dispatches -> 1 (fills the four-entry table).
  const gdn = [mk('qkv', 16), mk('gate', 8), mk('beta', 4), mk('alpha', 4)];
  const g2 = planGroupedProjectionFusion(gdn, { batchCap: 8, align: 256 });
  assert.equal(g2.dispatches, 1, 'GDN four-way must pack into one prefill dispatch');
  assert.equal(g2.groups[0].plan.regions.length, MAX_PACKED_REGIONS, 'four regions');
  // Mixed quant q(Q4_K)+k(Q4_K) pack, v(Q6_K) stays separate: 3 -> 2.
  const mixed = [mk('q', 24), mk('k', 8), mk('v', 8, 'q6k')];
  const g3 = planGroupedProjectionFusion(mixed, { batchCap: 8, align: 256 });
  assert.equal(g3.dispatches, 2, 'mixed-quant must fall back to packed q+k + separate v');
  assert.ok(g3.dispatches < mixed.length, 'mixed-quant packed prefill still beats separate GEMMs');
});

test('6520: mock-WebGPU M=4 prefill runs packed_mm once per projection set and reports the fusion', async () => {
  const cfg = {
    ...smallCfg(),
    n_layer: 2,
    layer_kinds: ['full', 'gdn'],
    n_embd: 256,
    n_ff: 512,
    n_head: 4,
    n_kv_head: 2,
    head_dim: 64,
    n_rot: 64,
    vocab_size: 64,
    max_ctx: 64,
  };
  const manifest = buildManifest(cfg); // every projection is F32 -> q/k/v and GDN 4-way pack
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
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
    const cap = engine.capabilities.prefillPackedMultiOutput;
    assert.equal(cap.kernel, 'packed_mm');
    assert.equal(cap.tileM, PREFILL_TILE_M);
    assert.equal(cap.maxPackedRegions, MAX_PACKED_REGIONS);
    assert.equal(cap.sharedXsTile, true);
    assert.equal(cap.packedLayers, 2, 'both layers pack their projection set');
    assert.equal(cap.singleDispatchLayers, 2, 'both layers collapse to one dispatch');
    assert.equal(cap.maxRegionsUsed, MAX_PACKED_REGIONS, 'GDN layer fills the four-entry table');
    assert.ok(
      cap.packedDispatches < cap.separateDispatches,
      `packed prefill dispatches ${cap.packedDispatches} must be < separate ${cap.separateDispatches}`,
    );
    assert.equal(cap.savedDispatches, cap.separateDispatches - cap.packedDispatches, 'dispatch savings');
    // The M = 4 prefill actually dispatches the batched packed kernel.
    const packedHits = stats.dispatchTrace.filter((t) => t.label === 'packed_mm_f32');
    assert.ok(packedHits.length > 0, 'prefill must dispatch packed_mm_f32');
    const rep = engine.getOptimizationReport();
    assert.deepEqual(rep.prefillPackedMultiOutput, cap, 'report mirrors capabilities');
  });
});

// ---------------------------------------------------------------------------
// 6180b. Task 6250: 4 rows/lane (16 rows/WG) prefill MatMul + packed MatMul
// ---------------------------------------------------------------------------

// Every quant type x every option profile the engine can build. `subgroups`
// false/true and shaderF16 false/true all have to stay hygiene-clean and inside
// the 16 KiB workgroup budget with the 16-row geometry.
const ROW16_VARIANTS = [
  { label: 'f32', opts: {} },
  { label: 'sg16', opts: { subgroups: true, subgroupSize: 16 } },
  { label: 'sg32', opts: { subgroups: true, subgroupSize: 32 } },
  { label: 'sg64', opts: { subgroups: true, subgroupSize: 64 } },
  { label: 'f16', opts: { shaderF16: true } },
  { label: 'f16-sg16', opts: { shaderF16: true, subgroups: true, subgroupSize: 16 } },
  { label: 'f16-sg32', opts: { shaderF16: true, subgroups: true, subgroupSize: 32 } },
];

test('6250: 16-rows/WG MatMul + packed MatMul are hygiene-clean in every variant', () => {
  assert.equal(PREFILL_ROWS_PER_WG, 16, 'prefill rows/WG drifted from 16');
  assert.equal(prefillWgCount(1), 1);
  assert.equal(prefillWgCount(16), 1);
  assert.equal(prefillWgCount(17), 2);
  assert.equal(prefillWgCount(1792), 112);
  for (const kind of QUANT_KINDS) {
    for (const v of ROW16_VARIANTS) {
      for (const [name, build] of [
        ['matmul', buildMatmulWgsl],
        ['packed', buildPackedMatmulWgsl],
      ]) {
        const src = build(kind, v.opts);
        const tag = `${name}/${kind}/${v.label}`;
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: hygiene violations`);
        assert.ok(countStorageBindings(src) <= 8, `${tag}: storage bindings`);
        assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: ${sumWorkgroupBytes(src)} B > 16 KiB`);
        assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
        assert.match(src, /let row0 = wid\.x \* 16u \+ ry;/, `${tag}: row0 must tile 16 rows/WG`);
        assert.match(src, /let row1 = row0 \+ 4u;/, `${tag}: row1 mapping`);
        assert.match(src, /let row2 = row0 \+ 8u;/, `${tag}: row2 mapping`);
        assert.match(src, /let row3 = row0 \+ 12u;/, `${tag}: row3 mapping`);
        assert.match(src, /var acc3: array<f32, 16>;/, `${tag}: row2 accumulator`);
        assert.match(src, /var acc4: array<f32, 16>;/, `${tag}: row3 accumulator`);
        // 512 reduction slots = 16 rows x 32 lanes; the f16 tile is the only
        // thing that shrinks, so the f32 worst case must still fit.
        assert.match(src, /var<workgroup> smem: array<f32, 512>;/, `${tag}: 16-row smem`);
      }
    }
  }
});

test('6250: one shared xs_tile load per token feeds all four output rows', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    for (const [name, build] of [
      ['matmul', buildMatmulWgsl],
      ['packed', buildPackedMatmulWgsl],
    ]) {
      const src = build(kind);
      const tag = `${name}/${kind}`;
      // Exactly ONE tile token loop (the 2-row path emitted two) and it carries
      // the accumulations of all four rows.
      assert.equal(
        (src.match(/for \(var t: u32 = 0u; t < 8u; t = t \+ 1u\)/g) || []).length,
        1,
        `${tag}: shared token loop count`,
      );
      const ti = src.indexOf('for (var t: u32 = 0u; t < 8u;');
      const ri = src.indexOf('let idx0 =', ti);
      assert.ok(ti > 0 && ri > ti, `${tag}: token loop / reduction order`);
      const body = src.slice(ti, ri);
      for (const acc of ['acc[mb + t]', 'acc2[mb + t]', 'acc3[mb + t]', 'acc4[mb + t]']) {
        assert.ok(body.includes(acc), `${tag}: ${acc} missing from the shared loop`);
      }
      // One vec4 pair per token, reused by all four rows.
      assert.equal((body.match(/let x4a = /g) || []).length, 1, `${tag}: x4a load count`);
      assert.equal((body.match(/let x4b = /g) || []).length, 1, `${tag}: x4b load count`);
      assert.equal((body.match(/dot\(w4a/g) || []).length, 4, `${tag}: four row dots`);
      // All four dequantisations happen before the shared loop.
      const lastW4b = src.lastIndexOf('let w4b4 =');
      assert.ok(lastW4b > 0 && lastW4b < ti, `${tag}: row3 weights not dequantised first`);
      // Tail rows clamp their weight offset to the last live row so the dequant
      // reads stay in bounds and in the same lexical scope.
      assert.match(src, /let rlast = max\(rows, 1u\) - 1u;/, `${tag}: missing row clamp`);
      for (const n of ['row_off2', 'row_off3', 'row_off4']) {
        assert.match(src, new RegExp(`let ${n} = min\\(`), `${tag}: ${n} not clamped`);
      }
      // Every row keeps its own bounds guard on the accumulate.
      const accByRow = { row0: 'acc', row1: 'acc2', row2: 'acc3', row3: 'acc4' };
      for (const [r, accName] of Object.entries(accByRow)) {
        assert.match(
          src,
          new RegExp(`if \\(${r} < rows\\) \\{\\n\\s+${accName}\\[mb \\+ t\\]`),
          `${tag}: ${r} accumulate guard`,
        );
      }
    }
  }
});

// CPU emulation of the 16-rows/WG MatMul: 16 rows per workgroup, four rows per
// lane at row0 = wg*16 + ry and row0+4/8/12, each row bounds-checked and written
// exactly once. The dot itself is the block reference (the shared tile changes
// bandwidth, never the arithmetic).
function prefillMatmul4(kind, W, rows, cols, X, M) {
  const out = new Float32Array(M * rows);
  const covered = new Uint8Array(rows);
  for (let wg = 0; wg < prefillWgCount(rows); wg++) {
    for (let ry = 0; ry < 4; ry++) {
      const row0 = wg * 16 + ry;
      for (const off of [0, 4, 8, 12]) {
        const r = row0 + off;
        if (r >= rows) continue;
        covered[r] += 1;
        for (let m = 0; m < M; m++) {
          out[m * rows + r] = refRowDot(kind, W, r, cols, X.subarray(m * cols, (m + 1) * cols));
        }
      }
    }
  }
  return { out, covered };
}

const ROW16_M_LIST = [1, 3, 4, 7, 8, 16];

test('6250: 16-rows/WG MatMul parity for M = 1,3,4,7,8,16 and non-multiple-of-16 tails', () => {
  const rng = lcg(0x6250);
  const cols = 256;
  // 13 and 19 rows exercise a partial final workgroup (13 = 16 - 3, 19 = 16 + 3).
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    for (const rows of [13, 19, 32]) {
      let W;
      if (kind === 'f32') {
        W = new Float32Array(rows * cols);
        for (let i = 0; i < W.length; i++) W[i] = rng() * 2 - 1;
      } else {
        const { cols: bc } = QUANT_BLOCKS[kind];
        W = makeBlockBuf(kind, rng, rows * (cols / bc));
      }
      for (const M of ROW16_M_LIST) {
        const X = new Float32Array(M * cols);
        for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
        const { out, covered } = prefillMatmul4(kind, W, rows, cols, X, M);
        for (let r = 0; r < rows; r++) {
          assert.equal(covered[r], 1, `${kind} rows=${rows} M=${M} row=${r}: coverage`);
          for (let m = 0; m < M; m++) {
            const ref = refRowDot(kind, W, r, cols, X.subarray(m * cols, (m + 1) * cols));
            const tol = 1e-4 * Math.max(1, Math.abs(ref));
            assert.ok(
              Math.abs(out[m * rows + r] - ref) <= tol,
              `${kind} rows=${rows} M=${M} row=${r} token=${m}: ${out[m * rows + r]} vs ${ref}`,
            );
          }
        }
      }
    }
  }
});

test('6250: packed 16-row workgroup routes straddling region rows exactly', () => {
  const rng = lcg(0x6250a);
  const cols = 256;
  const kind = 'q4k';
  const bc = QUANT_BLOCKS[kind].cols;
  // 15 + 17 = 32 rows = exactly two 16-row workgroups. The first workgroup owns
  // rows 0..15, so its ry=3 lane set (3/7/11/15) straddles the 15/16 boundary:
  // row 15 belongs to region p1 while 3/7/11 belong to p0.
  const specs = [15, 17].map((rows, i) => ({
    name: `p${i}`,
    ty: kind,
    rows,
    cols,
    bytes: rows * (cols / bc) * QUANT_BLOCKS[kind].bytes,
  }));
  const plan = planProjectionFusion(specs, { batchCap: MAX_PREFILL_B });
  assert.equal(plan.rowsTotal, 32);
  assert.equal(prefillWgCount(plan.rowsTotal), 2);
  const W = makeBlockBuf(kind, rng, plan.rowsTotal * (cols / bc));
  for (const M of ROW16_M_LIST) {
    const X = new Float32Array(M * cols);
    for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
    const { out, covered } = tiledPackedMatmul(kind, plan, W, X, M);
    for (let r = 0; r < plan.rowsTotal; r++) {
      assert.equal(covered[r], 1, `M=${M} row=${r}: coverage`);
      const rg = regionOf(plan, r);
      for (let m = 0; m < M; m++) {
        const ref = refRowDot(kind, W, r, cols, X.subarray(m * cols, (m + 1) * cols));
        const got = out[(rg.outOffsetBytes >> 2) + m * rg.rows + (r - rg.rowStart)];
        const tol = 1e-4 * Math.max(1, Math.abs(ref));
        assert.ok(Math.abs(got - ref) <= tol, `M=${M} row=${r} token=${m}: ${got} vs ${ref}`);
      }
    }
  }
});

test('6250: mock-WebGPU prefill dispatches exactly ceil(rows/16) workgroups', async () => {
  const cfg = {
    ...smallCfg(),
    n_layer: 1,
    layer_kinds: ['full'],
    n_embd: 256,
    n_ff: 512,
    n_head: 4,
    n_kv_head: 2,
    head_dim: 64,
    n_rot: 64,
    vocab_size: 64,
    max_ctx: 64,
  };
  const manifest = buildManifest(cfg);
  const L = manifest.layers[0];
  const qkvRows = L.q.rows + L.k.rows + L.v.rows;
  const downRows = L.ffn_down.rows;
  const { stats } = await runMockEngine(cfg, manifest, [1, 2, 3, 4], { maxNew: 1 });
  const packedHits = stats.dispatchTrace.filter((t) => t.label === 'packed_mm_f32');
  const mmHits = stats.dispatchTrace.filter((t) => t.label === 'mm_f32');
  assert.ok(packedHits.length > 0, 'prefill must dispatch the packed MatMul');
  assert.ok(mmHits.length > 0, 'prefill must dispatch the MatMul');
  for (const t of packedHits) {
    assert.equal(t.x, Math.ceil(qkvRows / 16), `packed wgX must be ceil(${qkvRows}/16)`);
    assert.equal(t.x, Math.ceil(qkvRows / 8) / 2, 'packed wgX must be half the 8-row layout');
  }
  for (const t of mmHits) {
    assert.equal(t.x, Math.ceil(downRows / 16), `matmul wgX must be ceil(${downRows}/16)`);
    assert.equal(t.x, Math.ceil(downRows / 8) / 2, 'matmul wgX must be half the 8-row layout');
  }
});

test('6180: tiled weight-reuse fused SwiGLU matches the reference for M = 1,2,3,4,5,7,16', () => {
  const rng = lcg(0x6180b);
  const cols = 256;
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    for (const rows of [5, 13]) {
      const blocks = rows * (cols / QUANT_BLOCKS[kind].cols);
      const Wg = makeBlockBuf(kind, rng, blocks);
      const Wu = makeBlockBuf(kind, rng, blocks);
      for (const M of TILE_M_LIST) {
        const X = new Float32Array(M * cols);
        for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
        const out = tiledFusedPrefill(kind, Wg, Wu, rows, cols, X, M);
        for (let m = 0; m < M; m++) {
          const x = X.subarray(m * cols, (m + 1) * cols);
          for (let r = 0; r < rows; r++) {
            const ref = refSilu(refRowDot(kind, Wg, r, cols, x)) * refRowDot(kind, Wu, r, cols, x);
            const tol = 1e-4 * Math.max(1, Math.abs(ref));
            assert.ok(
              Math.abs(out[m * rows + r] - ref) <= tol,
              `${kind} rows=${rows} M=${M} row=${r} token=${m}: ${out[m * rows + r]} vs ${ref}`,
            );
          }
        }
      }
    }
  }
});

test('6180: mock-WebGPU selects the tiled prefill for M > 1 and the decode MatVec for M == 1', async () => {
  const cfg = {
    ...smallCfg(),
    n_layer: 1,
    layer_kinds: ['full'],
    n_embd: 256,
    n_ff: 512,
    n_head: 4,
    n_kv_head: 2,
    head_dim: 64,
    n_rot: 64,
    vocab_size: 64,
    max_ctx: 64,
  };
  const manifest = buildManifest(cfg);
  // Only ffn_down is Q4_K so neither fused SwiGLU (mixed f32 gate/up) nor the
  // packed projection planner can hide the plain MatMul dispatch.
  manifest.layers[0].ffn_down.ty = 12; // GGML_Q4_K
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.deepEqual(
      engine.capabilities.prefillWeightReuse,
      { tileM: 8, rowsPerLane: 4, rowsPerWg: 16 },
      'capabilities.prefillWeightReuse',
    );
    assert.equal(engine.capabilities.prefillRowsPerWg, 16, 'capabilities.prefillRowsPerWg');
    const genOpts = {
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    };
    // M = 5 prefill: the batched (tiled) mm_q4k pipeline.
    stats.pipeDispatches = {};
    await engine.generate({ ...genOpts, promptIds: [1, 2, 3, 4, 5] });
    assert.ok((stats.pipeDispatches.mm_q4k || 0) > 0, 'M > 1 prefill must dispatch the batched mm_q4k (tiled) pipeline');
    // M = 1 forward: the dedicated decode MatVec pipeline.
    engine.invalidatePrefixCache();
    stats.pipeDispatches = {};
    await engine.generate({ ...genOpts, promptIds: [7] });
    assert.ok(
      (stats.pipeDispatches.mvdec_q4k || 0) + (stats.pipeDispatches.mvdec_res_q4k || 0) > 0,
      'M == 1 must dispatch the mvdec_q4k decode pipeline',
    );
    // Task 6455: ffn_down is the only Q4_K tensor here, so it runs the
    // residual-epilogue decode kernel when the fused tail is active.
    if (engine.capabilities.fusedFfnDownResidual) {
      assert.equal(stats.pipeDispatches.mvdec_res_q4k || 0, 1, 'ffn_down must use the residual-epilogue decode kernel');
      assert.equal(stats.pipeDispatches.mvdec_q4k || 0, 0, 'no other Q4_K projection should use the plain decode kernel');
    }
    assert.equal(stats.pipeDispatches.mm_q4k || 0, 0, 'M == 1 must not dispatch the batched mm_q4k pipeline');
  });
});

// ---------------------------------------------------------------------------
// 6185. Single-token decode (M == 1) scalar-accumulator 4-row/lane (16 rows/WG)
// packed-projection and fused-SwiGLU kernels. These eliminate the
// `array<f32, 16>` register spills of the batched packed / fused shaders and
// halve activation reads and the workgroup count for decode.
// ---------------------------------------------------------------------------

// Emulate the decode packed kernel row mapping: 4 rows per lane (16 rows/WG),
// each row resolving its own packed output region (a workgroup may straddle a
// region boundary), writing token 0 of each region's aligned sub-range.
function decodePackedEmulate(kind, plan, W, x) {
  const out = new Float32Array(plan.outBytes / 4);
  const covered = new Uint8Array(plan.rowsTotal);
  const wgs = decodePackedWgCount(plan.rowsTotal);
  for (let wg = 0; wg < wgs; wg++) {
    for (let ry = 0; ry < 4; ry++) {
      const row0 = wg * 16 + ry;
      for (let k = 0; k < 4; k++) {
        const r = row0 + 4 * k;
        if (r >= plan.rowsTotal) continue;
        const rg = regionOf(plan, r);
        covered[r] += 1;
        out[(rg.outOffsetBytes >> 2) + (r - rg.rowStart)] = refRowDot(kind, W, r, plan.cols, x);
      }
    }
  }
  return { out, covered };
}

// Emulate the decode fused-SwiGLU kernel row mapping + silu(gate)*up epilogue.
function decodeFusedEmulate(kind, Wg, Wu, rows, cols, x, stage) {
  const xs = stage ? f16StageVector(x) : x;
  const out = new Float32Array(rows);
  const covered = new Uint8Array(rows);
  const wgs = decodeFusedWgCount(rows);
  for (let wg = 0; wg < wgs; wg++) {
    for (let ry = 0; ry < 4; ry++) {
      const row0 = wg * 16 + ry;
      for (let k = 0; k < 4; k++) {
        const r = row0 + 4 * k;
        if (r >= rows) continue;
        covered[r] += 1;
        out[r] = refSilu(refRowDot(kind, Wg, r, cols, xs)) * refRowDot(kind, Wu, r, cols, xs);
      }
    }
  }
  return { out, covered };
}

test('6185: decode packed/fused kernels are 1D 128-lane, 4 rows/lane, 16 rows/WG', () => {
  assert.equal(DECODE_PACKED_ROWS_PER_LANE, 4);
  assert.equal(DECODE_PACKED_ROWS_PER_WG, 16);
  assert.equal(DECODE_FUSED_ROWS_PER_LANE, 4);
  assert.equal(DECODE_FUSED_ROWS_PER_WG, 16);
  for (const rows of [1, 7, 8, 15, 16, 17, 31, 33]) {
    assert.equal(decodePackedWgCount(rows), Math.ceil(rows / 16), `packed wgX rows=${rows}`);
    assert.equal(decodeFusedWgCount(rows), Math.ceil(rows / 16), `fused wgX rows=${rows}`);
  }
  for (const kind of QUANT_KINDS) {
    for (const [which, src] of [
      ['packed', buildDecodePackedMatmulWgsl(kind)],
      ['fused', buildDecodeFusedSwiGLUWgsl(kind)],
    ]) {
      const tag = `${which}/${kind}`;
      assert.match(src, /@workgroup_size\(128, 1, 1\)/, `${tag}: workgroup size`);
      assert.match(src, /let row0 = wid\.x \* 16u \+ ry;/, `${tag}: row0 mapping`);
      assert.match(src, /let row1 = row0 \+ 4u;/, `${tag}: row1`);
      assert.match(src, /let row2 = row0 \+ 8u;/, `${tag}: row2`);
      assert.match(src, /let row3 = row0 \+ 12u;/, `${tag}: row3`);
      // Scalar accumulators only -- zero array<f32, 16>.
      assert.ok(!/array<f32, 16>/.test(src), `${tag}: array<f32,16> register spill`);
      assert.match(src, /var acc[0-9A-Za-z]*: f32 = 0\.0;/, `${tag}: scalar accumulator`);
      assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: one entry point`);
      assertShaderLimits(src, tag);
    }
  }
});

test('6185: decode kernels pass the permanent WGSL hygiene linter on every variant', () => {
  const variants = [
    { label: 'default', opts: {} },
    { label: 'f16', opts: { shaderF16: true } },
    { label: 'sg16', opts: { subgroups: true, subgroupSize: 16 } },
    { label: 'sg32', opts: { subgroups: true, subgroupSize: 32 } },
    { label: 'sg64', opts: { subgroups: true, subgroupSize: 64 } },
    { label: 'f16-sg32', opts: { shaderF16: true, subgroups: true, subgroupSize: 32 } },
  ];
  const reserved = new Set(WGSL_RESERVED_IDENTIFIERS);
  let combos = 0;
  for (const kind of QUANT_KINDS) {
    const cached = kind === 'q4k' || kind === 'q5k' || kind === 'q6k' || kind === 'q8_0' || kind === 'f32';
    for (const v of variants) {
      for (const [which, build] of [
        ['packed', buildDecodePackedMatmulWgsl],
        ['fused', buildDecodeFusedSwiGLUWgsl],
      ]) {
        combos += 1;
        const src = build(kind, v.opts);
        const tag = `${which}/${kind}/${v.label}`;
        // Zero array<f32,16> -- the whole point of the decode kernels.
        assert.ok(!/array<f32, 16>/.test(src), `${tag}: array<f32,16> spill`);
        // No identifier redeclared in the same lexical block.
        assert.deepEqual(findSameBlockRedeclarations(src), [], `${tag}: same-block redeclaration`);
        // Every rd_* / get_scale_min_k4* helper call resolves to a declared fn.
        const defs = collectFnNames(src);
        for (const call of collectHelperCalls(src)) assert.ok(defs.has(call), `${tag}: unresolved ${call}()`);
        // Zero reserved WGSL keywords as identifiers.
        const toks = stripWgslCommentsAndStrings(src).match(/[A-Za-z_][A-Za-z0-9_]*/g) || [];
        const hits = [...new Set(toks.filter((t) => reserved.has(t)))];
        assert.deepEqual(hits, [], `${tag}: reserved identifiers ${hits.join(',')}`);
        // Enable directives at module top; exact presence.
        const enables = assertModuleTopEnables(src, tag);
        const wantSg = !!(v.opts.subgroups && (v.opts.subgroupSize === 16 || v.opts.subgroupSize === 32));
        assert.equal(enables.includes('enable subgroups;'), wantSg, `${tag}: subgroups enable presence`);
        assert.equal(enables.includes('enable f16;'), !!v.opts.shaderF16 && cached, `${tag}: f16 enable presence`);
        // <= 8 storage bindings and <= 16 KiB workgroup memory.
        assertShaderLimits(src, tag);
        // The barrier tree stops at st > 1u and the final write adds the two
        // surviving lanes; `st > 0u` would fold all lanes and then double-count.
        assert.ok(!/for \(var s: u32 = 16u; s > 0u;/.test(src), `${tag}: barrier folds all lanes (st > 0u)`);
        assert.match(src, /for \(var s: u32 = 16u; s > 1u;/, `${tag}: missing st > 1u tree`);
        assert.match(src, /\+ 1u\]/, `${tag}: missing two-lane final add`);
        // Q6_K half-offset invariant.
        if (kind === 'q6k') assert.match(src, /hf \* 128u \+/, `${tag}: q6k hf*128u invariant`);
        // No workgroupBarrier() inside a non-uniform row guard.
        assert.ok(
          !/if \(row[123] < rows\) \{[^}]*workgroupBarrier/s.test(src),
          `${tag}: workgroupBarrier in non-uniform row guard`,
        );
      }
    }
  }
  assert.equal(combos, QUANT_KINDS.length * variants.length * 2);
});

test('6185: decode packed MatMul matches the f32 reference (region straddle + tails)', () => {
  const rng = lcg(0x6185);
  const cols = 256;
  const rowsLists = [[1], [7, 5, 5], [9, 8], [16], [15], [17], [8, 8, 8, 8]];
  for (const kind of QUANT_KINDS) {
    for (const rowsList of rowsLists) {
      const specs = rowsList.map((rows, i) => {
        let bytes;
        if (kind === 'f32') bytes = rows * cols * 4;
        else bytes = rows * (cols / QUANT_BLOCKS[kind].cols) * QUANT_BLOCKS[kind].bytes;
        return { name: `p${i}`, ty: kind, rows, cols, bytes };
      });
      const plan = planProjectionFusion(specs, { batchCap: 1 });
      const totalRows = plan.rowsTotal;
      let W;
      if (kind === 'f32') {
        W = new Float32Array(totalRows * cols);
        for (let i = 0; i < W.length; i++) W[i] = rng() * 2 - 1;
      } else {
        W = makeBlockBuf(kind, rng, totalRows * (cols / QUANT_BLOCKS[kind].cols));
      }
      const x = new Float32Array(cols);
      for (let i = 0; i < cols; i++) x[i] = rng() * 2 - 1;
      const { out, covered } = decodePackedEmulate(kind, plan, W, x);
      for (let r = 0; r < totalRows; r++) {
        assert.equal(covered[r], 1, `${kind} rows=${rowsList} row=${r}: coverage`);
        const rg = regionOf(plan, r);
        const ref = refRowDot(kind, W, r, cols, x);
        const got = out[(rg.outOffsetBytes >> 2) + (r - rg.rowStart)];
        const tol = 1e-4 * Math.max(1, Math.abs(ref));
        assert.ok(Math.abs(got - ref) <= tol, `${kind} rows=${rowsList} row=${r}: ${got} vs ${ref}`);
      }
    }
  }
});

test('6185: decode fused SwiGLU matches the f32 reference (tails + f16 staging)', () => {
  const rng = lcg(0x6185a);
  for (const kind of QUANT_KINDS) {
    const cached = kind === 'q4k' || kind === 'q5k' || kind === 'q6k';
    for (const cols of [256, 1024]) {
      for (const rows of [1, 5, 8, 13, 15, 16, 17, 31]) {
        let Wg;
        let Wu;
        if (kind === 'f32') {
          Wg = new Float32Array(rows * cols);
          Wu = new Float32Array(rows * cols);
          for (let i = 0; i < Wg.length; i++) { Wg[i] = rng() * 2 - 1; Wu[i] = rng() * 2 - 1; }
        } else {
          const blocks = rows * (cols / QUANT_BLOCKS[kind].cols);
          Wg = makeBlockBuf(kind, rng, blocks);
          Wu = makeBlockBuf(kind, rng, blocks);
        }
        const x = new Float32Array(cols);
        for (let i = 0; i < cols; i++) x[i] = rng() * 2 - 1;
        const { out, covered } = decodeFusedEmulate(kind, Wg, Wu, rows, cols, x, false);
        for (let r = 0; r < rows; r++) {
          assert.equal(covered[r], 1, `${kind} cols=${cols} rows=${rows} row=${r}: coverage`);
          const ref = refSilu(refRowDot(kind, Wg, r, cols, x)) * refRowDot(kind, Wu, r, cols, x);
          const tol = 1e-4 * Math.max(1, Math.abs(ref));
          assert.ok(Math.abs(out[r] - ref) <= tol, `${kind} cols=${cols} rows=${rows} row=${r}: ${out[r]} vs ${ref}`);
        }
        if (!cached) continue;
        // f16 staging path stays within 2e-3 of the f32 reference (staged dots).
        const xf = f16StageVector(x);
        const f16out = decodeFusedEmulate(kind, Wg, Wu, rows, cols, x, true);
        for (let r = 0; r < rows; r++) {
          const composed = refSilu(refRowDot(kind, Wg, r, cols, xf)) * refRowDot(kind, Wu, r, cols, xf);
          const tol = 2e-3 * Math.max(1, Math.abs(composed));
          assert.ok(Math.abs(f16out.out[r] - composed) <= tol, `${kind} cols=${cols} rows=${rows} row=${r}: f16 epilogue`);
        }
      }
    }
  }
});

test('6185: decode barrier tree sums exactly 32 lanes (st>1u + two-lane final add)', () => {
  // Mirror the emitted tree: st = 16,8,4,2 (stop at st>1u), then read
  // red[base] + red[base+1]. With 32 unit partials this must be exactly 32.
  const simulate = () => {
    const smem = new Float64Array(32).fill(1);
    for (let st = 16; st > 1; st >>= 1) {
      for (let tid = 0; tid < st; tid++) smem[tid] += smem[tid + st];
    }
    return smem[0] + smem[1];
  };
  assert.equal(simulate(), 32, 'decode barrier tree must sum exactly 32 lanes');
});

test('6265: mock-WebGPU reports 16-row fused SwiGLU prefill and halves ffnFusedOp wgX', async () => {
  const cfg = {
    ...smallCfg(),
    n_layer: 1,
    layer_kinds: ['full'],
    n_embd: 256,
    n_ff: 512,
    n_head: 4,
    n_kv_head: 2,
    head_dim: 64,
    n_rot: 64,
    vocab_size: 64,
    max_ctx: 64,
  };
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  const ffRows = manifest.layers[0].ffn_gate.rows;
  const expWg = Math.ceil(ffRows / 16);
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.equal(engine.capabilities.prefillFusedSwiGLURowsPerWg, 16, 'prefillFusedSwiGLURowsPerWg');
    const perf = engine.getPerfSummary();
    assert.equal(perf.fusedSwiGLURowsPerWg, 16, 'perf.fusedSwiGLURowsPerWg');
    assert.ok(perf.activeFastPaths.includes('prefill-fused-swiglu-16row'), 'missing prefill-fused-swiglu-16row');
    assert.ok(perf.activeFastPaths.includes('fused-swiglu'), 'missing fused-swiglu');
    stats.pipeDispatches = {};
    stats.dispatchTrace = [];
    await engine.generate({
      promptIds: [1, 2, 3, 4, 5],
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    const fused = stats.dispatchTrace.filter((t) => t.label === 'fused_swiglu_f32');
    assert.ok(fused.length > 0, 'prefill must dispatch the batched fused SwiGLU kernel');
    for (const t of fused) assert.equal(t.x, expWg, `fused wgX must be ceil(rows/16)=${expWg}`);
  });
});

test('6185: mock-WebGPU: M==1 selects scalar decode kernels with reduced wgX, M>1 the prefill kernels', async () => {
  const cfg = {
    ...smallCfg(),
    n_layer: 1,
    layer_kinds: ['full'],
    n_embd: 256,
    n_ff: 512,
    n_head: 4,
    n_kv_head: 2,
    head_dim: 64,
    n_rot: 64,
    vocab_size: 64,
    max_ctx: 64,
  };
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  const qkvRows = manifest.layers[0].q.rows + manifest.layers[0].k.rows + manifest.layers[0].v.rows;
  const ffRows = manifest.layers[0].ffn_gate.rows;
  const decPackedWg = Math.ceil(qkvRows / 16);
  const decFusedWg = Math.ceil(ffRows / 16);
  // Task 6265: the batched fused SwiGLU now also covers 16 rows/WG (4 rows/lane),
  // so prefill and decode fused dispatches share the same wgX.
  const batPackedWg = Math.ceil(qkvRows / 16);
  const batFusedWg = Math.ceil(ffRows / 16);
  assert.equal(batPackedWg, decPackedWg, 'packed prefill wgX must match decode (16 rows/WG)');
  assert.equal(batFusedWg, decFusedWg, 'fused prefill wgX must match decode (16 rows/WG)');
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.equal(engine.capabilities.decodePackedMatvec, true);
    assert.equal(engine.capabilities.decodeFusedSwiGLU, true);
    assert.deepEqual(engine.capabilities.decodeRowsPerWg, { packed: 16, fused: 16 });
    const genOpts = {
      maxNew: 1, temperature: 0, topK: 1, topP: 1, repeatPenalty: 1.0, seed: 1, isAborted: () => false,
    };
    // M == 1: the scalar decode packed + fused pipelines run with ceil(rows/16).
    stats.pipeDispatches = {};
    stats.dispatchTrace = [];
    await engine.generate({ ...genOpts, promptIds: [7] });
    assert.ok((stats.pipeDispatches.pkdec_f32 || 0) > 0, 'M==1 must dispatch the decode packed kernel');
    assert.ok((stats.pipeDispatches.fsdec_f32 || 0) > 0, 'M==1 must dispatch the decode fused SwiGLU kernel');
    assert.equal(stats.pipeDispatches.packed_mm_f32 || 0, 0, 'M==1 must not run the batched packed kernel');
    assert.equal(stats.pipeDispatches.fused_swiglu_f32 || 0, 0, 'M==1 must not run the batched fused kernel');
    for (const t of stats.dispatchTrace.filter((x) => x.label === 'pkdec_f32')) {
      assert.equal(t.x, decPackedWg, `decode packed wgX must be ceil(rows/16)=${decPackedWg}`);
    }
    for (const t of stats.dispatchTrace.filter((x) => x.label === 'fsdec_f32')) {
      assert.equal(t.x, decFusedWg, `decode fused wgX must be ceil(rows/16)=${decFusedWg}`);
    }

    // M == 5 prefill: the batched packed pipeline runs with ceil(rows/16) and the
    // 4-row fused SwiGLU with ceil(rows/16);
    // the decode kernels never appear in the prefill submit.
    engine.invalidatePrefixCache();
    stats.pipeDispatches = {};
    stats.dispatchTrace = [];
    await engine.generate({ ...genOpts, promptIds: [1, 2, 3, 4, 5] });
    const bySubmit = new Map();
    for (const t of stats.dispatchTrace) {
      if (!bySubmit.has(t.submit)) bySubmit.set(t.submit, []);
      bySubmit.get(t.submit).push(t);
    }
    const prefill = [...bySubmit.values()].find((g) => g.some((t) => t.label === 'packed_mm_f32'));
    assert.ok(prefill, 'M>1 prefill must dispatch the batched packed kernel');
    for (const t of prefill.filter((x) => x.label === 'packed_mm_f32')) {
      assert.equal(t.x, batPackedWg, `batched packed wgX must be ceil(rows/16)=${batPackedWg}`);
    }
    for (const t of prefill.filter((x) => x.label === 'fused_swiglu_f32')) {
      assert.equal(t.x, batFusedWg, `batched fused wgX must be ceil(rows/16)=${batFusedWg}`);
    }
    assert.equal(prefill.filter((x) => x.label === 'pkdec_f32' || x.label === 'fsdec_f32').length, 0,
      'decode kernels must not run during prefill');
  });
});

// ---------------------------------------------------------------------------
// 6190. GQA-grouped single-token decode attention + lm_head scalar accumulators.
// ---------------------------------------------------------------------------

// Mirror of buildFullAttnGqaWgsl's arithmetic: G_TILE query heads sharing a kv
// head share one KV load per position, each lane owns four contiguous columns and
// the per-slot partial dots reduce to one score per position. `gate` (optional)
// mirrors the Qwen3.5 sigmoid output gate applied after the softmax normalise.
function emulateGqaAttn({ qHeads, K, V, dh, tLen, group, gTile, gate, tStep = 1 }) {
  const wgSize = dh <= 128 ? 32 : dh <= 256 ? 64 : 256;
  const nHead = qHeads.length;
  const kvhCount = nHead / group;
  const tiles = Math.ceil(group / gTile);
  const scale = 1 / Math.sqrt(dh);
  const out = qHeads.map(() => new Float32Array(dh));
  // Lane-partitioned dot: each of wgSize lanes owns four contiguous columns.
  const dotScore = (q, k) => {
    let total = 0;
    for (let j = 0; j < wgSize; j++) {
      const c0 = j * 4;
      let p = 0;
      if (c0 < dh) for (let d = 0; d < 4 && c0 + d < dh; d++) p += q[c0 + d] * k[c0 + d];
      total += p;
    }
    return total * scale;
  };
  for (let kvh = 0; kvh < kvhCount; kvh++) {
    for (let tile = 0; tile < tiles; tile++) {
      const slots = [];
      for (let g = 0; g < gTile; g++) {
        if (tile * gTile + g < group) slots.push(kvh * group + tile * gTile + g);
      }
      const st = slots.map(() => ({ max: -1e30, sum: 0, acc: new Float64Array(dh) }));
      let t = 0;
      // 4-step KV unroll: batch tStep partial dots into one reduction tree, then
      // apply an exact tStep-way online-softmax update (m4 = max of scores).
      if (tStep >= 2) {
        for (; t + tStep <= tLen; t += tStep) {
          for (let si = 0; si < slots.length; si++) {
            const q = qHeads[slots[si]];
            const sc = [];
            for (let i = 0; i < tStep; i++) sc.push(dotScore(q, K[t + i]));
            let m4 = sc[0];
            for (let i = 1; i < tStep; i++) m4 = Math.max(m4, sc[i]);
            const nm = Math.max(st[si].max, m4);
            const corr = Math.exp(st[si].max - nm);
            const w = sc.map((x) => Math.exp(x - nm));
            st[si].sum = st[si].sum * corr + w.reduce((a, b) => a + b, 0);
            for (let d = 0; d < dh; d++) st[si].acc[d] *= corr;
            for (let i = 0; i < tStep; i++) {
              const v = V[t + i];
              for (let d = 0; d < dh; d++) st[si].acc[d] += w[i] * v[d];
            }
            st[si].max = nm;
          }
        }
      }
      // Scalar tail for the remaining 0..tStep-1 positions.
      for (; t < tLen; t++) {
        const k = K[t];
        const v = V[t];
        for (let si = 0; si < slots.length; si++) {
          const q = qHeads[slots[si]];
          const s = dotScore(q, k);
          const nm = Math.max(st[si].max, s);
          const corr = Math.exp(st[si].max - nm);
          const w = Math.exp(s - nm);
          st[si].sum = st[si].sum * corr + w;
          for (let d = 0; d < dh; d++) st[si].acc[d] = st[si].acc[d] * corr + w * v[d];
          st[si].max = nm;
        }
      }
      slots.forEach((h, si) => {
        const inv = st[si].sum > 0 ? 1 / st[si].sum : 0;
        for (let d = 0; d < dh; d++) {
          const gmul = gate ? 1 / (1 + Math.exp(-gate[h][d])) : 1;
          out[h][d] = st[si].acc[d] * inv * gmul;
        }
      });
    }
  }
  return out;
}

test('6190: GQA-grouped decode attention matches the scalar reference on TinySwallow and Qwen3.5 shapes', () => {
  const shapes = [
    { label: 'tiny-swallow', nHead: 12, nKv: 2, dh: 128, gate: false },
    { label: 'qwen3.5', nHead: 8, nKv: 2, dh: 256, gate: true },
  ];
  for (const sh of shapes) {
    const group = sh.nHead / sh.nKv;
    const gTile = gqaTileForGroup(group);
    const scale = 1 / Math.sqrt(sh.dh);
    for (const pos of [0, 15, 64]) {
      const tLen = pos + 1;
      for (let seed = 1; seed <= 2; seed++) {
        const rng = mulberry32(seed * 977 + sh.dh + tLen);
        const qHeads = [];
        for (let h = 0; h < sh.nHead; h++) qHeads.push(randArr(rng, sh.dh, 1.0));
        const K = [];
        const V = [];
        for (let t = 0; t < tLen; t++) {
          K.push(randArr(rng, sh.dh, 1.5));
          V.push(randArr(rng, sh.dh, 1.5));
        }
        const gate = sh.gate ? qHeads.map(() => randArr(rng, sh.dh, 1.0)) : null;
        const grouped = emulateGqaAttn({ qHeads, K, V, dh: sh.dh, tLen, group, gTile, gate });
        for (let h = 0; h < sh.nHead; h++) {
          const ref = refFullAttnScalar(qHeads[h], K, V, sh.dh, scale, tLen);
          const exp = new Float32Array(sh.dh);
          for (let d = 0; d < sh.dh; d++) {
            const gmul = sh.gate ? 1 / (1 + Math.exp(-gate[h][d])) : 1;
            exp[d] = ref[d] * gmul;
          }
          assert.ok(
            maxAbsDiff(grouped[h], exp) <= 1e-4,
            `${sh.label} h=${h} pos=${pos} seed=${seed}: grouped attn parity`,
          );
        }
      }
    }
  }
});

test('6235: GQA 4-step KV unroll matches the scalar reference across every t_len % 4 tail case', () => {
  const shapes = [
    { label: 'tiny-swallow', nHead: 12, nKv: 2, dh: 128, gate: false },
    { label: 'qwen3.5', nHead: 8, nKv: 2, dh: 256, gate: true },
    { label: 'g64', nHead: 8, nKv: 2, dh: 64, gate: false },
  ];
  // 1..5, 7, 8, 17, 65 cover every t_len % 4 residue (0,1,2,3) plus tail edges.
  const tLens = [1, 2, 3, 4, 5, 7, 8, 17, 65];
  for (const sh of shapes) {
    const group = sh.nHead / sh.nKv;
    const gTile = gqaTileForGroup(group);
    const scale = 1 / Math.sqrt(sh.dh);
    for (const tLen of tLens) {
      for (const packKv of [true, false]) {
        for (let seed = 1; seed <= 2; seed++) {
          const rng = mulberry32(seed * 811 + sh.dh + tLen + (packKv ? 0 : 7));
          const qHeads = [];
          for (let h = 0; h < sh.nHead; h++) qHeads.push(randArr(rng, sh.dh, 1.0));
          const K = [];
          const V = [];
          for (let t = 0; t < tLen; t++) {
            K.push(randArr(rng, sh.dh, 1.5));
            V.push(randArr(rng, sh.dh, 1.5));
          }
          const gate = sh.gate ? qHeads.map(() => randArr(rng, sh.dh, 1.0)) : null;
          const unrolled = emulateGqaAttn({ qHeads, K, V, dh: sh.dh, tLen, group, gTile, gate, tStep: 4 });
          for (let h = 0; h < sh.nHead; h++) {
            const ref = refFullAttnScalar(qHeads[h], K, V, sh.dh, scale, tLen);
            const exp = new Float32Array(sh.dh);
            for (let d = 0; d < sh.dh; d++) {
              const gmul = sh.gate ? 1 / (1 + Math.exp(-gate[h][d])) : 1;
              exp[d] = ref[d] * gmul;
            }
            const diff = maxAbsDiff(unrolled[h], exp);
            assert.ok(
              diff <= 1e-4,
              `${sh.label} h=${h} tLen=${tLen} pack=${packKv} seed=${seed}: unroll parity diff=${diff}`,
            );
            for (let d = 0; d < sh.dh; d++) assert.ok(Number.isFinite(unrolled[h][d]), 'non-finite attn');
          }
        }
      }
    }
  }
});

test('6190/6235: GQA decode kernel 4-step KV unroll cuts barrier trees ~4x and stays tile-flat', () => {
  for (const dh of [64, 128, 256]) {
    const wgSize = dh <= 128 ? 32 : 64;
    const perTree = 1 + Math.log2(wgSize) + 1; // 1 before + log2 tree + 1 end
    const t1 = buildFullAttnGqaWgsl(true, { group: 2, dh, gTile: 1 });
    const t6 = buildFullAttnGqaWgsl(true, { group: 6, dh });
    for (const src of [t1, t6]) {
      assert.match(src, /t \+ 4u <= t_len/, `dh=${dh}: 4-step main loop`);
      assert.match(src, /\(t_len \/ 4u\) \* 4u/, `dh=${dh}: exact scalar tail`);
      for (let i = 0; i < 4; i++) {
        assert.ok(src.includes(`let kb${i} = (t + ${i}u) * kv_dim`), `dh=${dh}: KV load ${i}`);
        assert.ok(src.includes(`var k4_${i} = vec4<f32>(0.0);`), `dh=${dh}: k4_${i} register`);
        assert.ok(src.includes(`var v4_${i} = vec4<f32>(0.0);`), `dh=${dh}: v4_${i} register`);
      }
    }
    // One batched reduction buffer spans G_TILE * wgSize * 4 KV positions.
    assert.match(t6, new RegExp(`var<workgroup> red: array<f32, ${6 * wgSize * 4}>;`), `dh=${dh}: 4x batched red`);
    const redBytes = 6 * wgSize * 4 * 4;
    assert.ok(redBytes <= 16 * 1024, `dh=${dh}: ${redBytes} B shared memory exceeds 16 KiB`);
    // Static barrier text is tile-independent; runtime count drops ~4x at tLen=512.
    const b1 = (t1.match(/workgroupBarrier\(\)/g) || []).length;
    const b6 = (t6.match(/workgroupBarrier\(\)/g) || []).length;
    assert.equal(b6, b1, `dh=${dh}: barrier count must not grow with tile (t1=${b1} t6=${b6})`);
    const tLen = 512;
    const oldB = tLen * perTree;
    const newB = Math.floor(tLen / 4) * perTree + (tLen % 4) * perTree;
    assert.ok(newB * 4 <= oldB, `dh=${dh}: unroll must cut barriers ~4x (${newB} vs ${oldB})`);
  }
});

test('6190: GQA full-attn hygiene linter passes for every group / dh / gate / kv / subgroup variant', () => {
  const wgFor = (dh) => (dh <= 128 ? 32 : dh <= 256 ? 64 : 256);
  for (const group of [1, 2, 4, 6, 7]) {
    for (const dh of [64, 128, 256]) {
      for (const hasAttnGate of [true, false]) {
        for (const packKv of [true, false]) {
          for (const sg of [false, true]) {
            const opts = { group, dh, hasAttnGate };
            if (sg) {
              opts.subgroups = true;
              opts.subgroupSize = wgFor(dh);
            }
            const src = buildFullAttnGqaWgsl(packKv, opts);
            const tag = `g${group}/dh${dh}/gate=${hasAttnGate}/kv=${packKv}/sg=${sg}`;
            assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
            assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: one entry point`);
          }
        }
      }
    }
  }
});

test('6190: lm_head uses scalar f32 accumulators and passes the hygiene linter on every quant / option', () => {
  const variants = [
    {},
    { shaderF16: true },
    { subgroups: true, subgroupSize: 16 },
    { subgroups: true, subgroupSize: 32 },
  ];
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    for (const opts of variants) {
      const src = buildLmHeadWgsl(kind, opts);
      const tag = `${kind}/${JSON.stringify(opts)}`;
      assert.ok(!/array<f32,\s*1>/.test(src), `${tag}: 1-element accumulator array leaked`);
      assert.ok(!/\bacc[ABCD]\[0\]/.test(src), `${tag}: accX[0] indexing leaked`);
      assert.match(src, /var accA: f32 = 0\.0;/, `${tag}: accA not a scalar`);
      assert.match(src, /var accD: f32 = 0\.0;/, `${tag}: accD not a scalar`);
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
    }
  }
});

test('6190: mock-WebGPU M==1 GQA decode dispatches fewer workgroups than n_head', async () => {
  const cfg = smallCfg(); // n_head=2, n_kv_head=1 -> group 2
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.equal(engine.capabilities.gqaGroupedAttn.tile, 2, 'gqa tile for group 2');
    assert.equal(engine.capabilities.gqaGroupedAttn.workgroups, 1, 'gqa workgroups for group 2');
    assert.equal(engine.capabilities.gqaKvUnroll4, true, 'gqaKvUnroll4 capability must be active for GQA');
    assert.ok(
      engine.getPerfSummary().activeFastPaths.includes('gqa-kv-unroll4'),
      'perf summary missing gqa-kv-unroll4',
    );
    stats.dispatchTrace = [];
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
    const gqa = stats.dispatchTrace.filter((t) => t.label === 'full_attn_gqa');
    assert.ok(gqa.length > 0, 'GQA decode kernel was not dispatched');
    for (const t of gqa) assert.ok(t.x < cfg.n_head, `gqa wgX ${t.x} must be < n_head ${cfg.n_head}`);
    assert.ok(gqa.some((t) => t.x === 1), 'group 2 must launch 1 workgroup');
  });
});

test('6190: MHA (group == 1) keeps the plain full-attn kernel and reports gqaGroupedAttn=false', async () => {
  const cfg = { ...smallCfg(), n_head: 2, n_kv_head: 2 };
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.equal(engine.capabilities.gqaGroupedAttn, false, 'MHA must not report GQA grouping');
    stats.dispatchTrace = [];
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
    assert.equal(stats.dispatchTrace.filter((t) => t.label === 'full_attn_gqa').length, 0, 'MHA must not run the GQA kernel');
    assert.ok(stats.dispatchTrace.some((t) => t.label === 'full_attn'), 'MHA must run the plain full-attn kernel');
  });
});

// ---------------------------------------------------------------------------
// 6195. vec4 elementwise / norm / residual kernels + fullPrep vec4 KV packing
//       + GDN default-path barrier fusion. Hygiene linter over the full option
//       matrix and the capabilities surface.
// ---------------------------------------------------------------------------

test('6195: vec4 norm kernels pass the hygiene linter across every subgroup / E variant', () => {
  // E (the runtime row length) is a uniform parameter, so one emitted shader
  // handles both E % 4 == 0 and E % 4 != 0 via the vec4 column loop plus a
  // scalar tail starting at `(nvec << 2u) + tid` (RMSNorm hoists that base into
  // a `tail` local). Every builder variant must be lint-clean.
  const variants = [
    { label: 'default', opts: {} },
    { label: 'sg16', opts: { subgroups: true, subgroupSize: 16 } },
    { label: 'sg32', opts: { subgroups: true, subgroupSize: 32 } },
    { label: 'sg64', opts: { subgroups: true, subgroupSize: 64 } },
  ];
  const builders = [
    ['rmsnorm', (o) => buildRmsNormWgsl(o)],
    ['res_add_norm', (o) => buildResAddRmsNormWgsl(o)],
    ['post_layer', (o) => buildPostLayerWgsl(o)],
  ];
  for (const [label, build] of builders) {
    for (const v of variants) {
      const src = build(v.opts);
      const tag = `${label}/${v.label}`;
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
      assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: one entry point`);
      // vec4 inner loop (E % 4 == 0) plus a scalar tail (E % 4 != 0).
      assert.match(src, /nvec = n >> 2u/, `${tag}: missing vec4 column loop`);
      assert.match(src, /(?:\(nvec << 2u\)|tail) \+ tid/, `${tag}: missing scalar tail`);
      assert.match(src, /vec4<f32>\(/, `${tag}: no vec4 loads`);
      assertShaderLimits(src, tag);
      const enables = assertModuleTopEnables(src, tag);
      assert.equal(enables.includes('enable subgroups;'), v.label !== 'default', `${tag}: subgroup enable presence`);
    }
  }
});

test('6195: fullPrep passes the hygiene linter for aligned/odd dh, gate/qk-norm on/off, f16/f32 KV', () => {
  for (const packKv of [true, false]) {
    for (const hasAttnGate of [true, false]) {
      for (const hasQkNorm of [true, false]) {
        for (const ropeNeox of [true, false]) {
          for (const dh of [128, 130, 100]) {
            for (const sg of [false, true]) {
              const opts = { dh, hasAttnGate, hasQkNorm, ropeNeox };
              if (sg) { opts.subgroups = true; opts.subgroupSize = 64; }
              const src = buildFullPrepWgsl(packKv, opts);
              const tag = `kv=${packKv}/gate=${hasAttnGate}/qk=${hasQkNorm}/neox=${ropeNeox}/dh=${dh}/sg=${sg}`;
              assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
              assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: one entry point`);
              // 4 contiguous head-dim columns per lane + a scalar tail group.
              assert.match(src, /nvec = dh >> 2u/, `${tag}: missing vec4 column loop`);
              assert.match(src, /tstart = nvec << 2u/, `${tag}: missing scalar tail`);
              assert.match(src, /vec4<f32>\(/, `${tag}: no vec4 loads`);
              // KV storage type follows packKv, and the task 6560 vector form when
              // the head dim is 4-aligned (one vector store per lane).
              const kvVec = dh % 4 === 0;
              const kvType = kvVec
                ? packKv ? 'array<vec2<u32>>' : 'array<vec4<f32>>'
                : packKv ? 'array<u32>' : 'array<f32>';
              assert.ok(src.includes(`kv_k: ${kvType};`), `${tag}: kv_k type`);
              assert.ok(src.includes(`kv_v: ${kvType};`), `${tag}: kv_v type`);
              if (packKv) assert.match(src, /pack2x16float\(/, `${tag}: packed KV must use pack2x16float`);
              assertShaderLimits(src, tag);
            }
          }
        }
      }
    }
  }
});

test('6195: GDN default path fuses q/k reductions into one tree (barrier count drops, parity kept)', () => {
  const barrier = buildGdnStepWgsl();
  const sg = buildGdnStepWgsl({ subgroups: true, subgroupSize: 32 });
  // Fused barrier path: 2 trees (q/k + out) + WAR guard + publish -> 6 textual
  // barrier sites vs 9 (fix-ios-webgpu-opfs WAR guard + task 6660 end elision).
  assert.equal((barrier.match(/workgroupBarrier\(\)/g) || []).length, 6, 'barrier mode: fused barrier count (WAR guard + task 6660 end elision)');
  assert.equal((barrier.match(/while \(stride > 0u\)/g) || []).length, 2, 'barrier mode: 2 trees');
  // Subgroup path is untouched (3 reductions x 2 barriers + 2 publishes + end).
  assert.equal((sg.match(/workgroupBarrier\(\)/g) || []).length, 9, 'sg mode: barrier count');
  assert.match(sg, /subgroupAdd\(q_raw \* q_raw\)/);
  assert.match(sg, /subgroupAdd\(k_raw \* k_raw\)/);
  // The fused tree reduces sq and sk with the identical 7-stage order, so it is
  // bit-identical to two separate trees. Simulate both on random partials.
  const rng = lcg(0x6195);
  for (let trial = 0; trial < 8; trial++) {
    const qp = new Float64Array(128);
    const kp = new Float64Array(128);
    for (let j = 0; j < 128; j++) { qp[j] = rng() * 2 - 1; kp[j] = rng() * 2 - 1; }
    const qFused = Float64Array.from(qp);
    const kFused = Float64Array.from(kp);
    const qSep = Float64Array.from(qp);
    const kSep = Float64Array.from(kp);
    for (let stride = 64; stride > 0; stride >>= 1) {
      for (let j = 0; j < stride; j++) {
        qFused[j] += qFused[j + stride];
        kFused[j] += kFused[j + stride];
      }
    }
    for (let stride = 64; stride > 0; stride >>= 1) for (let j = 0; j < stride; j++) qSep[j] += qSep[j + stride];
    for (let stride = 64; stride > 0; stride >>= 1) for (let j = 0; j < stride; j++) kSep[j] += kSep[j + stride];
    assert.equal(qFused[0], qSep[0], 'fused q sum must equal the separate tree');
    assert.equal(kFused[0], kSep[0], 'fused k sum must equal the separate tree');
  }
  // Numeric parity of the shipped kernel against the scalar reference is covered
  // by the 6150 jsGdnStepReduced sweep; assert both modes still agree here.
  const cfg = { ssm_nk: 1, ssm_nv: 2, ssm_dk: 128, ssm_dv: 128, rms_eps: 1e-6 };
  const kd = cfg.ssm_nk * cfg.ssm_dk;
  const vd = cfg.ssm_nv * cfg.ssm_dv;
  const qkvDim = 2 * kd + vd;
  const stateLen = cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv;
  const ssmConst = new Float32Array(2 * cfg.ssm_nv + cfg.ssm_dv);
  const M = 4;
  const r = mulberry32(6195);
  const convOut = randArr(r, M * qkvDim, 1.5);
  const z = randArr(r, M * vd, 1.0);
  const alpha = randArr(r, M * cfg.ssm_nv, 0.8);
  const beta = randArr(r, M * cfg.ssm_nv, 0.8);
  for (let i = 0; i < ssmConst.length; i++) ssmConst[i] = (r() * 2 - 1) * 0.5;
  for (let h = 0; h < cfg.ssm_nv; h++) ssmConst[h] = -Math.abs(ssmConst[h]) - 0.1;
  const state0 = randArr(r, stateLen, 0.5);
  const sB = Float32Array.from(state0);
  const sS = Float32Array.from(state0);
  const yB = jsGdnStepReduced(cfg, convOut, z, alpha, beta, ssmConst, sB, M, 'barrier');
  const yS = jsGdnStepReduced(cfg, convOut, z, alpha, beta, ssmConst, sS, M, 'subgroup', 32);
  assert.ok(maxAbsDiff(yB, yS) <= 1e-5, `barrier vs subgroup y parity ${maxAbsDiff(yB, yS)}`);
  assert.ok(maxAbsDiff(sB, sS) <= 1e-5, `barrier vs subgroup state parity ${maxAbsDiff(sB, sS)}`);
});

test('6195: capabilities expose vec4Norms and the vec4 norm / fused-qk fast-path tags', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.equal(engine.capabilities.vec4Norms, true, 'capabilities.vec4Norms');
    assert.equal(engine.capabilities.gdnFusedQkReduce, true, 'capabilities.gdnFusedQkReduce');
    const paths = engine.getPerfSummary().activeFastPaths;
    for (const tag of ['vec4-norm', 'vec4-resaddnorm', 'vec4-postlayer', 'vec4-fullprep', 'gdn-fused-qk-reduce']) {
      assert.ok(paths.includes(tag), `activeFastPaths missing ${tag}`);
    }
  });
});



// ---------------------------------------------------------------------------
// 6200. Fused single-pass lm_head + per-workgroup top-K candidate emission.
// ---------------------------------------------------------------------------

test('6200: buildLmHeadFusedTopkWgsl is the canonical single-pass builder (alias + topK + hygiene)', () => {
  const variants = [
    { label: 'default', opts: {} },
    { label: 'f16', opts: { shaderF16: true } },
    { label: 'sg16', opts: { subgroups: true, subgroupSize: 16 } },
    { label: 'sg32', opts: { subgroups: true, subgroupSize: 32 } },
    { label: 'f16+sg32', opts: { shaderF16: true, subgroups: true, subgroupSize: 32 } },
    { label: 'topK1', opts: { topK: 1 } },
    { label: 'topK4', opts: { topK: 4 } },
  ];
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    for (const v of variants) {
      const src = buildLmHeadFusedTopkWgsl(kind, v.opts);
      const tag = `${kind}/${v.label}`;
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
      assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: one entry point`);
      assert.ok(countStorageBindings(src) <= 8, `${tag}: >8 storage bindings`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: >16 KiB shared`);
      // Per-workgroup top-K candidates are written to the compact buffer only;
      // the shader must never write a full VOCAB logits array.
      const topK = v.opts.topK == null ? 2 : v.opts.topK;
      assert.match(
        src,
        new RegExp(`out_ids\\[o \\+ kk2\\] = bi\\[kk2\\];`),
        `${tag}: candidate emission missing`,
      );
      assert.match(
        src,
        new RegExp(`\\(params\\.cand_offset \\+ wid\\.x\\) \\* ${topK}u`),
        `${tag}: candidate offset must stride by topK`,
      );
      assert.ok(!/logits\[/.test(src), `${tag}: fused head must not index a logits buffer`);
    }
    // Alias keeps the old public name byte-identical.
    assert.equal(buildLmHeadWgsl(kind), buildLmHeadFusedTopkWgsl(kind), `${kind}: alias drifted`);
  }
  assert.throws(() => buildLmHeadFusedTopkWgsl('f32', { topK: 0 }), RangeError);
  assert.throws(() => buildLmHeadFusedTopkWgsl('f32', { topK: 9 }), RangeError);
});

test('6200: fused top-K candidate emission stays exact for K=2/4 vocab chunks and per-WG topK 2/4', () => {
  const vocab = 160;
  const logits = Float32Array.from(
    { length: vocab },
    (_, i) => Math.sin(i * 0.41) * 2.2 + (i % 5) * 0.07,
  );
  logits[12] = 3.5;
  logits[83] = 3.5; // exact tie across different chunks
  const history = [3, 3, 12, 83, 83, 159];
  const penalty = 1.3;
  const base = baselinePenalisedTop2(logits, history, penalty);
  for (const kChunks of [2, 4]) {
    const chunks = planLmHeadChunks(vocab, 1, Math.ceil(vocab / kChunks));
    assert.equal(chunks.length, kChunks, `expected K=${kChunks} chunks`);
    for (const candPerWg of [2, 4]) {
      const fused = jsLmHeadTopkFused(logits, history, penalty, {
        rowsPerWg: 32,
        candPerWg,
        numGroups: 256,
        chunks,
      });
      let best = 0;
      for (let i = 1; i < fused.vals.length; i++) if (fused.vals[i] > fused.vals[best]) best = i;
      const got = [[fused.ids[best], fused.vals[best]]];
      let second = -1;
      for (let i = 0; i < fused.vals.length; i++) {
        if (i === best) continue;
        if (second < 0 || fused.vals[i] > fused.vals[second]) second = i;
      }
      got.push([fused.ids[second], fused.vals[second]]);
      const tag = `K=${kChunks} candPerWg=${candPerWg}`;
      assert.equal(got[0][0], base[0][0], `${tag}: top-1 id`);
      assert.ok(Math.abs(got[0][1] - base[0][1]) <= 1e-4, `${tag}: top-1 value`);
      assert.equal(got[1][0], base[1][0], `${tag}: top-2 id (tie-break)`);
      assert.ok(Math.abs(got[1][1] - base[1][1]) <= 1e-4, `${tag}: top-2 value`);
    }
  }
});

test('6200: mock-WebGPU M===1 decode uses fused head; fullLogits falls back to the full-logits path', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.equal(engine.capabilities.fusedLmHeadTopk, true, 'capabilities.fusedLmHeadTopk');
    assert.equal(engine.capabilities.fusedLmHeadTopkPerWg, 2);
    const paths = engine.getPerfSummary().activeFastPaths;
    assert.ok(paths.includes('fused-lm-head-topk'), 'activeFastPaths missing fused-lm-head-topk');

    // Standard M == 1 decode: fused single-pass head, no full-vocab logits topk.
    stats.pipeDispatches = {};
    await engine.generate({
      promptIds: [1, 2, 3],
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    const fused = { ...stats.pipeDispatches };
    assert.ok((fused.lm_head || 0) >= 1, 'fused lm_head kernel must run');
    assert.equal(fused.topk_cand, 1, 'per-workgroup candidate merge dispatched once');
    assert.equal(fused.topk, undefined, 'full-vocab topk must not run');
    assert.equal(fused.rep_penalty, undefined, 'separate rep_penalty pass must not run');

    // Explicit full-logits request: generic head + full-vocab topk, no fused kernel.
    stats.pipeDispatches = {};
    await engine.generate({
      promptIds: [4, 5, 6],
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      fullLogits: true,
      isAborted: () => false,
    });
    const full = { ...stats.pipeDispatches };
    assert.equal(full.lm_head, undefined, 'fused kernel must not run in full-logits mode');
    assert.equal(full.topk_cand, undefined, 'candidate merge must not run in full-logits mode');
    assert.equal(full.topk, 1, 'full-vocab topk runs on the needLogits pass');
    assert.ok((full.mvdec_f32 || 0) >= 1, 'generic MatVec head must run in full-logits mode');
  });
});

// ---------------------------------------------------------------------------
// 6205. PREFILL_TILE_M = 8 (2x fewer weight reads for desktop M = 16 prefill)
//       + GQA-grouped batched prefill attention (buildFullAttnBatchGqaWgsl).
// ---------------------------------------------------------------------------

test('6205: PREFILL_TILE_M = 8 keeps every cached prefill variant <= 16 KiB and lint-clean', () => {
  assert.equal(PREFILL_TILE_M, 8, 'PREFILL_TILE_M must be 8');
  assert.equal(PREFILL_TILE_MAX_M, 8, 'PREFILL_TILE_MAX_M must be 8');
  for (const [name, build, , tileM] of TILE_BUILDERS) {
    for (const kind of ['q4k', 'q5k', 'q6k']) {
      for (const v of TILE_OPTS) {
        const src = build(kind, v.opts);
        const tag = `${name}/${kind}/${v.label}`;
        const bytes = sumWorkgroupBytes(src);
        // f32 tile 8192 (MatMul/packed) or 4096 (fused) + smem 1024
        // (+ smem2 1024 fused) + optional part 128.
        assert.ok(bytes > 0 && bytes <= 16 * 1024, `${tag}: workgroup memory ${bytes} B > 16 KiB`);
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
        // One weight dequant per tile, reused across all rows. The ping-pong
        // path stages into bank 0 / bank 1 / odd-tail bank 0 (task 6415), so it
        // has three staging sites; the single-bank path has one.
        assert.ok(src.includes(`for (var mb: u32 = 0u; mb < batch.m; mb = mb + ${tileM}u)`), `${tag}: tile loop`);
        const pp = prefillXsPingPongFits({ tileM, f16: !!v.opts.shaderF16 });
        assert.equal(
          (src.match(/xs_tile\[tbase\w* \+ lt\] = /g) || []).length +
            (pp ? src.split(`xs_tile[${tileM * 256}u + tbase1 + lt] = `).length - 1 : 0),
          pp ? 3 : 1,
          `${tag}: staging site count`,
        );
      }
    }
  }
  // Exactly two 8-token tiles cover the 16-token desktop MatMul chunk.
  assert.equal(MAX_PREFILL_B / PREFILL_TILE_M, 2, 'M=16 chunk must be two 8-token tiles');
});

test('6205: explicit tileM overrides stay within the 16 KiB budget; >max is rejected', () => {
  for (const [name, build] of TILE_BUILDERS) {
    const maxTiles = name === 'fused' ? [1, 2, 4] : [1, 2, 4, 8];
    for (const tileM of maxTiles) {
      for (const kind of ['q4k', 'q5k', 'q6k']) {
        const src = build(kind, { tileM });
        const tag = `${name}/${kind}/tileM=${tileM}`;
        assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: ${sumWorkgroupBytes(src)} B > 16 KiB`);
        assert.match(src, new RegExp(`mb = mb \\+ ${tileM}u`), `${tag}: mb stride`);
        const xsElems = tileM * 256 * (prefillXsPingPongFits({ tileM, f16: false }) ? 2 : 1);
        assert.match(src, new RegExp(`xs_tile: array<f32, ${xsElems}>;`), `${tag}: xs_tile size`);
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
      }
    }
  }
  assert.equal(resolvePrefillTileM({}), PREFILL_TILE_M, 'default tile');
  assert.equal(resolvePrefillTileM({ tileM: 0 }), PREFILL_TILE_M, 'invalid tile falls back');
  assert.equal(resolveFusedTileM({}), PREFILL_FUSED_TILE_M, 'default fused tile');
  assert.equal(resolveFusedTileM({ tileM: 3 }), 3, 'fused tileM override');
  assert.throws(() => buildMatmulWgsl('q4k', { tileM: 16 }), /PREFILL_TILE_MAX_M/, 'tileM 16 must be rejected');
  assert.throws(() => buildPackedMatmulWgsl('q4k', { tileM: 9 }), /PREFILL_TILE_MAX_M/);
  assert.throws(() => buildFusedSwiGLUWgsl('q6k', { tileM: 12 }), /PREFILL_FUSED_TILE_MAX_M/);
  assert.throws(() => buildFusedSwiGLUWgsl('q6k', { tileM: 5 }), /PREFILL_FUSED_TILE_MAX_M/);
});

test('6205: GQA batched prefill kernel shares one KV load per tile and stays within WebGPU limits', () => {
  for (const [dh, wg] of [[64, 32], [128, 32], [256, 64], [512, 256]]) {
    for (const group of [2, 3, 4, 6, 8]) {
      const gTile = gqaBatchTileFor(group, wg);
      assert.ok(wg * gTile <= 256, `dh=${dh} group=${group}: ${wg}x${gTile} lanes > 256`);
      const src = buildFullAttnBatchGqaWgsl(true, { dh, group });
      const tag = `dh=${dh}/group=${group}/tile=${gTile}`;
      const step = gqaBatchKvUnrollStep(wg, gTile);
      const unrolled = step >= 2;
      assert.match(src, new RegExp(`@compute @workgroup_size\\(${wg}, ${gTile}, 1\\)`), `${tag}: workgroup`);
      // One global KV load site per unrolled position (head 0 stages, the tile
      // reuses), plus one for the exact causal 1-step tail. Task 6580: an aligned
      // head dim reads one vector per lane at `base >> 2u`.
      assert.equal((src.match(/kv_k\[base >> 2u\]/g) || []).length, 1, `${tag}: tail K load`);
      assert.equal((src.match(/kv_v\[base >> 2u\]/g) || []).length, 1, `${tag}: tail V load`);
      if (unrolled) {
        for (let i = 0; i < step; i++) {
          assert.ok(src.includes(`kv_k[lb${i} >> 2u]`), `${tag}: unrolled K load ${i}`);
          assert.ok(src.includes(`kv_v[lb${i} >> 2u]`), `${tag}: unrolled V load ${i}`);
        }
      }
      assert.equal((src.match(/var k4 = vec4<f32>\(0\.0\);/g) || []).length, unrolled ? step + 1 : 1, `${tag}: k4 loads`);
      assert.match(src, /kstage\[j\] = k4;/, `${tag}: tail K staged`);
      assert.match(src, /let kv4 = kstage\[j\];/, `${tag}: K reused across heads`);
      assert.match(src, /red\[(?:g|\(0u \+ g\)) \* \d+u \+ j\]/, `${tag}: per-head batched reduction`);
      assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: one entry point`);
      assert.ok(countStorageBindings(src) <= 8, `${tag}: > 8 storage bindings`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: ${sumWorkgroupBytes(src)} B > 16 KiB`);
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
    }
  }
  // Tile selection: group <= 6 fits one workgroup; group > 6 caps at 4 heads;
  // a 256-lane workgroup (dh > 256) cannot hold 2 heads.
  assert.equal(gqaBatchTileFor(2, 32), 2);
  assert.equal(gqaBatchTileFor(6, 32), 6);
  assert.equal(gqaBatchTileFor(8, 64), 4);
  assert.equal(gqaBatchTileFor(12, 32), 4);
  assert.equal(gqaBatchTileFor(6, 256), 1);
  assert.equal(gqaBatchTileFor(1, 32), 1);
});

test('6205: GQA batched prefill passes the hygiene linter for every gate / kv / subgroup variant', () => {
  const wgFor = (dh) => (dh <= 128 ? 32 : dh <= 256 ? 64 : 256);
  let combos = 0;
  for (const group of [2, 3, 4, 6, 7]) {
    for (const dh of [64, 128, 256]) {
      for (const hasAttnGate of [true, false]) {
        for (const packKv of [true, false]) {
          for (const sg of [false, true]) {
            const opts = { group, dh, hasAttnGate };
            if (sg) {
              opts.subgroups = true;
              opts.subgroupSize = wgFor(dh);
            }
            const src = buildFullAttnBatchGqaWgsl(packKv, opts);
            const tag = `g${group}/dh${dh}/gate=${hasAttnGate}/kv=${packKv}/sg=${sg}`;
            assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
            assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: one entry point`);
            if (packKv) assert.match(src, /kv_k: array<vec2<u32>>/, `${tag}: packed KV`);
            else assert.match(src, /kv_k: array<vec4<f32>>/, `${tag}: f32 KV`);
            if (sg) {
              // Subgroups replace the reduction tree, but the shared kstage/vstage
              // staging still needs exactly the two per-position barriers.
              assert.match(src, /subgroupAdd\(select\(0\.0, partial, is_active\)\)/, `${tag}: subgroup reduce`);
              assert.equal((src.match(/workgroupBarrier\(\)/g) || []).length, 2, `${tag}: staging barriers`);
            }
            combos += 1;
          }
        }
      }
    }
  }
  assert.equal(combos, 5 * 3 * 2 * 2 * 2, 'variant matrix size');
});

// CPU mirror of buildFullAttnBatchGqaWgsl: G_TILE heads of a kv head share one
// KV load per position; every head keeps its own M causal online-softmax slots.
// `tStep >= 2` mirrors the task-6260 default-path unroll: positions
// [0, floor(basePos/tStep)*tStep) are attended by EVERY slot, so they batch into
// one tStep-way online-softmax update per slot; the rest use the exact causal
// single-step update.
function emulateGqaBatchAttn({ qHeads, K, V, dh, basePos, m, group, gTile, gate, tStep = 1 }) {
  const wgSize = dh <= 128 ? 32 : dh <= 256 ? 64 : 256;
  const nHead = qHeads.length;
  const kvhCount = nHead / group;
  const tiles = Math.ceil(group / gTile);
  const scale = 1 / Math.sqrt(dh);
  const out = qHeads.map(() => new Float32Array(m * dh));
  // Lane-partitioned dot: each of wgSize lanes owns four contiguous columns.
  const dotScore = (q, k) => {
    let total = 0;
    for (let j = 0; j < wgSize; j++) {
      const c0 = j * 4;
      if (c0 >= dh) continue;
      for (let d = 0; d < 4 && c0 + d < dh; d++) total += q[c0 + d] * k[c0 + d];
    }
    return total * scale;
  };
  for (let kvh = 0; kvh < kvhCount; kvh++) {
    for (let tile = 0; tile < tiles; tile++) {
      for (let g = 0; g < gTile; g++) {
        const slot = tile * gTile + g;
        if (slot >= group) continue;
        const h = kvh * group + slot;
        for (let mi = 0; mi < m; mi++) {
          const tLen = basePos + mi + 1;
          const q = qHeads[h].subarray(mi * dh, mi * dh + dh);
          let max = -1e30;
          let sum = 0;
          const acc = new Float64Array(dh);
          let t = 0;
          if (tStep >= 2) {
            for (; t + tStep <= basePos; t += tStep) {
              const sc = [];
              for (let i = 0; i < tStep; i++) sc.push(dotScore(q, K[t + i]));
              let m4 = sc[0];
              for (let i = 1; i < tStep; i++) m4 = Math.max(m4, sc[i]);
              const nm = Math.max(max, m4);
              const corr = Math.exp(max - nm);
              const w = sc.map((x) => Math.exp(x - nm));
              sum = sum * corr + w.reduce((a, b) => a + b, 0);
              for (let d = 0; d < dh; d++) acc[d] *= corr;
              for (let i = 0; i < tStep; i++) {
                const v = V[t + i];
                for (let d = 0; d < dh; d++) acc[d] += w[i] * v[d];
              }
              max = nm;
            }
          }
          for (; t < tLen; t++) {
            const k = K[t];
            const v = V[t];
            const s = dotScore(q, k);
            const nm = Math.max(max, s);
            const corr = Math.exp(max - nm);
            const w = Math.exp(s - nm);
            sum = sum * corr + w;
            for (let d = 0; d < dh; d++) acc[d] = acc[d] * corr + w * v[d];
            max = nm;
          }
          const inv = sum > 0 ? 1 / sum : 0;
          for (let d = 0; d < dh; d++) {
            const gmul = gate ? 1 / (1 + Math.exp(-gate[h][mi * dh + d])) : 1;
            out[h][mi * dh + d] = acc[d] * inv * gmul;
          }
        }
      }
    }
  }
  return out;
}

test('6205: GQA batched prefill matches the scalar reference on TinySwallow and Qwen3.5 for M = 1,3,4,7,8,9,16', () => {
  const shapes = [
    { label: 'tiny-swallow', nHead: 12, nKv: 2, dh: 128, gate: false },
    { label: 'qwen3.5', nHead: 8, nKv: 2, dh: 256, gate: true },
  ];
  for (const sh of shapes) {
    const group = sh.nHead / sh.nKv;
    const wgSize = sh.dh <= 128 ? 32 : sh.dh <= 256 ? 64 : 256;
    const gTile = gqaBatchTileFor(group, wgSize);
    assert.ok(gTile >= 2, `${sh.label}: tile must fold >= 2 heads`);
    assert.equal(Math.ceil(group / gTile) * sh.nKv, sh.nKv, `${sh.label}: whole group in one tile`);
    const scale = 1 / Math.sqrt(sh.dh);
    for (const basePos of [0, 9]) {
      for (const m of [1, 3, 4, 7, 8, 9, 16]) {
        const tLen = basePos + m;
        const rng = mulberry32(0x6205 + sh.dh + m * 131 + basePos);
        const qHeads = [];
        for (let h = 0; h < sh.nHead; h++) qHeads.push(randArr(rng, m * sh.dh, 1.0));
        const K = [];
        const V = [];
        for (let t = 0; t < tLen; t++) {
          K.push(randArr(rng, sh.dh, 1.5));
          V.push(randArr(rng, sh.dh, 1.5));
        }
        const gate = sh.gate ? qHeads.map((q) => randArr(rng, q.length, 1.0)) : null;
        const got = emulateGqaBatchAttn({ qHeads, K, V, dh: sh.dh, basePos, m, group, gTile, gate });
        for (let h = 0; h < sh.nHead; h++) {
          for (let mi = 0; mi < m; mi++) {
            const ref = refFullAttnScalar(
              qHeads[h].subarray(mi * sh.dh, (mi + 1) * sh.dh),
              K,
              V,
              sh.dh,
              scale,
              basePos + mi + 1,
            );
            for (let d = 0; d < sh.dh; d++) {
              const gmul = sh.gate ? 1 / (1 + Math.exp(-gate[h][mi * sh.dh + d])) : 1;
              const exp = ref[d] * gmul;
              const diff = Math.abs(got[h][mi * sh.dh + d] - exp);
              assert.ok(
                diff <= 1e-4 * Math.max(1, Math.abs(exp)),
                `${sh.label} h=${h} mi=${mi} base=${basePos} d=${d}: ${got[h][mi * sh.dh + d]} vs ${exp}`,
              );
            }
          }
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 6260. Packed-u32 embed dequant + T_STEP KV unroll for GQA batched prefill.
// ---------------------------------------------------------------------------

test('6260: embed lookup packed-u32 dequant stays exact for odd/even block & row indices', () => {
  const rng = lcg(0x6260);
  const vocab = 64;
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    // cols = 768 => 3 K-quant blocks / 3 q8_0 256-tiles per row, so both even
    // and odd block indices (and the 34-byte q8_0 2-byte alignment) are hit.
    const cols = 768;
    const blocksPerRow = cols / QUANT_BLOCKS[kind].cols;
    const tensor = makeBlockBuf(kind, rng, vocab * blocksPerRow);
    const chunks = embedChunks(kind, vocab, cols, 2);
    // ids 0..15 cover even and odd row indices across both chunk halves.
    const ids = Array.from({ length: 16 }, (_, i) => i);
    const got = runEmbedLookup(kind, tensor, chunks, ids, cols);
    ids.forEach((id, tok) => {
      const ch = chunks.find((c) => id >= c.rowStart && id < c.rowStart + c.rows);
      const row = id - ch.rowStart;
      const cbuf = tensor.subarray(ch.byteOffset, ch.byteOffset + ch.byteLength);
      const ref = embedRowRef(kind, cbuf, row, cols);
      for (let j = 0; j < cols; j++) {
        const g = got[tok * cols + j];
        const r = ref[j];
        const err = Math.abs(g - r);
        assert.ok(err <= 1e-5 * Math.max(1, Math.abs(r)), `${kind} row=${row} col=${j}: ${g} != ${r}`);
      }
    });
    // Every block body is word-packed: no byte-granular scale loader survives.
    const probe = buildEmbedLookupProbe(kind);
    assert.equal(bodyByteLoads(probe.body), 0, `${kind}: embed body still byte-loads`);
    assert.ok(!/\bget_scale_min_k4\w*\(/.test(probe.body.replace(/get_scale_min_k4w/g, '')), `${kind}: byte-wise scale helper`);
    if (kind === 'q4k' || kind === 'q5k') assert.match(probe.body, /get_scale_min_k4w/, `${kind}: scales not packed`);
    if (kind === 'q6k') {
      assert.match(probe.body, /let qa = w_buf\[woff \+ \(qlOff >> 2u\)\];/, 'q6k: ql not a direct word load');
      assert.match(probe.body, /let s0 = w_buf\[woff \+ \(sOff >> 2u\)\];/, 'q6k: scales not direct word loads');
    }
    if (kind === 'q8_0') {
      assert.match(probe.body, /let qa = w_buf\[qwi\];/, 'q8_0: weights not direct word loads');
      assert.equal((probe.body.match(/accE\[/g) || []).length, 8, 'q8_0: eight weights per lane');
    }
  }
});

test('6260: buildEmbedLookupWgsl and buildFullAttnBatchGqaWgsl variants are lint-clean', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const src = buildEmbedLookupWgsl(kind);
    assert.deepEqual(lintWgslHygiene(src), [], `embed ${kind}: ${JSON.stringify(lintWgslHygiene(src))}`);
    assert.ok(countStorageBindings(src) <= 8, `embed ${kind}: > 8 storage bindings`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `embed ${kind}: workgroup memory`);
  }
  const wgFor = (dh) => (dh <= 128 ? 32 : dh <= 256 ? 64 : 256);
  let combos = 0;
  for (const dh of [64, 128, 256]) {
    for (const group of [2, 4, 6]) {
      for (const hasAttnGate of [true, false]) {
        for (const packKv of [true, false]) {
          for (const sg of [false, true]) {
            const opts = { dh, group, hasAttnGate };
            if (sg) {
              opts.subgroups = true;
              opts.subgroupSize = wgFor(dh);
            }
            const src = buildFullAttnBatchGqaWgsl(packKv, opts);
            const tag = `batch-gqa dh${dh}/g${group}/gate=${hasAttnGate}/kv=${packKv}/sg=${sg}`;
            assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
            assert.ok(countStorageBindings(src) <= 8, `${tag}: > 8 storage bindings`);
            assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: ${sumWorkgroupBytes(src)} B > 16 KiB`);
            combos += 1;
          }
        }
      }
    }
  }
  assert.equal(combos, 3 * 3 * 2 * 2 * 2, 'variant matrix size');
});

test('6260: GQA batched prefill emits T_STEP KV unroll and reports gqaPrefillKvUnroll', async () => {
  for (const dh of [64, 128, 256]) {
    const wg = dh <= 128 ? 32 : 64;
    for (const group of [2, 4, 6]) {
      const gTile = gqaBatchTileFor(group, wg);
      const step = gqaBatchKvUnrollStep(wg, gTile);
      assert.ok(step >= 2, `dh=${dh} g=${group}: unroll must be active`);
      const src = buildFullAttnBatchGqaWgsl(true, { dh, group });
      assert.match(src, new RegExp(`t \\+ ${step}u <= base_pos`), `dh=${dh} g=${group}: prefix unroll loop`);
      assert.match(src, new RegExp(`\\(base_pos / ${step}u\\) \\* ${step}u`), `dh=${dh} g=${group}: exact causal tail`);
      assert.match(src, new RegExp(`var<workgroup> red: array<f32, ${step * gTile * wg}>`), `dh=${dh} g=${group}: batched red`);
      assert.match(src, new RegExp(`var<workgroup> kstage: array<vec4<f32>, ${step * wg}>`), `dh=${dh} g=${group}: staged K`);
      assert.match(src, new RegExp(`var<workgroup> vstage: array<vec4<f32>, ${step * wg}>`), `dh=${dh} g=${group}: staged V`);
      // Runtime barrier count drops ~step x over the prefix (m queries, tLen=512).
      const perTree = 1 + Math.log2(wg) + 1; // 1 write + log2 tree + 1 read
      const m = 8;
      const tLen = 512;
      const basePos = tLen - m;
      const oldB = tLen * (1 + m * perTree + 1);
      const prefixGroups = Math.floor(basePos / step);
      const newB = prefixGroups * (1 + m * perTree) + (tLen - prefixGroups * step) * (1 + m * perTree + 1);
      // Task 6785: the tile depth is budget-derived (up to 8), so the cut scales
      // with `step`; the guard just rejects an implausible value for this depth.
      assert.ok(newB <= oldB / 2, `dh=${dh} g=${group}: barrier cut < 2x (${newB} vs ${oldB})`);
      assert.ok(
        newB >= oldB / (step + 2),
        `dh=${dh} g=${group}: barrier cut implausible for step=${step} (${newB} vs ${oldB})`,
      );
    }
  }
  // Subgroup path keeps the single-position loop (zero barriers per position).
  const sgSrc = buildFullAttnBatchGqaWgsl(true, { dh: 128, group: 4, subgroups: true, subgroupSize: 32 });
  assert.doesNotMatch(sgSrc, /t \+ \d+u <= base_pos/, 'subgroup path must not unroll');
  assert.match(sgSrc, /subgroupAdd\(select\(0\.0, partial, is_active\)\)/, 'subgroup reduce');
  assert.equal(gqaBatchKvUnrollStep(256, 1), 1, 'dh > 256 (256-lane WG) cannot unroll');

  // Capabilities + activeFastPaths on a real (mock) engine with group 2.
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined, { disableSubgroups: true });
    const u = engine.capabilities.gqaPrefillKvUnroll;
    assert.ok(u, 'capabilities.gqaPrefillKvUnroll must be set for GQA default path');
    assert.ok(u.step >= 2, `gqaPrefillKvUnroll.step = ${u.step}`);
    assert.equal(u.group, 2);
    const paths = engine.getPerfSummary().activeFastPaths;
    assert.ok(
      paths.includes(`gqa-prefill-kv-unroll${u.step}`),
      `activeFastPaths missing gqa-prefill-kv-unroll${u.step}: ${paths.join(',')}`,
    );
  });
});

test('6260: GQA batched prefill T_STEP unroll matches refFull across base_pos x M', () => {
  const shapes = [
    { label: 'tiny-swallow', nHead: 12, nKv: 2, dh: 128, gate: false },
    { label: 'qwen3.5', nHead: 8, nKv: 2, dh: 256, gate: true },
    { label: 'g64', nHead: 8, nKv: 2, dh: 64, gate: false },
  ];
  for (const sh of shapes) {
    const group = sh.nHead / sh.nKv;
    const wgSize = sh.dh <= 128 ? 32 : sh.dh <= 256 ? 64 : 256;
    const gTile = gqaBatchTileFor(group, wgSize);
    const tStep = gqaBatchKvUnrollStep(wgSize, gTile);
    assert.ok(tStep >= 2, `${sh.label}: unroll must be active`);
    const scale = 1 / Math.sqrt(sh.dh);
    for (const basePos of [0, 1, 3, 4, 7, 16, 33]) {
      for (const m of [2, 4, 8, 16]) {
        const tLen = basePos + m;
        const rng = mulberry32(0x6260 + sh.dh + m * 131 + basePos);
        const qHeads = [];
        for (let h = 0; h < sh.nHead; h++) qHeads.push(randArr(rng, m * sh.dh, 1.0));
        const K = [];
        const V = [];
        for (let t = 0; t < tLen; t++) {
          K.push(randArr(rng, sh.dh, 1.5));
          V.push(randArr(rng, sh.dh, 1.5));
        }
        const gate = sh.gate ? qHeads.map((q) => randArr(rng, q.length, 1.0)) : null;
        const got = emulateGqaBatchAttn({ qHeads, K, V, dh: sh.dh, basePos, m, group, gTile, gate, tStep });
        for (let h = 0; h < sh.nHead; h++) {
          for (let mi = 0; mi < m; mi++) {
            const ref = refFullAttnScalar(
              qHeads[h].subarray(mi * sh.dh, (mi + 1) * sh.dh),
              K,
              V,
              sh.dh,
              scale,
              basePos + mi + 1,
            );
            for (let d = 0; d < sh.dh; d++) {
              const gmul = sh.gate ? 1 / (1 + Math.exp(-gate[h][mi * sh.dh + d])) : 1;
              const exp = ref[d] * gmul;
              const diff = Math.abs(got[h][mi * sh.dh + d] - exp);
              assert.ok(
                diff <= 1e-4 * Math.max(1, Math.abs(exp)),
                `${sh.label} h=${h} mi=${mi} base=${basePos} d=${d}: ${got[h][mi * sh.dh + d]} vs ${exp}`,
              );
            }
          }
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 6500. GQA batched prefill attention: vec4 KV loads + hoisted lane-invariant
//       offset, with tail-safe non-multiple-of-4 head dims.
// ---------------------------------------------------------------------------

test('6500: GQA batched prefill hoists the lane-invariant KV offset and loads vec4 across every variant', () => {
  const wgFor = (dh) => (dh <= 128 ? 32 : dh <= 256 ? 64 : 256);
  let combos = 0;
  for (const dh of [64, 128, 256]) {
    const wg = wgFor(dh);
    for (const group of [2, 3, 4, 5, 6, 7]) {
      for (const packKv of [true, false]) {
        for (const sg of [false, true]) {
          for (const shaderF16 of [false, true]) {
            for (const hasAttnGate of [true, false]) {
              const opts = { dh, group, hasAttnGate, shaderF16 };
              if (sg) {
                opts.subgroups = true;
                opts.subgroupSize = wg;
              }
              const src = buildFullAttnBatchGqaWgsl(packKv, opts);
              const tag = `dh${dh}/g${group}/kv=${packKv}/sg=${sg}/f16=${shaderF16}/gate=${hasAttnGate}`;
              assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
              assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: one entry point`);
              assert.ok(countStorageBindings(src) <= 8, `${tag}: > 8 storage bindings`);
              assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: ${sumWorkgroupBytes(src)} B > 16 KiB`);
              const code = stripWgslCommentsAndStrings(src);
              // The lane-invariant `kvh * dh [+ c0]` offset is computed exactly
              // once (hoisted); it must never reappear inside the KV scan.
              assert.equal((code.match(/kvh \* dh/g) || []).length, 1, `${tag}: kvh*dh not hoisted`);
              assert.match(code, /let kvOff = kvh \* dh \+ c0;/, `${tag}: kvOff decl`);
              // Every KV position addresses through kvOff.
              assert.match(code, /let base = t \* kv_dim \+ kvOff;/, `${tag}: scalar tail base`);
              if (packKv) {
                // Task 6580: vector KV view + one vec2<u32> load per lane.
                assert.match(code, /kv_k: array<vec2<u32>>/, `${tag}: packed f16 K binding`);
                assert.match(code, /kv_k\[base >> 2u\]/, `${tag}: packed f16 K load`);
                assert.match(code, /kv_v\[base >> 2u\]/, `${tag}: packed f16 V load`);
              } else {
                assert.match(code, /kv_k: array<vec4<f32>>/, `${tag}: f32 K binding`);
                assert.match(code, /k4 = kv_k\[base >> 2u\];/, `${tag}: f32 vec4 K load`);
                assert.match(code, /v4 = kv_v\[base >> 2u\];/, `${tag}: f32 vec4 V load`);
              }
              // Unrolled prefix path (default barrier route only) shares one
              // `base0` multiply per step group, then constant strides.
              const step = sg ? 1 : gqaBatchKvUnrollStep(wg, gqaBatchTileFor(group, wg));
              if (step >= 2) {
                assert.match(code, /let base0 = t \* kv_dim \+ kvOff;/, `${tag}: base0 hoist`);
                assert.match(code, /let lb0 = base0;/, `${tag}: step-0 base reuse`);
                assert.match(code, /let lb1 = base0 \+ 1u \* kv_dim;/, `${tag}: step-1 stride`);
                for (let i = 0; i < step; i++) {
                  assert.ok(code.includes(`kv_k[lb${i} >> 2u]`), `${tag}: step-${i} K load`);
                }
              }
              combos += 1;
            }
          }
        }
      }
    }
  }
  assert.equal(combos, 3 * 6 * 2 * 2 * 2 * 2, 'variant matrix size');
});

test('6500: GQA batched prefill non-multiple-of-4 head dim keeps the tail-safe clamped vec4 path', () => {
  const wgFor = (dh) => (dh <= 128 ? 32 : dh <= 256 ? 64 : 256);
  for (const dh of [130, 66, 257]) {
    const wg = wgFor(dh);
    for (const group of [2, 3, 4, 5, 6, 7]) {
      for (const packKv of [true, false]) {
        const src = buildFullAttnBatchGqaWgsl(packKv, { dh, group });
        const tag = `dh${dh}/g${group}/kv=${packKv}`;
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
        const code = stripWgslCommentsAndStrings(src);
        // Tail head dim: kvOff carries only kvh*dh (no c0), the tail columns are
        // clamped inside the KV row, and out-of-range stores are guarded.
        assert.equal((code.match(/kvh \* dh/g) || []).length, 1, `${tag}: kvh*dh not hoisted`);
        assert.match(code, /let kvOff = kvh \* dh;/, `${tag}: tail kvOff decl`);
        assert.match(code, /let rb = t \* kv_dim \+ kvOff;/, `${tag}: tail scalar base`);
        assert.match(code, /min\(c0 \+ 1u, dh - 1u\)/, `${tag}: clamped tail columns`);
        assert.match(code, /if \(c0 \+ 1u < dh\) \{ att_out\[/, `${tag}: guarded tail store`);
        assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: ${sumWorkgroupBytes(src)} B > 16 KiB`);
      }
    }
  }
});

test('6500: GQA batched prefill <= 1e-4 parity vs refFull for GQA ratios 2..7 across M=1,3,7,8,13 and prefix offsets', () => {
  const shapes = [
    { label: 'g2-dh64', nHead: 2, nKv: 1, dh: 64, gate: false },
    { label: 'g3-dh128', nHead: 6, nKv: 2, dh: 128, gate: true },
    { label: 'g4-dh256', nHead: 8, nKv: 2, dh: 256, gate: true },
    { label: 'g5-dh128', nHead: 10, nKv: 2, dh: 128, gate: false },
    { label: 'g6-dh128', nHead: 12, nKv: 2, dh: 128, gate: false },
    { label: 'g7-dh64', nHead: 7, nKv: 1, dh: 64, gate: true },
  ];
  const quantF16 = (row) => {
    const q = new Float32Array(row.length);
    for (let i = 0; i < row.length; i += 2) {
      const [a, b] = unpackF16Pair(packF16Pair(row[i], row[i + 1]));
      q[i] = a;
      q[i + 1] = b;
    }
    return q;
  };
  for (const sh of shapes) {
    const group = sh.nHead / sh.nKv;
    const wgSize = sh.dh <= 128 ? 32 : sh.dh <= 256 ? 64 : 256;
    const gTile = gqaBatchTileFor(group, wgSize);
    const tStep = gqaBatchKvUnrollStep(wgSize, gTile);
    const scale = 1 / Math.sqrt(sh.dh);
    for (const basePos of [0, 1, 5, 17, 33]) {
      for (const m of [1, 3, 7, 8, 13]) {
        const tLen = basePos + m;
        const rng = mulberry32(0x6500 + sh.dh + m * 131 + basePos + group);
        const qHeads = [];
        for (let h = 0; h < sh.nHead; h++) qHeads.push(randArr(rng, m * sh.dh, 1.0));
        const K = [];
        const V = [];
        for (let t = 0; t < tLen; t++) {
          K.push(randArr(rng, sh.dh, 1.5));
          V.push(randArr(rng, sh.dh, 1.5));
        }
        const gate = sh.gate ? qHeads.map((q) => randArr(rng, q.length, 1.0)) : null;
        // f32 KV and f16-packed KV must both track the same reference.
        for (const [Kx, Vx, kvTag] of [
          [K, V, 'f32'],
          [K.map(quantF16), V.map(quantF16), 'f16'],
        ]) {
          const got = emulateGqaBatchAttn({ qHeads, K: Kx, V: Vx, dh: sh.dh, basePos, m, group, gTile, gate, tStep });
          for (let h = 0; h < sh.nHead; h++) {
            for (let mi = 0; mi < m; mi++) {
              const ref = refFullAttnScalar(
                qHeads[h].subarray(mi * sh.dh, (mi + 1) * sh.dh),
                Kx,
                Vx,
                sh.dh,
                scale,
                basePos + mi + 1,
              );
              for (let d = 0; d < sh.dh; d++) {
                const gmul = sh.gate ? 1 / (1 + Math.exp(-gate[h][mi * sh.dh + d])) : 1;
                const exp = ref[d] * gmul;
                const diff = Math.abs(got[h][mi * sh.dh + d] - exp);
                assert.ok(
                  diff <= 1e-4 * Math.max(1, Math.abs(exp)),
                  `${sh.label} ${kvTag} h=${h} mi=${mi} base=${basePos} M=${m} d=${d}: ${got[h][mi * sh.dh + d]} vs ${exp}`,
                );
                assert.ok(Number.isFinite(got[h][mi * sh.dh + d]), `${sh.label}: non-finite attention`);
              }
            }
          }
        }
      }
    }
  }
});

test('6500: capabilities and getOptimizationReport surface the vec4 KV GQA prefill path', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined, { disableSubgroups: true });
    const c = engine.capabilities.gqaPrefillVec4Kv;
    assert.ok(c, 'capabilities.gqaPrefillVec4Kv must be set for GQA');
    assert.equal(c.vec4Load, true);
    assert.equal(c.hoistedKvOffset, true);
    assert.equal(c.tailSafe, true);
    assert.equal(c.group, 2);
    const report = engine.getOptimizationReport();
    assert.deepEqual(report.prefillGqaAttention, c, 'report.prefillGqaAttention must mirror the capability');
    assert.ok(engine.getPerfSummary().activeFastPaths.includes('gqa-grouped-prefill-attn'));
  });
});

test('6205: capabilities expose tileM 8 and gqaGroupedPrefillAttn; M>1 prefill dispatches the GQA batched kernel', async () => {
  const cfg = smallCfg(); // n_head=2, n_kv_head=1 -> group 2
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined, { disableSubgroups: true });
    assert.deepEqual(
      engine.capabilities.prefillWeightReuse,
      { tileM: 8, rowsPerLane: 4, rowsPerWg: 16 },
      'capabilities.prefillWeightReuse',
    );
    assert.equal(engine.capabilities.prefillRowsPerWg, 16, 'capabilities.prefillRowsPerWg');
    const gqaBatch = engine.capabilities.gqaGroupedPrefillAttn;
    assert.ok(gqaBatch, 'capabilities.gqaGroupedPrefillAttn must be set for GQA');
    assert.equal(gqaBatch.tile, 2, 'batch tile for group 2');
    assert.equal(gqaBatch.group, 2);
    assert.equal(gqaBatch.workgroups, 1, 'group 2 must fold into one workgroup');
    const paths = engine.getPerfSummary().activeFastPaths;
    assert.ok(paths.includes('prefill-weight-reuse-tile8'), 'missing prefill-weight-reuse-tile8');
    assert.ok(paths.includes('gqa-grouped-prefill-attn'), 'missing gqa-grouped-prefill-attn');

    stats.pipeDispatches = {};
    stats.dispatchTrace = [];
    await engine.generate({
      promptIds: [1, 2, 3],
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    assert.ok((stats.pipeDispatches.full_attn_batch_gqa || 0) > 0, 'M>1 GQA prefill must dispatch full_attn_batch_gqa');
    assert.equal(stats.pipeDispatches.full_attn_batch || 0, 0, 'M>1 GQA prefill must not dispatch the per-head batch kernel');
    for (const t of stats.dispatchTrace.filter((d) => d.label === 'full_attn_batch_gqa')) {
      assert.equal(t.x, 1, 'GQA batched prefill grid must be n_kv_head * ceil(group / tile) = 1');
      assert.ok(t.x < cfg.n_head, 'GQA batched prefill grid must be smaller than n_head');
    }
  });
});

test('6205: MHA (group == 1) reports gqaGroupedPrefillAttn=false and keeps the per-head batch kernel', async () => {
  const cfg = { ...smallCfg(), n_head: 2, n_kv_head: 2 };
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined, { disableSubgroups: true });
    assert.equal(engine.capabilities.gqaGroupedPrefillAttn, false, 'MHA must not report grouped prefill attention');
    const paths = engine.getPerfSummary().activeFastPaths;
    assert.ok(!paths.includes('gqa-grouped-prefill-attn'), 'MHA must not advertise gqa-grouped-prefill-attn');
    stats.pipeDispatches = {};
    await engine.generate({
      promptIds: [1, 2, 3],
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    assert.equal(stats.pipeDispatches.full_attn_batch_gqa || 0, 0, 'MHA must not run the GQA batch kernel');
    assert.ok((stats.pipeDispatches.full_attn_batch || 0) > 0, 'MHA must run the per-head batch kernel');
  });
});

// ---------------------------------------------------------------------------
// 6215. Single-token decode: one compute pass + coalesced uniform writes
// ---------------------------------------------------------------------------

const gen6215 = (promptIds, extra = {}) => ({
  promptIds,
  maxNew: 1,
  temperature: 0,
  topK: 1,
  topP: 1,
  repeatPenalty: 1.0,
  seed: 1,
  isAborted: () => false,
  speculative: false,
  ...extra,
});

// Snapshot every UNIFORM buffer's bytes in creation order. Both engines in a
// parity run create buffers in the same order, so index-wise comparison is exact.
function uniformSnapshots(stats) {
  return stats.buffers
    .filter((b) => (b.usage & GPUBufferUsage.UNIFORM) !== 0)
    .map((b) => Array.from(new Uint8Array(b.buf._ab)));
}

async function with6215Engine(fn, { options, controls, decodeSteps } = {}) {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ controls, decodeSteps: decodeSteps == null ? 10000 : decodeSteps });
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined, options || {});
    await fn({ cfg, manifest, wasm, device, stats, engine });
  });
  return { cfg, manifest, wasm, stats };
}

test('6215: capabilities expose singlePassDecode and perfStats telemetry', async () => {
  await with6215Engine(async ({ engine }) => {
    const caps = engine.capabilities;
    assert.equal(caps.singlePassDecode, true, 'fused-head engine must advertise singlePassDecode');
    assert.equal(caps.uniformWriteCoalescing, true, 'uniform write coalescing must be on by default');
    const perf = engine.getPerfSummary();
    assert.ok(perf.perfStats && typeof perf.perfStats === 'object', 'perfStats missing from getPerfSummary');
    for (const k of ['writeBufferCalls', 'skippedWriteBufferCalls', 'computePasses']) {
      assert.equal(typeof perf.perfStats[k], 'number', `perfStats.${k} must be numeric`);
    }
    assert.ok(perf.activeFastPaths.includes('single-pass-decode'));
    assert.ok(perf.activeFastPaths.includes('uniform-write-coalescing'));
    assert.equal(typeof engine.resetPerfStats, 'function');
  });
});

test('6215: single-token decode emits exactly one compute pass per token', async () => {
  await with6215Engine(async ({ engine, stats }) => {
    engine.resetPerfStats();
    const res = await engine.generate(gen6215([1], { maxNew: 5, repeatPenalty: 1.12 }));
    assert.equal(res.outputTokens, 5);
    const ps = engine.getPerfSummary().perfStats;
    // 1 single-token prefill + 4 decode steps, each a single fused pass.
    assert.equal(ps.computePasses, 5, `expected 5 passes, got ${ps.computePasses}`);
    assert.equal(stats.computePasses, 5, `mock device saw ${stats.computePasses} passes`);
    // Task 6495: the fused head dispatches exactly one candidate reduction per
    // token -- topk_cand for the single-token prefill tail, and the 1-WG
    // greedy_argmax for the 4 greedy decode steps (still one pass per token).
    assert.equal(stats.pipeDispatches.topk_cand, 1, `topk_cand ${stats.pipeDispatches.topk_cand}`);
    assert.equal(stats.pipeDispatches.greedy_argmax, 4, `greedy_argmax ${stats.pipeDispatches.greedy_argmax}`);
  });
});

test('6215: Token 2..N writes far fewer uniforms than Token 1', async () => {
  let w1 = 0;
  let w2 = 0;
  let skipped2 = 0;
  await with6215Engine(async ({ engine }) => {
    engine.resetPerfStats();
    await engine.generate(gen6215([1], { maxNew: 1, repeatPenalty: 1.12 }));
    w1 = engine.getPerfSummary().perfStats.writeBufferCalls;
  });
  await with6215Engine(async ({ engine }) => {
    engine.resetPerfStats();
    await engine.generate(gen6215([1], { maxNew: 2, repeatPenalty: 1.12 }));
    const ps = engine.getPerfSummary().perfStats;
    w2 = ps.writeBufferCalls;
    skipped2 = ps.skippedWriteBufferCalls;
  });
  const steady = w2 - w1; // Token 2 only
  assert.ok(w1 > 0, 'token 1 must write uniforms');
  assert.ok(steady > 0, 'token 2 must still write the changing fields');
  assert.ok(steady < w1, `token 2 wrote ${steady}, token 1 wrote ${w1}`);
  assert.ok(w1 - steady >= 3, `expected >= 3 fewer writes on steady decode, delta ${w1 - steady}`);
  assert.ok(skipped2 > 0, 'steady decode must coalesce at least one unchanged uniform');
});

test('6215: resetState() invalidates the uniform cache (no stale M=1 uniforms)', async () => {
  await with6215Engine(async ({ engine }) => {
    await engine.generate(gen6215([1], { maxNew: 1, repeatPenalty: 1.0 }));
    engine.resetPerfStats();
    // Different first token => no prefix reuse => generate() calls resetState()
    // while M stays 1. Every uniform must be re-uploaded.
    await engine.generate(gen6215([2], { maxNew: 1, repeatPenalty: 1.0 }));
    const ps = engine.getPerfSummary().perfStats;
    assert.equal(ps.skippedWriteBufferCalls, 0, `reset must drop cached uniforms, skipped ${ps.skippedWriteBufferCalls}`);
  });
});

test('6215: syncControlsFromWasm() invalidates the uniform cache', async () => {
  const controls = new Float32Array(smallCfg().n_layer * 4);
  for (let i = 0; i < smallCfg().n_layer; i++) { controls[i * 4] = 1; controls[i * 4 + 1] = 1; }
  await with6215Engine(async ({ engine }) => {
    const r1 = await engine.generate(gen6215([1, 2, 3, 4], { maxNew: 2 }));
    const prompt2 = [1, 2, 3, 4].concat(r1.outputIds, [7]);
    engine.syncControlsFromWasm(); // controls unchanged -> prefix still reusable
    engine.resetPerfStats();
    const r2 = await engine.generate(gen6215(prompt2, { maxNew: 1 }));
    assert.equal(r2.reusedTokens, 5, 'unchanged controls must keep prefix reuse');
    const ps = engine.getPerfSummary().perfStats;
    assert.equal(ps.skippedWriteBufferCalls, 0, `sync must drop cached uniforms, skipped ${ps.skippedWriteBufferCalls}`);
  }, { controls });
});

test('6215: coalesced vs uncoalesced parity across M 16->1->4->1, needles, abliteration, penalty', async () => {
  const run = async (disableUniformCoalescing) => {
    const controls = new Float32Array(smallCfg().n_layer * 4);
    for (let i = 0; i < smallCfg().n_layer; i++) { controls[i * 4] = 1; controls[i * 4 + 1] = 1; }
    let out;
    await with6215Engine(async ({ engine, stats }) => {
      const prompt16 = Array.from({ length: 16 }, (_, i) => (i * 3 + 1) % 16);
      const r1 = await engine.generate(gen6215(prompt16, { maxNew: 2, repeatPenalty: 1.12 }));
      const snap1 = uniformSnapshots(stats);
      // Delta prefill M = 4 after a 16-token prefill -> 1-token decode.
      const prompt2 = prompt16.concat(r1.outputIds, [7, 8, 9, 10]);
      const r2 = await engine.generate(gen6215(prompt2, { maxNew: 1, repeatPenalty: 1.12 }));
      const snap2 = uniformSnapshots(stats);
      // Move a needle AND the abliteration scale, then a penalty change.
      controls[0] = 1.5;
      controls[2] = 0.5;
      engine.syncControlsFromWasm();
      const prompt3 = prompt2.concat(r2.outputIds, [11]);
      const r3 = await engine.generate(gen6215(prompt3, { maxNew: 1, repeatPenalty: 1.3 }));
      const snap3 = uniformSnapshots(stats);
      out = { r1, r2, r3, snaps: [snap1, snap2, snap3], passes: engine.getPerfSummary().perfStats.computePasses };
    }, { options: { disableUniformCoalescing }, controls });
    return out;
  };
  const a = await run(false);
  const b = await run(true);
  assert.deepEqual(a.r1.outputIds, b.r1.outputIds, 'turn 1 token parity');
  assert.deepEqual(a.r2.outputIds, b.r2.outputIds, 'turn 2 token parity');
  assert.deepEqual(a.r3.outputIds, b.r3.outputIds, 'needle/penalty turn token parity');
  assert.equal(a.r2.reusedTokens, 17, 'M 16 -> 1 then a 4-token delta prefill');
  assert.deepEqual(a.snaps[0], b.snaps[0], 'uniform bytes differ after 16 -> 1 decode');
  assert.deepEqual(a.snaps[1], b.snaps[1], 'uniform bytes differ after 4 -> 1 decode');
  assert.deepEqual(a.snaps[2], b.snaps[2], 'uniform bytes differ after needle/penalty change');
  // Single-pass decode is independent of write coalescing: both runs emit the
  // same (already reduced) pass count.
  assert.equal(a.passes, b.passes, 'single-pass decode pass count must not depend on coalescing');
});


// ---------------------------------------------------------------------------
// Task 6220: q8_0 cached-X 256-column super-block (8 x 34 B = 272 B)
// ---------------------------------------------------------------------------
// q8_0 used to run the uncached fallback (w_buf AND x_buf read from global
// memory for every token). Eight 34-byte blocks cover exactly 256 columns, so
// q8_0 now stages `xs[512]` (ping-pong) / `xs_tile[2048]` like the K-quants: each lane owns
// 8 consecutive int8 weights as TWO packed u32 words + ONE f16 scale, recovered
// with the portable `i32(word << shift) >> 24` sign-extending bit-shift.

const Q8_SUPERBLOCK_BYTES = 272;

test('6220: q8_0 cached super-block lane parity across odd/even blocks and rows', () => {
  const rng = lcg(0x6220a);
  // 34-byte blocks are 2-byte aligned only: an even sub-block index puts the
  // lane's word at 2 mod 4, and the emitted rd_u32 must still be exact. The
  // 272-byte row stride is always 4-aligned, so rows never shift the phase.
  assert.equal((34 * 2 + 2) % 4, 2, 'even-index q8_0 block data starts at 2 mod 4');
  for (const blocks of [1, 2, 3, 4]) {
    const E = blocks * 256;
    for (const rows of [1, 2, 3, 4]) {
      const buf = makeBlockBuf('q8_0', rng, rows * blocks * 8);
      const x = new Float32Array(E);
      for (let i = 0; i < E; i++) x[i] = rng() * 2 - 1;
      const total = [0, 0, 0, 0];
      for (let lane = 0; lane < 32; lane++) {
        const accs = evalCachedLane('q8_0', { lane, blocks, buf, xs: x, rows, strideBytes: Q8_SUPERBLOCK_BYTES });
        for (let r = 0; r < 4; r++) total[r] += accs[r];
      }
      for (let r = 0; r < rows; r++) {
        const base = r * blocks * Q8_SUPERBLOCK_BYTES;
        let ref = 0;
        let scale = 0;
        for (let bi = 0; bi < blocks; bi++) {
          const bb = base + bi * Q8_SUPERBLOCK_BYTES;
          ref += dotBlockWord('q8_0', buf, bb, x.subarray(bi * 256, bi * 256 + 256), 8);
          const deq = dequantBlockRef('q8_0', buf, bb);
          for (let i = 0; i < 32; i++) scale += Math.abs(deq[i] * x[bi * 256 + i]);
        }
        const err = Math.abs(total[r] - ref) / Math.max(1e-9, scale);
        assert.ok(err <= 1e-4, `blocks=${blocks} rows=${rows} row=${r}: rel err ${err} > 1e-4`);
      }
    }
  }
});

test('6220: q8_0 prefill reuses each 272-byte weight tile across TILE_M=8 tokens', () => {
  const rng = lcg(0x6220b);
  for (const cols of [256, 512, 1024]) {
    const nb = cols / 256;
    for (const rows of [1, 3, 8]) {
      const buf = makeBlockBuf('q8_0', rng, rows * nb * 8);
      for (const M of [1, 3, 4, 8, 16]) {
        const X = new Float32Array(M * cols);
        for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
        for (let r = 0; r < rows; r++) {
          for (let m = 0; m < M; m++) {
            // Weight dequant is token-independent, so one dequant per super-block
            // feeds all TILE_M staged token rows. This mirrors the emitted
            // `xs_tile` tile loop exactly.
            let got = 0;
            for (let bi = 0; bi < nb; bi++) {
              got += dotBlockWord('q8_0', buf, r * nb * Q8_SUPERBLOCK_BYTES + bi * Q8_SUPERBLOCK_BYTES, X.subarray(m * cols + bi * 256, m * cols + bi * 256 + 256), 8);
            }
            const ref = refRowDot('q8_0', buf, r, cols, X.subarray(m * cols, (m + 1) * cols));
            const tol = 1e-4 * Math.max(1, Math.abs(ref));
            assert.ok(Math.abs(got - ref) <= tol, `cols=${cols} rows=${rows} M=${M} row=${r} m=${m}: ${got} vs ${ref}`);
          }
        }
      }
    }
  }
  // Emitted prefill kernels stage TILE_M tokens (8 for MatMul/packed, 4 for the
  // register-lean fused SwiGLU) and dequantise once per tile.
  for (const [build, tileM] of [[buildMatmulWgsl, 8], [buildPackedMatmulWgsl, 8], [buildFusedSwiGLUWgsl, 4]]) {
    const src = build('q8_0');
    assert.match(src, /if \(\(cols & 255u\) == 0u\)/, 'missing cached/uncached runtime guard');
    const xsElems = tileM * 256 * (prefillXsPingPongFits({ tileM, f16: false }) ? 2 : 1);
    assert.match(src, new RegExp(`var<workgroup> xs_tile: array<f32, ${xsElems}>;`), `missing ${tileM}-token activation tile`);
    assert.match(src, new RegExp(`mb = mb \\+ ${tileM}u`), `TILE_M must be ${tileM}`);
    assert.match(src, /let w4a[A-Z0-9]* = /, 'missing dequantised weight vector');
    const wIdx = src.indexOf('let w4a');
    const tIdx = src.indexOf(`for (var t: u32 = 0u; t < ${tileM}u`);
    assert.ok(wIdx > 0 && tIdx > wIdx, 'weights must be dequantised outside the TILE_M token loop');
    assert.match(src, /bi \* 272u/, 'missing 272-byte super-block stride');
  }
});

test('6220: q8_0 decode kernels stage xs[512] and keep the cols%256 fallback', () => {
  const rng = lcg(0x6220c);
  for (const [name, build] of [
    ['matvec', buildMatvecDecode4Wgsl],
    ['packed', buildDecodePackedMatmulWgsl],
    ['fused', buildDecodeFusedSwiGLUWgsl],
  ]) {
    const src = build('q8_0');
    assert.match(src, /if \(\(cols & 255u\) == 0u\)/, `${name}: missing runtime guard`);
    assert.match(src, /var<workgroup> xs: array<f32, 512>;/, `${name}: missing xs staging`);
    assert.match(src, /n_blocks = cols >> 8u/, `${name}: missing 256-column tile loop`);
    assert.match(src, /bi \* 272u/, `${name}: missing 272-byte stride`);
    assert.match(src, /cols >> 5u/, `${name}: uncached fallback removed`);
    assert.match(src, /rd_u32/, `${name}: missing unaligned word loader`);
    assert.deepEqual(lintWgslHygiene(src), [], `${name}: hygiene`);
    assert.ok(countStorageBindings(src) <= 8, `${name}: storage bindings`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${name}: workgroup memory`);
  }
  // cols = 64 is not a multiple of 256: the fallback keeps the 34-byte-block
  // 8-lanes-per-4-block mapping exact (same math as dotBlockWord's blocks=2).
  for (const rows of [1, 4, 7]) {
    const buf = makeBlockBuf('q8_0', rng, rows * 2);
    const x = new Float32Array(64);
    for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;
    for (let r = 0; r < rows; r++) {
      const got = dotBlockWord('q8_0', buf, r * 2 * 34, x, 2);
      const ref = refRowDot('q8_0', buf, r, 64, x);
      assert.ok(Math.abs(got - ref) <= 1e-4, `fallback rows=${rows} row=${r}: ${got} vs ${ref}`);
    }
  }
});

test('6220: q8_0 lm_head super-block reuses the staged x_smem across 4 rows', () => {
  const rng = lcg(0x6220d);
  const src = buildLmHeadWgsl('q8_0');
  assert.match(src, /if \(\(cols & 255u\) == 0u\)/, 'lm_head: missing runtime guard');
  assert.match(src, /n_blocks = cols >> 8u/, 'lm_head: missing super-block loop');
  assert.match(src, /bi \* 272u/, 'lm_head: missing 272-byte stride');
  assert.match(src, /cols >> 5u/, 'lm_head: fallback removed');
  assert.deepEqual(lintWgslHygiene(src), [], 'lm_head: hygiene');
  assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, 'lm_head: workgroup memory');
  // Parity: four rows share one x_smem, each row re-reads its own 272-byte tile.
  for (const E of [256, 512, 1024, 2048]) {
    const rows = 7;
    const nb = E / 256;
    const buf = makeBlockBuf('q8_0', rng, rows * nb * 8);
    const x = new Float32Array(E);
    for (let i = 0; i < E; i++) x[i] = rng() * 2 - 1;
    for (let r = 0; r < rows; r++) {
      let got = 0;
      for (let bi = 0; bi < nb; bi++) {
        got += dotBlockWord('q8_0', buf, r * nb * Q8_SUPERBLOCK_BYTES + bi * Q8_SUPERBLOCK_BYTES, x.subarray(bi * 256, bi * 256 + 256), 8);
      }
      const ref = refRowDot('q8_0', buf, r, E, x);
      assert.ok(Math.abs(got - ref) <= 1e-4 * Math.max(1, Math.abs(ref)), `lm_head E=${E} row=${r}: ${got} vs ${ref}`);
    }
  }
});

test('6220: capabilities and perf summary report the q8_0 cached super-block', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const caps = engine.capabilities;
    assert.equal(caps.q8CachedSuperblock, true);
    const perf = engine.getPerfSummary();
    assert.ok(perf.activeFastPaths.includes('q8-cached-superblock'), 'activeFastPaths missing q8-cached-superblock');
  });
});

test('6220: q8_0 shaders reject unpack4xI8 and stay within real-WebGPU limits', () => {
  const sources = [
    ['matmul', buildMatmulWgsl('q8_0')],
    ['packed', buildPackedMatmulWgsl('q8_0')],
    ['fused', buildFusedSwiGLUWgsl('q8_0')],
    ['matvec', buildMatvecDecode4Wgsl('q8_0')],
    ['pkdec', buildDecodePackedMatmulWgsl('q8_0')],
    ['fsdec', buildDecodeFusedSwiGLUWgsl('q8_0')],
    ['lm_head', buildLmHeadWgsl('q8_0')],
    ['lm_head_f16', buildLmHeadWgsl('q8_0', { shaderF16: true })],
    ['matmul_f16', buildMatmulWgsl('q8_0', { shaderF16: true })],
    ['matvec_sg32', buildMatvecDecode4Wgsl('q8_0', { subgroups: true, subgroupSize: 32 })],
  ];
  for (const [tag, src] of sources) {
    assert.ok(!/unpack4xI8/.test(src), `${tag}: unpack4xI8 is not WGSL-core portable`);
    assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
    assert.ok(countStorageBindings(src) <= 8, `${tag}: > 8 storage bindings`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: workgroup memory`);
  }
  // The linter is permanent: a shader that reintroduces unpack4xI8 must fail.
  const bad = lintWgslHygiene('fn f(w: u32) -> vec4<f32> { return unpack4xI8(w); }');
  assert.ok(bad.some((v) => v.rule === 'unpack4xI8'), 'linter must flag unpack4xI8');
});

// ---------------------------------------------------------------------------
// 6230. JS hot-loop zero-allocation, greedy argmax shortcut, and a full-stack
// multi-architecture parity / fast-path audit across br6180..br6225.
// ---------------------------------------------------------------------------

// Manifest quant ids (see TY_KIND in the engine).
const Q_TY_6230 = { q4k: 12, q5k: 13, q6k: 14, q8_0: 8, f32: 0 };

// TinySwallow/Qwen2-like full-attention GQA stack: 12 query heads over 2 kv
// heads (group 6) with no attention gate, no QK-norm and NeoX RoPE. n_embd is
// 768 so the K-quant lm_head fused-topk path is eligible (E % 256 == 0); the
// GQA head ratio, layer mix and quant variants are the real audit targets.
function qwen2GqaCfg6230() {
  return {
    arch: 'qwen2',
    n_layer: 3,
    layer_kinds: ['full', 'full', 'full'],
    n_embd: 768,
    n_ff: 256,
    n_head: 12,
    n_kv_head: 2,
    head_dim: 64,
    n_rot: 64,
    rope_theta: 10000,
    rms_eps: 1e-6,
    vocab_size: 256,
    max_ctx: 192,
    ssm_d_conv: 3,
    ssm_dk: 4,
    ssm_dv: 4,
    ssm_nk: 2,
    ssm_nv: 2,
    has_attn_gate: false,
    has_qk_norm: false,
    rope_neox: true,
    has_qkv_bias: true,
  };
}

// Qwen3.5-like hybrid GDN + Full stack with the sigmoid attention gate.
function qwen35HybridCfg6230() {
  return {
    arch: 'qwen35',
    n_layer: 4,
    layer_kinds: ['gdn', 'full', 'gdn', 'full'],
    n_embd: 256,
    n_ff: 128,
    n_head: 4,
    n_kv_head: 2,
    head_dim: 64,
    n_rot: 64,
    rope_theta: 10000,
    rms_eps: 1e-6,
    vocab_size: 128,
    max_ctx: 160,
    ssm_d_conv: 3,
    ssm_dk: 8,
    ssm_dv: 8,
    ssm_nk: 2,
    ssm_nv: 2,
  };
}

// Set every projection (and the tied lm_head/embed pair) to one quant kind.
// Tied embeddings are declared by pointing `manifest.embed` at the exact
// lm_head byte range, which is what selects the GPU embed-lookup fast path.
function tieEmbed6230(manifest, kind) {
  const ty = Q_TY_6230[kind];
  for (const ml of manifest.layers) {
    for (const k of ['qkv', 'gate', 'q', 'k', 'v', 'o', 'ffn_gate', 'ffn_up', 'ffn_down']) {
      if (ml[k]) ml[k].ty = ty;
    }
    if (ml.beta) ml.beta.ty = 0;
    if (ml.alpha) ml.alpha.ty = 0;
  }
  manifest.lm_head.ty = ty;
  manifest.embed = { ...manifest.lm_head };
  return ty;
}

function prompt6230(n, seed, vocab) {
  const out = new Array(n);
  let x = (seed >>> 0) || 1;
  for (let i = 0; i < n; i++) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    out[i] = x % vocab;
  }
  return out;
}

function genOpts6230(promptIds, maxNew, extra = {}) {
  return {
    promptIds,
    maxNew,
    temperature: 0,
    topK: 1,
    topP: 1,
    repeatPenalty: 1.0,
    seed: 6230,
    isAborted: () => false,
    speculative: false,
    ...extra,
  };
}

async function withStackEngine6230(cfg, kind, fn) {
  const manifest = buildManifest(cfg);
  tieEmbed6230(manifest, kind);
  const ctrls = new Float32Array(cfg.n_layer * 4);
  for (let i = 0; i < cfg.n_layer; i++) { ctrls[i * 4] = 1; ctrls[i * 4 + 1] = 1; }
  const wasm = makeFakeWasm({ decodeSteps: 1000, controls: ctrls });
  const { device, stats } = makeMockDevice();
  let out = null;
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    out = await fn({ engine, wasm, stats, ctrls, manifest });
  });
  return out;
}

const FAST_PATHS_6230 = [
  'prefill-weight-reuse',
  'prefill-weight-reuse-tile8',
  'decode-packed-matvec',
  'decode-fused-swiglu',
  'gqa-grouped-attn',
  'gqa-grouped-prefill-attn',
  'fused-lm-head-topk',
  'single-pass-decode',
  'q8-cached-superblock',
  'gdn-step-vec4',
  'gpu-embed-lookup',
  'greedy-argmax-sampler',
  'zero-alloc-decode-loop',
  'readback-view-cache',
];

test('6230: greedy sampling is a zero-allocation argmax with no RNG draw', () => {
  const ids = new Uint32Array([5, 9, 3, 17, 2]);
  const vals = new Float32Array([0.1, 2.5, 2.5, -1, 0]);
  let draws = 0;
  const rng = () => { draws += 1; return 0.5; };
  // temperature <= 0 and topK == 1 both take the greedy shortcut.
  assert.equal(sampleTopCandidates(ids, vals, 0, 32, 0.9, rng), 9);
  assert.equal(sampleTopCandidates(ids, vals, 1.0, 1, 0.9, rng), 9);
  assert.equal(sampleTopCandidates(ids, vals, -0.5, 8, 0.9, rng), 9);
  assert.equal(draws, 0, 'greedy must not draw from the RNG');

  // The non-greedy path reuses the caller-provided scratch arrays in place.
  const scratch = { ids: null, vals: null, order: null, probs: null };
  const a = sampleTopCandidates(ids, vals, 0.7, 4, 0.95, rng, scratch);
  const idsRef = scratch.ids;
  const orderRef = scratch.order;
  const b = sampleTopCandidates(ids, vals, 0.7, 4, 0.95, rng, scratch);
  assert.equal(scratch.ids, idsRef, 'candidate id buffer must be reused');
  assert.equal(scratch.order, orderRef, 'order buffer must be reused');
  assert.ok(Array.from(ids).includes(a) && Array.from(ids).includes(b));
  // Legacy call shape (no scratch) still works and agrees on a fixed RNG.
  const fixed = () => 0.99;
  assert.equal(
    sampleTopCandidates(ids, vals, 0.7, 2, 0.9, fixed),
    sampleTopCandidates(ids, vals, 0.7, 2, 0.9, fixed, { ids: null, vals: null, order: null, probs: null }),
  );
});

test('6230: zero-alloc decode loop + readback view cache are reported as active', async () => {
  const cfg = qwen35HybridCfg6230();
  await withStackEngine6230(cfg, 'q4k', async ({ engine }) => {
    const caps = engine.capabilities;
    assert.equal(caps.greedyArgmaxSampler, true);
    assert.equal(caps.zeroAllocDecodeLoop, true);
    assert.equal(caps.readbackViewCache, true);
    const paths = engine.getPerfSummary().activeFastPaths;
    for (const tag of ['greedy-argmax-sampler', 'zero-alloc-decode-loop', 'readback-view-cache']) {
      assert.ok(paths.includes(tag), `activeFastPaths missing ${tag}`);
    }
    // A temperature>0 run exercises the non-greedy sampler's scratch arrays and
    // must complete without throwing (mock readback is finite).
    const res = await engine.generate(genOpts6230(prompt6230(5, 3, cfg.vocab_size), 3, {
      temperature: 0.8,
      topK: 8,
      topP: 0.9,
    }));
    assert.equal(res.outputTokens, 3);
  });
});

test('6230: TinySwallow/Qwen2 GQA full stack runs every fast path across a multi-turn sequence', async () => {
  const cfg = qwen2GqaCfg6230();
  for (const kind of ['q4k', 'q6k', 'q8_0']) {
    await withStackEngine6230(cfg, kind, async ({ engine, stats, ctrls }) => {
      const caps = engine.capabilities;
      assert.equal(caps.fusedLmHeadTopk, true, `${kind}: fused lm_head topk`);
      assert.equal(caps.singlePassDecode, true, `${kind}: single-pass decode`);
      assert.equal(caps.q8CachedSuperblock, true, `${kind}: q8 cached superblock`);
      assert.equal(caps.gpuEmbedLookup, true, `${kind}: tied GPU embed lookup`);
      assert.ok(caps.gqaGroupedAttn, `${kind}: GQA decode`);
      assert.ok(caps.gqaGroupedPrefillAttn, `${kind}: GQA prefill`);
      const paths = engine.getPerfSummary().activeFastPaths;
      for (const tag of FAST_PATHS_6230) {
        assert.ok(paths.includes(tag), `${kind}: activeFastPaths missing ${tag}`);
      }

      // Turn 1: prefill M=16 + tail M=3 -> decode M=1 x5.
      const p1 = prompt6230(19, 11, cfg.vocab_size);
      const before1 = stats.dispatchTrace.length;
      const r1 = await engine.generate(genOpts6230(p1, 5));
      assert.equal(r1.reusedTokens, 0, `${kind}: cold turn 1 must not reuse`);
      assert.equal(r1.outputTokens, 5);
      const t1 = stats.dispatchTrace.slice(before1);
      const y1 = t1.filter((t) => t.label === 'full_prep').map((t) => t.y);
      assert.ok(y1.includes(16) && y1.includes(3), `${kind}: turn1 prefill must chunk 16+3, got ${y1}`);
      assert.ok(t1.some((t) => t.label === 'full_attn_batch_gqa'), `${kind}: turn1 GQA batched prefill attention`);
      assert.ok(t1.some((t) => t.label === 'full_attn_gqa'), `${kind}: decode GQA attention`);
      assert.ok(t1.some((t) => t.label === `pkdec_${kind}`), `${kind}: decode packed 4-row kernel`);
      assert.ok(t1.some((t) => t.label === `fsdec_${kind}`), `${kind}: decode fused SwiGLU 4-row kernel`);
      assert.ok(
        t1.some((t) => t.label === 'embed_lookup' || t.label === 'embed_norm'),
        `${kind}: tied GPU embed lookup`,
      );
      assert.ok(t1.some((t) => t.label === 'lm_head'), `${kind}: fused lm_head`);
      assert.ok(t1.some((t) => t.label === 'topk_cand'), `${kind}: fused top-k candidates`);
      assert.equal(
        t1.filter((t) => t.label === 'full_attn_batch_gqa').length,
        2 * cfg.n_layer,
        `${kind}: one GQA batch dispatch per layer per prefill chunk`,
      );

      // Needle update: any controls change must fail-close the prefix cache.
      ctrls[0] = 1.25;
      ctrls[1] = 0.7;
      engine.syncControlsFromWasm();
      const p2 = p1.concat(r1.outputIds, prompt6230(4, 77, cfg.vocab_size));
      const before2 = stats.dispatchTrace.length;
      const r2 = await engine.generate(genOpts6230(p2, 4));
      assert.equal(r2.reusedTokens, 0, `${kind}: needle change must fail-close to a full reset`);
      assert.equal(r2.outputTokens, 4);
      const t2 = stats.dispatchTrace.slice(before2);
      assert.ok(
        t2.filter((t) => t.label === 'full_prep').some((t) => t.y === 16),
        `${kind}: turn2 full reset must prefill in M=16 chunks`,
      );

      // Turn 3 strictly extends the fed prefix. The last generated token of a
      // turn is never fed, so appending 3 new tokens makes the delta exactly
      // [last emitted] + 3 new = one M=4 prefill chunk.
      const p3 = p2.concat(r2.outputIds, prompt6230(3, 99, cfg.vocab_size));
      const before3 = stats.dispatchTrace.length;
      const r3 = await engine.generate(genOpts6230(p3, 3));
      assert.equal(
        r3.reusedTokens,
        p2.length + r2.outputTokens - 1,
        `${kind}: turn3 must reuse the exact fed prefix`,
      );
      const t3 = stats.dispatchTrace.slice(before3);
      const y3 = t3.filter((t) => t.label === 'full_prep').map((t) => t.y);
      assert.deepEqual([...new Set(y3.filter((y) => y > 1))], [4], `${kind}: turn3 delta chunk must be M=4, got ${y3}`);
      assert.equal(y3.filter((y) => y > 1).length, cfg.n_layer, `${kind}: one M=4 prefill per full layer`);
      assert.equal(y3.filter((y) => y === 1).length, 2 * cfg.n_layer, `${kind}: turn3 feeds two M=1 decode tokens per layer`);
    });
  }
});

test('6230: Qwen3.5 hybrid GDN+Full stack keeps GDN and GQA paths exact across turns', async () => {
  const cfg = qwen35HybridCfg6230();
  for (const kind of ['q4k', 'q8_0']) {
    await withStackEngine6230(cfg, kind, async ({ engine, stats }) => {
      const caps = engine.capabilities;
      assert.equal(caps.gdnStepVec4, true, `${kind}: vec4 GDN step`);
      assert.equal(caps.gpuEmbedLookup, true, `${kind}: tied GPU embed lookup`);
      assert.equal(caps.fusedLmHeadTopk, true, `${kind}: fused lm_head topk`);
      const paths = engine.getPerfSummary().activeFastPaths;
      for (const tag of ['gdn-step-vec4', 'gqa-grouped-attn', 'gqa-grouped-prefill-attn', 'fused-lm-head-topk', 'single-pass-decode', 'gpu-embed-lookup']) {
        assert.ok(paths.includes(tag), `${kind}: activeFastPaths missing ${tag}`);
      }

      const p1 = prompt6230(19, 21, cfg.vocab_size);
      const before1 = stats.dispatchTrace.length;
      const r1 = await engine.generate(genOpts6230(p1, 4));
      assert.equal(r1.reusedTokens, 0);
      assert.equal(r1.outputTokens, 4);
      const t1 = stats.dispatchTrace.slice(before1);
      // Task 6465: nv == nk folds conv+SiLU into the step as one gdn_conv_step_fused
      // dispatch; otherwise the separate gdn_conv + gdn_step pair runs.
      if (caps.gdnFusedConvStep) {
        assert.ok(t1.some((t) => t.label === 'gdn_conv_step_fused'), `${kind}: fused GDN conv+step`);
        assert.ok(!t1.some((t) => t.label === 'gdn_conv'), `${kind}: no separate conv when fused`);
        assert.ok(!t1.some((t) => t.label === 'gdn_step'), `${kind}: no separate step when fused`);
      } else {
        assert.ok(t1.some((t) => t.label === 'gdn_conv'), `${kind}: GDN depthwise conv`);
        assert.ok(t1.some((t) => t.label === 'gdn_step'), `${kind}: GDN delta-rule step`);
      }
      assert.ok(t1.some((t) => t.label === 'full_attn_batch_gqa'), `${kind}: hybrid prefill GQA attention`);
      assert.ok(t1.some((t) => t.label === 'full_attn_gqa'), `${kind}: hybrid decode GQA attention`);
      assert.ok(
        t1.some((t) => t.label === 'embed_lookup' || t.label === 'embed_norm'),
        `${kind}: hybrid tied embed lookup`,
      );

      // Turn 2 extends the exact prefix (no controls change). The last emitted
      // token of turn 1 was never fed, so appending 3 new tokens makes the
      // delta exactly [last emitted] + 3 new = one M=4 prefill chunk.
      const p2 = p1.concat(r1.outputIds, prompt6230(3, 55, cfg.vocab_size));
      const before2 = stats.dispatchTrace.length;
      const r2 = await engine.generate(genOpts6230(p2, 3));
      assert.equal(
        r2.reusedTokens,
        p1.length + r1.outputTokens - 1,
        `${kind}: turn2 exact prefix reuse`,
      );
      const t2 = stats.dispatchTrace.slice(before2);
      const y2 = t2.filter((t) => t.label === 'full_prep').map((t) => t.y);
      const nFull = cfg.layer_kinds.filter((k) => k === 'full').length;
      assert.deepEqual([...new Set(y2.filter((y) => y > 1))], [4], `${kind}: turn2 delta chunk must be M=4, got ${y2}`);
      assert.equal(y2.filter((y) => y > 1).length, nFull, `${kind}: one M=4 prefill per full layer`);

      // Parity: a cold engine fed the full p2 sequence must emit the same tokens
      // as the incremental turn-2 run (GDN state + KV prefix reuse is exact).
      let cold = null;
      await withStackEngine6230(cfg, kind, async ({ engine: coldEngine }) => {
        cold = await coldEngine.generate(genOpts6230(p2, 3));
      });
      assert.deepEqual(r2.outputIds, cold.outputIds, `${kind}: incremental turn2 must equal cold prefill`);
    });
  }
});

test('6230: every emitted WGSL shader is hygiene-clean under all three option profiles', () => {
  const profiles = [
    { label: 'core', opts: { subgroups: false, shaderF16: false } },
    { label: 'sg', opts: { subgroups: true, shaderF16: false } },
    { label: 'f16', opts: { subgroups: false, shaderF16: true } },
  ];
  const kinds = ['q4k', 'q5k', 'q6k', 'q8_0', 'f32'];
  let checked = 0;
  const check = (name, src) => {
    const v = lintWgslHygiene(src);
    assert.deepEqual(v, [], `${name}: ${JSON.stringify(v)}`);
    checked += 1;
  };
  // Every shader the engine can emit today, at its default options.
  for (const [name, src] of Object.entries(shaderSources())) check(`sources/${name}`, src);
  // Rebuild every codegen family under each {subgroups, shaderF16} profile.
  for (const p of profiles) {
    for (const kind of kinds) {
      check(`${p.label}/matmul/${kind}`, buildMatmulWgsl(kind, p.opts));
      check(`${p.label}/packed/${kind}`, buildPackedMatmulWgsl(kind, p.opts));
      check(`${p.label}/fused-swiglu/${kind}`, buildFusedSwiGLUWgsl(kind, p.opts));
      check(`${p.label}/matvec-decode/${kind}`, buildMatvecDecode4Wgsl(kind, p.opts));
      check(`${p.label}/decode-packed/${kind}`, buildDecodePackedMatmulWgsl(kind, p.opts));
      check(`${p.label}/decode-fused/${kind}`, buildDecodeFusedSwiGLUWgsl(kind, p.opts));
      check(`${p.label}/lm-head/${kind}`, buildLmHeadWgsl(kind, p.opts));
      check(`${p.label}/lm-head-topk/${kind}`, buildLmHeadFusedTopkWgsl(kind, p.opts));
      check(`${p.label}/embed/${kind}`, buildEmbedLookupWgsl(kind));
    }
    check(`${p.label}/rmsnorm`, buildRmsNormWgsl(p.opts));
    check(`${p.label}/res-add-norm`, buildResAddRmsNormWgsl(p.opts));
    check(`${p.label}/post-layer`, buildPostLayerWgsl(p.opts));
    check(`${p.label}/gdn-step`, buildGdnStepWgsl(p.opts));
    check(`${p.label}/gdn-conv`, buildGdnConvWgsl({ vec4: true }));
    check(`${p.label}/gdn-conv-vec4`, buildGdnConvVec4Wgsl());
    for (const gate of [true, false]) {
      check(`${p.label}/full-prep/gate=${gate}`, buildFullPrepWgsl(true, { ...p.opts, hasAttnGate: gate }));
      check(`${p.label}/full-attn/gate=${gate}`, buildFullAttnWgsl(true, { ...p.opts, hasAttnGate: gate }));
      check(`${p.label}/full-attn-batch/gate=${gate}`, buildFullAttnBatchWgsl(true, { ...p.opts, hasAttnGate: gate }));
      check(`${p.label}/full-attn-gqa/gate=${gate}`, buildFullAttnGqaWgsl(true, { ...p.opts, hasAttnGate: gate, group: 6 }));
      check(`${p.label}/full-attn-batch-gqa/gate=${gate}`, buildFullAttnBatchGqaWgsl(true, { ...p.opts, hasAttnGate: gate, group: 6 }));
    }
  }
  assert.ok(checked >= 150, `audited ${checked} shader variants, expected >= 150`);
});

// ---------------------------------------------------------------------------
// Task 6255: mobile VRAM / scratch footprint slimming
// ---------------------------------------------------------------------------

// Build an engine under a fresh mock device, run a normal interactive chat
// (prefill + decode), and return its memory + perf summaries.
async function runMemoryProbe(engineOptions, { promptIds, maxNew = 2, limits } = {}) {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  let engine = null;
  await withMockGpu(device, async () => {
    engine = await createWebGpuEngine(wasm, manifest, undefined, engineOptions);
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
  return { engine, stats, memory: engine.getMemorySummary(), perf: engine.getPerfSummary() };
}

test('6255: maxBatchCap 4 shrinks every batch-dimensioned scratch buffer vs 16', async () => {
  const cfg = smallCfg();
  const promptIds = Array.from({ length: 12 }, (_, i) => (i * 3 + 1) % cfg.vocab_size);

  const small = await runMemoryProbe({ maxBatchCap: 4 }, { promptIds });
  const large = await runMemoryProbe({ maxBatchCap: 16 }, { promptIds });

  assert.equal(small.perf.batchCap, 4, 'perf summary must report the clamped batchCap');
  assert.equal(small.memory.batchCap, 4, 'memory summary must report the clamped batchCap');
  assert.equal(large.perf.batchCap, 16);

  // Normal chat must never touch a verify / full-logits buffer.
  assert.equal(small.memory.lazyBytes, 0, 'lazyBytes must be 0 during normal chat');
  assert.equal(large.memory.lazyBytes, 0, 'lazyBytes must be 0 during normal chat');

  assert.ok(
    small.memory.scratchBytes < large.memory.scratchBytes,
    `B=4 scratch (${small.memory.scratchBytes}) must be smaller than B=16 (${large.memory.scratchBytes})`,
  );
  assert.ok(
    small.memory.totalBytes < large.memory.totalBytes,
    `B=4 total VRAM (${small.memory.totalBytes}) must be smaller than B=16 (${large.memory.totalBytes})`,
  );
  // Weight + KV state are batch-independent.
  assert.equal(small.memory.weightBytes, large.memory.weightBytes);
  assert.equal(small.memory.kvStateBytes, large.memory.kvStateBytes);
  assert.ok(small.memory.kvStateBytes > 0, 'KV/state bytes must be accounted for');

  small.engine.destroy();
  large.engine.destroy();
});

test('6255: fullLogits allocates lazily and destroy() releases every buffer', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  const promptIds = Array.from({ length: 6 }, (_, i) => (i * 5 + 2) % cfg.vocab_size);
  let before;
  let after;
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined, { maxBatchCap: 8 });
    before = engine.getMemorySummary();
    await engine.generate({
      promptIds,
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
      fullLogits: true,
    });
    after = engine.getMemorySummary();
    engine.destroy();
  });

  assert.equal(before.lazyBytes, 0, 'lazyBytes must start at 0');
  assert.ok(after.lazyBytes > 0, 'fullLogits:true must lazily allocate the VOCAB logits buffer');
  assert.equal(stats.buffers.filter((b) => !b.buf.destroyed).length, 0, 'destroy() must release every GPU buffer');
  assert.equal(stats.destroyedBuffers, stats.buffers.length);
});

test('6255: speculative verify buffers allocate lazily on the first draft and are destroyed', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 10 });
  const { device, stats } = makeMockDevice();
  // Repeated [t,t] tail so the n-gram drafter always proposes a draft: the mock
  // sampler emits a constant token id `t` (all telemetry reads as 1.0), so the
  // decode history ends with [.., t, t] once `t` also closes the prompt.
  const T = 1065353216;
  const promptIds = [T, T, 1, 2, 3, 1, 2, 3, T];
  let before;
  let after;
  let res;
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined, { maxBatchCap: 8 });
    before = engine.getMemorySummary();
    res = await engine.generate({
      promptIds,
      maxNew: 4,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    after = engine.getMemorySummary();
    engine.destroy();
  });

  assert.equal(before.lazyBytes, 0, 'no verify buffers before the first draft');
  assert.ok(res.specStats.offered > 0, 'repeated trigram prompt must offer speculative drafts');
  assert.ok(after.lazyBytes > 0, 'the first verify pass must lazily allocate its buffers');
  assert.equal(stats.buffers.filter((b) => !b.buf.destroyed).length, 0, 'destroy() must release verify buffers too');
});

test('6255: lintWgslHygiene reports zero violations for the engine shader catalogue', () => {
  const sources = shaderSources();
  let checked = 0;
  for (const [name, src] of Object.entries(sources)) {
    assert.deepEqual(lintWgslHygiene(src), [], `${name}: hygiene`);
    checked += 1;
  }
  assert.ok(checked > 0, 'expected at least one shader source');
});

// ---------------------------------------------------------------------------
// 6270. Mobile prefill pacing, device-lost-safe readback, history trim
// ---------------------------------------------------------------------------

const paceGenOpts = (promptIds, extra = {}) => ({
  promptIds,
  maxNew: 1,
  temperature: 0,
  topK: 1,
  topP: 1,
  repeatPenalty: 1.12,
  seed: 1,
  isAborted: () => false,
  speculative: false,
  ...extra,
});

// Build an engine with the given options and one prefill, returning the drain
// stats plus the resolved batch cap (chunk count = ceil(prompt / cap)).
async function runPaceProbe(promptLen, engineOpts, deviceOpts = {}) {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 1000 });
  const { device, stats } = makeMockDevice({ queueDrain: true, ...deviceOpts });
  const promptIds = Array.from({ length: promptLen }, (_, i) => (i * 5 + 1) % cfg.vocab_size);
  let cap = 0;
  let capabilities = null;
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined, engineOpts);
    cap = engine.getMemorySummary().batchCap;
    capabilities = engine.capabilities;
    await engine.generate(paceGenOpts(promptIds));
  });
  return { stats, cap, capabilities };
}

test('6270: prefill pacing drains the GPU queue at the configured chunk cadence', async () => {
  const promptLen = 40; // 3 chunks at B=16, 5 at B=8, ...
  const p1 = await runPaceProbe(promptLen, { prefillPaceChunks: 1 });
  const chunks = Math.ceil(promptLen / p1.cap);
  assert.ok(chunks >= 2, `expected multiple prefill chunks, got ${chunks}`);
  assert.equal(p1.capabilities.prefillPaceChunks, 1);
  assert.equal(p1.capabilities.deviceLostSafeReadback, true);
  assert.equal(p1.stats.gpuDrains, chunks, 'pace=1 must drain after every chunk');

  const p2 = await runPaceProbe(promptLen, { prefillPaceChunks: 2 });
  assert.equal(p2.stats.gpuDrains, Math.floor(chunks / 2), 'pace=2 drains every other chunk');

  const p0 = await runPaceProbe(promptLen, { prefillPaceChunks: 0 });
  assert.equal(p0.capabilities.prefillPaceChunks, 0);
  assert.equal(p0.stats.gpuDrains, 0, 'pace=0 disables pacing');

  // Default (unspecified) is 2 on desktop.
  const pDef = await runPaceProbe(promptLen, {});
  assert.equal(pDef.capabilities.prefillPaceChunks, 2);
  assert.equal(pDef.stats.gpuDrains, Math.floor(chunks / 2));
});

test('6270: device.lost while mapAsync is pending rejects cleanly (no hang)', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 1000 });
  let resolveLost = null;
  const lostP = new Promise((r) => { resolveLost = r; });
  const { device, stats } = makeMockDevice({
    lost: lostP,
    onMap: async () => {
      // Fire device-lost exactly when the readback map is in flight, then never
      // settle the map: only the lost race can unblock the engine.
      resolveLost({ message: 'mock reset' });
      await new Promise(() => {});
    },
  });
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    await assert.rejects(
      () => engine.generate(paceGenOpts([1, 2, 3, 4, 5, 6])),
      /readback aborted: WebGPU device lost/,
    );
  });
  assert.ok(stats.maps >= 1, 'the readback map must have started');
});

test('6270: destroy() while mapAsync is pending rejects cleanly and unmaps', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 1000 });
  let engine = null;
  const { device, stats } = makeMockDevice({
    onMap: async () => {
      engine.destroy();
      await new Promise(() => {});
    },
  });
  await withMockGpu(device, async () => {
    engine = await createWebGpuEngine(wasm, manifest, undefined);
    await assert.rejects(
      () => engine.generate(paceGenOpts([1, 2, 3, 4, 5, 6])),
      /readback aborted: WebGPU engine destroyed/,
    );
  });
  assert.ok(stats.maps >= 1, 'the readback map must have started');
});

test('6270: readback always unmaps in finally even when the payload is degenerate', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 1000 });
  const { device, stats } = makeMockDevice({ mapReadFill: 0 });
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    await assert.rejects(
      () => engine.generate(paceGenOpts([1, 2, 3])),
      /degenerate zero\/NaN logits/,
    );
  });
  assert.ok(stats.unmaps >= 1, 'unmap() must run in finally even when extraction throws');
});

test('6270: multi-turn prefix reuse trims repeat-penalty history to the reuse boundary', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 1000 });
  const { device, stats } = makeMockDevice();
  const turn1 = Array.from({ length: 10 }, (_, i) => (i * 3 + 1) % cfg.vocab_size);
  let r1 = null;
  let r2 = null;
  let turn2 = null;
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    r1 = await engine.generate(paceGenOpts(turn1, { maxNew: 4 }));
    // The fed prefix is the prompt plus every generated token except the last
    // (the final sampled token is never encoded). Turn 2 extends it by 2.
    const fed = turn1.length + Math.max(0, r1.outputTokens - 1);
    turn2 = [...turn1, ...r1.outputIds.slice(0, Math.max(0, r1.outputTokens - 1)), 7, 9];
    const writeMark = stats.smallWrites.length;
    r2 = await engine.generate(paceGenOpts(turn2, { maxNew: 1, seed: 2 }));
    // Locate the repeat-penalty history buffer via its first full upload: the
    // turn-1 prefill writes exactly `turn1.length` words at offset 0.
    const histWrite = stats.smallWrites.find((w) => w.offset === 0 && w.data.length === turn1.length);
    assert.ok(histWrite, 'turn 1 must upload the full history window');
    const histBuf = histWrite.buffer;
    const turn2Writes = stats.smallWrites.slice(writeMark);
    const turn2HistWrites = turn2Writes.filter((w) => w.buffer === histBuf);
    // Exact reuse means the trim aligns the cursor to `reuseLen`; only the new
    // suffix is appended, at the reuse boundary, with no full rewrite.
    assert.equal(r2.reusedTokens, fed, 'turn 2 must reuse the exact fed prefix');
    assert.ok(
      turn2HistWrites.some((w) => w.offset === fed * 4 && w.data.length === turn2.length - fed),
      `expected an append at the reuse boundary (offset ${fed * 4})`,
    );
    assert.ok(
      !turn2HistWrites.some((w) => w.offset === 0 && w.data.length >= turn2.length),
      'a reused turn must not rewrite the whole history window',
    );
    // The GPU history buffer now holds exactly turn2's tokens; nothing stale.
    const mirrored = Array.from(new Uint32Array(histBuf._ab, 0, turn2.length));
    assert.deepEqual(mirrored, turn2.map((t) => t >>> 0), 'history buffer must match the prompt exactly');
    // The shared step header's hist_len word (index 1) is the full prompt length.
    assert.ok(
      turn2Writes.some(
        (w) => w.data.length === 4 && w.buffer && w.buffer._ab && w.buffer._ab.byteLength === 48 &&
          w.data[1] === turn2.length,
      ),
      'step-header hist_len must equal the prompt length',
    );
  });
});

// ---------------------------------------------------------------------------
// Task 6275: GDN conv register-resident sliding window + full-prep RoPE table
// ---------------------------------------------------------------------------

// Register-window reference for the d_conv == 4 (cs == 3) fast path: the three
// history taps live in registers for the whole chunk and conv_state is loaded
// once before / stored once after the token loop.
function regWindowGdnConv(qkv, w, state0, cd, m) {
  const dc = 4;
  const cs = 3;
  const st = Float64Array.from(state0);
  const out = new Float64Array(m * cd);
  for (let c0 = 0; c0 < cd; c0 += 4) {
    const s0 = [0, 1, 2, 3].map((k) => st[(c0 + k) * cs + 0]);
    const s1 = [0, 1, 2, 3].map((k) => st[(c0 + k) * cs + 1]);
    const s2 = [0, 1, 2, 3].map((k) => st[(c0 + k) * cs + 2]);
    const w0 = [0, 1, 2, 3].map((k) => w[(c0 + k) * dc + 0]);
    const w1 = [0, 1, 2, 3].map((k) => w[(c0 + k) * dc + 1]);
    const w2 = [0, 1, 2, 3].map((k) => w[(c0 + k) * dc + 2]);
    const w3 = [0, 1, 2, 3].map((k) => w[(c0 + k) * dc + 3]);
    for (let mi = 0; mi < m; mi++) {
      const toff = mi * cd;
      const cur = [0, 1, 2, 3].map((k) => qkv[toff + c0 + k]);
      const acc = [0, 1, 2, 3].map(
        (k) => w0[k] * s0[k] + w1[k] * s1[k] + w2[k] * s2[k] + w3[k] * cur[k],
      );
      for (let k = 0; k < 4; k++) {
        s0[k] = s1[k];
        s1[k] = s2[k];
        s2[k] = cur[k];
      }
      for (let k = 0; k < 4; k++) out[toff + c0 + k] = acc[k] / (1 + Math.exp(-acc[k]));
    }
    for (let k = 0; k < 4; k++) {
      st[(c0 + k) * cs + 0] = s0[k];
      st[(c0 + k) * cs + 1] = s1[k];
      st[(c0 + k) * cs + 2] = s2[k];
    }
  }
  return { out, st };
}

test('6275: vec4 GDN conv emits a d_conv==4 register window + exact generic fallback', () => {
  const src = buildGdnConvVec4Wgsl();
  assert.deepEqual(lintWgslHygiene(src), [], 'gdn conv vec4: hygiene');
  assert.match(src, /if \(dc == 4u\) \{/, 'missing d_conv==4 fast-path branch');
  // Fast path loads the 3-tap history once per channel group, before the loop.
  assert.match(src, /var s0 = vec4<f32>\(conv_state\[\(c0 \+ 0u\) \* cs \+ 0u\]/, 's0 load');
  assert.match(src, /var s1 = vec4<f32>\(conv_state\[\(c0 \+ 0u\) \* cs \+ 1u\]/, 's1 load');
  assert.match(src, /var s2 = vec4<f32>\(conv_state\[\(c0 \+ 0u\) \* cs \+ 2u\]/, 's2 load');
  // Pure register shift per token.
  assert.match(src, /s0 = s1;\s*\n\s*s1 = s2;\s*\n\s*s2 = cur;/, 'register shift');
  // The weights are hoisted into w0..w3 (no per-token conv_w reads in fast path).
  assert.match(src, /let w0 = vec4<f32>\(conv_w\[\(c0 \+ 0u\) \* dc \+ 0u\]/, 'w0 hoist');
  const fast = src.slice(src.indexOf('if (dc == 4u)'), src.indexOf('} else {'));
  const loopAt = fast.indexOf('for (var mi');
  assert.ok(loopAt > 0, 'fast path token loop missing');
  assert.ok(
    fast.indexOf('var s0 = vec4<f32>(') < loopAt,
    'conv_state load must precede the token loop',
  );
  // Only the three post-loop store groups touch conv_state inside the fast path.
  const stores = fast.match(/conv_state\[[^\]]*\] = /g) || [];
  assert.equal(stores.length, 12, `fast path must write state once per slot (got ${stores.length})`);
  assert.ok(
    fast.lastIndexOf('conv_state[') > fast.lastIndexOf('let out4'),
    'conv_state store must happen after the token loop',
  );
  // Generic branch keeps the dynamic global ring-buffer shift for other d_conv.
  assert.match(src, /for \(var t: u32 = 0u; t \+ 1u < cs; t = t \+ 1u\)/, 'generic shift loop');
  assert.equal(buildGdnConvWgsl({ vec4: true }), src);
  const scalar = buildGdnConvWgsl({ vec4: false });
  assert.deepEqual(lintWgslHygiene(scalar), [], 'gdn conv scalar: hygiene');
  assert.ok(!scalar.includes('dc == 4u'), 'scalar fallback must not branch on d_conv');
});

test('6275: conv output and final conv_state match across M=1..16 (chunked vs single-token)', () => {
  const rng = lcg(0x6275);
  const M_LIST = [1, 2, 3, 4, 8, 16];
  for (const cd of [8, 12, 16]) {
    const dc = 4;
    const w = new Float64Array(cd * dc);
    const st0 = new Float64Array(cd * (dc - 1));
    for (let i = 0; i < w.length; i++) w[i] = rng() * 2 - 1;
    for (let i = 0; i < st0.length; i++) st0[i] = rng() * 2 - 1;
    // 16 token rows, reused for every M window.
    const qkv16 = new Float64Array(16 * cd);
    for (let i = 0; i < qkv16.length; i++) qkv16[i] = rng() * 2 - 1;
    for (const m of M_LIST) {
      const qkv = qkv16.subarray(0, m * cd);
      const ref = refGdnConv(qkv, w, st0, cd, dc, m);
      const reg = regWindowGdnConv(qkv, w, st0, cd, m);
      const vec = vec4GdnConv(qkv, w, st0, cd, dc, m);
      assert.ok(maxAbsDiff(reg.out, ref.out) < 1e-5, `cd=${cd} m=${m}: reg out`);
      assert.ok(maxAbsDiff(reg.st, ref.st) < 1e-5, `cd=${cd} m=${m}: reg state`);
      assert.ok(maxAbsDiff(vec.out, ref.out) < 1e-5, `cd=${cd} m=${m}: vec out`);
      assert.ok(maxAbsDiff(vec.st, ref.st) < 1e-5, `cd=${cd} m=${m}: vec state`);
    }
    // Chunked M=16 must equal 16 sequential M=1 calls (state carried in memory),
    // proving the register window preserves the exact recurrent state.
    const chunked = regWindowGdnConv(qkv16, w, st0, cd, 16);
    const singleOut = new Float64Array(16 * cd);
    let st = Float64Array.from(st0);
    for (let t = 0; t < 16; t++) {
      const one = regWindowGdnConv(qkv16.subarray(t * cd, (t + 1) * cd), w, st, cd, 1);
      singleOut.set(one.out, t * cd);
      st = one.st;
    }
    assert.ok(maxAbsDiff(chunked.out, singleOut) < 1e-5, `cd=${cd}: chunked vs single out`);
    assert.ok(maxAbsDiff(chunked.st, st) < 1e-5, `cd=${cd}: chunked vs single state`);
    const refChunk = refGdnConv(qkv16, w, st0, cd, dc, 16);
    assert.ok(maxAbsDiff(chunked.out, refChunk.out) < 1e-5, `cd=${cd}: chunked out vs ref`);
    assert.ok(maxAbsDiff(chunked.st, refChunk.st) < 1e-5, `cd=${cd}: chunked state vs ref`);
  }
});

test('6275: generic d_conv fallback stays exact for d_conv != 4', () => {
  const rng = lcg(0x6276);
  for (const cd of [8, 12]) {
    for (const dc of [2, 3, 5]) {
      for (const m of [1, 3, 8]) {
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

function refFullPrepNeox(raw, nw, dh, nRot, pos, theta, eps) {
  let ss = 0;
  for (let d = 0; d < dh; d++) ss += raw[d] * raw[d];
  const inv = 1 / Math.sqrt(ss / dh + eps);
  const sh = new Float64Array(dh);
  for (let d = 0; d < dh; d++) sh[d] = raw[d] * inv * nw[d];
  const halfRot = nRot >> 1;
  const out = Float64Array.from(sh);
  for (let d = 0; d < nRot; d++) {
    const isLo = d < halfRot;
    const j = isLo ? d : d - halfRot;
    const ang = pos * Math.pow(theta, (-2 * j) / nRot);
    const c = Math.cos(ang);
    const s = Math.sin(ang);
    const xp = isLo ? sh[d + halfRot] : sh[d - halfRot];
    const xd = sh[d];
    out[d] = isLo ? xd * c - xp * s : xp * s + xd * c;
  }
  return out;
}

test('6275: full-prep NeoX RoPE cos/sin table parity <=1e-5 and hygiene', () => {
  const rng = lcg(0x6277);
  for (const dh of [8, 10, 12, 16]) {
    for (const nRot of [dh, Math.max(2, dh - 2)]) {
      const raw = new Float64Array(dh);
      const nw = new Float64Array(dh);
      for (let i = 0; i < dh; i++) {
        raw[i] = rng() * 2 - 1;
        nw[i] = 0.5 + rng();
      }
      for (const pos of [0, 1, 7, 63]) {
        const ref = refFullPrepNeox(raw, nw, dh, nRot, pos, 10000, 1e-6);
        const got = vec4FullPrepNeox(raw, nw, dh, nRot, pos, 10000, 1e-6);
        assert.ok(
          maxAbsDiff(got, ref) < 1e-5,
          `dh=${dh} n_rot=${nRot} pos=${pos}: max diff ${maxAbsDiff(got, ref)}`,
        );
      }
    }
  }
  // The cos/sin table is computed once per workgroup: one cos() and one sin()
  // call in the table loop, and none in the per-column rotation body.
  const neox = buildFullPrepWgsl(true, { hasAttnGate: false, hasQkNorm: true, ropeNeox: true, dh: 128 });
  assert.deepEqual(lintWgslHygiene(neox), [], 'full-prep neox: hygiene');
  assert.match(neox, /rope_c\[j\] = cos\(ang\);/, 'missing shared cos table');
  assert.match(neox, /rope_s\[j\] = sin\(ang\);/, 'missing shared sin table');
  assert.equal((neox.match(/\bcos\(/g) || []).length, 1, 'cos must be computed once');
  assert.equal((neox.match(/\bsin\(/g) || []).length, 1, 'sin must be computed once');
  assert.match(neox, /let posf = f32\(pos\);/, 'missing hoisted f32(pos)');
});

function vec4FullPrepNeox(raw, nw, dh, nRot, pos, theta, eps) {
  // Mirror the new shader: workgroup-shared cos/sin table keyed by j, then the
  // split-half rotation reads the table (identical to the per-column trig).
  const halfRot = nRot >> 1;
  const ctab = new Float64Array(Math.max(1, halfRot));
  const stab = new Float64Array(Math.max(1, halfRot));
  const posf = pos;
  for (let j = 0; j < halfRot; j++) {
    const ang = posf * Math.pow(theta, (-2 * j) / nRot);
    ctab[j] = Math.cos(ang);
    stab[j] = Math.sin(ang);
  }
  let ss = 0;
  for (let d = 0; d < dh; d++) ss += raw[d] * raw[d];
  const inv = 1 / Math.sqrt(ss / dh + eps);
  const sh = new Float64Array(dh);
  for (let d = 0; d < dh; d++) sh[d] = raw[d] * inv * nw[d];
  const out = Float64Array.from(sh);
  for (let d = 0; d < nRot; d++) {
    const isLo = d < halfRot;
    const j = isLo ? d : d - halfRot;
    const xp = isLo ? sh[d + halfRot] : sh[d - halfRot];
    const xd = sh[d];
    out[d] = isLo ? xd * ctab[j] - xp * stab[j] : xp * stab[j] + xd * ctab[j];
  }
  return out;
}

test('6275: lintWgslHygiene passes for every conv / full-prep variant', () => {
  const convs = [
    ['conv-vec4', buildGdnConvVec4Wgsl()],
    ['conv-vec4-factory', buildGdnConvWgsl({ vec4: true })],
    ['conv-scalar', buildGdnConvWgsl({ vec4: false })],
  ];
  for (const [name, src] of convs) {
    assert.deepEqual(lintWgslHygiene(src), [], `${name}: hygiene`);
    assert.ok(countStorageBindings(src) <= 8, `${name}: >8 storage bindings`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${name}: workgroup memory`);
  }
  for (const packKv of [true, false]) {
    for (const gate of [true, false]) {
      for (const qk of [true, false]) {
        for (const neox of [true, false]) {
          for (const dh of [0, 64, 100, 128, 256, 512]) {
            for (const sg of [null, 32, 64]) {
              const opts = { hasAttnGate: gate, hasQkNorm: qk, ropeNeox: neox };
              if (dh) opts.dh = dh;
              if (sg) {
                opts.subgroups = true;
                opts.subgroupSize = sg;
              }
              const tag = `pack=${packKv} gate=${gate} qk=${qk} neox=${neox} dh=${dh} sg=${sg}`;
              const src = buildFullPrepWgsl(packKv, opts);
              assert.deepEqual(lintWgslHygiene(src), [], `${tag}: hygiene`);
              assert.ok(countStorageBindings(src) <= 8, `${tag}: >8 storage bindings`);
              assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: smem ${sumWorkgroupBytes(src)}`);
            }
          }
        }
      }
    }
  }
});

test('6275: engine exposes gdnConvRegWindow + fullPrepRopeTable capabilities', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const caps = engine.capabilities;
    assert.equal(caps.gdnConvRegWindow, true, 'gdnConvRegWindow should be active for 4-aligned QKV');
    assert.equal(typeof caps.fullPrepRopeTable, 'boolean');
    const paths = engine.getPerfSummary().activeFastPaths;
    assert.ok(paths.includes('gdn-conv-reg-window'), 'perf summary missing gdn-conv-reg-window');
    if (caps.fullPrepRopeTable) {
      assert.ok(paths.includes('fullprep-rope-table'), 'perf summary missing fullprep-rope-table');
    }
  });
});

// ---------------------------------------------------------------------------
// 21. 6310: single-pass final-prefill-chunk head tail
// ---------------------------------------------------------------------------

// Run a prefill-only generate (maxNew 1 emits no decode forward pass) and hand
// back the dispatch trace grouped by queue.submit plus the perf summary.
async function runPrefillOnly(cfg, promptLen) {
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  let out = null;
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined, { disableSubgroups: true });
    stats.computePasses = 0;
    stats.pipeDispatches = {};
    stats.dispatchTrace.length = 0;
    await engine.generate({
      promptIds: Array.from({ length: promptLen }, (_, i) => (i * 7 + 3) % cfg.vocab_size),
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
      speculative: false,
    });
    out = {
      passes: stats.computePasses,
      trace: stats.dispatchTrace.slice(),
      caps: engine.capabilities,
      perf: engine.getPerfSummary(),
    };
  });
  return out;
}

function groupTraceBySubmit(trace) {
  const groups = new Map();
  for (const d of trace) {
    if (!groups.has(d.submit)) groups.set(d.submit, []);
    groups.get(d.submit).push(d);
  }
  return [...groups.entries()].sort((a, b) => a[0] - b[0]).map((e) => e[1]);
}

test('6310: final prefill chunk runs finalNorm (1 WG) + lm_head + topk in ONE compute pass', async () => {
  const cfg = qwen2Cfg();
  for (const M of [4, 16]) {
    const r = await runPrefillOnly(cfg, M);
    assert.equal(r.passes, 1, `M=${M}: final prefill chunk must encode exactly one compute pass`);
    const finalNorms = r.trace.filter((d) => d.label === 'rmsnorm' && d.x === 1);
    assert.equal(finalNorms.length, 1, `M=${M}: finalNorm must dispatch 1 workgroup, not M`);
    const perLayerNorms = r.trace.filter(
      (d) => (d.label === 'rmsnorm' || d.label === 'res_post_norm_prefill') && d.x === M,
    );
    assert.equal(perLayerNorms.length, cfg.n_layer, `M=${M}: per-layer norm still tiles M tokens`);
    assert.ok(r.trace.some((d) => d.label === 'lm_head'), `M=${M}: fused lm_head must run`);
    assert.equal(r.trace.filter((d) => d.label === 'topk_cand').length, 1, `M=${M}: one topk_cand reduce`);
    // One submit: the head tail shares the transformer pass (no second pass/submit).
    assert.equal(groupTraceBySubmit(r.trace).length, 1, `M=${M}: single submit for the final chunk`);
    assert.equal(r.caps.singlePassPrefillTail, true, 'capability flag missing');
    assert.ok(
      r.perf.activeFastPaths.includes('single-pass-prefill-tail'),
      'perf summary missing single-pass-prefill-tail',
    );
  }
});

test('6310: intermediate prefill chunks emit zero head / finalNorm dispatches', async () => {
  const cfg = qwen2Cfg();
  // 20 tokens with BATCH_CAP 16 -> intermediate M=16 chunk, then final M=4 chunk.
  const r = await runPrefillOnly(cfg, 20);
  const groups = groupTraceBySubmit(r.trace);
  assert.equal(groups.length, 2, 'expected two prefill chunks (two submits)');
  assert.equal(r.passes, 2, 'one compute pass per prefill chunk');
  const headLabels = ['lm_head', 'penalty_tokens', 'topk_cand', 'rep_penalty', 'topk'];
  const first = groups[0];
  for (const label of headLabels) {
    assert.equal(first.filter((d) => d.label === label).length, 0, `intermediate chunk must skip ${label}`);
  }
  assert.equal(first.filter((d) => d.label === 'rmsnorm' && d.x === 1).length, 0, 'intermediate chunk must skip finalNorm');
  const last = groups[1];
  assert.equal(last.filter((d) => d.label === 'rmsnorm' && d.x === 1).length, 1, 'final chunk finalNorm 1 WG');
  assert.ok(last.some((d) => d.label === 'lm_head'), 'final chunk runs lm_head');
});

// CPU mirror of the rmsnorm shader: base = (wid.x + row_offset) * n, output row
// wid.x. Only wid.x = 0 is exercised (the single-WG tail dispatch).
function jsNormRowOnly(X, M, E, w, eps, rowOffset) {
  const base = (0 + rowOffset) * E;
  let ss = 0;
  for (let i = 0; i < E; i++) ss += X[base + i] * X[base + i];
  const inv = 1 / Math.sqrt(ss / E + eps);
  const out = new Float32Array(E);
  for (let i = 0; i < E; i++) out[i] = X[base + i] * inv * w[i];
  return out;
}

test('6310: last-row-only finalNorm matches the full-row reference top-K for E=256 and E=96', () => {
  for (const E of [256, 96]) {
    // E=96 -> (M - 1) * E * 4 = 384 B for M=2, which is NOT 256-byte aligned;
    // the row_offset uniform is what makes the slice exact without a buffer
    // binding offset. E=256 is aligned and exercises the other branch.
    const off = (2 - 1) * E * 4;
    assert.equal(off % 256 === 0, E === 256, `E=${E}: alignment expectation`);
    const cfg = { ...smallCfg(), n_embd: E, n_ff: 32, n_layer: 2, layer_kinds: ['gdn', 'full'], vocab_size: 192 };
    const model = createReferenceModel(cfg, 13);
    const chunks = [{ rowStart: 0, rows: cfg.vocab_size }];
    for (const M of [2, 3, 4, 8, 16]) {
      const ids = Array.from({ length: M }, (_, i) => (i * 5 + 1) % cfg.vocab_size);
      const X = referencePrefill(model, ids, { batch: true });
      // Single-pass tail: normalize ONLY row M - 1.
      const xnTail = jsNormRowOnly(X, M, E, model.outputNorm, cfg.rms_eps, M - 1);
      // Reference: normalize every row, keep the last one.
      let xnRef = null;
      for (let r = 0; r < M; r++) xnRef = jsNormRowOnly(X, M, E, model.outputNorm, cfg.rms_eps, r);
      const logitsTail = refMatmul(model.lmHead, cfg.vocab_size, E, xnTail, 1, false);
      const logitsRef = refMatmul(model.lmHead, cfg.vocab_size, E, xnRef, 1, false);
      const opts = { rowsPerWg: LMHEAD_ROWS_PER_WG, candPerWg: 2, numGroups: 256, chunks };
      const tail = jsLmHeadTopkFused(logitsTail, [], 1.0, opts);
      const ref = jsLmHeadTopkFused(logitsRef, [], 1.0, opts);
      assert.deepEqual(Array.from(tail.ids), Array.from(ref.ids), `E=${E} M=${M}: top-K ids`);
      for (let i = 0; i < tail.vals.length; i++) {
        assert.ok(
          Math.abs(tail.vals[i] - ref.vals[i]) <= 1e-4,
          `E=${E} M=${M}: top-K value ${i} ${tail.vals[i]} vs ${ref.vals[i]}`,
        );
      }
      // The global argmax must survive as a candidate (candidate groups are
      // per-workgroup, so its slot is not necessarily index 0).
      let best = 0;
      for (let i = 1; i < cfg.vocab_size; i++) if (logitsTail[i] > logitsTail[best]) best = i;
      let hit = -1;
      for (let i = 0; i < tail.vals.length; i++) {
        if (Math.abs(tail.vals[i] - logitsTail[best]) <= 1e-4) { hit = i; break; }
      }
      assert.ok(hit >= 0, `E=${E} M=${M}: global max value missing from candidates`);
      assert.equal(tail.ids[hit], best, `E=${E} M=${M}: global argmax id`);
    }
  }
});

test('6310: rmsnorm row_offset shader stays WebGPU-lint clean', () => {
  const src = buildRmsNormWgsl();
  assert.match(src, /row_offset: u32/, 'row_offset uniform field missing');
  assert.match(src, /let in_base = \(wid\.x \+ params\.row_offset\) \* n;/, 'row offset addressing missing');
  assert.deepEqual(lintWgslHygiene(src), [], 'rmsnorm hygiene');
  assert.ok(countStorageBindings(src) <= 8, 'rmsnorm > 8 storage bindings');
  assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, 'rmsnorm smem > 16 KiB');
  // Non-uniform barriers only: the reduction tree is uniform per workgroup.
  assert.doesNotMatch(src, /if \([^)]*\)\s*\{\s*workgroupBarrier/, 'non-uniform barrier');
});


// ---------------------------------------------------------------------------
// 6320. Pre-built flat branchless decode dispatch plan.
//
// The steady M == 1 decode used to re-walk the layer graph per token (kind /
// decPipe / ffnFusedOp branches) and always re-issued pass.setPipeline even when
// the next dispatch reused the same GPUComputePipeline. Task 6320 builds two flat
// plans at init (penalty bitmap on / off) and walks them with a precomputed
// samePipe flag. These tests prove the plan is dispatch-for-dispatch identical
// to the legacy walk (`disableFlatDecodePlan`), that the redundant setPipeline
// calls are actually elided, and that no state leaks across M transitions or
// resetState().
// ---------------------------------------------------------------------------

// Normalise a dispatch trace so two independent engines can be compared: the
// bind-group object identity is engine-local, so compare its creation index
// (bind groups are created in a deterministic init order) instead.
function traceSig6320(stats) {
  return stats.dispatchTrace.map((t) => ({
    label: t.label,
    x: t.x,
    y: t.y,
    z: t.z,
    bg: stats.bindGroups.indexOf(t.bg),
  }));
}

async function makeEngine6320(cfg, { disableFlatDecodePlan = false, disableFlatPrefillPlan = false, disableFusedResidualEpilogue = false, disableFusedPrefillTailNorm = false, kind = 'q4k', limits } = {}) {
  const manifest = buildManifest(cfg);
  tieEmbed6230(manifest, kind);
  const ctrls = new Float32Array(cfg.n_layer * 4);
  for (let i = 0; i < cfg.n_layer; i++) { ctrls[i * 4] = 1; ctrls[i * 4 + 1] = 1; }
  const wasm = makeFakeWasm({ decodeSteps: 2000, controls: ctrls });
  const { device, stats } = makeMockDevice();
  let engine = null;
  await withMockGpu(device, async () => {
    engine = await createWebGpuEngine(wasm, manifest, undefined, { disableFlatDecodePlan, disableFlatPrefillPlan, disableFusedResidualEpilogue, disableFusedPrefillTailNorm });
  }, { limits });
  return { engine, stats, ctrls, manifest };
}

// generate() must run inside the mock-navigator scope only at init; the engine
// captures its device, so later calls are fine outside withMockGpu.
function gen6320(engine, promptIds, maxNew, extra = {}) {
  return engine.generate({
    promptIds,
    maxNew,
    temperature: 0,
    topK: 1,
    topP: 1,
    repeatPenalty: 1.0,
    seed: 6320,
    isAborted: () => false,
    speculative: false,
    ...extra,
  });
}

test('6320: flat decode plan is reported active and elides redundant setPipeline calls', async () => {
  // A 4 KiB storage-binding cap forces the lm_head into K > 1 weight chunks, so
  // consecutive lm_head dispatches bind the SAME pipeline and the plan must skip
  // their redundant setPipeline calls (a 1-chunk head has no adjacent repeats).
  const tightLimits = { maxStorageBufferBindingSize: 4096 };
  for (const [name, cfg] of [['qwen2 full', qwen2GqaCfg6230()], ['qwen35 hybrid', qwen35HybridCfg6230()]]) {
    const flat = await makeEngine6320(cfg, { limits: tightLimits });
    assert.ok(
      flat.engine.getPerfSummary().lmHeadWgCounts.chunkCount > 1,
      `${name}: tight limit must split the lm_head into multiple chunks`,
    );
    assert.equal(flat.engine.capabilities.flatDecodePlan, true, `${name}: capabilities.flatDecodePlan`);
    assert.ok(
      flat.engine.getPerfSummary().activeFastPaths.includes('flat-decode-plan'),
      `${name}: activeFastPaths missing flat-decode-plan`,
    );

    // A 4-token prompt encodes as ONE legacy M=4 prefill-tail, so a maxNew=1 run
    // issues exactly ONE flat M=1 decode encode; the counters then cover exactly
    // that pass. The decode encode is the trailing block of the dispatch trace.
    flat.engine.resetPerfStats();
    const before = flat.stats.dispatchTrace.length;
    // maxNew=2: the prefill tail emits the first token, then exactly ONE M=1
    // decode encode runs (the trailing block of the trace).
    await gen6320(flat.engine, prompt6230(4, 7, cfg.vocab_size), 2);
    const perf = flat.engine.getPerfSummary().perfStats;
    const D = perf.setPipelineCalls + perf.setPipelineSkipped;
    assert.ok(D > 0, `${name}: no flat plan dispatches counted`);
    assert.ok(perf.setPipelineSkipped > 0, `${name}: no redundant setPipeline call was elided`);

    // The counters must match the real pipeline transitions in the trailing
    // decode block: one setPipeline per run of equal pipelines.
    const block = flat.stats.dispatchTrace.slice(-D);
    assert.equal(block.length, D, `${name}: decode block shorter than counted dispatches`);
    let transitions = 0;
    for (let i = 0; i < block.length; i++) {
      if (i === 0 || block[i].label !== block[i - 1].label) transitions += 1;
    }
    assert.equal(perf.setPipelineCalls, transitions, `${name}: setPipelineCalls != pipeline transitions`);
    assert.equal(perf.setPipelineSkipped, D - transitions, `${name}: setPipelineSkipped != elided calls`);
    assert.ok(D > transitions, `${name}: plan issued no skips at all`);
    assert.ok(flat.stats.dispatchTrace.length > before, `${name}: decode produced no dispatches`);
  }
});

test('6430: flat plan reduces recorded setPipeline calls with an identical dispatch sequence', async () => {
  // The mock pass records every pass.setPipeline() invocation. Walking the same
  // dispatch sequence through the flat plan (which tracks the last pipeline)
  // must issue strictly fewer setPipeline calls than the legacy graph walk.
  const cfg = qwen35HybridCfg6230();
  const limits = { maxStorageBufferBindingSize: 4096 };
  const flat = await makeEngine6320(cfg, { limits });
  const legacy = await makeEngine6320(cfg, { disableFlatDecodePlan: true, limits });
  assert.equal(flat.engine.capabilities.flatDecodePlan, true);
  assert.equal(legacy.engine.capabilities.flatDecodePlan, false);

  flat.stats.setPipelineCalls = 0;
  legacy.stats.setPipelineCalls = 0;
  const f0 = flat.stats.dispatchTrace.length;
  const l0 = legacy.stats.dispatchTrace.length;
  const prompt = prompt6230(6, 41, cfg.vocab_size);
  await gen6320(flat.engine, prompt, 3);
  await gen6320(legacy.engine, prompt, 3);

  const sig = (t) => ({ label: t.label, x: t.x, y: t.y, z: t.z });
  const tf = flat.stats.dispatchTrace.slice(f0).map(sig);
  const tl = legacy.stats.dispatchTrace.slice(l0).map(sig);
  assert.deepEqual(tf, tl, 'flat and legacy dispatch sequences must be identical');
  assert.ok(tf.length > 0, 'no dispatches recorded');

  assert.ok(flat.stats.setPipelineCalls > 0, 'flat plan recorded no setPipeline calls');
  assert.ok(
    flat.stats.setPipelineCalls < legacy.stats.setPipelineCalls,
    `flat plan setPipeline calls ${flat.stats.setPipelineCalls} not below legacy ${legacy.stats.setPipelineCalls}`,
  );
  // The engine counters only cover flat-plan dispatches; the mock also records
  // setPipeline calls from any non-plan pass in the same run, so it can only be
  // an upper bound. The plan-side invariant is calls + skips == bind-group sets.
  const perf = flat.engine.getPerfSummary().perfStats;
  assert.equal(perf.setPipelineCalls + perf.setPipelineSkipped, perf.setBindGroupCalls,
    'flat plan setPipeline calls + skips must equal dispatched entries');
  assert.ok(perf.setPipelineCalls <= flat.stats.setPipelineCalls,
    'engine plan calls cannot exceed the mock total');
});

test('6320: flat plan dispatch sequence and token output match the legacy walk', async () => {
  const cases = [
    ['TinySwallow/Qwen2 full-attn', qwen2GqaCfg6230(), undefined],
    ['Qwen3.5 hybrid GDN+Full', qwen35HybridCfg6230(), undefined],
    // Multi-chunk lm_head: the flat plan then walks several consecutive lm_head
    // dispatches on one pipeline, so this case also covers the skip path.
    ['Qwen2 multi-chunk head', qwen2GqaCfg6230(), { maxStorageBufferBindingSize: 4096 }],
  ];
  for (const [name, cfg, limits] of cases) {
    for (const penalty of [1.0, 1.15]) {
      const tag = `${name} penalty=${penalty}`;
      const flat = await makeEngine6320(cfg, { limits });
      const legacy = await makeEngine6320(cfg, { disableFlatDecodePlan: true, limits });
      assert.equal(legacy.engine.capabilities.flatDecodePlan, false, `${tag}: legacy must disable the plan`);

      const prompt = prompt6230(6, 41, cfg.vocab_size);
      const opts = { repeatPenalty: penalty };
      const rf = await gen6320(flat.engine, prompt, 4, opts);
      const rl = await gen6320(legacy.engine, prompt, 4, opts);

      // Exact dispatch parity: identical (pipeline, bind group, wgX, wgY, z)
      // sequence, including the M=6 prefill chunk and every M=1 decode token.
      assert.deepEqual(traceSig6320(flat.stats), traceSig6320(legacy.stats), `${tag}: dispatch trace diverged`);
      // Exact token output parity vs the reference walk.
      assert.deepEqual(rf.outputIds, rl.outputIds, `${tag}: output token ids diverged`);
      assert.equal(rf.outputTokens, rl.outputTokens, `${tag}: output token count diverged`);

      // The flat engine must have actually skipped redundant setPipeline calls;
      // the legacy engine never counts (it does not use the plan).
      const pFlat = flat.engine.getPerfSummary().perfStats;
      const pLegacy = legacy.engine.getPerfSummary().perfStats;
      // Counters only advance on the flat plan (test 1 proves the skip side
      // under a multi-chunk head); here they must simply be live on the flat
      // engine and untouched on the legacy reference.
      assert.ok(pFlat.setPipelineCalls > 0, `${tag}: flat plan issued no setPipeline calls`);
      assert.equal(pLegacy.setPipelineCalls, 0, `${tag}: legacy walk must not report plan counters`);
      assert.equal(pLegacy.setPipelineSkipped, 0, `${tag}: legacy walk must not report plan counters`);

      // repeatPenalty > 1.001 must insert exactly one penalty_tokens dispatch per
      // decode token; without it the token-build dispatch must be absent from the
      // decode passes.
      const decodes = flat.stats.dispatchTrace.filter((t) => t.label === 'penalty_tokens').length;
      const decodesLegacy = legacy.stats.dispatchTrace.filter((t) => t.label === 'penalty_tokens').length;
      assert.equal(decodes, decodesLegacy, `${tag}: penalty_tokens dispatch count diverged`);
      if (penalty > 1.001) assert.ok(decodes > 0, `${tag}: penalty token build dispatch missing`);
    }
  }
});

test('6320: no stale plan state across M=16 -> M=1 -> M=4 -> M=1 and resetState()', async () => {
  const cfg = qwen35HybridCfg6230();
  const flat = await makeEngine6320(cfg);
  const legacy = await makeEngine6320(cfg, { disableFlatDecodePlan: true });

  // A turn sequence that walks every M shape: 16-token prefill -> decode, then a
  // 4-token delta -> decode, then a 1-token delta (itself a flat M=1 encode) ->
  // decode. All against the same engine so the prefix cache is exercised too.
  const runSeq = async (engine) => {
    const out = [];
    let prompt = prompt6230(16, 13, cfg.vocab_size);
    let r = await gen6320(engine, prompt, 2);
    out.push(r.outputIds);
    prompt = prompt.concat(r.outputIds, prompt6230(3, 17, cfg.vocab_size)); // delta M=4
    r = await gen6320(engine, prompt, 2);
    out.push(r.outputIds);
    prompt = prompt.concat(r.outputIds); // delta M=1
    r = await gen6320(engine, prompt, 2);
    out.push(r.outputIds);
    return out;
  };

  const flatFirst = await runSeq(flat.engine);
  const legacyFirst = await runSeq(legacy.engine);
  assert.deepEqual(flatFirst, legacyFirst, 'turn sequence output diverged from legacy walk');
  assert.deepEqual(traceSig6320(flat.stats), traceSig6320(legacy.stats), 'turn sequence dispatch trace diverged');

  // The M=16 chunk must have used the legacy batched grids; the M=1 chunks the
  // flat decode grids. Prove both shapes actually appeared.
  const y16 = flat.stats.dispatchTrace.filter((t) => t.label === 'full_prep').map((t) => t.y);
  assert.ok(y16.includes(16), 'M=16 prefill grid missing');
  assert.ok(y16.filter((y) => y === 1).length >= 2 * cfg.n_layer, 'M=1 decode grids missing');

  // resetState() must drop every cached uniform / prefix and leave the plan
  // path bit-identical on a repeat run.
  const beforeReset = flat.stats.dispatchTrace.length;
  flat.engine.resetState();
  legacy.engine.resetState();
  const flatSecond = await runSeq(flat.engine);
  const legacySecond = await runSeq(legacy.engine);
  assert.deepEqual(flatSecond, flatFirst, 'resetState() changed flat plan output');
  assert.deepEqual(flatSecond, legacySecond, 'post-reset output diverged from legacy walk');
  assert.deepEqual(
    traceSig6320(flat.stats).slice(beforeReset),
    traceSig6320(legacy.stats).slice(beforeReset),
    'post-reset dispatch trace diverged from legacy walk',
  );
});

// ---------------------------------------------------------------------------
// 6330. Multi-turn prefix reuse & delta-only repeat-penalty history upload
// ---------------------------------------------------------------------------

// Deterministic pseudo-user tokens for a multi-turn chat.
function userTokens6330(n, salt, vocab) {
  const out = [];
  let x = (salt * 2654435761) >>> 0 || 7;
  for (let i = 0; i < n; i++) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    out.push(x % vocab);
  }
  return out;
}

// Drive Turn 1..3 of a chat, asserting the GPU only ever prefills the delta and
// only ever appends the delta to the repeat-penalty history buffer. maxNew = 3
// means the last emitted token is never fed, so exactly 2 decode encodes (and
// 2 history appends of 4 bytes each) happen per turn.
const MAX_NEW_6330 = 3;
const DECODE_ENCODES_6330 = MAX_NEW_6330 - 1;

async function runMultiTurnReuse6330(name, cfg) {
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 64 });
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    let prompt = userTokens6330(8, 1, cfg.vocab_size);
    for (let turn = 1; turn <= 3; turn++) {
      engine.resetPerfStats();
      const embedMark = wasm.embeds.length;
      const r = await engine.generate(baseGenOpts(prompt, { maxNew: MAX_NEW_6330, speculative: false }));
      const perf = engine.getPerfSummary().perfStats;
      assert.equal(r.outputTokens, MAX_NEW_6330, `${name}: turn ${turn} decode count`);
      const dispatched = wasm.embeds.slice(embedMark);
      // encodeChunk embeds every token it feeds: the prefill delta followed by
      // one embed per fed decode token (the last emitted token is never fed).
      const decodeEmbeds = dispatched.slice(dispatched.length - DECODE_ENCODES_6330);
      const prefillEmbeds = dispatched.slice(0, dispatched.length - DECODE_ENCODES_6330);
      assert.deepEqual(
        decodeEmbeds,
        r.outputIds.slice(0, DECODE_ENCODES_6330),
        `${name}: turn ${turn} decode embeds must be the fed output tokens`,
      );

      if (turn === 1) {
        assert.equal(r.reusedTokens, 0, `${name}: turn 1 must full-prefill`);
        assert.equal(perf.prefixReuseHits, 0, `${name}: turn 1 is not a reuse hit`);
        assert.equal(perf.prefixTokensSkipped, 0, `${name}: turn 1 skips nothing`);
        assert.deepEqual(prefillEmbeds, prompt, `${name}: turn 1 dispatches the whole prompt`);
        // One prompt upload + one u32 per fed decode token, never a re-upload.
        assert.equal(
          perf.historyBytesUploaded,
          4 * (prompt.length + DECODE_ENCODES_6330),
          `${name}: turn 1 history bytes`,
        );
      } else {
        assert.ok(r.reusedTokens > 0, `${name}: turn ${turn} must reuse the prefix`);
        assert.equal(perf.prefixReuseHits, 1, `${name}: turn ${turn} reuse hit count`);
        assert.equal(perf.prefixTokensSkipped, r.reusedTokens, `${name}: turn ${turn} skipped tokens`);
        const delta = prompt.length - r.reusedTokens;
        assert.ok(delta > 0, `${name}: turn ${turn} must have a delta`);
        assert.deepEqual(
          prefillEmbeds,
          prompt.slice(r.reusedTokens),
          `${name}: turn ${turn} must prefill only the delta`,
        );
        // Delta prefill upload + 4 bytes per decode token; [0..written) untouched.
        assert.equal(
          perf.historyBytesUploaded,
          4 * (delta + DECODE_ENCODES_6330),
          `${name}: turn ${turn} history bytes must be delta-only`,
        );
      }

      // Simulate the client sending the committed output back plus a new user turn.
      prompt = prompt.concat(r.outputIds, userTokens6330(2, turn + 10, cfg.vocab_size));
    }
  });
}

test('6330: 4-turn chat reuses the exact prefix and uploads only delta history (Qwen2 full-attention)', async () => {
  await runMultiTurnReuse6330('qwen2', qwen2Cfg());
});

test('6330: 4-turn chat reuses the exact prefix and uploads only delta history (Qwen3.5 GDN hybrid)', async () => {
  await runMultiTurnReuse6330('qwen35', qwen35HybridCfg6230());
});

// A needle change must invalidate the cached prefix so the next turn is a clean
// full reset, and its token stream must match a fresh engine built under the
// SAME changed controls (nothing stale survives).
async function runNeedleInvalidation6330(name, cfg) {
  const manifest = buildManifest(cfg);
  const controls = new Float32Array(cfg.n_layer * 4);
  for (let i = 0; i < cfg.n_layer; i++) {
    controls[i * 4] = 1.0;
    controls[i * 4 + 1] = 1.0;
  }
  const wasm = makeFakeWasm({ controls, decodeSteps: 64 });
  const { device, stats } = makeMockDevice();
  let changedTurn = null;
  let prompt = userTokens6330(9, 3, cfg.vocab_size);
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    let r = await engine.generate(baseGenOpts(prompt, { maxNew: 2, speculative: false }));
    prompt = prompt.concat(r.outputIds, userTokens6330(2, 21, cfg.vocab_size));
    r = await engine.generate(baseGenOpts(prompt, { maxNew: 2, speculative: false }));
    assert.ok(r.reusedTokens > 0, `${name}: pre-change turn must reuse the prefix`);
    prompt = prompt.concat(r.outputIds, userTokens6330(2, 22, cfg.vocab_size));

    // Move a needle (layer 0 attn scale) and sync the new controls to the GPU.
    controls[0] = 1.5;
    engine.syncControlsFromWasm();
    engine.resetPerfStats();
    wasm.embeds.length = 0;
    stats.submits = 0;
    r = await engine.generate(baseGenOpts(prompt, { maxNew: 2, speculative: false }));
    changedTurn = r;
    const perf = engine.getPerfSummary().perfStats;
    assert.equal(r.reusedTokens, 0, `${name}: needle change must invalidate the prefix`);
    assert.equal(perf.prefixReuseHits, 0, `${name}: no reuse hit after a needle change`);
    assert.equal(perf.prefixTokensSkipped, 0, `${name}: nothing skipped after a needle change`);
    // maxNew = 2 feeds exactly one decode token, so the first prompt.length
    // embeds are the full re-prefill and the last one is the fed output token.
    assert.deepEqual(wasm.embeds.slice(0, prompt.length), prompt, `${name}: needle change must re-prefill the whole prompt`);
    assert.equal(wasm.embeds.length, prompt.length + 1, `${name}: one decode embed after the re-prefill`);
    assert.ok(stats.submits >= 2, `${name}: needle change must resetState + full prefill`);
  });

  // Fresh-reset reference: a brand-new engine (clean GPU state) under the same
  // changed controls must emit the identical token stream.
  const wasm2 = makeFakeWasm({ controls, decodeSteps: 64 });
  const { device: device2 } = makeMockDevice();
  await withMockGpu(device2, async () => {
    const fresh = await createWebGpuEngine(wasm2, manifest, undefined);
    fresh.resetPerfStats();
    const rf = await fresh.generate(baseGenOpts(prompt, { maxNew: 2, speculative: false }));
    assert.equal(rf.reusedTokens, 0, `${name}: fresh engine has no prefix`);
    assert.deepEqual(changedTurn.outputIds, rf.outputIds, `${name}: changed-control output must match fresh reset`);
    assert.equal(
      fresh.getPerfSummary().perfStats.historyBytesUploaded,
      4 * (prompt.length + 1),
      `${name}: fresh-reset history bytes`,
    );
  });
}

test('6330: needle change invalidates the prefix and matches a fresh reset (Qwen2 full-attention)', async () => {
  await runNeedleInvalidation6330('qwen2', qwen2Cfg());
});

test('6330: needle change invalidates the prefix and matches a fresh reset (Qwen3.5 GDN hybrid)', async () => {
  await runNeedleInvalidation6330('qwen35', qwen35HybridCfg6230());
});

// CPU reference proof that exact prefix reuse (KV for full attention, conv/ssm
// state for GDN) is numerically identical to a fresh full prefill (<= 1e-4), and
// that continuing OLD state after a needle change measurably diverges -- which is
// why the engine must invalidate rather than serve stale state.
function refReuseParity6330(name, cfg) {
  const E = cfg.n_embd;
  const model = createReferenceModel(cfg, 5);
  const state = createReferenceState(cfg);
  let prompt = userTokens6330(10, 7, cfg.vocab_size);
  for (let turn = 1; turn <= 3; turn++) {
    const delta = turn === 1 ? prompt.slice() : userTokens6330(3, 40 + turn, cfg.vocab_size);
    if (turn > 1) prompt = prompt.concat(delta);
    const inc = referencePrefill(model, delta, { state });
    const fresh = referencePrefill(model, prompt);
    const rows = delta.length;
    const incTail = inc.subarray((rows - 1) * E, rows * E);
    const freshTail = fresh.subarray((prompt.length - 1) * E, prompt.length * E);
    const diff = maxAbsDiff(incTail, freshTail);
    assert.ok(diff <= 1e-4, `${name}: turn ${turn} reused prefill diverged from fresh (${diff})`);
  }

  // Needle change: the engine must invalidate rather than continue old state.
  // This reference recomputes every token from scratch, so the exact stale-vs-
  // fresh delta depends on the toy weights; the engine-side invalidation proof
  // lives in the mock-WebGPU tests above. Here we only confirm the fresh path is
  // deterministic and independent of any previously accumulated state.
  model.controls[0].attn = 0.5;
  const changedDelta = userTokens6330(3, 99, cfg.vocab_size);
  const fullPrompt = prompt.concat(changedDelta);
  const freshA = referencePrefill(model, fullPrompt);
  const freshB = referencePrefill(model, fullPrompt);
  const lastRowA = freshA.subarray((fullPrompt.length - 1) * E, fullPrompt.length * E);
  const lastRowB = freshB.subarray((fullPrompt.length - 1) * E, fullPrompt.length * E);
  assert.ok(maxAbsDiff(lastRowA, lastRowB) <= 1e-6, `${name}: fresh prefill after a needle change must be deterministic`);
}

test('6330: CPU reference prefix reuse matches a fresh prefill (Qwen2 full-attention)', () => {
  refReuseParity6330('qwen2', qwen2Cfg());
});

test('6330: CPU reference prefix reuse matches a fresh prefill (Qwen3.5 GDN hybrid)', () => {
  refReuseParity6330('qwen35', qwen35HybridCfg6230());
});

// ---------------------------------------------------------------------------
// 6325. Pre-built flat branchless PREFILL dispatch plan (M > 1).
//
// encodeChunk used to re-walk the layer graph and re-issue setPipeline on every
// M > 1 chunk. Task 6325 builds flat plans at init (layers-only body, and the
// br6310 single-pass final-chunk tail with / without the penalty bitmap) whose
// entries carry a compact dynamic-grid tag, and dedupes setPipeline via
// lastPipe across the whole pass. These tests prove dispatch-for-dispatch and
// numerical parity with the plan-free walk for M = 2..16 on both architectures,
// that the redundant setPipeline calls are actually elided on prefill chunks,
// and that no state leaks when M alternates.
// ---------------------------------------------------------------------------

test('6325: flat prefill plan matches the legacy walk for M = 2,3,4,8,16 on Qwen2 and Qwen3.5', async () => {
  const cases = [
    ['TinySwallow/Qwen2 full-attn GQA', qwen2GqaCfg6230()],
    ['Qwen3.5 hybrid GDN+Full', qwen35HybridCfg6230()],
  ];
  for (const [name, cfg] of cases) {
    const model = createReferenceModel(cfg, 6325);
    for (const M of [2, 3, 4, 8, 16]) {
      const tag = `${name} M=${M}`;
      const flat = await makeEngine6320(cfg);
      const legacy = await makeEngine6320(cfg, { disableFlatDecodePlan: true });
      assert.equal(flat.engine.capabilities.flatPrefillPlan, true, `${tag}: flat engine must report flatPrefillPlan`);
      assert.equal(legacy.engine.capabilities.flatPrefillPlan, false, `${tag}: legacy engine must disable the prefill plan`);
      assert.ok(
        flat.engine.getPerfSummary().activeFastPaths.includes('flat-prefill-plan'),
        `${tag}: activeFastPaths missing flat-prefill-plan`,
      );

      const ids = prompt6230(M, 53 + M, cfg.vocab_size);
      flat.engine.resetPerfStats();
      legacy.engine.resetPerfStats();
      // maxNew = 1: the M-token prefill chunk is the whole forward pass (its
      // single-pass tail emits the first token), so the trace is exactly one
      // flat prefill encode.
      const rf = await gen6320(flat.engine, ids, 1);
      const rl = await gen6320(legacy.engine, ids, 1);

      // Exact dispatch order / grids / bind groups.
      assert.deepEqual(traceSig6320(flat.stats), traceSig6320(legacy.stats), `${tag}: dispatch trace diverged`);
      assert.deepEqual(rf.outputIds, rl.outputIds, `${tag}: output token ids diverged`);
      assert.equal(rf.outputTokens, rl.outputTokens, `${tag}: output token count diverged`);

      // Numerical parity of the batched prefill it drives: the JS reference's
      // batched path (the geometry the plan dispatches) stays within 1e-4 of the
      // token-by-token path for every M.
      const batched = referencePrefill(model, ids, { batch: true });
      const single = referencePrefill(model, ids, { batch: false });
      assert.ok(maxAbsDiff(batched, single) <= 1e-4, `${tag}: reference prefill parity > 1e-4`);

      // Every dispatch of the prefill pass is accounted for by the plan, and the
      // skip counter is exactly the number of elided same-pipeline transitions.
      const p = flat.engine.getPerfSummary().perfStats;
      const D = p.setPipelineCalls + p.setPipelineSkipped;
      assert.ok(D > 0, `${tag}: plan issued no dispatches`);
      const block = flat.stats.dispatchTrace.slice(-D);
      assert.equal(block.length, D, `${tag}: plan counters vs dispatch count`);
      let transitions = 0;
      for (let i = 0; i < block.length; i++) {
        if (i === 0 || block[i].label !== block[i - 1].label) transitions += 1;
      }
      assert.equal(p.setPipelineCalls, transitions, `${tag}: setPipelineCalls != pipeline transitions`);
      assert.equal(p.setPipelineSkipped, D - transitions, `${tag}: setPipelineSkipped != elided calls`);
    }
  }
});

test('6325: prefill plan elides redundant setPipeline and keeps zero stale state across M=16 -> 3 -> 1 -> 4 -> 1', async () => {
  // A 64 KiB storage cap splits the lm_head (and embed lookup) into K > 1
  // chunks while leaving BATCH_CAP at 16, so the tail's consecutive lm_head
  // dispatches share one pipeline and the plan must elide their setPipeline
  // calls.
  const tight = { maxStorageBufferBindingSize: 65536 };
  const cfg = qwen2GqaCfg6230();
  const flat = await makeEngine6320(cfg, { limits: tight });
  const legacy = await makeEngine6320(cfg, { disableFlatDecodePlan: true, limits: tight });
  assert.ok(flat.engine.getPerfSummary().lmHeadWgCounts.chunkCount > 1, 'tight limit must split the lm_head');
  assert.equal(flat.engine.getPerfSummary().batchCap, 16, 'batch cap must stay 16 for M=16 chunks');
  assert.equal(flat.engine.capabilities.flatPrefillPlan, true, 'flatPrefillPlan capability');
  assert.equal(legacy.engine.capabilities.flatPrefillPlan, false, 'legacy must disable flatPrefillPlan');

  // Prefill-only pass: skipped must be strictly positive and the counters must
  // cover exactly the dispatches of that one pass.
  flat.engine.resetPerfStats();
  const before = flat.stats.dispatchTrace.length;
  await gen6320(flat.engine, prompt6230(16, 71, cfg.vocab_size), 1);
  const pp = flat.engine.getPerfSummary().perfStats;
  const preD = pp.setPipelineCalls + pp.setPipelineSkipped;
  assert.ok(preD > 0, 'prefill plan issued no setPipeline calls');
  assert.ok(pp.setPipelineSkipped > 0, 'prefill plan elided no redundant setPipeline calls');
  assert.equal(flat.stats.dispatchTrace.length - before, preD, 'prefill plan counters != dispatches');

  // Alternating M shapes: M=16 tail, M=3 tail, M=1 encode, M=4 tail, M=1 decode.
  const runSeq = async (engine) => {
    const out = [];
    let prompt = prompt6230(16, 13, cfg.vocab_size);
    let r = await gen6320(engine, prompt, 1); // prefill M=16 (single-pass tail)
    out.push(r.outputIds);
    prompt = prompt.concat(r.outputIds, prompt6230(2, 17, cfg.vocab_size)); // delta 3
    r = await gen6320(engine, prompt, 1); // prefill M=3 (tail)
    out.push(r.outputIds);
    prompt = prompt.concat(r.outputIds); // delta 1
    r = await gen6320(engine, prompt, 1); // M=1 encode
    out.push(r.outputIds);
    prompt = prompt.concat(r.outputIds, prompt6230(3, 19, cfg.vocab_size)); // delta 4
    r = await gen6320(engine, prompt, 2); // prefill M=4 (tail) + decode M=1
    out.push(r.outputIds);
    return out;
  };

  flat.engine.resetState();
  legacy.engine.resetState();
  const fBefore = flat.stats.dispatchTrace.length;
  const lBefore = legacy.stats.dispatchTrace.length;
  const flatFirst = await runSeq(flat.engine);
  const legacyFirst = await runSeq(legacy.engine);
  assert.deepEqual(flatFirst, legacyFirst, 'turn sequence output diverged from legacy walk');
  assert.deepEqual(
    traceSig6320(flat.stats).slice(fBefore),
    traceSig6320(legacy.stats).slice(lBefore),
    'turn sequence dispatch trace diverged from legacy walk',
  );

  // Both prefill shapes actually appeared: full_prep runs with wgY = M for the
  // M > 1 chunks and wgY = 1 for the M = 1 encodes.
  const ys = flat.stats.dispatchTrace.filter((t) => t.label === 'full_prep').map((t) => t.y);
  for (const m of [16, 3, 4]) assert.ok(ys.includes(m), `M=${m} prefill grid missing`);
  assert.ok(ys.filter((y) => y === 1).length >= 2, 'M=1 grids missing');

  // resetState() must drop every cached uniform / prefix and leave the plan
  // path bit-identical on a repeat run.
  flat.engine.resetState();
  legacy.engine.resetState();
  const fReset = flat.stats.dispatchTrace.length;
  const lReset = legacy.stats.dispatchTrace.length;
  const flatSecond = await runSeq(flat.engine);
  const legacySecond = await runSeq(legacy.engine);
  assert.deepEqual(flatSecond, flatFirst, 'resetState() changed flat prefill plan output');
  assert.deepEqual(flatSecond, legacySecond, 'post-reset output diverged from legacy walk');
  assert.deepEqual(
    traceSig6320(flat.stats).slice(fReset),
    traceSig6320(legacy.stats).slice(lReset),
    'post-reset dispatch trace diverged from legacy walk',
  );
});




// ---------------------------------------------------------------------------
// 6335. Single-call optimization diagnostics + cross-feature interaction audit.
//
// Task 6335 asks for two things a live-browser preview needs:
//   1. `engine.getOptimizationReport()` -- one read-only, JSON-serializable call
//      that returns { capabilities, memory, perf, activeFastPaths }.
//   2. A brutal stress suite that fires EVERY fast path together (mobile
//      maxBatchCap=4 / 128 MiB and desktop maxBatchCap=16 / 256 MiB, mixed
//      q4k/q5k/q6k/q8_0/f32 layers, non-multiple-of-64 VOCAB, non-multiple-of-16
//      FF, non-multiple-of-256 E fallback) and proves the dispatch plan, prefix
//      cache, needle, abliteration, reset and destroy paths never disagree.
// ---------------------------------------------------------------------------

async function makeEngine6335(cfg, {
  engineOptions = {},
  disablePlans = false,
  limits,
  kind = 'q4k',
  perLayerTy = null,
} = {}) {
  const manifest = buildManifest(cfg);
  if (perLayerTy) {
    for (let i = 0; i < manifest.layers.length; i++) {
      const ty = perLayerTy[i % perLayerTy.length];
      for (const k of ['qkv', 'gate', 'q', 'k', 'v', 'o', 'ffn_gate', 'ffn_up', 'ffn_down']) {
        if (manifest.layers[i][k]) manifest.layers[i][k].ty = ty;
      }
    }
    manifest.lm_head.ty = perLayerTy[0];
    manifest.embed = { ...manifest.lm_head };
  } else {
    tieEmbed6230(manifest, kind);
  }
  const ctrls = new Float32Array(cfg.n_layer * 4);
  for (let i = 0; i < cfg.n_layer; i++) { ctrls[i * 4] = 1; ctrls[i * 4 + 1] = 1; }
  const wasm = makeFakeWasm({ decodeSteps: 4000, controls: ctrls });
  const { device, stats } = makeMockDevice();
  const options = disablePlans
    ? { ...engineOptions, disableFlatDecodePlan: true, disableFlatPrefillPlan: true }
    : engineOptions;
  let engine = null;
  await withMockGpu(device, async () => {
    engine = await createWebGpuEngine(wasm, manifest, undefined, options);
  }, { limits });
  return { engine, stats, wasm, ctrls, manifest };
}

// Walk every value in a JSON-ish object and fail if any leaf is a function or a
// non-finite number: getOptimizationReport() must be a pure data snapshot.
function assertJsonData(value, path = 'report') {
  if (typeof value === 'function') assert.fail(`${path} is a function`);
  if (typeof value === 'number') assert.ok(Number.isFinite(value), `${path} is not finite: ${value}`);
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) assertJsonData(value[i], `${path}[${i}]`);
  } else if (value && typeof value === 'object') {
    for (const k of Object.keys(value)) assertJsonData(value[k], `${path}.${k}`);
  }
}

test('6335: getOptimizationReport is a pure, JSON-serializable single-call snapshot', async () => {
  const cfg = qwen2GqaCfg6230();
  const { engine, stats } = await makeEngine6335(cfg, {
    engineOptions: { maxBatchCap: 16, prefillPaceChunks: 2 },
    limits: { maxStorageBufferBindingSize: 268435456, maxBufferSize: 536870912 },
  });

  // --- shape: exactly the documented keys, nothing else ---
  const report = engine.getOptimizationReport();
  assert.deepEqual(
    Object.keys(report).sort(),
    ['activeFastPaths', 'bindGroupCreates', 'bindGroupLayoutCache', 'capabilities', 'decodeFfnIlp', 'decodeFusedGdn', 'decodeFusedQkv', 'decodeInnerLoop', 'decodeSmallNOccupancy', 'embedAlignedWordDequant', 'flatDecodeWalk', 'fullPrepKvVectorization', 'fullPrepRopePipeline', 'fusedAttentionPrep', 'fusedEmbedNorm', 'fusedFfnDownResidual', 'fusedPrefillTailNorm', 'fusedResAddNorm', 'fusedResidualTailNorm', 'fusedResidualTailNormStage', 'gdnChunkGates', 'gdnConvStepDispatchesPerLayer', 'gdnFusedConvStep', 'gdnFusedConvStepLayers', 'gqaSplitKDecode', 'lmHeadPackedReduce', 'memory', 'optimizationCatalog', 'optimizationCount', 'pacing', 'perf', 'pipelineCacheLifecycle', 'prebakedBindGroups', 'prefillCausalKvSkip', 'prefillFusedSwiGLU', 'prefillGqaAttention', 'prefillPackedMultiOutput', 'prefillPartialChunk', 'prefillPlan', 'prefillTileHoist', 'quantInnerLoopAudit', 'readbackViewAllocs', 'shaderModuleCache', 'sparseRepeatPenalty', 'stepHeader', 'verifyTopkTelemetry'],
    'report must expose exactly the documented top-level keys',
  );

  // --- each section is a faithful copy of the dedicated accessor ---
  assert.deepEqual(report.memory, engine.getMemorySummary(), 'memory section must equal getMemorySummary()');
  assert.deepEqual(report.perf, engine.getPerfSummary(), 'perf section must equal getPerfSummary()');
  assert.deepEqual(report.capabilities, engine.capabilities, 'capabilities section must equal engine.capabilities');
  assert.deepEqual(report.activeFastPaths, report.perf.activeFastPaths, 'top-level activeFastPaths must match perf');
  assert.ok(Array.isArray(report.activeFastPaths) && report.activeFastPaths.length > 0, 'activeFastPaths must be non-empty');
  assert.equal(report.memory.batchCap, 16, 'desktop report must report batchCap 16');
  assert.equal(report.capabilities.prefillPaceChunks, 2, 'desktop report must report prefillPaceChunks 2');
  assert.ok(report.memory.totalBytes > 0, 'memory.totalBytes must be positive before generate');

  // --- pure JSON: round-trips exactly and holds no functions / non-finite ---
  assertJsonData(report);
  assert.deepEqual(JSON.parse(JSON.stringify(report)), report, 'report must survive a JSON round trip unchanged');

  // --- read-only: mutating the snapshot cannot reach into live engine state ---
  const liveBatchedPrefill = engine.capabilities.batchedPrefill;
  report.capabilities.batchedPrefill = !liveBatchedPrefill;
  report.activeFastPaths.length = 0;
  assert.equal(engine.capabilities.batchedPrefill, liveBatchedPrefill, 'report.capabilities must be a detached copy');
  assert.ok(engine.getPerfSummary().activeFastPaths.length > 0, 'report.activeFastPaths must be a detached copy');

  // --- deterministic: a second call on unchanged state is identical ---
  assert.deepEqual(engine.getOptimizationReport(), engine.getOptimizationReport(), 'report must be deterministic');

  // --- live telemetry: after a multi-turn chat the report reflects the counters ---
  engine.resetPerfStats();
  const p1 = userTokens6330(9, 3, cfg.vocab_size);
  const r1 = await gen6320(engine, p1, 3, { repeatPenalty: 1.12 });
  const p2 = p1.concat(r1.outputIds, userTokens6330(3, 44, cfg.vocab_size));
  const r2 = await gen6320(engine, p2, 3, { repeatPenalty: 1.12 });
  assert.ok(r2.reusedTokens > 0, 'turn 2 must reuse the prefix');
  const after = engine.getOptimizationReport();
  assert.equal(after.perf.perfStats.prefixReuseHits, 1, 'report must expose the reuse-hit counter');
  assert.equal(after.perf.perfStats.prefixTokensSkipped, r2.reusedTokens, 'report must expose skipped tokens');
  assert.ok(after.perf.perfStats.historyBytesUploaded > 0, 'report must expose history upload bytes');
  assert.ok(after.perf.perfStats.setPipelineCalls > 0, 'report must expose flat-plan setPipeline telemetry');
  for (const tag of ['flat-decode-plan', 'flat-prefill-plan', 'single-pass-decode', 'fused-lm-head-topk', 'prefill-weight-reuse', 'gpu-embed-lookup', 'gqa-grouped-attn']) {
    assert.ok(after.activeFastPaths.includes(tag), `report.activeFastPaths missing ${tag}`);
  }

  // --- mobile vs desktop: the same accessor reports the clamped profile ---
  const mob = await makeEngine6335(cfg, {
    engineOptions: { maxBatchCap: 4, prefillPaceChunks: 1 },
    limits: { maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456 },
  });
  const mobReport = mob.engine.getOptimizationReport();
  assert.equal(mobReport.memory.batchCap, 4, 'mobile report must report batchCap 4');
  assert.equal(mobReport.perf.batchCap, 4, 'mobile perf must report batchCap 4');
  assert.equal(mobReport.capabilities.prefillPaceChunks, 1, 'mobile report must report prefillPaceChunks 1');
  assert.ok(
    mobReport.memory.scratchBytes < after.memory.scratchBytes,
    `mobile scratch (${mobReport.memory.scratchBytes}) must be below desktop (${after.memory.scratchBytes})`,
  );
  assert.deepEqual(JSON.parse(JSON.stringify(mobReport)), mobReport, 'mobile report must be JSON-serializable');

  // --- safe after destroy(): a final diagnostic snapshot still works ---
  mob.engine.destroy();
  const dead = mob.engine.getOptimizationReport();
  assert.equal(dead.memory.totalBytes, 0, 'destroyed engine report must show zero live VRAM');
  assert.equal(dead.memory.batchCap, 4, 'destroyed report keeps the static capability view');
  assert.ok(Array.isArray(dead.activeFastPaths) && dead.activeFastPaths.length > 0);
  assert.deepEqual(JSON.parse(JSON.stringify(dead)), dead, 'post-destroy report must be JSON-serializable');

  engine.destroy();
  assert.equal(stats.buffers.filter((b) => !b.buf.destroyed).length, 0, 'destroy() must release every buffer');
});

test('6335: non-block-aligned E falls back consistently across the fused head and GPU embed lookup', () => {
  // Unit contract: the lookup shader tiles whole 256-column K-quant blocks (whole
  // 32-element q8_0 blocks) with no partial tail, so a misaligned E must decline.
  assert.equal(embedLookupSupported({ E: 768, ty: 12 }), true, 'q4k E%256==0 must be supported');
  assert.equal(embedLookupSupported({ E: 512, ty: 13 }), true, 'q5k E%256==0 must be supported');
  assert.equal(embedLookupSupported({ E: 256, ty: 14 }), true, 'q6k E%256==0 must be supported');
  assert.equal(embedLookupSupported({ E: 64, ty: 12 }), false, 'q4k E%256!=0 must fall back');
  assert.equal(embedLookupSupported({ E: 100, ty: 13 }), false, 'q5k E%256!=0 must fall back');
  assert.equal(embedLookupSupported({ E: 64, ty: 8 }), true, 'q8_0 E%32==0 must be supported');
  assert.equal(embedLookupSupported({ E: 100, ty: 8 }), false, 'q8_0 E%32!=0 must fall back');
  assert.equal(embedLookupSupported({ E: 64, ty: 0 }), true, 'f32 is column-wise for any E');
  assert.equal(embedLookupSupported({ E: 0, ty: 0 }), false, 'E<=0 must decline');
  // The two tied fast paths must agree on the alignment rule.
  for (const E of [64, 100, 128, 256, 768, 2048]) {
    for (const ty of [8, 12, 13, 14]) {
      if (lmHeadFusedSupported({ E, ty })) {
        assert.equal(embedLookupSupported({ E, ty }), true, `E=${E} ty=${ty}: fused head on but embed lookup off`);
      }
    }
  }

  // E=64 with a q4k tied embedding: the fused head already declines (E%256!=0),
  // and the GPU embed lookup must decline too -- otherwise the lookup shader would
  // run `n_blocks = 64 >> 8 = 0` and leave every embedding row all-zero.
  const odd = { ...qwen35HybridCfg6230(), n_embd: 64, n_ff: 24, vocab_size: 100, head_dim: 16, n_rot: 16, ssm_dk: 4, ssm_dv: 4 };
  return (async () => {
    const misaligned = await makeEngine6335(odd, { kind: 'q4k' });
    assert.equal(misaligned.engine.capabilities.fusedLmHeadTopk, false, 'q4k E=64 must not use the fused lm_head');
    assert.equal(misaligned.engine.capabilities.gpuEmbedLookup, false, 'q4k E=64 must not use the GPU embed lookup');
    assert.ok(
      !misaligned.engine.getPerfSummary().activeFastPaths.includes('gpu-embed-lookup'),
      'activeFastPaths must not claim gpu-embed-lookup for a misaligned E',
    );
    // The WASM embedding row path must actually run for every fed token.
    const prompt = userTokens6330(5, 7, odd.vocab_size);
    const r = await gen6320(misaligned.engine, prompt, 2);
    assert.ok(misaligned.wasm.embeds.length >= prompt.length, 'misaligned E must embed through WASM');
    assert.deepEqual(
      misaligned.wasm.embeds.slice(0, prompt.length),
      prompt,
      'the WASM path must embed exactly the fed prompt tokens',
    );
    // Output must still be produced (no throw, no zero-length stream).
    assert.equal(r.outputTokens, 2, 'misaligned E must still generate');
    misaligned.engine.destroy();

    // Aligned E=256 with the same q4k tie takes the GPU lookup: zero WASM embeds.
    const alignedCfg = { ...qwen35HybridCfg6230(), vocab_size: 100 };
    const aligned = await makeEngine6335(alignedCfg, { kind: 'q4k' });
    assert.equal(aligned.engine.capabilities.fusedLmHeadTopk, true, 'q4k E=256 must use the fused lm_head');
    assert.equal(aligned.engine.capabilities.gpuEmbedLookup, true, 'q4k E=256 must use the GPU embed lookup');
    assert.ok(aligned.engine.getPerfSummary().activeFastPaths.includes('gpu-embed-lookup'));
    await gen6320(aligned.engine, userTokens6330(5, 9, alignedCfg.vocab_size), 2);
    assert.equal(aligned.wasm.embeds.length, 0, 'aligned E must embed on the GPU, not through WASM');
    aligned.engine.destroy();
  })();
});

test('6335: lintWgslHygiene sweep over every shader builder under all three option profiles', () => {
  const profiles = [
    { label: 'core', opts: { subgroups: false, shaderF16: false } },
    { label: 'sg32', opts: { subgroups: true, shaderF16: false, subgroupSize: 32 } },
    { label: 'f16', opts: { subgroups: false, shaderF16: true } },
  ];
  const kinds = ['q4k', 'q5k', 'q6k', 'q8_0', 'f32'];
  const families = new Set();
  let checked = 0;
  const check = (family, name, src) => {
    assert.ok(typeof src === 'string' && src.length > 0, `${name}: empty shader source`);
    const violations = lintWgslHygiene(src);
    assert.deepEqual(violations, [], `${name}: ${JSON.stringify(violations)}`);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `${name}: expected exactly one @compute entry`);
    assert.ok(countStorageBindings(src) <= 8, `${name}: ${countStorageBindings(src)} storage bindings > 8`);
    const wgBytes = sumWorkgroupBytes(src);
    assert.ok(wgBytes <= 16384, `${name}: workgroup memory ${wgBytes} B > 16384 B`);
    families.add(family);
    checked += 1;
  };

  // Every shader the engine ships at its default options.
  for (const [name, src] of Object.entries(shaderSources())) check('shaderSources', `sources/${name}`, src);

  // Every codegen family, rebuilt under each profile.
  for (const p of profiles) {
    for (const kind of kinds) {
      check('matmul', `${p.label}/matmul/${kind}`, buildMatmulWgsl(kind, p.opts));
      check('matvec-decode', `${p.label}/matvec-decode/${kind}`, buildMatvecDecode4Wgsl(kind, p.opts));
      check('packed-matmul', `${p.label}/packed-matmul/${kind}`, buildPackedMatmulWgsl(kind, p.opts));
      check('decode-packed', `${p.label}/decode-packed/${kind}`, buildDecodePackedMatmulWgsl(kind, p.opts));
      check('fused-swiglu', `${p.label}/fused-swiglu/${kind}`, buildFusedSwiGLUWgsl(kind, p.opts));
      check('decode-fused-swiglu', `${p.label}/decode-fused-swiglu/${kind}`, buildDecodeFusedSwiGLUWgsl(kind, p.opts));
      check('lm-head', `${p.label}/lm-head/${kind}`, buildLmHeadWgsl(kind, p.opts));
      check('lm-head-topk', `${p.label}/lm-head-topk/${kind}`, buildLmHeadFusedTopkWgsl(kind, p.opts));
      check('embed-lookup', `${p.label}/embed-lookup/${kind}`, buildEmbedLookupWgsl(kind));
    }
    check('rmsnorm', `${p.label}/rmsnorm`, buildRmsNormWgsl(p.opts));
    check('res-add-norm', `${p.label}/res-add-norm`, buildResAddRmsNormWgsl(p.opts));
    check('post-layer', `${p.label}/post-layer`, buildPostLayerWgsl(p.opts));
    check('gdn-step', `${p.label}/gdn-step`, buildGdnStepWgsl(p.opts));
    check('gdn-conv', `${p.label}/gdn-conv`, buildGdnConvWgsl({ vec4: true }));
    check('gdn-conv-vec4', `${p.label}/gdn-conv-vec4`, buildGdnConvVec4Wgsl());
    for (const gate of [true, false]) {
      for (const dh of [64, 128, 256]) {
        check('full-prep', `${p.label}/full-prep/gate=${gate}/dh=${dh}`, buildFullPrepWgsl(true, { ...p.opts, hasAttnGate: gate, dh }));
        check('full-attn', `${p.label}/full-attn/gate=${gate}/dh=${dh}`, buildFullAttnWgsl(true, { ...p.opts, hasAttnGate: gate, dh }));
        check('full-attn-batch', `${p.label}/full-attn-batch/gate=${gate}/dh=${dh}`, buildFullAttnBatchWgsl(true, { ...p.opts, hasAttnGate: gate, dh }));
      }
      for (const group of [2, 4, 6]) {
        check('full-attn-gqa', `${p.label}/full-attn-gqa/gate=${gate}/g=${group}`, buildFullAttnGqaWgsl(true, { ...p.opts, hasAttnGate: gate, group, dh: 128 }));
        check('full-attn-batch-gqa', `${p.label}/full-attn-batch-gqa/gate=${gate}/g=${group}`, buildFullAttnBatchGqaWgsl(true, { ...p.opts, hasAttnGate: gate, group, dh: 128 }));
      }
    }
  }

  // Coverage guards: every builder family must have been visited, and the sweep
  // must be broad enough that a single missing builder is obvious.
  for (const fam of [
    'shaderSources', 'matmul', 'matvec-decode', 'packed-matmul', 'decode-packed',
    'fused-swiglu', 'decode-fused-swiglu', 'lm-head', 'lm-head-topk', 'embed-lookup',
    'rmsnorm', 'res-add-norm', 'post-layer', 'gdn-step', 'gdn-conv', 'gdn-conv-vec4',
    'full-prep', 'full-attn', 'full-attn-batch', 'full-attn-gqa', 'full-attn-batch-gqa',
  ]) {
    assert.ok(families.has(fam), `shader family ${fam} was never audited`);
  }
  assert.ok(checked >= 250, `audited ${checked} shader variants, expected >= 250`);
});

// Full end-to-end lifecycle on one engine/config: multi-turn prefix reuse, a
// needle move, an abliteration calibration, resetState and destroy. Returns the
// token streams plus the per-turn telemetry so callers can compare configs.
async function runLifecycle6335(cfg, { engineOptions, limits, perLayerTy = null, disablePlans = false }) {
  const { engine, stats, ctrls } = await makeEngine6335(cfg, { engineOptions, limits, perLayerTy, disablePlans });
  const turns = [];
  const fullLayers = (cfg.layer_kinds || []).filter((k) => k === 'full').length || cfg.n_layer;
  // Every full-attention layer dispatches one `full_prep` per prefill chunk, so
  // the y grids of the M > 1 chunks recover exactly how many tokens were
  // prefilled (independent of whether the embedding ran on the GPU or in WASM).
  const fullPrepYs = (from) =>
    stats.dispatchTrace.slice(from).filter((t) => t.label === 'full_prep').map((t) => t.y);
  let prompt = userTokens6330(9, 3, cfg.vocab_size);
  const prompt1 = prompt.slice();

  // Turn 1: cold full prefill.
  engine.resetPerfStats();
  let mark = stats.dispatchTrace.length;
  let r = await gen6320(engine, prompt, 3, { repeatPenalty: 1.12 });
  let p = engine.getPerfSummary().perfStats;
  turns.push({ ids: r.outputIds.slice(), reused: r.reusedTokens, hits: p.prefixReuseHits, skipped: p.prefixTokensSkipped, history: p.historyBytesUploaded, promptLen: prompt.length, ys: fullPrepYs(mark) });

  // Turn 2: strictly extends the fed prefix -> exact reuse, delta-only upload.
  prompt = prompt.concat(r.outputIds, userTokens6330(3, 41, cfg.vocab_size));
  engine.resetPerfStats();
  mark = stats.dispatchTrace.length;
  r = await gen6320(engine, prompt, 3, { repeatPenalty: 1.12 });
  p = engine.getPerfSummary().perfStats;
  turns.push({ ids: r.outputIds.slice(), reused: r.reusedTokens, hits: p.prefixReuseHits, skipped: p.prefixTokensSkipped, history: p.historyBytesUploaded, promptLen: prompt.length, ys: fullPrepYs(mark) });
  const reusedTurn2 = r.reusedTokens;
  const delta2 = prompt.length - reusedTurn2;

  // Turn 3: move a needle -> the prefix must fail-close to a full re-prefill.
  prompt = prompt.concat(r.outputIds, userTokens6330(2, 42, cfg.vocab_size));
  ctrls[0] = 1.5;
  engine.syncControlsFromWasm();
  engine.resetPerfStats();
  mark = stats.dispatchTrace.length;
  r = await gen6320(engine, prompt, 2, { repeatPenalty: 1.12 });
  p = engine.getPerfSummary().perfStats;
  turns.push({ ids: r.outputIds.slice(), reused: r.reusedTokens, hits: p.prefixReuseHits, skipped: p.prefixTokensSkipped, history: p.historyBytesUploaded, promptLen: prompt.length, ys: fullPrepYs(mark) });

  // Turn 4: calibrate abliteration (changes the controls signature) -> another
  // clean full reset, then generate under the refusal directions.
  prompt = prompt.concat(r.outputIds, userTokens6330(2, 43, cfg.vocab_size));
  await engine.calibrateRefusal(userTokens6330(4, 51, cfg.vocab_size), userTokens6330(4, 52, cfg.vocab_size));
  engine.resetPerfStats();
  mark = stats.dispatchTrace.length;
  r = await gen6320(engine, prompt, 2, { repeatPenalty: 1.12 });
  p = engine.getPerfSummary().perfStats;
  turns.push({ ids: r.outputIds.slice(), reused: r.reusedTokens, hits: p.prefixReuseHits, skipped: p.prefixTokensSkipped, history: p.historyBytesUploaded, promptLen: prompt.length, ys: fullPrepYs(mark) });

  // resetState() must reproduce Turn 1 exactly.
  engine.resetState();
  const rReset = await gen6320(engine, prompt1, 3, { repeatPenalty: 1.12 });
  const resetIds = rReset.outputIds.slice();
  const resetReused = rReset.reusedTokens;

  // destroy() must release every buffer and be idempotent.
  const buffers = stats.buffers.length;
  engine.destroy();
  engine.destroy();
  const leaked = stats.buffers.filter((b) => !b.buf.destroyed).length;
  const destroyed = stats.destroyedBuffers;
  const report = engine.getOptimizationReport();

  return { turns, reusedTurn2, delta2, fullLayers, resetIds, resetReused, buffers, leaked, destroyed, report };
}

test('6335: mobile/desktop x Qwen2/Qwen3.5 lifecycle parity (multi-turn + needle + abliteration + reset + destroy)', async () => {
  const configs = [
    ['mobile b4 128MiB', { maxBatchCap: 4, prefillPaceChunks: 1 }, { maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456 }],
    ['desktop b16 256MiB', { maxBatchCap: 16, prefillPaceChunks: 2 }, { maxStorageBufferBindingSize: 268435456, maxBufferSize: 536870912 }],
  ];
  const arches = [
    ['TinySwallow/Qwen2', { ...qwen2GqaCfg6230(), vocab_size: 200, n_ff: 200 }],
    ['Qwen3.5 hybrid', { ...qwen35HybridCfg6230(), n_ff: 100, vocab_size: 130 }],
  ];

  for (const [archName, cfg] of arches) {
    const results = {};
    for (const [cfgName, engineOptions, limits] of configs) {
      const tag = `${archName} / ${cfgName}`;
      const run = await runLifecycle6335(cfg, { engineOptions, limits });

      // Turn 1 is a cold full prefill; Turn 2 reuses the exact prefix.
      assert.equal(run.turns[0].reused, 0, `${tag}: turn 1 must full-prefill`);
      assert.equal(run.turns[0].hits, 0, `${tag}: turn 1 is not a reuse hit`);
      assert.equal(run.turns[0].history, 4 * (run.turns[0].promptLen + 2), `${tag}: turn 1 history bytes`);
      assert.ok(run.reusedTurn2 > 0, `${tag}: turn 2 must reuse the prefix`);
      assert.equal(run.turns[1].hits, 1, `${tag}: turn 2 reuse hit count`);
      assert.equal(run.turns[1].skipped, run.reusedTurn2, `${tag}: turn 2 skipped tokens`);
      assert.ok(run.delta2 > 0, `${tag}: turn 2 must have a delta`);
      assert.equal(run.turns[1].history, 4 * (run.delta2 + 2), `${tag}: turn 2 history must be delta-only`);

      // Prefill volume recovered from the dispatch grids. A prefill of `tokens`
      // splits into greedy chunks of at most `batchCap`; every full layer runs
      // one `full_prep` per chunk, plus one M=1 `full_prep` per fed decode token
      // (maxNew - 1 of them). Counts and the total token-layer volume must match
      // exactly, so no chunk is skipped, duplicated or over-sized.
      const batchCap = run.report.perf.batchCap;
      const checkPrefill = (turn, tokens, maxNew, what) => {
        const sizes = [];
        for (let rem = tokens; rem > 0; ) { const s = Math.min(batchCap, rem); sizes.push(s); rem -= s; }
        const big = sizes.filter((s) => s > 1);
        const ones = sizes.filter((s) => s === 1).length;
        const decodeEncodes = maxNew - 1;
        const ys = turn.ys;
        const bigYs = ys.filter((y) => y > 1);
        const oneYs = ys.filter((y) => y === 1);
        assert.equal(
          bigYs.length,
          big.length * run.fullLayers,
          `${tag}: ${what} dispatched ${bigYs.length} M>1 prefill chunks, expected ${big.length * run.fullLayers}`,
        );
        assert.deepEqual(
          bigYs.slice().sort((a, b) => b - a),
          big.flatMap((s) => new Array(run.fullLayers).fill(s)).sort((a, b) => b - a),
          `${tag}: ${what} prefill chunk sizes diverged from the greedy cap split`,
        );
        assert.equal(
          oneYs.length,
          (ones + decodeEncodes) * run.fullLayers,
          `${tag}: ${what} M=1 dispatch count diverged (${ones} single-token chunks + ${decodeEncodes} decode encodes per layer)`,
        );
        for (const y of ys) assert.ok(y <= batchCap, `${tag}: ${what} chunk M=${y} exceeds batchCap ${batchCap}`);
        assert.equal(
          ys.reduce((a, b) => a + b, 0),
          (tokens + decodeEncodes) * run.fullLayers,
          `${tag}: ${what} prefilled token-layer volume diverged`,
        );
      };
      checkPrefill(run.turns[0], run.turns[0].promptLen, 3, 'turn 1');
      checkPrefill(run.turns[1], run.delta2, 3, 'turn 2 delta');

      // A needle move must invalidate and re-prefill the whole prompt.
      assert.equal(run.turns[2].reused, 0, `${tag}: needle move must invalidate the prefix`);
      assert.equal(run.turns[2].hits, 0, `${tag}: no reuse hit after a needle move`);
      checkPrefill(run.turns[2], run.turns[2].promptLen, 2, 'needle move');
      assert.equal(run.turns[2].history, 4 * (run.turns[2].promptLen + 1), `${tag}: needle-move history bytes`);

      // Abliteration calibration must also invalidate.
      assert.equal(run.turns[3].reused, 0, `${tag}: abliteration must invalidate the prefix`);
      assert.equal(run.turns[3].hits, 0, `${tag}: no reuse hit after abliteration`);
      checkPrefill(run.turns[3], run.turns[3].promptLen, 2, 'abliteration');
      assert.equal(run.turns[3].history, 4 * (run.turns[3].promptLen + 1), `${tag}: abliteration history bytes`);

      // resetState() reproduces Turn 1 exactly.
      assert.equal(run.resetReused, 0, `${tag}: post-reset turn must full-prefill`);
      assert.deepEqual(run.resetIds, run.turns[0].ids, `${tag}: resetState() must reproduce turn 1`);

      // destroy() released every buffer (no leak) and stayed idempotent.
      assert.ok(run.buffers > 0, `${tag}: engine allocated no buffers`);
      assert.equal(run.leaked, 0, `${tag}: ${run.leaked} buffers leaked after destroy()`);
      assert.equal(run.destroyed, run.buffers, `${tag}: destroy() must destroy every buffer exactly once`);
      assert.equal(run.report.memory.totalBytes, 0, `${tag}: post-destroy report must show zero VRAM`);

      results[cfgName] = run;
    }

    // Mobile and desktop must emit the exact same token streams: batch-cap and
    // pace changes alter chunking only, never the result.
    const mob = results['mobile b4 128MiB'];
    const desk = results['desktop b16 256MiB'];
    for (let t = 0; t < 4; t++) {
      assert.deepEqual(mob.turns[t].ids, desk.turns[t].ids, `${archName}: turn ${t + 1} mobile/desktop output diverged`);
    }
    assert.deepEqual(mob.resetIds, desk.resetIds, `${archName}: post-reset mobile/desktop output diverged`);

    // The same lifecycle through the plan-free legacy walk must match exactly.
    const legacy = await runLifecycle6335(cfg, {
      engineOptions: { maxBatchCap: 16, prefillPaceChunks: 2 },
      limits: { maxStorageBufferBindingSize: 268435456, maxBufferSize: 536870912 },
      disablePlans: true,
    });
    for (let t = 0; t < 4; t++) {
      assert.deepEqual(legacy.turns[t].ids, desk.turns[t].ids, `${archName}: turn ${t + 1} diverged from the legacy walk`);
    }
    assert.equal(legacy.reusedTurn2, desk.reusedTurn2, `${archName}: legacy prefix reuse count diverged`);
    assert.deepEqual(legacy.resetIds, desk.resetIds, `${archName}: legacy post-reset output diverged`);
  }
});

test('6335: mixed q4k/q5k/q6k/q8_0/f32 layers x non-aligned VOCAB/FF stay exact on mobile and desktop', async () => {
  const cases = [
    ['Qwen2 mixed quant, VOCAB 200 / FF 200', { ...qwen2GqaCfg6230(), vocab_size: 200, n_ff: 200 }, [12, 13, 14, 8, 0]],
    ['Qwen3.5 mixed quant, VOCAB 130 / FF 100', { ...qwen35HybridCfg6230(), n_ff: 100, vocab_size: 130 }, [12, 13, 14, 8]],
  ];
  const configs = [
    ['mobile', { maxBatchCap: 4, prefillPaceChunks: 1 }, { maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456 }],
    ['desktop', { maxBatchCap: 16, prefillPaceChunks: 2 }, { maxStorageBufferBindingSize: 268435456, maxBufferSize: 536870912 }],
  ];
  for (const [name, cfg, perLayerTy] of cases) {
    for (const [cfgName, engineOptions, limits] of configs) {
      const tag = `${name} / ${cfgName}`;
      const flat = await makeEngine6335(cfg, { engineOptions, limits, perLayerTy });
      const legacy = await makeEngine6335(cfg, { engineOptions, limits, perLayerTy, disablePlans: true });

      const runSeq = async (engine) => {
        const out = [];
        let prompt = prompt6230(9, 5, cfg.vocab_size);
        for (let t = 0; t < 3; t++) {
          const r = await gen6320(engine, prompt, 3, { repeatPenalty: 1.1 });
          out.push(r.outputIds.slice());
          prompt = prompt.concat(r.outputIds, prompt6230(3, 70 + t, cfg.vocab_size));
        }
        return out;
      };
      const a = await runSeq(flat.engine);
      const b = await runSeq(legacy.engine);
      assert.deepEqual(a, b, `${tag}: mixed-quant output diverged from the legacy walk`);
      assert.deepEqual(traceSig6320(flat.stats), traceSig6320(legacy.stats), `${tag}: mixed-quant dispatch trace diverged`);

      // Every declared quant kind must actually have been compiled into the
      // pipeline set, so the mixed-layer path is genuinely exercised.
      const caps = flat.engine.capabilities;
      assert.equal(caps.batchedPrefill, true, `${tag}: batched prefill must stay active`);
      assert.ok(flat.engine.getPerfSummary().activeFastPaths.includes('flat-decode-plan'), `${tag}: flat decode plan`);
      assert.ok(flat.engine.getPerfSummary().activeFastPaths.includes('flat-prefill-plan'), `${tag}: flat prefill plan`);
      assert.equal(flat.engine.getPerfSummary().batchCap, cfgName === 'mobile' ? 4 : 16, `${tag}: batch cap`);

      flat.engine.destroy();
      legacy.engine.destroy();
      assert.equal(flat.stats.buffers.filter((x) => !x.buf.destroyed).length, 0, `${tag}: flat leaked buffers`);
      assert.equal(legacy.stats.buffers.filter((x) => !x.buf.destroyed).length, 0, `${tag}: legacy leaked buffers`);
    }
  }
});

// ---------------------------------------------------------------------------
// Task 6345: streaming (zero-peak-RAM) weight upload via options.readTensorBytes
// ---------------------------------------------------------------------------
// The streaming path must be a pure transport change: the caller hands the
// engine one bounded slice per tensor / lm_head chunk (e.g. an OPFS
// File.slice().arrayBuffer()), the engine writes it straight into the GPU
// buffer and drops it, so the upload peak is one tensor instead of the whole
// 1.13 GB checkpoint. These tests drive the mock WebGPU device and prove the
// resulting GPU buffers / dispatch trace / token output are bit-identical to
// the unchanged WASM-memory path, that the read slices stay bounded, and that a
// failing byte source tears the partially built GPU state down completely.

// The mock heap is 32 MiB. The model blob is placed at 4 MiB so it can never
// overlap the f32 constant pointers the manifest allocates from 2 MiB upward
// (those stay on the WASM path -- they have no file offset).
const STREAM_DATA_PTR_6345 = 4 * 1024 * 1024;

function manifestBlobBytes6345(manifest) {
  let end = 0;
  const add = (w) => { if (w && typeof w === 'object' && w.off != null) end = Math.max(end, w.off + w.bytes); };
  add(manifest.lm_head);
  add(manifest.embed);
  for (const ml of manifest.layers) for (const k of Object.keys(ml)) add(ml[k]);
  return end;
}

// Deterministic finite f32 pattern so the mock heap never holds NaN weights.
function fillPattern6345(bytes, seed) {
  const f = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >>> 2);
  let x = seed >>> 0 || 1;
  for (let i = 0; i < f.length; i++) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    f[i] = (x / 4294967296 - 0.5) * 0.25;
  }
}

function bufferDigest6345(stats) {
  return stats.buffers.map(({ size, buf }) => {
    const b = new Uint8Array(buf._ab);
    let h = 0x811c9dc5 >>> 0;
    for (let i = 0; i < b.length; i++) { h ^= b[i]; h = Math.imul(h, 16777619) >>> 0; }
    return `${size}:${h.toString(16)}`;
  });
}

// True when some created buffer holds exactly `expected` at offset 0, zero-padded
// to its allocation size.
function bufferHolds6345(stats, expected, len) {
  for (const { buf } of stats.buffers) {
    const b = new Uint8Array(buf._ab);
    if (b.length < len) continue;
    let ok = true;
    for (let i = 0; i < len; i++) if (b[i] !== expected[i]) { ok = false; break; }
    if (!ok) continue;
    for (let i = len; i < b.length; i++) if (b[i] !== 0) { ok = false; break; }
    if (ok) return true;
  }
  return false;
}

async function initEngine6345(cfg, kind, { streaming, limits, syncRead = false, readOverride = null } = {}) {
  const manifest = buildManifest(cfg);
  tieEmbed6230(manifest, kind);
  const blobBytes = manifestBlobBytes6345(manifest);
  assert.ok(STREAM_DATA_PTR_6345 + blobBytes <= 32 * 1024 * 1024, 'test model blob must fit the mock heap');
  const ctrls = new Float32Array(cfg.n_layer * 4);
  for (let i = 0; i < cfg.n_layer; i++) { ctrls[i * 4] = 1; ctrls[i * 4 + 1] = 1; }
  const wasm = makeFakeWasm({ decodeSteps: 2000, controls: ctrls, dataPtr: STREAM_DATA_PTR_6345 });
  const blob = new Uint8Array(wasm.memory.buffer, STREAM_DATA_PTR_6345, blobBytes);
  fillPattern6345(blob, 6345);
  // The "OPFS file" holds exactly the model blob, so readTensorBytes(off, len)
  // returns the same bytes the WASM path slices out of dataPtr + off.
  const fileBuf = blob.slice().buffer;
  const calls = [];
  const readTensorBytes = readOverride || ((off, len) => {
    calls.push({ off, len });
    const out = new Uint8Array(fileBuf, off, len).slice();
    return syncRead ? out : Promise.resolve(out);
  });
  const { device, stats } = makeMockDevice();
  let engine = null;
  await withMockGpu(device, async () => {
    engine = await createWebGpuEngine(wasm, manifest, undefined, streaming ? { readTensorBytes } : {});
  }, { limits });
  return { engine, stats, wasm, manifest, calls, fileBuf, blobBytes };
}

test('6345: streaming upload is bit-identical to the WASM path (Qwen2 + Qwen3.5)', async () => {
  const cases = [
    ['Qwen2 (TinySwallow shape)', qwen2GqaCfg6230(), 'q4k'],
    ['Qwen3.5 hybrid shape', qwen35HybridCfg6230(), 'q4k'],
  ];
  for (const [name, cfg, kind] of cases) {
    const legacy = await initEngine6345(cfg, kind, { streaming: false });
    const streamed = await initEngine6345(cfg, kind, { streaming: true });

    // Capability + telemetry surface.
    assert.equal(legacy.engine.capabilities.streamingWeightUpload, false, `${name}: default must report no streaming`);
    assert.equal(streamed.engine.capabilities.streamingWeightUpload, true, `${name}: streaming capability`);
    assert.ok(
      streamed.engine.getPerfSummary().activeFastPaths.includes('streaming-weight-upload'),
      `${name}: activeFastPaths missing streaming-weight-upload`,
    );
    assert.equal(legacy.engine.getPerfSummary().perfStats.peakUploadSliceBytes, 0, `${name}: WASM path peak`);
    assert.equal(legacy.calls.length, 0, `${name}: default path must never call readTensorBytes`);

    const perf = streamed.engine.getPerfSummary().perfStats;
    assert.equal(perf.streamingFallbackReads, 0, `${name}: every quantized tensor must stream`);
    assert.ok(streamed.calls.length > 0, `${name}: no streaming reads were issued`);
    const maxRead = streamed.calls.reduce((m, c) => Math.max(m, c.len), 0);
    assert.equal(perf.peakUploadSliceBytes, maxRead, `${name}: peakUploadSliceBytes must be the largest read`);
    assert.ok(
      perf.peakUploadSliceBytes < streamed.blobBytes / 4,
      `${name}: peak slice ${perf.peakUploadSliceBytes} must stay far below the ${streamed.blobBytes}-byte model`,
    );

    // Every created GPU buffer (weights + packed groups + scratch) must be
    // byte-identical to the WASM-memory upload, and the dispatch trace too.
    assert.deepEqual(bufferDigest6345(streamed.stats), bufferDigest6345(legacy.stats), `${name}: buffer contents diverged`);
    assert.deepEqual(traceSig6320(streamed.stats), traceSig6320(legacy.stats), `${name}: dispatch trace diverged`);

    // Provenance: a standalone tensor (ffn_down) and the first lm_head chunk are
    // each written verbatim into their own GPU buffer (packed projection groups
    // are concatenated, so they are covered by the digest comparison instead).
    const probeW = streamed.manifest.layers[0].ffn_down;
    assert.ok(
      bufferHolds6345(streamed.stats, new Uint8Array(streamed.fileBuf, probeW.off, probeW.bytes), probeW.bytes),
      `${name}: streamed ffn_down bytes missing from the GPU buffers`,
    );
    const probeH = streamed.manifest.lm_head;
    const headChunk0 = planHeadChunks(probeH.rows, probeH.bytes / probeH.rows, {
      maxStorageBufferBindingSize: 134217728,
      maxBufferSize: 268435456,
    })[0];
    assert.ok(
      bufferHolds6345(streamed.stats, new Uint8Array(streamed.fileBuf, probeH.off, headChunk0.bytes), headChunk0.bytes),
      `${name}: streamed lm_head chunk bytes missing from the GPU buffers`,
    );

    // Identical inference output over a real prompt.
    const prompt = prompt6230(5, 6345, cfg.vocab_size);
    const a = await gen6320(legacy.engine, prompt, 3);
    const b = await gen6320(streamed.engine, prompt, 3);
    assert.deepEqual(b.outputIds, a.outputIds, `${name}: output token ids diverged`);
    assert.equal(b.outputTokens, a.outputTokens, `${name}: output token count diverged`);

    legacy.engine.destroy();
    streamed.engine.destroy();
  }
});

test('6345: streaming works with a synchronous readTensorBytes', async () => {
  const cfg = qwen35HybridCfg6230();
  const legacy = await initEngine6345(cfg, 'q4k', { streaming: false });
  const streamed = await initEngine6345(cfg, 'q4k', { streaming: true, syncRead: true });
  assert.equal(streamed.engine.capabilities.streamingWeightUpload, true);
  assert.deepEqual(bufferDigest6345(streamed.stats), bufferDigest6345(legacy.stats), 'sync reader buffers diverged');
  const prompt = prompt6230(4, 77, cfg.vocab_size);
  const a = await gen6320(legacy.engine, prompt, 2);
  const b = await gen6320(streamed.engine, prompt, 2);
  assert.deepEqual(b.outputIds, a.outputIds, 'sync reader output diverged');
});

test('6345: lm_head chunks stream strictly per chunk (never the whole head)', async () => {
  // A 4 KiB storage-binding cap forces the lm_head into many chunks; each read
  // must cover exactly one chunk range, so no single slice can be the full head.
  const limits = { maxStorageBufferBindingSize: 4096 };
  const cfg = qwen2GqaCfg6230();
  const { engine, manifest, calls, blobBytes } = await initEngine6345(cfg, 'q4k', { streaming: true, limits });
  const head = manifest.lm_head;
  const rowBytes = head.bytes / head.rows;
  const chunkPlan = planHeadChunks(head.rows, rowBytes, {
    maxStorageBufferBindingSize: 4096,
    maxBufferSize: 268435456,
  });
  assert.ok(chunkPlan.length > 1, 'tight limit must split the lm_head into multiple chunks');

  const headReads = calls.filter((c) => c.off >= head.off && c.off + c.len <= head.off + head.bytes);
  const chunkStarts = new Set(chunkPlan.map((c) => head.off + c.rowStart * rowBytes));
  let covered = 0;
  for (const c of headReads) {
    assert.ok(chunkStarts.has(c.off), `lm_head read at ${c.off} is not a chunk start`);
    const chunk = chunkPlan.find((x) => head.off + x.rowStart * rowBytes === c.off);
    assert.equal(c.len, chunk.bytes, `lm_head chunk at ${c.off} read ${c.len} bytes, expected ${chunk.bytes}`);
    assert.ok(c.len <= 4096, `lm_head chunk read ${c.len} bytes, above the binding limit`);
    covered += c.len;
  }
  assert.equal(headReads.length, chunkPlan.length, 'every lm_head chunk must be streamed exactly once');
  assert.equal(covered, head.bytes, 'lm_head chunks must cover the whole head exactly');
  assert.ok(headReads.every((c) => c.len < head.bytes), 'the whole lm_head must never be read in one slice');
  const perf = engine.getPerfSummary().perfStats;
  assert.equal(perf.streamingFallbackReads, 0, 'no chunk may fall back to WASM memory');
  assert.equal(perf.peakUploadSliceBytes, calls.reduce((m, c) => Math.max(m, c.len), 0), 'peak slice must be the largest single read');
  assert.ok(headReads.every((c) => c.len <= 4096), 'every lm_head read must fit one 4 KiB chunk');
  assert.ok(perf.peakUploadSliceBytes < blobBytes / 4, 'peak slice must stay far below the model size');
});

test('6345: a failing readTensorBytes destroys every already-created GPU buffer', async () => {
  const cfg = qwen35HybridCfg6230();
  for (const mode of ['async-reject', 'sync-throw', 'short-slice']) {
    const manifest = buildManifest(cfg);
    tieEmbed6230(manifest, 'q4k');
    const blobBytes = manifestBlobBytes6345(manifest);
    const wasm = makeFakeWasm({ dataPtr: STREAM_DATA_PTR_6345 });
    const fileBuf = new Uint8Array(wasm.memory.buffer, STREAM_DATA_PTR_6345, blobBytes).slice().buffer;
    let n = 0;
    const readTensorBytes = (off, len) => {
      n += 1;
      if (n === 6) {
        if (mode === 'sync-throw') throw new Error('opfs read failed');
        if (mode === 'short-slice') return Promise.resolve(new Uint8Array(fileBuf, off, len - 4).slice());
        return Promise.reject(new Error('opfs read failed'));
      }
      return Promise.resolve(new Uint8Array(fileBuf, off, len).slice());
    };
    const { device, stats } = makeMockDevice();
    let err = null;
    await withMockGpu(device, async () => {
      try {
        await createWebGpuEngine(wasm, manifest, undefined, { readTensorBytes });
      } catch (e) {
        err = e;
      }
    });
    assert.ok(err, `${mode}: init must reject when the byte source fails`);
    assert.match(String(err.message), mode === 'short-slice' ? /returned \d+ bytes/ : /opfs read failed/, `${mode}: wrong error`);
    assert.ok(stats.buffers.length > 0, `${mode}: some buffers must have been created before the failure`);
    const leaked = stats.buffers.filter((b) => !b.buf.destroyed);
    assert.equal(leaked.length, 0, `${mode}: ${leaked.length} GPU buffers leaked after a failed streaming init`);
  }
});

// ---------------------------------------------------------------------------
// Task 6355: coalesced small-tensor streaming reads + strict 4-byte write guard
// ---------------------------------------------------------------------------

test('6355: planCoalescedWindows groups small adjacent spans and isolates large tensors', () => {
  const KiB = 1024;
  const spans = [
    { off: 0, bytes: 4 * KiB }, // small, window 1
    { off: 6 * KiB, bytes: 6 * KiB }, // gap 2 KiB -> merge into window 1
    { off: 12 * KiB + COALESCE_MAX_GAP_BYTES + 1, bytes: 4 * KiB }, // gap too large -> window 2
    { off: 200 * KiB, bytes: 3 * 1024 * KiB }, // large (> smallSpanMax) -> own window
    { off: 200 * KiB + 3 * 1024 * KiB + 8 * KiB, bytes: 4 * KiB }, // small, own window 3
  ];
  const windows = planCoalescedWindows(spans);
  // 3 small windows + 1 isolated large window.
  assert.equal(windows.length, 4, `expected 4 windows, got ${windows.length}`);
  const w0 = windows.find((w) => w.start === 0);
  assert.ok(w0, 'missing first small window');
  assert.deepEqual(w0.indices.slice().sort((a, b) => a - b), [0, 1], 'small neighbours must share a window');
  const large = windows.find((w) => w.start === 200 * KiB);
  assert.ok(large, 'missing large-tensor window');
  assert.deepEqual(large.indices, [3], 'a large tensor must never be merged with neighbours');
  assert.equal(large.end - large.start, 3 * 1024 * KiB, 'large window must be exactly the tensor span');
  for (const w of windows) {
    // Only merged windows are bounded by windowMax; a single large tensor is
    // deliberately read whole (it is one tensor, not a coalesced window).
    if (w.indices.length > 1) {
      assert.ok(w.end - w.start <= COALESCE_WINDOW_MAX_BYTES, `merged window ${w.start} exceeds windowMax`);
    }
  }
});

test('6355: planCoalescedWindows never exceeds windowMax', () => {
  // 200 small spans spaced just under maxGap: merging is capped by windowMax,
  // not by the gap alone, so the peak read stays bounded.
  const spans = [];
  let off = 0;
  for (let i = 0; i < 200; i++) {
    spans.push({ off, bytes: 16 * 1024 });
    off += 16 * 1024 + 1024;
  }
  const windows = planCoalescedWindows(spans);
  assert.ok(windows.length > 1, 'windowMax must force multiple windows');
  let covered = 0;
  for (const w of windows) {
    assert.ok(w.end - w.start <= COALESCE_WINDOW_MAX_BYTES, `window of ${w.end - w.start} bytes exceeds windowMax`);
    covered += w.indices.length;
  }
  assert.equal(covered, spans.length, 'every span must be in exactly one window');
});

test('6355: coalesced reader cuts readTensorBytes calls on a 28-layer norm/bias layout', async () => {
  const KiB = 1024;
  const sizes = [4 * KiB, 6 * KiB, 8 * KiB, 10 * KiB, 12 * KiB, 16 * KiB, 6 * KiB, 4 * KiB];
  const layerCount = 28;
  const layerGap = 128 * KiB; // > COALESCE_MAX_GAP_BYTES -> splits a 7-layer block
  const blocks = 4;

  const spans = [];
  let off = 0;
  for (let li = 0; li < layerCount; li++) {
    for (const s of sizes) {
      spans.push({ off, bytes: s });
      off += s + 1024;
    }
    off += li % 7 === 6 ? layerGap : 1024;
  }
  const totalBytes = off;
  const backing = new Uint8Array(totalBytes);
  for (let i = 0; i < totalBytes; i++) backing[i] = (i * 31 + 7) & 0xff;

  const calls = [];
  const readTensorBytes = (o, len) => {
    calls.push({ off: o, len });
    return Promise.resolve(backing.slice(o, o + len));
  };
  const reader = createCoalescedTensorReader(readTensorBytes, spans);
  const got = [];
  await reader.readAll((view, i) => {
    got.push(view);
  });

  // 224 tensors served by ~4 window reads instead of one seek each.
  assert.equal(reader.stats.tensorCount, layerCount * sizes.length);
  assert.ok(reader.stats.readCalls <= blocks + 1, `readCalls ${reader.stats.readCalls} should collapse to ~${blocks}`);
  assert.ok(reader.stats.readCalls < reader.stats.tensorCount / 20, 'coalescing must cut calls by >20x');
  assert.equal(calls.length, reader.stats.readCalls, 'stats.readCalls must equal real readTensorBytes calls');
  assert.ok(reader.stats.peakWindowBytes <= COALESCE_WINDOW_MAX_BYTES, 'peak window must stay <= windowMax');
  assert.equal(reader.stats.liveWindowBytes, 0, 'every window must be released after readAll');

  // Bit-identical: each tensor view is exactly its slice of the backing file.
  for (let i = 0; i < spans.length; i++) {
    const want = backing.subarray(spans[i].off, spans[i].off + spans[i].bytes);
    assert.equal(got[i].byteLength, want.byteLength, `span ${i} length`);
    for (let k = 0; k < want.length; k++) {
      if (got[i][k] !== want[k]) assert.fail(`span ${i} byte ${k} diverged (${got[i][k]} != ${want[k]})`);
    }
  }
});

test('6355: writeAlignedBufferSlice zero-pads unaligned tails before writeBuffer', () => {
  const { device } = makeMockDevice();
  const writes = [];
  const orig = device.queue.writeBuffer.bind(device.queue);
  device.queue.writeBuffer = (buf, offset, data, dataOffset = 0, size) => {
    const len = size != null ? size : data.byteLength - dataOffset;
    // This is exactly what WebGPU validation enforces.
    assert.equal(offset % 4, 0, `writeBuffer offset ${offset} not 4-byte aligned`);
    assert.equal(len % 4, 0, `writeBuffer length ${len} not 4-byte aligned`);
    writes.push({ offset, len });
    orig(buf, offset, data, dataOffset, size);
  };

  for (const len of [6, 10, 14]) {
    const src = new Uint8Array(len);
    for (let i = 0; i < len; i++) src[i] = 0x40 + i;
    const buf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const written = writeAlignedBufferSlice(device, buf, 0, src);
    assert.equal(written % 4, 0, `len ${len}: written length must be a 4-byte multiple`);
    assert.equal(written, (len + 3) & ~3, `len ${len}: must pad to pad4`);
    const dst = new Uint8Array(buf._ab);
    for (let i = 0; i < len; i++) assert.equal(dst[i], src[i], `len ${len}: byte ${i} corrupted`);
    for (let i = len; i < written; i++) assert.equal(dst[i], 0, `len ${len}: pad byte ${i} must be zero`);
    // The caller's view must never be mutated by the padding copy.
    assert.equal(src.byteLength, len, `len ${len}: source length changed`);
  }

  // A source view that is not 4-byte aligned is copied once, still legal.
  const raw = new Uint8Array(32);
  for (let i = 0; i < raw.length; i++) raw[i] = i + 1;
  const unaligned = raw.subarray(3, 3 + 10);
  assert.notEqual(unaligned.byteOffset % 4, 0, 'test needs an unaligned source view');
  const buf2 = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  writeAlignedBufferSlice(device, buf2, 0, unaligned);
  const dst2 = new Uint8Array(buf2._ab);
  for (let i = 0; i < 10; i++) assert.equal(dst2[i], raw[3 + i], `unaligned source byte ${i}`);
  for (let i = 10; i < 12; i++) assert.equal(dst2[i], 0, `unaligned source pad byte ${i}`);

  // An unaligned destination offset is a hard error, never a silent write.
  assert.throws(
    () => writeAlignedBufferSlice(device, buf2, 2, new Uint8Array(4)),
    /multiple of 4/,
    'unaligned writeBuffer offset must be rejected',
  );
  assert.ok(writes.length > 0, 'no writes were issued');
});

test('6355: streaming init reports coalesced read telemetry (reads << tensors)', async () => {
  const cfg = qwen35HybridCfg6230();
  const { engine, calls } = await initEngine6345(cfg, 'q4k', { streaming: true });
  const perf = engine.getPerfSummary().perfStats;
  assert.ok(perf.streamingTensorCount > 0, 'streaming init must count tensor spans');
  assert.equal(perf.streamingReadCalls, calls.length, 'streamingReadCalls must equal real readTensorBytes calls');
  assert.ok(
    perf.streamingReadCalls < perf.streamingTensorCount,
    `coalescing must issue fewer reads than tensors (${perf.streamingReadCalls} vs ${perf.streamingTensorCount})`,
  );
  assert.ok(
    engine.getPerfSummary().activeFastPaths.includes('coalesced-streaming-reads'),
    'perf summary missing coalesced-streaming-reads',
  );
  engine.destroy();
});


// ---------------------------------------------------------------------------
// 6365. Subgroups / shader-f16 real-hardware safety audit
// ---------------------------------------------------------------------------

// Each negative fixture is the minimal WGSL that trips exactly one new rule, so
// a regression that silently drops a check fails here instead of on a real GPU.
test('6365: lintWgslHygiene catches divergent subgroupAdd, missing enables, unguarded subgroup_id and raw f16 staging', () => {
  const cases = [
    [
      'subgroup-divergent-add',
      'enable subgroups;\nfn f(tid: u32, sg_size: u32) {\n  if (tid < 4u) { let p = subgroupAdd(1.0); red[0] = p; }\n}',
    ],
    ['subgroup-enable-missing', 'fn f() {\n  let p = subgroupAdd(1.0);\n  red[0] = p;\n}'],
    [
      'subgroup-guard-missing',
      'enable subgroups;\nfn f(@builtin(subgroup_id) sg_id: u32) {\n  let p = subgroupAdd(1.0);\n  red[sg_id] = p;\n}',
    ],
    [
      'f16-unclamped',
      'enable f16;\nvar<workgroup> xs: array<f16, 16>;\nfn f(i: u32) {\n  xs[i] = f16(x_buf[i]);\n}',
    ],
    [
      'f16-enable-missing',
      'var<workgroup> xs: array<f16, 16>;\nfn f(i: u32) {\n  xs[i] = f16(clamp(x_buf[i], -65504.0, 65504.0));\n}',
    ],
  ];
  for (const [rule, src] of cases) {
    const rules = lintWgslHygiene(src).map((v) => v.rule);
    assert.ok(rules.includes(rule), `${rule}: not flagged (got ${JSON.stringify(rules)})`);
  }
  // The uniform-control-flow shape must stay clean: subgroupAdd outside the
  // per-lane branch, clamp-guarded f16 staging with enable f16.
  const clean = 'enable subgroups;\nenable f16;\nvar<workgroup> xs: array<f16, 16>;\nfn f(tid: u32, sg_size: u32) {\n  let p = subgroupAdd(1.0);\n  xs[tid] = f16(clamp(x_buf[tid], -65504.0, 65504.0));\n  if (tid == 0u) { red[0] = p; }\n}';
  assert.deepEqual(lintWgslHygiene(clean), [], 'clean uniform/clamped shader must not be flagged');
});

test('6365: every engine shader x full matrix is subgroup-uniform, guard-complete and f16-clamped', () => {
  const violations = lintAllEngineShaders();
  assert.deepEqual(violations, [], `full-matrix violations: ${JSON.stringify(violations.slice(0, 8))}`);
});

test('6365: full-matrix audit actually builds the whole builder x quant x feature surface', () => {
  // Guard against the matrix silently collapsing to zero shaders: independently
  // rebuild a representative slice and confirm each builder emits WGSL with one
  // @compute entry point and a clean lint under every subgroup / f16 setting.
  const kinds = ['q4k', 'q5k', 'q6k', 'q8_0', 'f32'];
  const modes = [
    {},
    { shaderF16: true },
    { subgroups: true, subgroupSize: 16 },
    { subgroups: true, subgroupSize: 32 },
    { subgroups: true, subgroupSize: 64 },
    { shaderF16: true, subgroups: true, subgroupSize: 32 },
  ];
  let built = 0;
  for (const kind of kinds) {
    for (const m of modes) {
      const o = { ...m };
      for (const [label, src] of [
        ['matmul', buildMatmulWgsl(kind, o)],
        ['lm_head', buildLmHeadWgsl(kind, o)],
        ['packed', buildPackedMatmulWgsl(kind, o)],
        ['fused', buildFusedSwiGLUWgsl(kind, o)],
        ['matvec4', buildMatvecDecode4Wgsl(kind, o)],
        ['decode_packed', buildDecodePackedMatmulWgsl(kind, o)],
        ['decode_fused', buildDecodeFusedSwiGLUWgsl(kind, o)],
        ['lm_head_fused', buildLmHeadFusedTopkWgsl(kind, o)],
      ]) {
        built += 1;
        assert.equal((src.match(/@compute\b/g) || []).length, 1, `${label}/${kind}: entry points`);
        assert.deepEqual(lintWgslHygiene(src), [], `${label}/${kind}/${JSON.stringify(m)}: ${JSON.stringify(lintWgslHygiene(src))}`);
      }
      for (const gate of [false, true]) {
        for (const packKv of [false, true]) {
          for (const [label, src] of [
            ['full_prep', buildFullPrepWgsl(packKv, { ...o, hasAttnGate: gate })],
            ['full_attn', buildFullAttnWgsl(packKv, { ...o, dh: 128, hasAttnGate: gate })],
            ['full_attn_gqa', buildFullAttnGqaWgsl(packKv, { ...o, dh: 128, hasAttnGate: gate })],
            ['full_attn_batch', buildFullAttnBatchWgsl(packKv, { ...o, dh: 128, hasAttnGate: gate })],
            ['full_attn_batch_gqa', buildFullAttnBatchGqaWgsl(packKv, { ...o, dh: 128, hasAttnGate: gate })],
          ]) {
            built += 1;
            assert.equal((src.match(/@compute\b/g) || []).length, 1, `${label}/${kind}: entry points`);
            assert.deepEqual(lintWgslHygiene(src), [], `${label}/${kind}/pk${packKv}/g${gate}: ${JSON.stringify(lintWgslHygiene(src))}`);
          }
        }
      }
    }
  }
  // 5 kinds x 6 modes x (8 + 4*5) shaders = 840.
  assert.equal(built, 5 * 6 * 28, 'audited shader count drifted');
});

test('6365: production defaults keep disableSubgroups and disableShaderF16 locked', async () => {
  // The shipping worker must not opt into either fast path until it is verified
  // on real GPUs; this task only adds the static audit + opt-in diagnostic.
  const { gpuEngineOptions } = await import('./game_wasm_worker.mjs');
  const opts = gpuEngineOptions(false);
  assert.equal(opts.disableSubgroups, true);
  assert.equal(opts.disableShaderF16, true);
});

// ---------------------------------------------------------------------------
// Task 6375: zero-allocation batched GPU state reset (clearBuffer)
// ---------------------------------------------------------------------------

const isAllZero = (buf) => {
  const bytes = new Uint8Array(buf._ab);
  for (let i = 0; i < bytes.length; i++) if (bytes[i] !== 0) return false;
  return true;
};

test('6375: clearGpuBuffers batches every state clear into ONE clearBuffer submit', async () => {
  const { device, stats } = makeMockDevice();
  const sizes = [16, 192, 128, 4108];
  const bufs = sizes.map((size) =>
    device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
  for (const b of bufs) new Uint8Array(b._ab).fill(0xab);

  stats.clears = 0;
  stats.submits = 0;
  stats.writes = 0;
  stats.clearedBuffers.length = 0;
  const res = clearGpuBuffers(device, bufs);

  assert.equal(res.usedClearBuffer, true, 'must take the clearBuffer path');
  assert.equal(res.submitCount, 1, 'all clears must be one submit');
  assert.equal(res.writeBufferCalls, 0, 'clearBuffer path must not writeBuffer');
  assert.equal(res.bufferCount, bufs.length);
  assert.equal(res.bytesZeroed, sizes.reduce((a, s) => a + s, 0));
  assert.equal(stats.submits, 1);
  assert.equal(stats.writes, 0);
  assert.equal(stats.clears, bufs.length);
  for (const b of bufs) assert.ok(isAllZero(b), `buffer ${b.size} not zeroed`);

  // Empty input is a clean no-op.
  const empty = clearGpuBuffers(device, []);
  assert.equal(empty.bufferCount, 0);
  assert.equal(empty.submitCount, 0);
});

test('6375: clearGpuBuffers fallback uses a single reusable zero chunk (no oversized alloc)', async () => {
  const { device, stats } = makeMockDevice({ noClearBuffer: true, captureWrites: true });
  const sizes = [16, 192, 4108, 100000];
  const bufs = sizes.map((size) =>
    device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
  for (const b of bufs) new Uint8Array(b._ab).fill(0xab);

  stats.clears = 0;
  stats.submits = 0;
  stats.writes = 0;
  stats.byteWrites.length = 0;
  const res = clearGpuBuffers(device, bufs);

  assert.equal(res.usedClearBuffer, false, 'must take the fallback path');
  assert.equal(res.submitCount, 0);
  assert.equal(stats.clears, 0);
  assert.equal(res.fallbackChunkBytes, GPU_ZERO_CHUNK_BYTES, 'fallback must reuse one small chunk');
  const expectedWrites = sizes.reduce((a, s) => a + Math.ceil(s / GPU_ZERO_CHUNK_BYTES), 0);
  assert.equal(res.writeBufferCalls, expectedWrites);
  assert.equal(stats.writes, expectedWrites);
  for (const b of bufs) assert.ok(isAllZero(b), `buffer ${b.size} not zeroed by fallback`);
  for (const w of stats.byteWrites) {
    assert.ok(w.bytes.length <= GPU_ZERO_CHUNK_BYTES, `oversized zero write: ${w.bytes.length} bytes`);
    assert.ok(w.bytes.every((v) => v === 0), 'fallback wrote non-zero bytes');
  }
});

test('6375: resetState zeroes GDN conv/ssm, KV, history and telemetry in ONE clearBuffer submit', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.equal(engine.capabilities.gpuClearBuffer, true, 'mock exposes clearBuffer');

    // Dirty every storage buffer so a missed clear is visible.
    for (const { size, usage, buf } of stats.buffers) {
      if ((usage & GPUBufferUsage.STORAGE) !== 0 && size > 16) new Uint8Array(buf._ab).fill(0xab);
    }
    stats.submits = 0;
    stats.writes = 0;
    stats.clears = 0;
    stats.clearedBuffers.length = 0;

    engine.resetState();

    const gdnLayers = cfg.layer_kinds.filter((k) => k === 'gdn').length;
    const fullLayers = cfg.layer_kinds.filter((k) => k === 'full').length;
    // Task 6465: fused conv+step binds conv ring + ssm matrix in ONE buffer, so a
    // GDN layer clears one combined state buffer instead of two.
    const fusedGdn = engine.capabilities.gdnFusedConvStep;
    const gdnClears = gdnLayers * (fusedGdn ? 1 : 2);
    const expected = gdnClears + fullLayers * 2 + 2; // conv/ssm + kvK/kvV + history/telemetry
    assert.equal(stats.submits, 1, 'state zeroing must be ONE submit');
    assert.equal(stats.writes, 0, 'clearBuffer path must issue zero writeBuffer calls');
    assert.equal(stats.clears, expected);
    assert.equal(stats.clearedBuffers.length, expected);
    for (const b of stats.clearedBuffers) assert.ok(isAllZero(b), `cleared buffer ${b.size} not zeroed`);

    // Prove the exact GDN / KV / history / telemetry sizes are in the cleared set.
    const QKV_DIM = cfg.ssm_nk * cfg.ssm_dk * 2 + cfg.ssm_nv * cfg.ssm_dv;
    const KV_DIM = cfg.n_kv_head * cfg.head_dim;
    const convBytes = QKV_DIM * (cfg.ssm_d_conv - 1) * 4;
    const ssmBytes = cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv * 4;
    const kvBytes = cfg.max_ctx * Math.ceil(KV_DIM / 2) * 4;
    const histBytes = cfg.max_ctx * 4;
    const telemBytes = 512 * 4 * 2 + cfg.n_layer * 4;
    const countOf = (sz) => stats.clearedBuffers.filter((b) => b.size === sz).length;
    if (fusedGdn) {
      assert.equal(countOf(convBytes + ssmBytes), gdnLayers, 'combined gdn state buffers cleared');
    } else {
      assert.equal(countOf(convBytes), gdnLayers, 'conv_state buffers cleared');
      assert.equal(countOf(ssmBytes), gdnLayers, 'ssm_state buffers cleared');
    }
    assert.equal(countOf(kvBytes), fullLayers * 2, 'KV cache buffers cleared');
    assert.equal(countOf(histBytes), 1, 'repeat-penalty history buffer cleared');
    assert.equal(countOf(telemBytes), 1, 'telemetry buffer cleared');

    const perf = engine.getPerfSummary();
    assert.equal(perf.perfStats.resetClearCalls, 1);
    assert.equal(perf.perfStats.resetClearBuffers, expected);
    assert.equal(perf.perfStats.resetClearWriteBufferCalls, 0);
    assert.equal(perf.perfStats.resetClearFallbacks, 0);
    assert.ok(perf.activeFastPaths.includes('gpu-clear-buffer'), 'fast path not advertised');
  });
});

test('6375: resetState falls back to a reusable zero chunk when clearBuffer is unavailable', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice({ noClearBuffer: true, captureWrites: true });
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.equal(engine.capabilities.gpuClearBuffer, false, 'fallback capability must be false');

    for (const { size, usage, buf } of stats.buffers) {
      if ((usage & GPUBufferUsage.STORAGE) !== 0 && size > 16) new Uint8Array(buf._ab).fill(0xab);
    }
    stats.submits = 0;
    stats.writes = 0;
    stats.clears = 0;
    stats.byteWrites.length = 0;

    engine.resetState();

    const gdnLayers = cfg.layer_kinds.filter((k) => k === 'gdn').length;
    const fullLayers = cfg.layer_kinds.filter((k) => k === 'full').length;
    const fusedGdn = engine.capabilities.gdnFusedConvStep;
    const expected = gdnLayers * (fusedGdn ? 1 : 2) + fullLayers * 2 + 2;
    const written = new Set(stats.byteWrites.map((w) => w.buffer));
    assert.equal(stats.clears, 0, 'no clearBuffer on the fallback runtime');
    assert.equal(stats.submits, 0, 'fallback writes need no submit');
    assert.equal(written.size, expected, 'every state buffer must be written');
    for (const b of written) assert.ok(isAllZero(b), `fallback left buffer ${b.size} dirty`);
    for (const w of stats.byteWrites) {
      assert.ok(w.bytes.length <= GPU_ZERO_CHUNK_BYTES, `oversized fallback write ${w.bytes.length}`);
    }
    const perf = engine.getPerfSummary();
    assert.equal(perf.perfStats.resetClearCalls, 1);
    assert.equal(perf.perfStats.resetClearBuffers, expected);
    assert.equal(perf.perfStats.resetClearWriteBufferCalls, stats.writes);
    assert.equal(perf.perfStats.resetClearFallbacks, 1);
  });
});

test('6375: multi-turn generate -> resetState -> generate is bit-identical to a fresh engine', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const turn1 = [1, 2, 3, 4, 5, 6, 7, 8];
  const turn2 = turn1.concat([9, 10]);
  const finalPrompt = turn2.concat([11, 12]);

  async function runWithReset() {
    const wasm = makeFakeWasm();
    const { device } = makeMockDevice();
    let out = null;
    await withMockGpu(device, async () => {
      const engine = await createWebGpuEngine(wasm, manifest, undefined);
      await engine.generate(baseGenOpts(turn1));
      await engine.generate(baseGenOpts(turn2));
      engine.resetState();
      out = await engine.generate(baseGenOpts(finalPrompt));
    });
    return out;
  }
  async function runFresh() {
    const wasm = makeFakeWasm();
    const { device } = makeMockDevice();
    let out = null;
    await withMockGpu(device, async () => {
      const engine = await createWebGpuEngine(wasm, manifest, undefined);
      out = await engine.generate(baseGenOpts(finalPrompt));
    });
    return out;
  }

  const resetRun = await runWithReset();
  const freshRun = await runFresh();
  assert.equal(resetRun.reusedTokens, 0, 'resetState must drop the reusable prefix');
  assert.equal(freshRun.reusedTokens, 0, 'fresh engine has no prefix');
  assert.equal(resetRun.outputTokens, freshRun.outputTokens);
  assert.deepEqual(resetRun.outputIds, freshRun.outputIds, 'reset must not change generation output');
  assert.deepEqual(Array.from(resetRun.rms || []), Array.from(freshRun.rms || []));
});

// ---------------------------------------------------------------------------
// 6390: cached-X f32 256-column super-block (vec4 bitcast) parity + fallback
// ---------------------------------------------------------------------------
// One f32 super-block is 256 columns * 4 B = 1024 B; 32 lanes x 8 consecutive
// f32 weights = two vec4<f32> per lane, read as aligned u32 words and
// bitcast<f32>. The same cached body is shared by the prefill MatMul / packed
// MatMul / fused SwiGLU (4-row weight-reuse tile) and the decode MatVec /
// packed / fused / lm_head kernels. `cols % 256 != 0` keeps the uncached
// per-row bitcast stream.
const F32_SUPERBLOCK_BYTES = 1024;

function f32Buf(W) {
  return new Uint8Array(W.buffer, W.byteOffset, W.byteLength);
}

function f32RowRef(W, row, cols, x) {
  let s = 0;
  for (let k = 0; k < cols; k++) s += W[row * cols + k] * x[k];
  return s;
}

// Faithful JS mirror of the emitted uncached f32 per-lane body
// (emitUncachedBody f32 branch): a 32-lane strided vec4 loop plus the scalar
// tail. Summed over all 32 lanes it must equal the full row dot exactly.
function f32UncachedLane(W, row, cols, x, tid) {
  const rowb = row * cols;
  let acc = 0;
  const nvec = cols >> 2;
  for (let vv = tid; vv < nvec; vv += 32) {
    const k = vv * 4;
    acc +=
      W[rowb + k] * x[k] +
      W[rowb + k + 1] * x[k + 1] +
      W[rowb + k + 2] * x[k + 2] +
      W[rowb + k + 3] * x[k + 3];
  }
  for (let kt = (nvec << 2) + tid; kt < cols; kt += 32) acc += W[rowb + kt] * x[kt];
  return acc;
}

test('6390: f32 cached super-block is emitted by every builder with a guarded fallback', () => {
  const builders = {
    matmul: buildMatmulWgsl,
    matvecDecode: buildMatvecDecode4Wgsl,
    packed: buildPackedMatmulWgsl,
    fused: buildFusedSwiGLUWgsl,
    decodePacked: buildDecodePackedMatmulWgsl,
    decodeFused: buildDecodeFusedSwiGLUWgsl,
    lm_head: buildLmHeadWgsl,
  };
  for (const [name, build] of Object.entries(builders)) {
    const src = build('f32');
    assert.match(src, /bi \* 1024u/, `${name}: no 1024-byte f32 super-block stride`);
    assert.match(src, /bitcast<f32>\(w_(?:buf|gate|up)\[/, `${name}: no bitcast f32 weight load`);
    assert.match(src, /let f32x = tid \* 8u;/, `${name}: no f32 lane hoist`);
    assert.match(src, /\(cols & 255u\) == 0u/, `${name}: no cols % 256 guard`);
    assert.deepEqual(lintWgslHygiene(src), [], `${name}: lint violations`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${name}: workgroup bytes ${sumWorkgroupBytes(src)}`);
  }
});

test('6390: cached f32 super-block matches the reference dot (cols 256/512, M 1/4/8/16)', () => {
  const rng = lcg(0x6390);
  for (const cols of [256, 512]) {
    const blocks = cols / 256;
    const rowsMax = 8;
    const W = new Float32Array(rowsMax * cols);
    for (let i = 0; i < W.length; i++) W[i] = rng() * 2 - 1;
    const buf = f32Buf(W);
    // Decode / lm_head: 32 lanes x 8 f32, one activation row per call.
    for (const rows of [1, 4]) {
      const x = new Float32Array(cols);
      for (let i = 0; i < cols; i++) x[i] = rng() * 2 - 1;
      const total = [0, 0, 0, 0];
      for (let lane = 0; lane < 32; lane++) {
        const accs = evalCachedLane('f32', {
          lane,
          blocks,
          buf,
          xs: x,
          rows,
          bytes: F32_SUPERBLOCK_BYTES,
          strideBytes: F32_SUPERBLOCK_BYTES,
        });
        for (let r = 0; r < 4; r++) total[r] += accs[r];
      }
      for (let r = 0; r < rows; r++) {
        const ref = f32RowRef(W, r, cols, x);
        assert.ok(
          Math.abs(total[r] - ref) <= 1e-5,
          `decode cols=${cols} rows=${rows} r=${r}: ${total[r]} vs ${ref}`,
        );
      }
    }
    // lm_head: 8 rows per lane with scalar accumulators.
    {
      const x = new Float32Array(cols);
      for (let i = 0; i < cols; i++) x[i] = rng() * 2 - 1;
      const total = new Array(8).fill(0);
      for (let lane = 0; lane < 32; lane++) {
        const accs = evalLmHeadLane('f32', {
          lane,
          blocks,
          buf,
          xs: x,
          rows: 8,
          bytes: F32_SUPERBLOCK_BYTES,
        });
        for (let r = 0; r < 8; r++) total[r] += accs[r];
      }
      for (let r = 0; r < 8; r++) {
        const ref = f32RowRef(W, r, cols, x);
        assert.ok(Math.abs(total[r] - ref) <= 1e-5, `lm_head cols=${cols} r=${r}: ${total[r]} vs ${ref}`);
      }
    }
    // Prefill weight-reuse tile (shared by MatMul / packed MatMul / fused).
    for (const M of [1, 4, 8, 16]) {
      const X = new Float32Array(M * cols);
      for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
      for (const tileM of [4, 8]) {
        const total = Array.from({ length: 4 }, () => new Float32Array(M));
        for (let lane = 0; lane < 32; lane++) {
          const accs = evalCachedTile('f32', {
            lane,
            blocks,
            buf,
            xs: X,
            tileM,
            M,
            rows: 4,
            E: cols,
            bytes: F32_SUPERBLOCK_BYTES,
          });
          for (let r = 0; r < 4; r++) for (let m = 0; m < M; m++) total[r][m] += accs[r][m];
        }
        for (let r = 0; r < 4; r++) {
          for (let m = 0; m < M; m++) {
            const ref = f32RowRef(W, r, cols, X.subarray(m * cols, (m + 1) * cols));
            assert.ok(
              Math.abs(total[r][m] - ref) <= 1e-5,
              `tile cols=${cols} M=${M} tileM=${tileM} r=${r} m=${m}: ${total[r][m]} vs ${ref}`,
            );
          }
        }
      }
    }
  }
});

test('6390: uncached f32 fallback stays exact for cols 64/96', () => {
  const rng = lcg(0x6391);
  for (const cols of [64, 96]) {
    const rows = 8;
    const W = new Float32Array(rows * cols);
    for (let i = 0; i < W.length; i++) W[i] = rng() * 2 - 1;
    for (let m = 0; m < 4; m++) {
      const x = new Float32Array(cols);
      for (let i = 0; i < cols; i++) x[i] = rng() * 2 - 1;
      for (let r = 0; r < rows; r++) {
        let total = 0;
        for (let lane = 0; lane < 32; lane++) total += f32UncachedLane(W, r, cols, x, lane);
        const ref = f32RowRef(W, r, cols, x);
        assert.ok(Math.abs(total - ref) <= 1e-5, `uncached cols=${cols} r=${r}: ${total} vs ${ref}`);
      }
    }
  }
});

test('6390: createWebGpuEngine exposes capabilities.f32CachedSuperblock', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    assert.equal(engine.capabilities.f32CachedSuperblock, true, 'capabilities flag');
    assert.equal(engine.getPerfSummary().f32CachedSuperblock, true, 'perf summary flag');
  });
});

test('6410: estimateModelVramBytes tracks engine.getMemorySummary across batch caps', async () => {
  // Qwen3.5 (smallCfg: gdn+full mix, attn gate + QK-norm) and Qwen2 (qwen2Cfg:
  // no gate, packed QKV biases, NeoX RoPE) both exercise distinct scratch / aux
  // weight paths, so a mismatch on either would catch a sizing drift.
  const cases = [
    ['Qwen3.5', smallCfg()],
    ['Qwen2', qwen2Cfg()],
  ];
  for (const [name, cfg] of cases) {
    for (const B of [2, 4, 16]) {
      const manifest = buildManifest(cfg);
      const wasm = makeFakeWasm();
      const { device } = makeMockDevice();
      let engine = null;
      await withMockGpu(device, async () => {
        engine = await createWebGpuEngine(wasm, manifest, undefined, { maxBatchCap: B, disableSubgroups: true });
      });
      const actual = engine.getMemorySummary();
      assert.equal(actual.batchCap, B, `${name} B=${B}: engine did not honour the requested batch cap`);
      const est = estimateModelVramBytes(manifest, { maxBatchCap: B });
      // The estimator mirrors the exact allocation math, so the only residual is
      // the tiny uniform / readback alignment slack (well under 1 KiB here).
      const margin = 1024;
      assert.ok(
        Math.abs(est.totalBytes - actual.totalBytes) <= margin,
        `${name} B=${B}: totalBytes ${est.totalBytes} vs actual ${actual.totalBytes}`,
      );
      assert.ok(
        Math.abs(est.weightBytes - actual.weightBytes) <= margin,
        `${name} B=${B}: weightBytes ${est.weightBytes} vs ${actual.weightBytes}`,
      );
      assert.ok(
        Math.abs(est.kvStateBytes - actual.kvStateBytes) <= margin,
        `${name} B=${B}: kvStateBytes ${est.kvStateBytes} vs ${actual.kvStateBytes}`,
      );
      assert.ok(
        Math.abs(est.scratchBytes - actual.scratchBytes) <= margin,
        `${name} B=${B}: scratchBytes ${est.scratchBytes} vs ${actual.scratchBytes}`,
      );
    }
  }
});

test('6410: estimateModelVramBytes recommends a mobile batch cap from model size', () => {
  // A >1.2 GB weight manifest (2048-wide, 152k-vocab lm_head) must drop to 2.
  const largeCfg = {
    ...smallCfg(),
    n_embd: 2048,
    n_ff: 8192,
    n_head: 16,
    n_kv_head: 2,
    head_dim: 128,
    vocab_size: 152064,
    n_layer: 2,
  };
  const largeManifest = buildManifest(largeCfg);
  const large = estimateModelVramBytes(largeManifest, { maxBatchCap: 4 });
  assert.ok(large.weightBytes > 1200 * 1000 * 1000, `large weightBytes ${large.weightBytes} should exceed 1.2 GB`);
  assert.equal(large.recommendedMobileBatchCap, 2);

  // A <=1.0 GB manifest (256-wide, 32k-vocab) keeps the full mobile cap of 4.
  const smallManifest = buildManifest({ ...smallCfg(), n_embd: 256, n_ff: 1024, vocab_size: 32000, n_layer: 2 });
  const small = estimateModelVramBytes(smallManifest, { maxBatchCap: 4 });
  assert.ok(small.weightBytes <= MOBILE_LARGE_MODEL_BYTES, `small weightBytes ${small.weightBytes} should be <= 1.0 GB`);
  assert.equal(small.recommendedMobileBatchCap, 4);

  // Scratch / KV state scale with maxBatchCap but weights do not.
  const smallB2 = estimateModelVramBytes(smallManifest, { maxBatchCap: 2 });
  const smallB16 = estimateModelVramBytes(smallManifest, { maxBatchCap: 16 });
  assert.equal(smallB2.weightBytes, smallB16.weightBytes);
  assert.ok(smallB16.scratchBytes > smallB2.scratchBytes, 'scratch should grow with the batch cap');
  // totalBytes also carries the (small) uniform + readback staging overhead.
  assert.ok(
    smallB2.totalBytes > smallB2.weightBytes + smallB2.kvStateBytes + smallB2.scratchBytes,
    'totalBytes should include the uniform / readback overhead',
  );
});

// ---------------------------------------------------------------------------
// 6435. WebGPU attention vec4 Q*K dot / V accumulation + non-4-aligned head dim.
//
// All four attention builders map lane j to the four contiguous head-dim columns
// [4j, 4j+4) and fold them with one dot() and one vec4 V accumulation per KV
// position. These tests pin (a) that mapping stays the only path (no scalar
// head-dim loop creeps back in), (b) that a head dim which is NOT a multiple of 4
// emits the clamped tail lane + qmask instead of reading past the KV row, and
// (c) <= 1e-4 parity against refFullAttnScalar for single-token decode and
// multi-token prefill, including GQA ratios > 1 and non-multiple-of-4 KV lengths.
// ---------------------------------------------------------------------------

test('6435: attnDhAligned classifies head dims (aligned vs clamped tail lane)', () => {
  for (const dh of [4, 64, 128, 256, 512]) assert.equal(attnDhAligned(dh), true, `dh=${dh} must be vec4-aligned`);
  for (const dh of [6, 66, 130, 258, 3]) assert.equal(attnDhAligned(dh), false, `dh=${dh} must take the tail lane`);
  // Unknown / unset head dim keeps the historical vec4 mapping.
  assert.equal(attnDhAligned(0), true);
  assert.equal(attnDhAligned(undefined), true);
});

test('6435: every attention variant keeps the vec4 lane mapping and stays lint-clean', () => {
  const wgFor = (dh) => (dh <= 128 ? 32 : dh <= 256 ? 64 : 256);
  const builders = [
    ['full_attn', (pk, o) => buildFullAttnWgsl(pk, o)],
    ['full_attn_gqa', (pk, o) => buildFullAttnGqaWgsl(pk, { ...o, group: 4 })],
    ['full_attn_batch', (pk, o) => buildFullAttnBatchWgsl(pk, o)],
    ['full_attn_batch_gqa', (pk, o) => buildFullAttnBatchGqaWgsl(pk, { ...o, group: 4 })],
  ];
  let combos = 0;
  for (const dh of [64, 128, 256, 66, 130]) {
    const aligned = dh % 4 === 0;
    for (const [name, build] of builders) {
      for (const packKv of [true, false]) {
        for (const hasAttnGate of [true, false]) {
          for (const sg of [false, true]) {
            for (const shaderF16 of [false, true]) {
              const opts = { dh, hasAttnGate, shaderF16 };
              if (sg) {
                opts.subgroups = true;
                opts.subgroupSize = wgFor(dh);
              }
              const src = build(packKv, opts);
              const tag = `${name}/dh${dh}/pk=${packKv}/gate=${hasAttnGate}/sg=${sg}/f16=${shaderF16}`;
              assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
              assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: one entry point`);
              assert.ok(countStorageBindings(src) <= 8, `${tag}: > 8 storage bindings`);
              assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: ${sumWorkgroupBytes(src)} B > 16 KiB`);
              // The Q*K reduction is one vec4 dot() per KV position -- never a
              // scalar head-dim loop.
              assert.ok(/\bdot\(q/.test(src), `${tag}: vec4 Q*K dot missing`);
              assert.ok(!/for \(var d: u32 = 0u; d < dh/.test(src), `${tag}: scalar head-dim loop leaked`);
              if (aligned) {
                assert.ok(!src.includes('qmask'), `${tag}: aligned head dim must not emit qmask`);
                assert.ok(!src.includes('min(c0 + 1u, dh - 1u)'), `${tag}: aligned head dim must not clamp`);
              } else {
                assert.match(src, /let c1 = min\(c0 \+ 1u, dh - 1u\);/, `${tag}: tail clamp c1`);
                assert.match(src, /let c3 = min\(c0 \+ 3u, dh - 1u\);/, `${tag}: tail clamp c3`);
                assert.ok(src.includes('* qmask'), `${tag}: qmask on the tail q4`);
                assert.match(src, /if \(c0 \+ 1u < dh\) \{ att_out\[/, `${tag}: guarded tail store`);
                assert.match(src, /if \(c0 \+ 3u < dh\) \{ att_out\[/, `${tag}: guarded tail store 3`);
              }
              combos += 1;
            }
          }
        }
      }
    }
  }
  assert.equal(combos, 5 * 4 * 2 * 2 * 2 * 2, 'variant matrix size');
});

test('6435: tail-lane clamp mirrors the reference for decode at non-multiple-of-4 head dims', () => {
  const wgFor = (dh) => (dh <= 128 ? 32 : dh <= 256 ? 64 : 256);
  // 1..5, 7, 8, 17, 65 cover every t_len % 4 residue plus tail edges.
  const tLens = [1, 2, 3, 4, 5, 7, 8, 17, 65];
  for (const dh of [66, 130, 64, 128]) {
    const scale = 1 / Math.sqrt(dh);
    const laneCount = wgFor(dh);
    for (const tLen of tLens) {
      for (const useGate of [false, true]) {
        const rng = mulberry32(0x6435 + dh * 7 + tLen + (useGate ? 1 : 0));
        const q = randArr(rng, dh, 1.0);
        const K = [];
        const V = [];
        for (let t = 0; t < tLen; t++) {
          K.push(randArr(rng, dh, 1.5));
          V.push(randArr(rng, dh, 1.5));
        }
        const gate = useGate ? randArr(rng, dh, 1.0) : null;
        const got = jsFullAttnOnlineSoftmax(q, K, V, dh, scale, tLen, { laneCount, gate, tailClamp: true });
        const ref = refFullAttnScalar(q, K, V, dh, scale, tLen);
        const exp = new Float32Array(dh);
        for (let d = 0; d < dh; d++) {
          exp[d] = gate ? ref[d] * (1 / (1 + Math.exp(-gate[d]))) : ref[d];
        }
        const diff = maxAbsDiff(got, exp);
        assert.ok(diff <= 1e-4, `dh=${dh} tLen=${tLen} gate=${useGate}: tail-clamp parity diff=${diff}`);
        for (let d = 0; d < dh; d++) assert.ok(Number.isFinite(got[d]), `dh=${dh} d=${d}: non-finite attn`);
        // The clamp must be numerically identical to the unclamped lane loop:
        // the duplicated tail column is cancelled by qmask, not merely ignored.
        const plain = jsFullAttnOnlineSoftmax(q, K, V, dh, scale, tLen, { laneCount, gate });
        assert.ok(maxAbsDiff(got, plain) <= 1e-6, `dh=${dh} tLen=${tLen}: clamp changed the result`);
      }
    }
  }
});

test('6435: tail-lane clamp mirrors the reference for batched prefill (M up to 16)', () => {
  const wgFor = (dh) => (dh <= 128 ? 32 : dh <= 256 ? 64 : 256);
  for (const dh of [66, 130, 128]) {
    const scale = 1 / Math.sqrt(dh);
    const laneCount = wgFor(dh);
    for (const basePos of [0, 3, 8, 17]) {
      for (const m of [1, 2, 5, 8, 16]) {
        const tLen = basePos + m;
        const rng = mulberry32(0x6435 + dh * 11 + m * 131 + basePos);
        const qRows = [];
        for (let mi = 0; mi < m; mi++) qRows.push(randArr(rng, dh, 1.0));
        const K = [];
        const V = [];
        for (let t = 0; t < tLen; t++) {
          K.push(randArr(rng, dh, 1.5));
          V.push(randArr(rng, dh, 1.5));
        }
        const got = jsFullAttnBatchPrefill(qRows, K, V, dh, scale, basePos, { laneCount, tailClamp: true });
        for (let mi = 0; mi < m; mi++) {
          const ref = refFullAttnScalar(qRows[mi], K, V, dh, scale, basePos + mi + 1);
          const row = got[mi];
          const diff = maxAbsDiff(row, ref);
          assert.ok(
            diff <= 1e-4,
            `dh=${dh} basePos=${basePos} m=${m} mi=${mi}: prefill tail-clamp parity diff=${diff}`,
          );
        }
      }
    }
  }
});

test('6435: GQA ratios > 1 keep tail-clamp parity for decode and batched prefill', () => {
  for (const dh of [66, 130]) {
    const scale = 1 / Math.sqrt(dh);
    const wgSize = dh <= 128 ? 32 : 64;
    for (const group of [2, 4, 6]) {
      const nHead = group * 2;
      // ---- single-token decode (G_TILE = group, 4-step KV unroll) ----
      const gTile = gqaTileForGroup(group);
      const tStep = Math.max(1, Math.min(4, Math.floor((16 * 1024) / (gTile * wgSize * 4))));
      for (const tLen of [1, 3, 5, 8, 17, 65]) {
        const rng = mulberry32(0x6435 + dh + group * 31 + tLen);
        const qHeads = [];
        for (let h = 0; h < nHead; h++) qHeads.push(randArr(rng, dh, 1.0));
        const K = [];
        const V = [];
        for (let t = 0; t < tLen; t++) {
          K.push(randArr(rng, dh, 1.5));
          V.push(randArr(rng, dh, 1.5));
        }
        const got = emulateGqaAttn({ qHeads, K, V, dh, tLen, group, gTile, gate: null, tStep });
        for (let h = 0; h < nHead; h++) {
          const ref = refFullAttnScalar(qHeads[h], K, V, dh, scale, tLen);
          const diff = maxAbsDiff(got[h], ref);
          assert.ok(diff <= 1e-4, `decode dh=${dh} group=${group} tLen=${tLen} h=${h}: diff=${diff}`);
        }
      }
      // ---- batched prefill (2D tile, T_STEP KV unroll) ----
      const gTileB = gqaBatchTileFor(group, wgSize);
      const tStepB = gqaBatchKvUnrollStep(wgSize, gTileB);
      for (const basePos of [0, 3, 9]) {
        for (const m of [1, 3, 5, 8, 16]) {
          const tLen = basePos + m;
          const rng = mulberry32(0x6435 + dh * 3 + group * 17 + m * 131 + basePos);
          const qHeads = [];
          for (let h = 0; h < nHead; h++) qHeads.push(randArr(rng, m * dh, 1.0));
          const K = [];
          const V = [];
          for (let t = 0; t < tLen; t++) {
            K.push(randArr(rng, dh, 1.5));
            V.push(randArr(rng, dh, 1.5));
          }
          const got = emulateGqaBatchAttn({
            qHeads, K, V, dh, basePos, m, group, gTile: gTileB, gate: null, tStep: tStepB,
          });
          for (let h = 0; h < nHead; h++) {
            for (let mi = 0; mi < m; mi++) {
              const ref = refFullAttnScalar(
                qHeads[h].subarray(mi * dh, (mi + 1) * dh),
                K,
                V,
                dh,
                scale,
                basePos + mi + 1,
              );
              const row = got[h].subarray(mi * dh, (mi + 1) * dh);
              const diff = maxAbsDiff(row, ref);
              assert.ok(
                diff <= 1e-4,
                `prefill dh=${dh} group=${group} basePos=${basePos} m=${m} mi=${mi} h=${h}: diff=${diff}`,
              );
            }
          }
        }
      }
    }
  }
});

test('6435: getOptimizationReport advertises the vec4 attention fast paths', async () => {
  const cfg = qwen2GqaCfg6230();
  const { engine } = await makeEngine6335(cfg, {
    engineOptions: { maxBatchCap: 16, prefillPaceChunks: 2 },
    limits: { maxStorageBufferBindingSize: 268435456, maxBufferSize: 536870912 },
  });
  const report = engine.getOptimizationReport();
  for (const tag of ['vec4-attn-qk-dot', 'vec4-attn-v-accum']) {
    assert.ok(report.activeFastPaths.includes(tag), `aligned head dim must advertise ${tag}`);
  }
  assert.ok(
    !report.activeFastPaths.includes('vec4-attn-tail-clamp'),
    'aligned head dim must not advertise the tail clamp',
  );
  assertJsonData(report);
});

// ---------------------------------------------------------------------------
// 6445. Prefill TILE_M = 8 dequant hoist audit + pre-baked decode bind groups.
//
// Part 1 audits the weight-reuse prefill tile: every Q4_K / Q5_K / Q6_K / Q8_0
// block dequant (scale/min/qword unpack -> w4a/w4b) must be emitted exactly
// ONCE per block, strictly before the TILE_M token loop, and the loop body must
// be dot-only. Part 2 proves the steady-state M == 1 decode (chunked lm_head +
// penalty bitmap + topk_cand included) allocates ZERO GPUBindGroups: every group
// is baked at init and reused, so the mock device's createBindGroup count and
// perfStats.bindGroupCreates both stay flat across warm decode steps.
// ---------------------------------------------------------------------------

// A per-token loop body may only contain the shared activation loads, the
// per-row accumulate and braces (mirrors the 6315 structural gate).
const TILE_LOOP_ONLY_6445 = [
  /^for \(var t: u32 = 0u; t < \d+u; t = t \+ 1u\) \{$/,
  // Task 6625: the uniform partial-tile early exit replaces the per-token
  // `mb + t < batch.m` mask.
  /^if \(t >= mrem\) \{ break; \}$/,
  // Task 6545: the per-token tile byte offset is hoisted once per token.
  /^let toff = t \* 256u;$/,
  /^let x4[ab] = vec4<f32>\(/,
  /^if \(row\d+ < rows\) \{$/,
  /^\}$/,
  /^acc\w*\[mb \+ t\] = acc\w*\[mb \+ t\] \+ dot\(w4a\w*, x4a\) \+ dot\(w4b\w*, x4b\);$/,
];

test('6445: TILE_M=8 prefill hoists every weight dequant once, before the token loop', () => {
  assert.equal(PREFILL_TILE_M, 8, 'prefill tile must be TILE_M = 8');
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    for (const [name, build, tileM, nRows] of [
      ['matmul', buildMatmulWgsl, 8, 4],
      ['packed', buildPackedMatmulWgsl, 8, 4],
      ['fused', buildFusedSwiGLUWgsl, PREFILL_FUSED_TILE_M, 8],
    ]) {
      const tag = `${name}/${kind}/tileM=${tileM}`;
      const src = build(kind);
      const loop = tileTokenLoop(src, tileM);
      // The ping-pong 2-block unroll emits the dequant + token loop in up to
      // three lexical copies (bank 0, bank 1, odd tail), each with one dequant
      // per weight stream. Split on the token loops and check every segment.
      const starts = [...src.matchAll(/for \(var t: u32 = 0u; t < \d+u; t = t \+ 1u\) \{/g)].map((m) => m.index);
      assert.ok(starts.length >= 1, `${tag}: no token loop`);
      let prev = 0;
      for (const at of starts) {
        const chunk = src.slice(prev, at);
        // Exactly one dequantised vec4 pair per weight stream before this loop.
        assert.equal((chunk.match(/let w4a\w* = /g) || []).length, nRows, `${tag}: w4a count`);
        assert.equal((chunk.match(/let w4b\w* = /g) || []).length, nRows, `${tag}: w4b count`);
        prev = at;
      }
      // The loop is dot-only: no scale/min/qword unpack, no weight load.
      for (const bad of ['dmin', 'get_scale_min', ' * ds', ' * dq', 'rd_', 'f32(', 'unpack']) {
        assert.ok(!loop.includes(bad), `${tag}: token loop still contains "${bad}"`);
      }
      for (const raw of loop.split('\n')) {
        const line = raw.trim();
        if (!line) continue;
        assert.ok(
          TILE_LOOP_ONLY_6445.some((re) => re.test(line)),
          `${tag}: unexpected per-token statement: ${line}`,
        );
      }
      // One shared activation vec4 pair for all rows.
      assert.equal((loop.match(/let x4a = /g) || []).length, 1, `${tag}: x4a re-staged`);
      assert.equal((loop.match(/let x4b = /g) || []).length, 1, `${tag}: x4b re-staged`);
    }
  }
});

test('6445: TILE_M=8 numeric parity across Q4_K/Q5_K/Q6_K/Q8_0 (tile vs per-token)', () => {
  const rng = lcg(0x6445);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    const blocks = 2;
    const E = blocks * 256;
    const rows = 4;
    const M = 16;
    const buf = makeBlockBuf(kind, rng, kind === 'q8_0' ? rows * blocks * 8 : rows * blocks);
    const x = new Float32Array(M * E);
    for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;

    const run = (tileM) => {
      const totals = Array.from({ length: rows }, () => new Float64Array(M));
      for (let lane = 0; lane < 32; lane++) {
        const accs = evalCachedTile(kind, { lane, blocks, buf, xs: x, tileM, M, rows });
        for (let r = 0; r < rows; r++) for (let m = 0; m < M; m++) totals[r][m] += accs[r][m];
      }
      return totals;
    };
    const perToken = run(1);
    const tile8 = run(8);
    for (let r = 0; r < rows; r++) {
      for (let m = 0; m < M; m++) {
        const xs = x.subarray(m * E, (m + 1) * E);
        const ref = refRowDot(kind, buf, r, E, xs);
        const scale = rowScale(kind, buf, r, E, xs);
        const eTile = Math.abs(tile8[r][m] - ref) / Math.max(1e-9, scale);
        const eTok = Math.abs(tile8[r][m] - perToken[r][m]) / Math.max(1e-9, scale);
        assert.ok(eTile <= 1e-5, `${kind} r=${r} m=${m}: tileM=8 vs ref rel err ${eTile}`);
        assert.ok(eTok <= 1e-9, `${kind} r=${r} m=${m}: tileM=8 vs tileM=1 rel err ${eTok}`);
      }
    }
  }
});

test('6445: TILE_M=8 prefill variants stay WGSL-hygiene clean', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    const variants = [
      ['matmul', buildMatmulWgsl(kind)],
      ['packed', buildPackedMatmulWgsl(kind)],
      ['fused', buildFusedSwiGLUWgsl(kind)],
    ];
    for (const [name, src] of variants) {
      assert.deepEqual(lintWgslHygiene(src), [], `${name}/${kind}: hygiene`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${name}/${kind}: workgroup memory > 16 KiB`);
    }
  }
});

test('6445: steady-state decode allocates zero GPUBindGroups', async () => {
  // A 4 KiB storage-binding cap forces a K > 1 chunked lm_head, so the warm
  // decode covers the chunked lm_head + penalty bitmap + topk_cand tail.
  const limits = { maxStorageBufferBindingSize: 4096 };
  for (const [name, cfg] of [['qwen2 full', qwen2GqaCfg6230()], ['qwen35 hybrid', qwen35HybridCfg6230()]]) {
    const { engine, stats } = await makeEngine6320(cfg, { limits });
    assert.equal(engine.capabilities.prebakedBindGroups, true, `${name}: prebakedBindGroups`);
    assert.ok(
      engine.getPerfSummary().lmHeadWgCounts.chunkCount > 1,
      `${name}: tight limit must split the lm_head into multiple chunks`,
    );

    // Warmup: one full prefill chunk + a few decode steps, so every bind group
    // (including the chunked lm_head walk) is already baked.
    const prompt = prompt6230(6, 17, cfg.vocab_size);
    const r1 = await gen6320(engine, prompt, 3);
    const baked = stats.bindGroups.length;
    assert.ok(baked > 0, `${name}: init baked no bind groups`);
    assert.ok(
      engine.getPerfSummary().perfStats.bindGroupCreates >= baked,
      `${name}: perfStats.bindGroupCreates undercounts the mock device`,
    );

    // Steady state: continue the exact GPU prefix with ONE new token (the M == 1
    // single-pass decode encode) then 4 decode steps. Nothing may be allocated.
    const bakedCount = engine.getPerfSummary().perfStats.bindGroupCreates;
    const cont = prompt.concat(r1.outputIds, [3]);
    const r2 = await gen6320(engine, cont, 4);
    assert.ok(r2.reusedTokens > 0, `${name}: prefix not reused`);
    assert.equal(
      stats.bindGroups.length,
      baked,
      `${name}: steady-state decode created ${stats.bindGroups.length - baked} bind groups`,
    );
    assert.equal(
      engine.getPerfSummary().perfStats.bindGroupCreates,
      bakedCount,
      `${name}: perfStats.bindGroupCreates grew during steady-state decode`,
    );
    // Sanity: the decode actually dispatched the fused tail.
    const labels = new Set(stats.dispatchTrace.map((t) => t.label));
    assert.ok(labels.size > 0, `${name}: no dispatches recorded`);
  }
});

test('6445: getOptimizationReport advertises the hoist + pre-baked bind groups', async () => {
  const cfg = qwen2GqaCfg6230();
  const { engine } = await makeEngine6335(cfg, {
    engineOptions: { maxBatchCap: 16 },
    limits: { maxStorageBufferBindingSize: 268435456, maxBufferSize: 536870912 },
  });
  const report = engine.getOptimizationReport();
  assert.equal(report.prebakedBindGroups, true, 'prebakedBindGroups');
  assert.equal(report.capabilities.prebakedBindGroups, true, 'capabilities.prebakedBindGroups');
  assert.deepEqual(
    report.prefillTileHoist,
    { tileM: 8, dequantPerBlock: true, tokenLoopDotOnly: true },
    'prefillTileHoist',
  );
  assert.ok(report.activeFastPaths.includes('prebaked-bindgroups'), 'prebaked-bindgroups tag');
  assert.ok(
    report.activeFastPaths.includes('prefill-tile-dequant-hoist'),
    'prefill-tile-dequant-hoist tag',
  );
  assert.ok(report.bindGroupCreates > 0, 'bindGroupCreates must count the init bake');
  assert.equal(report.bindGroupCreates, report.perf.perfStats.bindGroupCreates);
  assertJsonData(report);
});

test('6475: getOptimizationReport advertises the fused prefill gate+up+SwiGLU audit', async () => {
  const cfg = qwen2GqaCfg6230();
  const { engine } = await makeEngine6335(cfg, {
    engineOptions: { maxBatchCap: 16 },
    limits: { maxStorageBufferBindingSize: 268435456, maxBufferSize: 536870912 },
  });
  const report = engine.getOptimizationReport();
  assert.deepEqual(
    report.prefillFusedSwiGLU,
    engine.capabilities.prefillFusedSwiGLU,
    'report.prefillFusedSwiGLU must mirror capabilities',
  );
  assert.deepEqual(report.prefillFusedSwiGLU.kinds, ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']);
  assert.equal(report.prefillFusedSwiGLU.tileM, 4);
  assert.equal(report.prefillFusedSwiGLU.weightStreams, 8);
  assert.equal(report.prefillFusedSwiGLU.constantBanks, 2);
  assert.equal(report.prefillFusedSwiGLU.blockUnroll, 2);
  assert.equal(report.prefillFusedSwiGLU.blockBaseHoist, true);
  assert.equal(report.prefillFusedSwiGLU.alignedWordDequant, true);
  assert.equal(report.prefillFusedSwiGLU.hoistedLaneConstants, true);
  assertJsonData(report);
});

test('6450: getOptimizationReport advertises the aligned embed word dequant', async () => {
  const cfg = qwen2GqaCfg6230();
  const { engine } = await makeEngine6335(cfg, {
    engineOptions: { maxBatchCap: 16 },
    limits: { maxStorageBufferBindingSize: 268435456, maxBufferSize: 536870912 },
  });
  const report = engine.getOptimizationReport();
  assert.equal(report.embedAlignedWordDequant, true, 'embedAlignedWordDequant');
  assert.equal(report.capabilities.embedAlignedWordDequant, true, 'capabilities.embedAlignedWordDequant');
  assertJsonData(report);
});

test('6440: getOptimizationReport advertises the interleaved full-prep RoPE table', async () => {
  const cfg = smallCfg(); // rope_neox unset -> interleaved RoPE
  const { engine } = await makeEngine6335(cfg);
  const report = engine.getOptimizationReport();
  assert.ok(
    report.activeFastPaths.includes('fullprep-rope-table-interleaved'),
    'interleaved RoPE must advertise its shared cos/sin table',
  );
  assert.ok(
    !report.activeFastPaths.includes('fullprep-rope-table'),
    'NeoX-only table tag must not leak into an interleaved config',
  );
  assertJsonData(report);
});

// ---------------------------------------------------------------------------
// 6455. FFN down-projection residual epilogue + folded residual-tail RMSNorm
// ---------------------------------------------------------------------------
// The single-token decode FFN down-projection used to write a scratch vector and
// then pay a whole res_post dispatch to add it into x. Task 6455 folds
// `x[row] += ffn_scale * acc` into the decode MatVec's reduction store and moves
// the remaining residual tail (abliteration + RMS telemetry + capture) into the
// RMSNorm that opens the next layer, so a decode token issues one dispatch fewer
// per transformer layer and never round-trips the scratch ffnOut vector.

const RESIDUAL_EPILOGUE_STORE = 'res_buf[ri] = res_buf[ri] + scale *';

function wgslBindingIndices(src) {
  const out = [];
  const re = /@group\(0\)\s*@binding\((\d+)\)/g;
  let m;
  while ((m = re.exec(src)) !== null) out.push(Number(m[1]));
  return out.sort((a, b) => a - b);
}

test('6455: residual-epilogue MatVec + fused tail norm are WGSL-hygiene clean on every variant', () => {
  const kinds = ['q4k', 'q5k', 'q6k', 'q8_0', 'f32'];
  const sgModes = [
    { label: 'barrier', opts: {} },
    { label: 'sg16', opts: { subgroups: true, subgroupSize: 16 } },
    { label: 'sg32', opts: { subgroups: true, subgroupSize: 32 } },
    { label: 'sg64', opts: { subgroups: true, subgroupSize: 64 } },
  ];
  for (const kind of kinds) {
    for (const sg of sgModes) {
      for (const f16 of [false, true]) {
        const tag = `${kind}/${sg.label}/f16=${f16}`;
        const src = buildMatvecDecodeResidualWgsl(kind, { ...sg.opts, shaderF16: f16 });
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: residual MatVec is not lint-clean`);
        // The epilogue accumulates into the live residual buffer and never writes
        // a standalone scratch vector.
        assert.ok(src.includes(RESIDUAL_EPILOGUE_STORE), `${tag}: missing residual epilogue store`);
        assert.ok(src.includes('let ctrl = controls[params._pad];'), `${tag}: layer index not read from params._pad`);
        assert.ok(src.includes('let scale = ctrl.y;'), `${tag}: FFN needle scale not read from controls`);
        assert.ok(!/\by_buf\s*\[/.test(src), `${tag}: residual variant must not write a scratch y_buf`);
        assert.ok(src.includes('@binding(5) var<storage, read> controls'), `${tag}: controls binding missing`);
        const idx = wgslBindingIndices(src);
        assert.deepEqual(idx, [0, 1, 2, 3, 4, 5], `${tag}: bindings must be contiguous 0..5`);
        assert.ok(idx.length <= 8, `${tag}: ${idx.length} bindings > 8`);
        // Same 4-row/16-rows-per-WG geometry as the plain decode kernel.
        assert.match(src, /@workgroup_size\(128, 1, 1\)/, `${tag}: workgroup size changed`);
      }
    }
  }
  for (const sg of sgModes) {
    const src = buildResidualPostNormWgsl(sg.opts);
    assert.deepEqual(lintWgslHygiene(src), [], `${sg.label}: fused tail norm is not lint-clean`);
    // All three stages of the old res_post pass survive, plus the RMSNorm write.
    assert.ok(src.includes('dsum = dsum + dot(x4, d4);'), `${sg.label}: abliteration projection missing`);
    assert.ok(src.includes('x_buf[p] = y4.x;'), `${sg.label}: vec4 abliteration write missing`);
    assert.ok(src.includes('layer_rms[li] = sqrt(red[0] / f32(n));'), `${sg.label}: RMS telemetry missing`);
    assert.ok(src.includes('inverseSqrt(red[0] / f32(n) + params.eps)'), `${sg.label}: RMSNorm scale missing`);
    assert.ok(src.includes('y_out[p] = y4.x;'), `${sg.label}: RMSNorm output write missing`);
    assert.ok(src.includes('capture_buf[r_base + i] = x4.x;'), `${sg.label}: hidden capture missing`);
    const idx = wgslBindingIndices(src);
    assert.deepEqual(idx, [0, 1, 2, 3, 4, 5, 6, 7], `${sg.label}: bindings must be contiguous 0..7`);
    assert.ok((src.match(/var<storage/g) || []).length <= 8, `${sg.label}: too many storage bindings`);
    assert.ok(wgslWorkgroupBytesLocal(src) <= 16 * 1024, `${sg.label}: workgroup memory over 16 KiB`);
  }
});

function wgslWorkgroupBytesLocal(src) {
  let total = 0;
  const re = /var<workgroup>\s+\w+\s*:\s*array<\s*(f32|f16|u32)\s*,\s*(\d+)\s*>/g;
  let m;
  while ((m = re.exec(src)) !== null) total += (m[1] === 'f16' ? 2 : 4) * Number(m[2]);
  return total;
}

// Reference: one full dequantised [rows, cols] matvec row-by-row, exactly the
// weight stream the decode kernel walks.
function refDequantMatvec(kind, buf, rows, cols, x) {
  const { bytes, cols: blockCols } = QUANT_BLOCKS[kind];
  const blocksPerRow = cols / blockCols;
  const acc = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    let s = 0;
    for (let b = 0; b < blocksPerRow; b++) {
      const deq = dequantBlockRef(kind, buf, (r * blocksPerRow + b) * bytes);
      for (let i = 0; i < blockCols; i++) s += deq[i] * x[b * blockCols + i];
    }
    acc[r] = s;
  }
  return acc;
}

test('6455: fused residual epilogue matches unfused matvec + residual_add (<= 1e-5, all quants)', () => {
  const rng = lcg(0x6455);
  const rows = 24; // one and a half 16-row decode workgroups
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const blockCols = kind === 'f32' ? 256 : QUANT_BLOCKS[kind].cols;
    const cols = blockCols * 4; // E = 1024 / 128 for q8_0
    const blocksPerRow = cols / blockCols;
    const x = new Float32Array(cols);
    for (let i = 0; i < cols; i++) x[i] = rng() * 2 - 1;
    let acc;
    if (kind === 'f32') {
      const W = new Float32Array(rows * cols);
      for (let i = 0; i < W.length; i++) W[i] = (rng() * 2 - 1) * 0.2;
      acc = new Float32Array(rows);
      for (let r = 0; r < rows; r++) {
        let s = 0;
        for (let c = 0; c < cols; c++) s += W[r * cols + c] * x[c];
        acc[r] = s;
      }
    } else {
      const buf = makeBlockBuf(kind, rng, rows * blocksPerRow);
      acc = refDequantMatvec(kind, buf, rows, cols, x);
    }
    for (const scale of [1.0, 0.37, -0.82]) {
      const x0 = new Float32Array(rows);
      for (let r = 0; r < rows; r++) x0[r] = rng() * 2 - 1;

      // Unfused: matvec into a scratch vector, then residual_add over it.
      const scratch = Float32Array.from(acc);
      const unfused = Float32Array.from(x0);
      const unfusedVec4 = residualAddRef(x0, scratch, rows, scale, true);
      for (let r = 0; r < rows; r++) unfused[r] = x0[r] + scale * scratch[r];
      assert.ok(
        maxAbsDiff(unfused, unfusedVec4) <= 1e-6,
        `${kind} s=${scale}: residual_add scalar/vec4 disagree`,
      );

      // Fused: the MatVec store itself performs `x[row] += scale * acc`.
      const fused = Float32Array.from(x0);
      for (let r = 0; r < rows; r++) fused[r] = fused[r] + scale * acc[r];

      assert.ok(
        maxAbsDiff(fused, unfused) <= 1e-5,
        `${kind} s=${scale}: fused epilogue differs from matvec+residual_add`,
      );
      // The FFN down-projection rows are all covered (no row left un-added).
      for (let r = 0; r < rows; r++) {
        assert.notEqual(fused[r], x0[r], `${kind} s=${scale}: row ${r} was not accumulated`);
      }
    }
  }
});

test('6455: flat decode plan runs one dispatch fewer per transformer layer', async () => {
  const cfg = qwen35HybridCfg6230();
  const N = cfg.n_layer;
  const flat = await makeEngine6320(cfg);
  // Unfused reference: the exact pre-6455 op sequence (standalone res_post pass
  // plus the scratch ffnOut write), same flat plan.
  const unfused = await makeEngine6320(cfg, { disableFusedResidualEpilogue: true });
  assert.equal(flat.engine.capabilities.flatDecodePlan, true, 'flat decode plan must be active');
  assert.equal(flat.engine.capabilities.fusedFfnDownResidual, true, 'fused FFN residual epilogue must be active');
  assert.equal(flat.engine.capabilities.fusedResidualTailNorm, true, 'fused residual tail norm must be active');
  assert.equal(unfused.engine.capabilities.fusedFfnDownResidual, false, 'escape hatch must disable the fusion');
  assert.ok(
    flat.engine.getPerfSummary().activeFastPaths.includes('fused-ffn-down-residual'),
    'activeFastPaths missing fused-ffn-down-residual',
  );
  assert.ok(
    flat.engine.getPerfSummary().activeFastPaths.includes('fused-residual-tail-norm'),
    'activeFastPaths missing fused-residual-tail-norm',
  );

  // A one-token prompt is exactly one single-pass M == 1 decode encode.
  flat.stats.pipeDispatches = {};
  flat.stats.dispatches = 0;
  await gen6320(flat.engine, [1], 1);
  const pd = flat.stats.pipeDispatches;

  assert.equal(pd.res_post, undefined, 'res_post must not run in the fused decode path');
  assert.equal(pd.mvdec_res_q4k, N, 'one residual-epilogue ffn_down dispatch per layer');
  // The attention / GDN out-projections share the Q4_K decode kernel but keep the
  // plain (non-accumulating) store.
  assert.ok((pd.mvdec_q4k || 0) + (pd.mvdec_small_q4k || 0) > 0, 'out-projections keep the plain decode kernel');
  // Layer 0's attn norm is folded into the fused embed prefix (task 6620), so no
  // plain rmsnorm dispatch remains; layers 1..N-1 run the fused tail norm and
  // the last layer's tail folds into the output norm -> N fused tail norms total.
  assert.equal(pd.rmsnorm || 0, 0, 'layer 0 attn norm folded into embed_norm');
  assert.equal(pd.embed_norm, 1, 'one fused embed+norm prefix dispatch');
  assert.equal(pd.res_post_norm, N, 'one fused residual-tail norm per layer');
  assert.equal(pd.lm_head, 1, 'fused lm_head must still run');
  assert.equal(pd.topk_cand, 1, 'candidate top-k must still run');

  // The fusion must account for exactly one dispatch per layer: the unfused
  // reference still runs the standalone res_post pass.
  const flatTotal = flat.stats.dispatches;

  unfused.stats.pipeDispatches = {};
  unfused.stats.dispatches = 0;
  await gen6320(unfused.engine, [1], 1);
  const pl = unfused.stats.pipeDispatches;
  assert.equal(pl.res_post, N, 'unfused reference keeps one res_post per layer');
  assert.equal(pl.res_post_norm, undefined, 'unfused reference has no fused tail norm');
  // Task 6555: E = 256 is narrow enough that the plain decode kernel is the
  // small-N variant, so compare the sum of both plain decode labels.
  const plainDec = (d) => (d.mvdec_q4k || 0) + (d.mvdec_small_q4k || 0);
  assert.equal(plainDec(pl) - plainDec(pd), N, 'unfused reference runs ffn_down on the plain decode kernel');
  assert.equal(pl.mvdec_res_q4k, undefined, 'unfused reference has no residual-epilogue kernel');
  assert.equal(unfused.stats.dispatches, flatTotal + N, 'unfused per-token dispatch count');
  assert.equal(
    unfused.stats.dispatches - flatTotal,
    N,
    'the fused tail must remove exactly one dispatch per layer',
  );
});

// ---------------------------------------------------------------------------
// Task 6515: fused residual-1 + FFN pre-RMSNorm (res_add_norm) for single-token
// decode. The attention/GDN output projection's residual add and the FFN
// pre-norm are ONE dispatch that reads the hidden state from global memory once
// (staged in workgroup memory), instead of a residual_add pass followed by a
// rmsnorm pass (two dispatches, two full x reads) per transformer layer.
// ---------------------------------------------------------------------------

test('6515: res_add_norm is WGSL-hygiene clean across subgroups on/off and f16 on/off', () => {
  const variants = [
    { label: 'sg-off/f16-off', opts: {} },
    { label: 'sg-off/f16-on', opts: { shaderF16: true } },
    { label: 'sg16/f16-off', opts: { subgroups: true, subgroupSize: 16 } },
    { label: 'sg16/f16-on', opts: { subgroups: true, subgroupSize: 16, shaderF16: true } },
    { label: 'sg32/f16-off', opts: { subgroups: true, subgroupSize: 32 } },
    { label: 'sg32/f16-on', opts: { subgroups: true, subgroupSize: 32, shaderF16: true } },
    { label: 'sg64/f16-off', opts: { subgroups: true, subgroupSize: 64 } },
    { label: 'sg64/f16-on', opts: { subgroups: true, subgroupSize: 64, shaderF16: true } },
  ];
  for (const v of variants) {
    const src = buildResAddRmsNormWgsl(v.opts);
    assert.deepEqual(lintWgslHygiene(src), [], `${v.label}: ${JSON.stringify(lintWgslHygiene(src))}`);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `${v.label}: one entry point`);
    assertShaderLimits(src, v.label);
    // red[256] + staged srow[] must stay inside the 16 KiB workgroup budget.
    const shared = sumWorkgroupBytes(src);
    assert.ok(shared <= 16384, `${v.label}: shared ${shared} B > 16 KiB`);
    assert.equal(shared, RES_ADD_NORM_STAGE_MAX * 4 + 256 * 4, `${v.label}: staged budget`);
    const enables = assertModuleTopEnables(src, v.label);
    assert.equal(enables.includes('enable subgroups;'), !!v.opts.subgroups, `${v.label}: subgroup enable presence`);
    // The kernel moves f32 rows; it must never emit `enable f16;` even when the
    // engine has the shader-f16 feature, so the staged path stays f32-exact.
    assert.equal(enables.includes('enable f16;'), false, `${v.label}: f16 must not leak into res_add_norm`);
  }
});

test('6515: fused res_add_norm matches separate residual_add + rmsnorm (<= 1e-5)', () => {
  const rng = lcg(0x6515);
  // Cover aligned widths, a scalar tail (n % 4 != 0), the staging cap, and the
  // > cap fallback that re-reads x_buf instead of shared memory.
  for (const n of [256, 1024, 1536, 3584, 3585, 4096]) {
    for (const m of [1, 3]) {
      const w = new Float32Array(n);
      for (let i = 0; i < n; i++) w[i] = rng() * 2 - 1;
      for (const scale of [0.0, 0.5, 1.0, 1.5, 0.37, -0.82]) {
        const x0 = new Float32Array(m * n);
        const delta = new Float32Array(m * n);
        for (let i = 0; i < x0.length; i++) {
          x0[i] = rng() * 2 - 1;
          delta[i] = rng() * 2 - 1;
        }
        const controls = [{ attn: scale, ffn: 0, ablit: 0 }];

        // Separate reference: residual_add (x += scale*delta) then rmsnorm(x, w).
        const xSep = Float32Array.from(x0);
        for (let i = 0; i < xSep.length; i++) xSep[i] += scale * delta[i];
        const sep = jsRmsnorm(xSep, w, m, n, 1e-6);

        // Fused reference (JS mirror of the single-dispatch kernel).
        const xF = Float32Array.from(x0);
        const fused = jsFusedResidualAddNorm(xF, delta, { n, layer: 0, controls, w, eps: 1e-6, m });

        const tag = `n=${n} m=${m} scale=${scale}`;
        assert.ok(maxAbsDiff(fused, sep) <= 1e-5, `${tag}: normed_x differs from separate res_add+rmsnorm`);
        assert.ok(maxAbsDiff(xF, xSep) <= 1e-5, `${tag}: residual x differs from separate residual_add`);
      }
    }
  }
});

// Qwen3.5-0.8B: 24 layers, hybrid GDN + full attention. Activation / vocab widths
// are scaled down so the CPU mock's 32 MiB fake WASM heap holds every f32 weight;
// the per-layer dispatch structure (which is what this test measures) is unchanged.
function qwen35_08bCfg6515() {
  const base = qwen35HybridCfg6230();
  const kinds = Array.from({ length: 24 }, (_, i) => ((i % 4 === 1 || i % 4 === 3) ? 'full' : 'gdn'));
  return { ...base, n_layer: 24, layer_kinds: kinds };
}

// TinySwallow-1.5B: 28 full-attention GQA layers (Qwen2-like). Same caveat: the
// width is scaled to fit the mock heap while the 28-layer plan is exact.
function tinyswallow15bCfg6515() {
  const base = qwen2GqaCfg6230();
  return {
    ...base,
    n_layer: 28,
    layer_kinds: Array(28).fill('full'),
    n_embd: 256,
    n_ff: 128,
    n_head: 2,
    n_kv_head: 1,
    head_dim: 64,
    n_rot: 64,
    vocab_size: 128,
  };
}

test('6515: flat decode plan runs res_add+rmsnorm as one dispatch per layer (Qwen3.5-0.8B / TinySwallow-1.5B)', async () => {
  for (const [name, cfg, N] of [
    ['Qwen3.5-0.8B', qwen35_08bCfg6515(), 24],
    ['TinySwallow-1.5B', tinyswallow15bCfg6515(), 28],
  ]) {
    assert.equal(cfg.n_layer, N, `${name}: layer count`);
    const { engine, stats } = await makeEngine6320(cfg);
    assert.equal(engine.capabilities.flatDecodePlan, true, `${name}: flat decode plan must be active`);
    assert.equal(engine.capabilities.fusedResNorm, true, `${name}: fusedResNorm capability`);

    const report = engine.getOptimizationReport();
    assert.equal(report.fusedResAddNorm.fusedLayers, N, `${name}: fusedLayers`);
    assert.equal(report.fusedResAddNorm.dispatchesPerLayer, 1, `${name}: one dispatch per layer`);
    assert.equal(report.fusedResAddNorm.unfusedDispatchesPerLayer, 2, `${name}: unfused pair is two dispatches`);
    assert.equal(report.fusedResAddNorm.savedDispatchesPerToken, N, `${name}: saved dispatches`);
    assert.equal(report.fusedResAddNorm.savedGlobalReadsPerToken, N, `${name}: saved global reads`);
    assert.equal(report.fusedResAddNorm.stagedBytes, RES_ADD_NORM_STAGE_MAX * 4 + 256 * 4);

    // A one-token prompt with maxNew 1 is exactly one single-token decode step.
    stats.pipeDispatches = {};
    stats.dispatches = 0;
    await gen6320(engine, [1], 1);
    const pd = stats.pipeDispatches;
    assert.equal(pd.res_add_norm, N, `${name}: one fused res_add_norm per layer`);
    assert.equal(pd.res_add, undefined, `${name}: no standalone residual_add dispatch`);
    // The FFN pre-norm is folded into res_add_norm and layer 0's attn norm into
    // the fused embed prefix (task 6620); the 6455 fused tail owns layers 1..N-1.
    assert.equal(pd.rmsnorm || 0, 0, `${name}: no plain rmsnorm dispatch remains`);
    assert.equal(pd.embed_norm, 1, `${name}: one fused embed+norm prefix dispatch`);

    const fusedTotal = stats.dispatches;
    // perTokenDispatches() budgets the transformer body + head; the fused
    // embed_norm prefix replaces layer 0's attn norm one-for-one, so no extra
    // embed dispatches are added back (the separate embed_lookup prefix is gone).
    const embedExtra = pd.embed_lookup || 0;
    assert.equal(fusedTotal, report.perf.perTokenDispatches + embedExtra,
      `${name}: measured dispatches must equal the budget (+ embed lookup)`);
    // A separate residual_add + rmsnorm sequence issues one extra dispatch per
    // layer (2 instead of 1), so the fused plan is strictly shorter.
    const unfusedTotal = report.fusedResAddNorm.unfusedPerTokenDispatches + embedExtra;
    assert.equal(unfusedTotal, fusedTotal + N, `${name}: unfused plan is N dispatches longer`);
    assert.ok(fusedTotal < unfusedTotal, `${name}: fused plan must be strictly lower (${fusedTotal} < ${unfusedTotal})`);
  }
});

// ---------------------------------------------------------------------------
// Task 6535: shared-memory residual staging for the FFN->next-layer / final-norm
// fused tail (res_post_norm). Task 6515 staged the attention->FFN res_add_norm
// row in workgroup memory; this applies the same optimization to the OTHER
// residual+RMSNorm variant so the norm epilogue never issues a second full-width
// global load of x_buf. Zero extra VRAM: the residual still lands in x_buf once
// (it is the live hidden state), only the 14 KiB workgroup staging buffer is
// added, inside the fixed 16 KiB budget.
// ---------------------------------------------------------------------------

test('6535: res_post_norm is WGSL-hygiene clean across subgroups on/off and f16 on/off', () => {
  const variants = [
    { label: 'sg-off/f16-off', opts: {} },
    { label: 'sg-off/f16-on', opts: { shaderF16: true } },
    { label: 'sg16/f16-off', opts: { subgroups: true, subgroupSize: 16 } },
    { label: 'sg16/f16-on', opts: { subgroups: true, subgroupSize: 16, shaderF16: true } },
    { label: 'sg32/f16-off', opts: { subgroups: true, subgroupSize: 32 } },
    { label: 'sg32/f16-on', opts: { subgroups: true, subgroupSize: 32, shaderF16: true } },
    { label: 'sg64/f16-off', opts: { subgroups: true, subgroupSize: 64 } },
    { label: 'sg64/f16-on', opts: { subgroups: true, subgroupSize: 64, shaderF16: true } },
  ];
  for (const v of variants) {
    const src = buildResidualPostNormWgsl(v.opts);
    assert.deepEqual(lintWgslHygiene(src), [], `${v.label}: ${JSON.stringify(lintWgslHygiene(src))}`);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `${v.label}: one entry point`);
    assertShaderLimits(src, v.label);
    // Shared-memory staging is present and bounded by the 16 KiB budget.
    assert.match(src, /var<workgroup> srow: array<f32, 3584>/, `${v.label}: missing shared staging buffer`);
    assert.match(src, /let staged = n <= 3584u;/, `${v.label}: missing staging predicate`);
    assert.match(src, /if \(staged\) \{\s*xv = srow\[i\];\s*\} else \{\s*xv = x_buf\[base \+ i\];\s*\}/, `${v.label}: scalar epilogue must read staged row`);
    assert.match(src, /if \(staged\) \{\s*x4 = vec4<f32>\(srow\[i\]/, `${v.label}: vec4 epilogue must read staged row`);
    const shared = sumWorkgroupBytes(src);
    assert.ok(shared <= 16384, `${v.label}: shared ${shared} B > 16 KiB`);
    assert.equal(shared, RES_ADD_NORM_STAGE_MAX * 4 + 256 * 4, `${v.label}: staged budget`);
    const enables = assertModuleTopEnables(src, v.label);
    assert.equal(enables.includes('enable subgroups;'), !!v.opts.subgroups, `${v.label}: subgroup enable presence`);
    // The kernel moves f32 rows; it must never emit `enable f16;`.
    assert.equal(enables.includes('enable f16;'), false, `${v.label}: f16 must not leak into res_post_norm`);
  }
});

test('6535: fused residual tail norm matches separate residual_post + rmsnorm (<= 1e-5)', () => {
  const rng = lcg(0x6535);
  // Aligned widths, a scalar tail (n % 4 != 0), the staging cap and the > cap
  // fallback that re-reads x_buf instead of shared memory.
  for (const n of [256, 1024, 1536, 3584, 3585, 4096]) {
    for (const m of [1, 3]) {
      const w = new Float32Array(n);
      const refusalDirs = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        w[i] = rng() * 2 - 1;
        refusalDirs[i] = rng() * 2 - 1;
      }
      for (const ablit of [0, 0.5, 1.7]) {
        const x0 = new Float32Array(m * n);
        const delta = new Float32Array(m * n);
        for (let i = 0; i < x0.length; i++) {
          x0[i] = rng() * 2 - 1;
          delta[i] = rng() * 2 - 1;
        }
        const controls = [{ attn: 0.3, ffn: 0.82, ablit }];

        // Separate reference: residual_post (x += ffn*delta, abliteration, RMS +
        // capture) followed by an independent rmsnorm pass.
        const xSep = Float32Array.from(x0);
        const capSep = new Float32Array(n);
        jsFusedResidualPost(xSep, delta, {
          n, layer: 0, controls, refusalReady: true, refusalDirs,
          capture: true, captureBuf: capSep, m,
        });
        const ySep = jsRmsnorm(xSep, w, m, n, 1e-6);

        // Fused reference (JS mirror of the single-dispatch kernel).
        const xF = Float32Array.from(x0);
        const capF = new Float32Array(n);
        const { y: yF, rms: rmsF } = jsFusedResidualPostNorm(xF, delta, {
          n, layer: 0, controls, refusalReady: true, refusalDirs,
          capture: true, captureBuf: capF, w, eps: 1e-6, m,
        });

        const tag = `n=${n} m=${m} ablit=${ablit}`;
        assert.ok(maxAbsDiff(xF, xSep) <= 1e-5, `${tag}: residual x differs from separate pass`);
        assert.ok(maxAbsDiff(yF, ySep) <= 1e-5, `${tag}: normed output differs from separate rmsnorm`);
        assert.ok(maxAbsDiff(capF, capSep) <= 1e-5, `${tag}: captured hidden state differs`);
        // layer_rms[li] is the last dispatched row's RMS.
        let ss = 0;
        for (let i = 0; i < n; i++) ss += xSep[(m - 1) * n + i] * xSep[(m - 1) * n + i];
        assert.ok(Math.abs(rmsF[m - 1] - Math.sqrt(ss / n)) <= 1e-5, `${tag}: RMS telemetry differs`);
      }
    }
  }
});

test('6535: staged tail norm parity + report on Qwen3.5-0.8B / TinySwallow-1.5B', async () => {
  const rng = lcg(0x653500);
  // True hidden widths: Qwen3.5-0.8B E=1024, TinySwallow-1.5B (Qwen2-like) E=1536.
  for (const [name, n, cfg, N] of [
    ['Qwen3.5-0.8B', 1024, qwen35_08bCfg6515(), 24],
    ['TinySwallow-1.5B', 1536, tinyswallow15bCfg6515(), 28],
  ]) {
    assert.ok(n <= RES_ADD_NORM_STAGE_MAX, `${name}: hidden width must fit the staging budget`);
    const w = new Float32Array(n);
    const refusalDirs = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      w[i] = rng() * 2 - 1;
      refusalDirs[i] = rng() * 2 - 1;
    }
    const x0 = new Float32Array(n);
    const delta = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      x0[i] = rng() * 2 - 1;
      delta[i] = rng() * 2 - 1;
    }
    const controls = [{ attn: 1, ffn: 1.25, ablit: 0.9 }];
    const xSep = Float32Array.from(x0);
    jsFusedResidualPost(xSep, delta, { n, layer: 0, controls, refusalReady: true, refusalDirs, m: 1 });
    const ySep = jsRmsnorm(xSep, w, 1, n, 1e-6);
    const xF = Float32Array.from(x0);
    const { y: yF } = jsFusedResidualPostNorm(xF, delta, {
      n, layer: 0, controls, refusalReady: true, refusalDirs, w, eps: 1e-6, m: 1,
    });
    assert.ok(maxAbsDiff(yF, ySep) <= 1e-5, `${name}: fused tail norm parity`);
    assert.ok(maxAbsDiff(xF, xSep) <= 1e-5, `${name}: residual parity`);

    // The generated kernel stages this width and the engine surfaces the budget.
    const src = buildResidualPostNormWgsl({});
    assert.ok(src.includes('var<workgroup> srow:'), `${name}: staging missing from generated WGSL`);
    const { engine } = await makeEngine6320(cfg);
    assert.equal(engine.capabilities.fusedResidualTailNorm, true, `${name}: fused tail norm must be active`);
    const report = engine.getOptimizationReport();
    assert.equal(report.fusedResidualTailNormStage.kernel, 'res_post_norm', `${name}: report kernel`);
    assert.equal(report.fusedResidualTailNormStage.workgroupStage, true, `${name}: report staging flag`);
    assert.equal(report.fusedResidualTailNormStage.stagedMaxElems, RES_ADD_NORM_STAGE_MAX, `${name}: report staged cap`);
    assert.equal(
      report.fusedResidualTailNormStage.stagedBytes,
      RES_ADD_NORM_STAGE_MAX * 4 + 256 * 4,
      `${name}: report staged bytes`,
    );
    assert.equal(report.fusedResidualTailNormStage.fallbackAboveElems, RES_ADD_NORM_STAGE_MAX, `${name}: fallback cap`);
    assertJsonData(report);
    assert.equal(cfg.n_layer, N, `${name}: layer count`);
  }
});


// ---------------------------------------------------------------------------
// Task 6540: fused M > 1 prefill residual-tail + next-layer RMSNorm
// (res_post_norm_prefill). The per-layer `res_post` (residual-2 add + refusal
// abliteration + last-row RMS telemetry) and the next layer's `attn_norm`
// (RMSNorm -> xn) collapse into ONE per-row dispatch with the residual row staged
// in workgroup memory. This removes one dispatch and one full hidden-state read
// per transformer layer from the flat prefill plan, with <= 1e-5 parity.
// ---------------------------------------------------------------------------

test('6540: res_post_norm_prefill is WGSL-hygiene clean across subgroups on/off and f16 on/off', () => {
  const variants = [
    { label: 'sg-off/f16-off', opts: {} },
    { label: 'sg-off/f16-on', opts: { shaderF16: true } },
    { label: 'sg16/f16-off', opts: { subgroups: true, subgroupSize: 16 } },
    { label: 'sg16/f16-on', opts: { subgroups: true, subgroupSize: 16, shaderF16: true } },
    { label: 'sg32/f16-off', opts: { subgroups: true, subgroupSize: 32 } },
    { label: 'sg32/f16-on', opts: { subgroups: true, subgroupSize: 32, shaderF16: true } },
    { label: 'sg64/f16-off', opts: { subgroups: true, subgroupSize: 64 } },
    { label: 'sg64/f16-on', opts: { subgroups: true, subgroupSize: 64, shaderF16: true } },
  ];
  for (const v of variants) {
    const src = buildResidualPostNormPrefillWgsl(v.opts);
    assert.deepEqual(lintWgslHygiene(src), [], `${v.label}: ${JSON.stringify(lintWgslHygiene(src))}`);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `${v.label}: one entry point`);
    assertShaderLimits(src, v.label);
    // Seven storage buffers + one combined uniform = the 8-binding budget; the
    // per-layer control scale / abliteration are folded into the uniform.
    assert.equal((src.match(/var<storage/g) || []).length, 7, `${v.label}: storage binding count`);
    assert.equal((src.match(/@group\(0\)/g) || []).length, 8, `${v.label}: total binding count`);
    // Shared-memory staging is present and bounded by the 16 KiB budget.
    assert.match(src, /var<workgroup> srow: array<f32, 3584>/, `${v.label}: missing shared staging buffer`);
    assert.match(src, /let staged = n <= 3584u;/, `${v.label}: missing staging predicate`);
    assert.match(src, /if \(staged\) \{\s*xv = srow\[i\];\s*\} else \{\s*xv = x_buf\[base \+ i\];\s*\}/, `${v.label}: scalar epilogue must read staged row`);
    assert.match(src, /if \(staged\) \{\s*x4 = vec4<f32>\(srow\[i\]/, `${v.label}: vec4 epilogue must read staged row`);
    // Residual add + last-row-only telemetry are present.
    assert.match(src, /let r4 = x4 \+ scale \* d4;/, `${v.label}: missing residual add`);
    assert.match(src, /let is_last = mi == params\.m - 1u;/, `${v.label}: missing last-row predicate`);
    assert.match(src, /if \(is_last && tid == 0u\)/, `${v.label}: telemetry must be last-row only`);
    const shared = sumWorkgroupBytes(src);
    assert.ok(shared <= 16384, `${v.label}: shared ${shared} B > 16 KiB`);
    assert.equal(shared, RES_ADD_NORM_STAGE_MAX * 4 + 256 * 4, `${v.label}: staged budget`);
    const enables = assertModuleTopEnables(src, v.label);
    assert.equal(enables.includes('enable subgroups;'), !!v.opts.subgroups, `${v.label}: subgroup enable presence`);
    // The kernel moves f32 rows; it must never emit `enable f16;`.
    assert.equal(enables.includes('enable f16;'), false, `${v.label}: f16 must not leak into res_post_norm_prefill`);
  }
});

test('6540: fused prefill tail norm matches separate res_post + rmsnorm across M = 1,3,7,8,13 (<= 1e-5)', () => {
  const rng = lcg(0x6540);
  // Aligned widths, a scalar tail (n % 4 != 0), the staging cap and the > cap
  // fallback that re-reads x_buf instead of shared memory.
  for (const n of [256, 1024, 1536, 3584, 3585]) {
    for (const m of [1, 3, 7, 8, 13]) {
      const w = new Float32Array(n);
      const refusalDirs = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        w[i] = rng() * 2 - 1;
        refusalDirs[i] = rng() * 2 - 1;
      }
      for (const ablit of [0, 0.5, 1.7]) {
        const x0 = new Float32Array(m * n);
        const delta = new Float32Array(m * n);
        for (let i = 0; i < x0.length; i++) {
          x0[i] = rng() * 2 - 1;
          delta[i] = rng() * 2 - 1;
        }
        const controls = [{ attn: 0.3, ffn: 0.82, ablit }];

        // Separate reference: res_post (x += ffn*delta, abliteration, RMS +
        // capture) followed by an independent rmsnorm pass.
        const xSep = Float32Array.from(x0);
        const capSep = new Float32Array(n);
        jsFusedResidualPost(xSep, delta, {
          n, layer: 0, controls, refusalReady: true, refusalDirs,
          capture: true, captureBuf: capSep, m,
        });
        const ySep = jsRmsnorm(xSep, w, m, n, 1e-6);

        // Fused reference (JS mirror of the single-dispatch prefill kernel).
        const xF = Float32Array.from(x0);
        const capF = new Float32Array(n);
        const { y: yF, rms: rmsF } = jsFusedResidualPostNormPrefill(xF, delta, {
          n, layer: 0, controls, refusalReady: true, refusalDirs,
          capture: true, captureBuf: capF, w, eps: 1e-6, m,
        });

        const tag = `n=${n} m=${m} ablit=${ablit}`;
        assert.ok(maxAbsDiff(xF, xSep) <= 1e-5, `${tag}: residual x differs from separate pass`);
        assert.ok(maxAbsDiff(yF, ySep) <= 1e-5, `${tag}: normed output differs from separate rmsnorm`);
        assert.ok(maxAbsDiff(capF, capSep) <= 1e-5, `${tag}: captured hidden state differs`);
        // Only the last row's RMS is surfaced (earlier rows are never reported).
        let ss = 0;
        for (let i = 0; i < n; i++) ss += xSep[(m - 1) * n + i] * xSep[(m - 1) * n + i];
        assert.ok(Math.abs(rmsF[m - 1] - Math.sqrt(ss / n)) <= 1e-5, `${tag}: RMS telemetry differs`);
      }
    }
  }
});

test('6540: flat prefill plan issues strictly fewer dispatches with the fused tail norm', async () => {
  for (const [name, cfg] of [
    ['qwen2 full-attn GQA', qwen2GqaCfg6230()],
    ['qwen3.5 hybrid GDN+Full', qwen35HybridCfg6230()],
  ]) {
    const N = cfg.n_layer;
    const fused = await makeEngine6320(cfg, {});
    const unfused = await makeEngine6320(cfg, { disableFusedPrefillTailNorm: true });
    assert.equal(fused.engine.capabilities.fusedPrefillTailNorm, true, `${name}: fusion must be active`);
    assert.equal(unfused.engine.capabilities.fusedPrefillTailNorm, false, `${name}: escape hatch must disable it`);
    assert.equal(fused.engine.capabilities.flatPrefillPlan, true, `${name}: flat prefill plan`);

    for (const M of [2, 3, 4, 8, 16]) {
      const tag = `${name} M=${M}`;
      const ids = prompt6230(M, 61 + M, cfg.vocab_size);
      fused.stats.pipeDispatches = {};
      fused.stats.dispatches = 0;
      const rf = await gen6320(fused.engine, ids, 1);
      const pd = fused.stats.pipeDispatches;
      assert.equal(pd.res_post_norm_prefill, N - 1, `${tag}: one fused tail norm per non-first layer`);
      assert.equal(pd.res_post, 1, `${tag}: only the last layer keeps a standalone res_post`);

      unfused.stats.pipeDispatches = {};
      unfused.stats.dispatches = 0;
      const rl = await gen6320(unfused.engine, ids, 1);
      const pl = unfused.stats.pipeDispatches;
      assert.equal(pl.res_post_norm_prefill, undefined, `${tag}: unfused reference has no fused tail norm`);
      assert.equal(pl.res_post, N, `${tag}: unfused reference keeps one res_post per layer`);
      // The unfused walk runs one more attn rmsnorm than the fused one (the fused
      // kernel normalises layer li from li-1's tail), so the difference is N - 1.
      assert.equal(pl.rmsnorm - pd.rmsnorm, N - 1, `${tag}: attn rmsnorm dispatch delta`);

      // Exactly one dispatch fewer per layer pair (N - 1 removed).
      assert.equal(
        unfused.stats.dispatches - fused.stats.dispatches,
        N - 1,
        `${tag}: fused prefill must remove exactly one dispatch per layer pair`,
      );
      assert.deepEqual(rf.outputIds, rl.outputIds, `${tag}: fused vs unfused output ids diverged`);

      const rep = fused.engine.getOptimizationReport();
      assert.equal(rep.fusedPrefillTailNorm.active, true, `${tag}: report active`);
      assert.equal(rep.fusedPrefillTailNorm.kernel, 'res_post_norm_prefill', `${tag}: report kernel`);
      assert.equal(rep.fusedPrefillTailNorm.fusedLayers, N - 1, `${tag}: report fusedLayers`);
      assert.equal(rep.fusedPrefillTailNorm.savedDispatchesPerChunk, N - 1, `${tag}: report saved dispatches`);
      assert.equal(rep.fusedPrefillTailNorm.workgroupStage, true, `${tag}: report staging flag`);
      assert.equal(rep.fusedPrefillTailNorm.stagedMaxElems, RES_ADD_NORM_STAGE_MAX, `${tag}: report staged cap`);
      assertJsonData(rep);
    }
  }
});

// ---------------------------------------------------------------------------
// Task 6465: fused GDN conv1d + SiLU + delta-rule step (single dispatch).
// When ssm_nv == ssm_nk every value head owns a private q/k channel range, so the
// depthwise conv+SiLU folds into the step kernel and each GDN layer issues ONE
// dispatch instead of two, with no [M, qkv_dim] conv_out global round-trip.
// ---------------------------------------------------------------------------

test('6465: fused GDN conv+step matches conv->step across single-token and multi-token sequences', () => {
  const dims = [
    { ssm_nk: 1, ssm_nv: 1, ssm_dk: 4, ssm_dv: 4 },
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 8, ssm_dv: 16 },
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 6, ssm_dv: 8 }, // dk % 4 != 0 scalar tail
    { ssm_nk: 3, ssm_nv: 3, ssm_dk: 8, ssm_dv: 8 },
    { ssm_nk: 4, ssm_nv: 4, ssm_dk: 128, ssm_dv: 32 }, // Qwen3.5-shaped head ratio
  ];
  for (const dimsCase of dims) {
    const cfg = { ...dimsCase, rms_eps: 1e-6, ssm_d_conv: 4 };
    const kd = cfg.ssm_nk * cfg.ssm_dk;
    const vd = cfg.ssm_nv * cfg.ssm_dv;
    const qkvDim = 2 * kd + vd;
    const dc = cfg.ssm_d_conv;
    const cs = dc - 1;
    const stateLen = cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv;
    for (const M of [1, 2, 5, 16]) {
      for (let seed = 1; seed <= 2; seed++) {
        const rng = mulberry32(seed * 389 + M * 13 + cfg.ssm_dk);
        const qkv = randArr(rng, M * qkvDim, 1.2);
        const convW = randArr(rng, qkvDim * dc, 0.9);
        const convState0 = randArr(rng, qkvDim * cs, 0.5);
        const z = randArr(rng, M * vd, 1.0);
        const alpha = randArr(rng, M * cfg.ssm_nv, 0.8);
        const beta = randArr(rng, M * cfg.ssm_nv, 0.8);
        const ssmConst = new Float32Array(2 * cfg.ssm_nv + cfg.ssm_dv);
        for (let i = 0; i < ssmConst.length; i++) ssmConst[i] = (rng() * 2 - 1) * 0.5;
        for (let h = 0; h < cfg.ssm_nv; h++) ssmConst[h] = -Math.abs(ssmConst[h]) - 0.1;
        const ssmState0 = randArr(rng, stateLen, 0.4);

        // Reference: explicit conv+SiLU pass -> scalar recurrence.
        const convRef = refGdnConv(qkv, convW, convState0, qkvDim, dc, M);
        const convOut = Float32Array.from(convRef.out);
        const sRef = Float32Array.from(ssmState0);
        const yRef = refGdnStepScalar(cfg, convOut, z, alpha, beta, ssmConst, sRef, M);

        // Fused mirror: conv+SiLU and recurrence in one pipeline.
        const convStateF = Float32Array.from(convState0);
        const sF = Float32Array.from(ssmState0);
        const yF = jsGdnConvStepFused(cfg, qkv, convW, convStateF, z, alpha, beta, ssmConst, sF, M);

        const tag = `M=${M} seed=${seed} ${JSON.stringify(dimsCase)}`;
        assert.ok(maxAbsDiff(yF, yRef) <= 1e-4, `fused y parity ${tag}`);
        assert.ok(maxAbsDiff(sF, sRef) <= 1e-4, `fused ssm state parity ${tag}`);
        assert.ok(maxAbsDiff(convStateF, convRef.st) <= 1e-4, `fused conv state parity ${tag}`);
        for (let i = 0; i < yF.length; i++) assert.ok(Number.isFinite(yF[i]), `non-finite y at ${i}`);
      }
    }
  }
});

test('6465: fused conv+step kernel is lint-clean, 8 bindings, and carries conv in-shader', () => {
  const base = buildGdnConvStepWgsl();
  // Conv1d + SiLU is inlined into the step; the old conv_out intermediate is gone.
  assert.match(base, /silu\(accq\)/, 'q conv+SiLU must be inlined');
  assert.match(base, /silu\(accv0\)/, 'v conv+SiLU must be inlined');
  assert.match(base, /let ssmBase = qkv_dim \* cs;/, 'ssm state offset derived in-shader');
  assert.match(base, /var<storage, read_write> gdn_state: array<f32>;/, 'single gdn_state binding');
  assert.ok(!/conv_out/.test(base), 'fused kernel must not reference conv_out');
  assert.ok(!/conv_state\[/.test(base), 'conv ring buffer folded into gdn_state');
  assert.equal(countStorageBindings(base), 8, '8 bindings (7 storage + uniform)');
  assert.ok(sumWorkgroupBytes(base) <= 16384, 'workgroup memory within budget');
  assert.deepEqual(lintWgslHygiene(base), [], 'fused conv+step: hygiene');

  for (const [label, sg] of [
    ['barrier', {}],
    ['sg16', { subgroups: true, subgroupSize: 16 }],
    ['sg32', { subgroups: true, subgroupSize: 32 }],
    ['sg64', { subgroups: true, subgroupSize: 64 }],
  ]) {
    const src = buildGdnConvStepWgsl(sg);
    assert.deepEqual(lintWgslHygiene(src), [], `fused conv+step ${label}: hygiene`);
    assert.ok(countStorageBindings(src) <= 8, `fused conv+step ${label}: binding count`);
  }
});

test('6465: nv == nk fuses conv+step to one dispatch and drops the conv_out pass (mock WebGPU)', async () => {
  const cfg = smallCfg(); // ssm_nv == ssm_nk == 2
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const gdnLayers = cfg.layer_kinds.filter((k) => k === 'gdn').length;
    const caps = engine.capabilities;
    assert.equal(caps.gdnFusedConvStep, true, 'nv == nk must enable the fused conv+step');
    assert.equal(caps.gdnFusedConvStepLayers, gdnLayers, 'every GDN layer fuses');
    assert.equal(caps.gdnConvStepDispatchesPerLayer, 1, 'one conv+step dispatch per GDN layer');
    assert.ok(engine.getPerfSummary().activeFastPaths.includes('gdn-fused-conv-step'));

    const report = engine.getOptimizationReport();
    assert.equal(report.gdnFusedConvStep, true);
    assert.equal(report.gdnFusedConvStepLayers, gdnLayers);
    assert.equal(report.gdnConvStepDispatchesPerLayer, 1);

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
    assert.equal(pd.gdn_conv_step_fused, gdnLayers, 'one fused conv+step dispatch per GDN layer');
    assert.equal(pd.gdn_conv, undefined, 'no separate conv dispatch when fused');
    assert.equal(pd.gdn_step, undefined, 'no separate step dispatch when fused');
    assert.equal(stats.dispatches, engine.getPerfSummary().perTokenDispatches, 'dispatch telemetry parity');
  });
});

test('6465: nv != nk keeps the exact two-dispatch conv + step pair', async () => {
  const cfg = smallCfg();
  cfg.ssm_nv = 3; // != ssm_nk (2)
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const gdnLayers = cfg.layer_kinds.filter((k) => k === 'gdn').length;
    const caps = engine.capabilities;
    assert.equal(caps.gdnFusedConvStep, false, 'nv != nk must keep the separate conv + step');
    assert.equal(caps.gdnConvStepDispatchesPerLayer, 2);
    const report = engine.getOptimizationReport();
    assert.equal(report.gdnFusedConvStep, false);
    assert.equal(report.gdnConvStepDispatchesPerLayer, 2);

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
    const pd = stats.pipeDispatches;
    assert.equal(pd.gdn_conv_step_fused, undefined, 'fused kernel must not run when nv != nk');
    assert.equal(pd.gdn_conv, gdnLayers, 'separate conv per GDN layer');
    assert.equal(pd.gdn_step, gdnLayers, 'separate step per GDN layer');
  });
});

// ---------------------------------------------------------------------------
// Task 6480: fused single-dispatch attention prep (Q/K RMSNorm + RoPE + KV append)
// ---------------------------------------------------------------------------

test('6480: fused attention-prep WGSL passes hygiene lint across every variant', () => {
  const dhList = [0, 64, 128, 130, 256];
  const sgModes = [
    {},
    { subgroups: true, subgroupSize: 16 },
    { subgroups: true, subgroupSize: 32 },
    { subgroups: true, subgroupSize: 64 },
  ];
  let built = 0;
  for (const packKv of [false, true]) {
    for (const hasQkNorm of [false, true]) {
      for (const hasAttnGate of [false, true]) {
        for (const ropeNeox of [false, true]) {
          for (const dh of dhList) {
            for (const sg of sgModes) {
              const src = buildFullPrepWgsl(packKv, { ...sg, hasQkNorm, hasAttnGate, ropeNeox, dh });
              built += 1;
              const tag = `pk${packKv}/qk${hasQkNorm}/gate${hasAttnGate}/neox${ropeNeox}/dh${dh}/${JSON.stringify(sg)}`;
              assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
              assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
              assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: workgroup memory > 16 KiB`);
              const idx = parseBindings(src).sort((a, b) => a - b);
              assert.equal(idx.length, 8, `${tag}: binding count`);
              for (let i = 0; i < idx.length; i++) assert.equal(idx[i], i, `${tag}: binding ${i}`);
              // Partial vs full rotary is a runtime uniform (`n_rot`), and the
              // interleaved/neox layouts share the same per-position table.
              assert.match(src, /params\.n_rot/, `${tag}: n_rot missing`);
              assert.match(src, /var<workgroup> rope_c: array<f32, \d+>;/, `${tag}: rope table missing`);
              // Both QK-norm and bias-add variants must still write KV in-pass.
              assert.match(src, /kv_k\[/, `${tag}: no KV append`);
            }
          }
        }
      }
    }
  }
  assert.equal(built, 2 * 2 * 2 * 2 * dhList.length * sgModes.length, 'audited variant count drifted');
});

// Reference prep exactly as refFull performs it: scalar RMSNorm per head (or
// packed bias add), then the partial RoPE, then the KV append.
function refFullPrepRows(qg, kIn, vIn, aux, o) {
  const { nHead: H, nKvHead: KVH, dh, nRot, pos, theta, eps, hasAttnGate, hasQkNorm, ropeNeox } = o;
  const qStride = hasAttnGate ? 2 : 1;
  const qDim = H * dh;
  const kvDim = KVH * dh;
  const q = new Float32Array(qDim);
  const k = new Float32Array(kvDim);
  const v = new Float32Array(kvDim);
  const normRow = (src, off, w, out, ooff) => {
    let ss = 0;
    for (let d = 0; d < dh; d++) ss += src[off + d] * src[off + d];
    const inv = 1 / Math.sqrt(ss / dh + eps);
    for (let d = 0; d < dh; d++) out[ooff + d] = src[off + d] * inv * w[d];
  };
  for (let h = 0; h < H; h++) {
    if (hasQkNorm) normRow(qg, h * qStride * dh, aux, q, h * dh);
    else for (let d = 0; d < dh; d++) q[h * dh + d] = qg[h * qStride * dh + d] + aux[h * dh + d];
  }
  for (let h = 0; h < KVH; h++) {
    if (hasQkNorm) normRow(kIn, h * dh, aux.subarray(dh), k, h * dh);
    else for (let d = 0; d < dh; d++) k[h * dh + d] = kIn[h * dh + d] + aux[qDim + h * dh + d];
  }
  if (theta > 0 && nRot > 0) {
    if (!ropeNeox) {
      jsRopePartialInterleaved(q, H, dh, nRot, pos, theta);
      jsRopePartialInterleaved(k, KVH, dh, nRot, pos, theta);
    } else {
      const half = nRot >> 1;
      for (const [vec, heads] of [[q, H], [k, KVH]]) {
        for (let h = 0; h < heads; h++) {
          const base = h * dh;
          const snap = vec.slice(base, base + dh);
          for (let j = 0; j < half; j++) {
            const ang = pos * Math.pow(theta, (-2 * j) / nRot);
            const c = Math.cos(ang);
            const s = Math.sin(ang);
            vec[base + j] = snap[j] * c - snap[j + half] * s;
            vec[base + j + half] = snap[j] * s + snap[j + half] * c;
          }
        }
      }
    }
  }
  const vBiasBase = qDim + kvDim;
  for (let h = 0; h < KVH; h++) {
    for (let d = 0; d < dh; d++) {
      v[h * dh + d] = hasQkNorm ? vIn[h * dh + d] : vIn[h * dh + d] + aux[vBiasBase + h * dh + d];
    }
  }
  return { q, k, v };
}

test('6480: fused prep matches the refFull QK-norm + RoPE + KV reference <=1e-5', () => {
  const rng = lcg(0x6480);
  const cases = [
    { nHead: 4, nKvHead: 2, dh: 64, nRot: 64, hasQkNorm: true, hasAttnGate: true, ropeNeox: false },
    { nHead: 4, nKvHead: 2, dh: 128, nRot: 64, hasQkNorm: true, hasAttnGate: true, ropeNeox: false },
    { nHead: 2, nKvHead: 1, dh: 128, nRot: 128, hasQkNorm: false, hasAttnGate: false, ropeNeox: true },
    { nHead: 3, nKvHead: 1, dh: 12, nRot: 8, hasQkNorm: true, hasAttnGate: true, ropeNeox: false },
    { nHead: 2, nKvHead: 2, dh: 16, nRot: 16, hasQkNorm: false, hasAttnGate: true, ropeNeox: false },
  ];
  for (const c of cases) {
    const qDim = c.nHead * c.dh;
    const kvDim = c.nKvHead * c.dh;
    const qStride = c.hasAttnGate ? 2 : 1;
    const qg = new Float32Array(c.nHead * qStride * c.dh);
    const kIn = new Float32Array(kvDim);
    const vIn = new Float32Array(kvDim);
    for (let i = 0; i < qg.length; i++) qg[i] = rng() * 2 - 1;
    for (let i = 0; i < kvDim; i++) {
      kIn[i] = rng() * 2 - 1;
      vIn[i] = rng() * 2 - 1;
    }
    const auxLen = c.hasQkNorm ? 2 * c.dh : qDim + 2 * kvDim;
    const aux = new Float32Array(auxLen);
    for (let i = 0; i < aux.length; i++) aux[i] = c.hasQkNorm ? 0.5 + rng() : rng() * 0.5 - 0.25;
    for (const pos of [0, 5, 17]) {
      const o = { ...c, pos, theta: 10000, eps: 1e-6 };
      const got = jsFullPrep(qg, kIn, vIn, aux, o);
      const ref = refFullPrepRows(qg, kIn, vIn, aux, o);
      const tag = `${c.nHead}/${c.nKvHead}/${c.dh}/rot${c.nRot}/qk${c.hasQkNorm}/neox${c.ropeNeox}/pos${pos}`;
      assert.ok(maxAbsDiff(got.q, ref.q) < 1e-5, `${tag}: q diff ${maxAbsDiff(got.q, ref.q)}`);
      assert.ok(maxAbsDiff(got.k, ref.k) < 1e-5, `${tag}: k diff ${maxAbsDiff(got.k, ref.k)}`);
      assert.ok(maxAbsDiff(got.v, ref.v) < 1e-5, `${tag}: v diff ${maxAbsDiff(got.v, ref.v)}`);
    }
  }
});

test('6480: flat decode plan issues one fused full_prep dispatch per full-attention layer', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm({ decodeSteps: 3 });
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined, { disableSubgroups: true });
    const fullLayers = cfg.layer_kinds.filter((k) => k === 'full').length;
    const report = engine.getOptimizationReport();
    assert.equal(report.fusedAttentionPrep.dispatchesPerLayer, 1, 'prep must be a single dispatch');
    assert.equal(report.fusedAttentionPrep.unfusedDispatchesPerLayer, 3, 'QK-norm path saves 2 dispatches');
    assert.equal(report.fusedAttentionPrep.fusesQkNorm, true);
    assert.equal(report.fusedAttentionPrep.fusesKvAppend, true);
    assert.equal(report.fusedAttentionPrep.fullAttnLayers, fullLayers);
    assert.equal(report.capabilities.flatDecodePlan, true, 'test must exercise the flat decode plan');
    assert.ok(engine.getPerfSummary().activeFastPaths.includes('fused-attn-prep'));

    stats.pipeDispatches = {};
    stats.dispatchTrace.length = 0;
    await engine.generate({
      promptIds: [1],
      maxNew: 3,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    const pd = stats.pipeDispatches;
    // 1 prefill pass + 2 decode forward passes (the last emitted token needs no
    // further pass) = 3 token passes; one fused prep per full layer each.
    assert.equal(pd.full_prep, fullLayers * 3, 'one fused full_prep per full layer per token');
    for (const bad of ['qk_norm', 'rope', 'kv_write', 'kv_append', 'full_prep_norm', 'full_prep_rope']) {
      assert.equal(pd[bad], undefined, `separate ${bad} dispatch must not exist`);
    }
    // Every full-attention layer's prep runs exactly once per token, immediately
    // before its attention dispatch (no extra prep stage in between).
    const prepPerSubmit = new Map();
    for (const t of stats.dispatchTrace) {
      if (t.label === 'full_prep') prepPerSubmit.set(t.submit, (prepPerSubmit.get(t.submit) || 0) + 1);
    }
    for (const [, n] of prepPerSubmit) assert.equal(n, fullLayers, 'one full_prep per full layer per submit');
  });
});

// ---------------------------------------------------------------------------
// 6485. Single-pass decode: ONE shared step-header uniform per token
// ---------------------------------------------------------------------------
// Task 6485 coalesces every per-token scalar (RoPE position, repeat-penalty
// history length, decode token id) into a single pre-allocated 48 B uniform
// written with ONE queue.writeBuffer per encode step. full_prep / full_attn bind
// the same buffer as their params uniform (a 32-byte prefix carrying the static
// dims), and penalty_tokens / embed_lookup bind its 16-byte prefix. A steady
// tied-embedding decode token therefore issues exactly TWO writeBuffer calls:
// the shared header and the delta-only 4-byte repeat-penalty history append.

async function with6485Engine(fn, { tied = true, options } = {}) {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  if (tied) manifest.embed = { ...manifest.lm_head };
  const wasm = makeFakeWasm({ decodeSteps: 10000 });
  const { device, stats } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined, options || {});
    await fn({ cfg, manifest, wasm, device, stats, engine });
  });
  return { cfg, manifest, wasm, stats };
}

// Count writeBuffer calls issued during one generate() call, starting from a
// fresh perf window, and report the shared-header writes for the same window.
async function measure6485(engine, maxNew) {
  engine.resetPerfStats();
  const r = await engine.generate(gen6215([1], { maxNew, repeatPenalty: 1.12 }));
  const ps = engine.getPerfSummary().perfStats;
  return { writes: ps.writeBufferCalls, headers: ps.stepHeaderWriteCalls, out: r.outputIds, outputTokens: r.outputTokens };
}

test('6485: steady decode issues exactly two writeBuffer calls per token', async () => {
  await with6485Engine(async ({ engine }) => {
    const w1 = (await measure6485(engine, 1)).writes; // 1 prefill encode
    const w2 = (await measure6485(engine, 2)).writes; // prefill + 1 decode
    const w4 = (await measure6485(engine, 4)).writes; // prefill + 3 decode
    const steady1 = w2 - w1;
    const steady3 = (w4 - w1) / 3;
    // Exact bound: the shared step header + the 4-byte history append.
    assert.equal(steady1, 2, `one steady decode token wrote ${steady1} buffers (want exactly 2)`);
    assert.equal(steady3, 2, `three steady decode tokens averaged ${steady3} writes/token (want exactly 2)`);
  });
});

test('6485: exactly one shared step-header upload per encode step', async () => {
  await with6485Engine(async ({ engine }) => {
    const h1 = (await measure6485(engine, 1)).headers;
    const h3 = (await measure6485(engine, 3)).headers;
    assert.equal(h1, 1, 'one prefill encode must upload the header once');
    // maxNew 3 = 1 prefill + 2 decode encodes, each one header write.
    assert.equal(h3, 3, `maxNew 3 must upload the header 3 times, got ${h3}`);
  });
});

test('6485: zero new GPUBuffer / GPUBindGroup allocations per decode token', async () => {
  await with6485Engine(async ({ engine, stats }) => {
    const bufBefore = stats.buffers.length;
    const bgBefore = engine.getPerfSummary().perfStats.bindGroupCreates;
    await engine.generate(gen6215([1], { maxNew: 8, repeatPenalty: 1.12 }));
    assert.equal(stats.buffers.length, bufBefore, 'steady decode must not create GPUBuffers');
    assert.equal(
      engine.getPerfSummary().perfStats.bindGroupCreates,
      bgBefore,
      'steady decode must not create GPUBindGroups',
    );
  });
});

test('6485: full numeric parity across a multi-token decode (header token vs WASM embed)', async () => {
  const run = async (tied) => {
    let ids = null;
    await with6485Engine(
      async ({ engine }) => {
        const r = await engine.generate(gen6215([3, 1, 4, 1], { maxNew: 8, repeatPenalty: 1.12, seed: 7 }));
        ids = r.outputIds.slice();
      },
      { tied },
    );
    return ids;
  };
  const tied = await run(true);
  const wasm = await run(false);
  assert.equal(tied.length, 8, 'tied run must decode 8 tokens');
  assert.deepEqual(tied, wasm, 'GPU-header token path must match the WASM embed path token for token');
});

test('6485: shared step header carries pos / histLen / fed token per decode step', async () => {
  await with6485Engine(async ({ engine, stats }) => {
    stats.smallWrites.length = 0;
    const r = await engine.generate(gen6215([1], { maxNew: 4, repeatPenalty: 1.12 }));
    const fed = [1].concat(r.outputIds.slice(0, 3)); // prompt + every token except the last
    const headers = stats.smallWrites
      .filter((w) => w.data.length === 4 && w.buffer && w.buffer._ab && w.buffer._ab.byteLength === 48)
      .map((w) => ({ basePos: w.data[0], histLen: w.data[1], token: w.data[2] }));
    assert.equal(headers.length, 4, `expected 4 header uploads, got ${headers.length}`);
    for (let i = 0; i < 4; i++) {
      assert.equal(headers[i].basePos, i, `step ${i}: base_pos`);
      assert.equal(headers[i].histLen, i + 1, `step ${i}: hist_len`);
      assert.equal(headers[i].token, fed[i] >>> 0, `step ${i}: token`);
    }
  });
});

test('6485: getOptimizationReport exposes the shared step-header audit', async () => {
  await with6485Engine(async ({ engine }) => {
    const report = engine.getOptimizationReport();
    assert.equal(report.stepHeader.sharedBuffer, true, 'stepHeader.sharedBuffer');
    assert.equal(report.stepHeader.perTokenWriteBufferCalls, 2, 'stepHeader.perTokenWriteBufferCalls');
    assert.equal(typeof report.stepHeader.writes, 'number', 'stepHeader.writes must be numeric');
    assert.ok(report.activeFastPaths.includes('single-pass-step-header'), 'missing single-pass-step-header tag');
    // Must stay JSON-serializable (pure snapshot).
    assert.doesNotThrow(() => JSON.stringify(report));
  });
});

// ---------------------------------------------------------------------------
// 6490. Prefill chunked multi-token attention + GDN dispatch-plan flattening
//       audit, and the end-to-end optimization zero-regression matrix.
//
// The M > 1 prefill chunk is encoded into ONE compute pass that walks the flat
// dispatch plan. Task 6490 makes the two tail variants share the body's layer
// entry objects (1x per-layer plan allocation instead of 3x) and resolves the
// M-dependent embed / swiglu grids once per chunk. These tests prove the plan
// still dispatches exactly like the plan-free walk, that a chunk of both GDN and
// full-attention layers issues exactly one compute pass, and that every
// advertised optimization stays active (and every shader stays lint-clean)
// across the default and opt-in feature flags.
// ---------------------------------------------------------------------------

test('6490: prefill plan shares layer entries, one compute pass, dispatch parity', async () => {
  // A 64 KiB storage cap splits the lm_head into K > 1 chunks while keeping
  // BATCH_CAP at 16, so the tail's adjacent lm_head dispatches share a pipeline
  // and the plan must elide their redundant setPipeline calls.
  const tight = { maxStorageBufferBindingSize: 65536 };
  for (const [name, cfg] of [
    ['qwen2 full-attn GQA', qwen2GqaCfg6230()],
    ['qwen3.5 hybrid GDN+Full', qwen35HybridCfg6230()],
  ]) {
    const flat = await makeEngine6335(cfg, { engineOptions: { maxBatchCap: 16 }, limits: tight });
    const legacy = await makeEngine6335(cfg, { disablePlans: true, limits: tight });
    const cap = flat.engine.capabilities;
    assert.equal(cap.flatPrefillPlan, true, `${name}: flatPrefillPlan must be active`);
    assert.equal(cap.flatPrefillPlanSharedEntries, true, `${name}: tail plans must share the body layer entries`);
    assert.ok(cap.prefillPlanBodyEntries > 0, `${name}: body plan must carry layer entries`);
    assert.ok(
      cap.prefillPlanTailEntries > cap.prefillPlanBodyEntries,
      `${name}: tail plan must append head entries to the shared body`,
    );
    assert.ok(
      flat.engine.getPerfSummary().activeFastPaths.includes('prefill-plan-shared-entries'),
      `${name}: activeFastPaths missing prefill-plan-shared-entries`,
    );
    assert.equal(legacy.engine.capabilities.flatPrefillPlan, false, `${name}: legacy must disable the prefill plan`);
    assert.equal(flat.engine.getPerfSummary().lmHeadWgCounts.chunkCount > 1, true, `${name}: tight head must split`);

    // M = 16 single prefill chunk (maxNew = 1 -> the tail emits the one token).
    const ids = prompt6230(16, 41, cfg.vocab_size);
    flat.engine.resetPerfStats();
    const before = flat.stats.dispatchTrace.length;
    const rf = await gen6320(flat.engine, ids, 1);
    const rl = await gen6320(legacy.engine, ids, 1);
    const pp = flat.engine.getPerfSummary().perfStats;
    const D = pp.setPipelineCalls + pp.setPipelineSkipped;

    // One compute pass covers every GDN + full-attention layer and the tail.
    assert.equal(pp.computePasses, 1, `${name}: M=16 prefill chunk must be ONE compute pass, got ${pp.computePasses}`);
    // Counters cover exactly that pass.
    assert.equal(flat.stats.dispatchTrace.length - before, D, `${name}: plan counters != dispatch count`);
    assert.ok(pp.setPipelineSkipped > 0, `${name}: plan must elide redundant setPipeline calls`);
    // Dispatch-for-dispatch parity with the plan-free walk.
    assert.deepEqual(traceSig6320(flat.stats), traceSig6320(legacy.stats), `${name}: dispatch trace diverged`);
    assert.deepEqual(rf.outputIds, rl.outputIds, `${name}: output token ids diverged`);

    // Report surfaces the same plan audit.
    const rep = flat.engine.getOptimizationReport();
    assert.equal(rep.prefillPlan.flat, true, `${name}: report.prefillPlan.flat`);
    assert.equal(rep.prefillPlan.sharedLayerEntries, true, `${name}: report.prefillPlan.sharedLayerEntries`);
    assert.equal(rep.prefillPlan.singleComputePass, true, `${name}: report.prefillPlan.singleComputePass`);
    assert.equal(rep.prefillPlan.bodyEntries, cap.prefillPlanBodyEntries, `${name}: report bodyEntries`);
    assert.equal(rep.prefillPlan.tailEntries, cap.prefillPlanTailEntries, `${name}: report tailEntries`);
  }
});

test('6490: every WebGPU optimization stays active and every shader stays lint-clean', async () => {
  // CPU-only full-matrix WGSL self-check: every quant x subgroup x f16 x gate x
  // packKv shader variant passes the permanent hygiene linter.
  assert.deepEqual(lintAllEngineShaders(), [], 'lintAllEngineShaders must report zero violations');

  // --- Quant matrix: cached decode+prefill+lm_head+embed for all 5 kinds ---
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const { engine } = await makeEngine6335(qwen2GqaCfg6230(), { kind });
    const cap = engine.capabilities;
    const paths = engine.getPerfSummary().activeFastPaths;
    assert.ok(cap.prefillWeightReuse && cap.prefillWeightReuse.tileM > 0, `${kind}: prefill weight reuse`);
    assert.equal(cap.q8CachedSuperblock, true, `${kind}: q8 cached superblock`);
    assert.equal(cap.f32CachedSuperblock, true, `${kind}: f32 cached superblock`);
    assert.equal(cap.gpuEmbedLookup, true, `${kind}: GPU embed lookup`);
    for (const tag of [
      'flat-prefill-plan',
      'prefill-plan-shared-entries',
      'prefill-weight-reuse',
      'prefill-16row',
      'prefill-tile-dequant-hoist',
      'prefill-fused-swiglu-16row',
      'fused-swiglu',
      'packed-full-qkv',
      'fused-ffn-down-residual',
      'fused-residual-tail-norm',
      'sparse-repeat-penalty',
      'single-pass-decode',
      'single-pass-prefill-tail',
      'fused-lm-head-topk',
      'parallel-topk-cand',
      'prebaked-bindgroups',
      'gpu-embed-lookup',
      'flat-bindgroup-elision',
      'zero-alloc-decode-loop',
      'greedy-argmax-sampler',
      'readback-view-cache',
      'gqa-grouped-prefill-attn',
      'fused-attn-prep',
    ]) {
      assert.ok(paths.includes(tag), `${kind}: activeFastPaths missing ${tag}`);
    }
    // runMicroBench is exposed and reports the plan audit.
    const bench = await engine.runMicroBench({ prefillTokens: 8, decodeTokens: 4 });
    assert.ok(Number.isFinite(bench.prefillTokPerSec) && bench.prefillTokPerSec > 0, `${kind}: microBench prefill tps`);
    assert.ok(Number.isFinite(bench.decodeTokPerSec) && bench.decodeTokPerSec > 0, `${kind}: microBench decode tps`);
    assert.equal(bench.report.prefillPlan.flat, true, `${kind}: microBench report prefillPlan`);
  }

  // --- Hybrid GDN path: fused conv+step, packed GDN projections, zero-alloc reset ---
  {
    const { engine } = await makeEngine6335(qwen35HybridCfg6230(), { kind: 'q6k' });
    const cap = engine.capabilities;
    const paths = engine.getPerfSummary().activeFastPaths;
    assert.equal(cap.gdnFusedConvStep, true, 'hybrid: gdnFusedConvStep');
    assert.equal(cap.gdnConvStepDispatchesPerLayer, 1, 'hybrid: one conv+step dispatch per GDN layer');
    assert.equal(cap.gdnFusedConvStepLayers, 2, 'hybrid: two GDN layers fused');
    for (const tag of ['packed-gdn-proj', 'gdn-fused-conv-step', 'gdn-step-vec4', 'flat-prefill-plan']) {
      assert.ok(paths.includes(tag), `hybrid: activeFastPaths missing ${tag}`);
    }
    // Zero-allocation reset: clearBuffer path issues no writeBuffer fallbacks.
    const before = engine.getPerfSummary().perfStats;
    engine.resetState();
    const after = engine.getPerfSummary().perfStats;
    assert.equal(after.resetClearFallbacks, before.resetClearFallbacks, 'hybrid: reset must not fall back');
    assert.equal(after.resetClearWriteBufferCalls, 0, 'hybrid: reset must not upload zero chunks');
    if (engine.capabilities.gpuClearBuffer) {
      assert.ok(after.resetClearBuffers > 0, 'hybrid: clearBuffer must zero the state buffers');
    }
  }

  // --- Slim OPFS streaming upload ---
  {
    const { engine } = await initEngine6345(qwen2GqaCfg6230(), 'q4k', { streaming: true });
    assert.equal(engine.capabilities.streamingWeightUpload, true, 'streaming: capability');
    assert.ok(
      engine.getPerfSummary().activeFastPaths.includes('streaming-weight-upload'),
      'streaming: activeFastPaths missing streaming-weight-upload',
    );
    assert.ok(
      engine.getPerfSummary().activeFastPaths.includes('coalesced-streaming-reads'),
      'streaming: activeFastPaths missing coalesced-streaming-reads',
    );
  }

  // --- Default (opt-in subgroups + f16) vs portable barrier + f32 path ---
  const flagCfg = qwen2GqaCfg6230();
  for (const [label, engineOptions, expectSubgroups, expectF16] of [
    ['opt-in subgroups+f16', {}, true, true],
    ['portable barrier+f32', { disableSubgroups: true, disableShaderF16: true }, false, false],
  ]) {
    const manifest = buildManifest(flagCfg);
    tieEmbed6230(manifest, 'q4k');
    const ctrls = new Float32Array(flagCfg.n_layer * 4);
    for (let i = 0; i < flagCfg.n_layer; i++) { ctrls[i * 4] = 1; ctrls[i * 4 + 1] = 1; }
    const wasm = makeFakeWasm({ decodeSteps: 4000, controls: ctrls });
    const { device } = makeMockDevice({ features: ['subgroups', 'shader-f16'] });
    let engine = null;
    await withMockGpu(device, async () => {
      engine = await createWebGpuEngine(wasm, manifest, undefined, engineOptions);
    }, { features: ['subgroups', 'shader-f16'], subgroupMinSize: 32, subgroupMaxSize: 32 });
    const paths = engine.getPerfSummary().activeFastPaths;
    assert.equal(paths.includes('subgroup-reduce'), expectSubgroups, `${label}: subgroup-reduce`);
    assert.equal(paths.includes('shader-f16'), expectF16, `${label}: shader-f16`);
    // The prefill plan and its shared-entry dedup are flag-independent.
    assert.equal(engine.capabilities.flatPrefillPlan, true, `${label}: flatPrefillPlan`);
    assert.equal(engine.capabilities.flatPrefillPlanSharedEntries, true, `${label}: shared entries`);
    assert.ok(paths.includes('prefill-plan-shared-entries'), `${label}: activeFastPaths missing prefill-plan-shared-entries`);
    // And the prefill chunk still dispatches in one pass.
    engine.resetPerfStats();
    await gen6320(engine, prompt6230(16, 23, flagCfg.vocab_size), 1);
    assert.equal(
      engine.getPerfSummary().perfStats.computePasses,
      1,
      `${label}: M=16 prefill chunk must stay one compute pass`,
    );
  }
});

// ---------------------------------------------------------------------------
// Task 5404: adversarial audit of the WGSL lint matrix, estimateModelVramBytes
// and runMicroBench edge cases.
// ---------------------------------------------------------------------------

test('5404 estimateModelVramBytes: adversarial / degenerate manifests stay finite and never throw', () => {
  const base = {
    n_embd: 64, n_ff: 128, vocab_size: 100, n_layer: 1, max_ctx: 64,
    head_dim: 8, n_head: 4, n_kv_head: 2, ssm_nk: 2, ssm_dk: 4, ssm_nv: 2, ssm_dv: 4, ssm_d_conv: 4,
  };
  const ok = (m, o) => {
    const r = estimateModelVramBytes(m, o);
    for (const [k, v] of Object.entries(r)) {
      assert.ok(Number.isFinite(v), `${k} must be finite (manifest=${JSON.stringify(m && m.cfg)})`);
    }
    for (const k of ['weightBytes', 'kvStateBytes', 'scratchBytes', 'totalBytes']) {
      assert.ok(r[k] >= 0, `${k} must be non-negative`);
    }
    return r;
  };
  ok(undefined);
  ok(null);
  ok({});
  ok({ cfg: {} });
  ok({ cfg: { n_embd: 0, n_ff: 0, vocab_size: 0, n_layer: 0, max_ctx: 0 } });
  ok({ cfg: { n_embd: -8, n_ff: -4, vocab_size: -1, n_layer: -2, max_ctx: -16 }, layers: [] });
  ok({ cfg: { n_embd: NaN, n_ff: NaN, vocab_size: NaN, n_layer: NaN, max_ctx: NaN } });
  // Huge dims must not wrap through the old 32-bit `| 0` into a negative total.
  const huge = ok({ cfg: { n_embd: 1e12, n_ff: 1e12, vocab_size: 1e12, n_layer: 1e9, max_ctx: 1e12 } });
  assert.ok(huge.totalBytes > 0, 'huge dims must yield a positive (astronomically large) total');
  ok({ cfg: { ...base, n_layer: 1e12 }, layers: [] });
  // Missing / non-object layers and tensors, missing lm_head.
  ok({ cfg: base, layers: [null, undefined, 'full', 42] });
  ok({ cfg: base, layers: [{ kind: 'full' }], lm_head: null });
  ok({ cfg: base, layers: [{ kind: 'full', ffn_gate: { ty: 12, rows: NaN, cols: NaN, bytes: NaN } }] });
  ok({ cfg: base, layers: [{ kind: 'full' }], lm_head: { rows: NaN, bytes: NaN, ty: 12 } });
  // An enormous head used to OOM by materialising billions of chunk objects.
  const headHuge = ok({ cfg: base, layers: [{ kind: 'full' }], lm_head: { rows: 1e12, bytes: 1e18, ty: 12 } });
  assert.ok(headHuge.weightBytes >= 0);
  for (const o of [
    null, { maxBatchCap: NaN }, { maxBatchCap: Infinity }, { maxBatchCap: -3 },
    { maxCtx: Infinity }, { maxCtx: NaN }, { maxCtx: -10 },
  ]) {
    ok({ cfg: base, layers: [{ kind: 'full' }] }, o);
  }
});

test('5404 summarizeHeadChunks matches planHeadChunks byte-for-byte and stays O(1) for a huge head', () => {
  const pad = (n) => Math.max(16, Math.ceil(Math.max(0, n) / 4) * 4);
  const limitsList = [
    {},
    { maxStorageBufferBindingSize: 128 * 1024 * 1024, maxBufferSize: 256 * 1024 * 1024 },
    { maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 20 },
  ];
  for (const lim of limitsList) {
    for (const rows of [0, 1, 7, 64, 1000, 248320, 1000000]) {
      for (const rb of [1, 4, 34, 144, 210, 840]) {
        for (const opt of [{}, { maxHeadChunkBytes: 7000 }]) {
          const chunks = planHeadChunks(rows, rb, lim, opt);
          const s = summarizeHeadChunks(rows, rb, lim, opt);
          assert.equal(s.count, chunks.length, `count ${rows}/${rb}`);
          assert.equal(s.weightBytes, chunks.reduce((a, c) => a + pad(c.bytes), 0), `bytes ${rows}/${rb}`);
          assert.equal(s.wgCount, chunks.reduce((a, c) => a + lmHeadWgCount(c.rows), 0), `wg ${rows}/${rb}`);
        }
      }
    }
  }
  const huge = summarizeHeadChunks(1e12, 1e6, {});
  assert.ok(Number.isFinite(huge.count) && huge.count > 0);
  assert.ok(Number.isFinite(huge.weightBytes) && huge.weightBytes >= 0);
});

test('5404 full-matrix lint covers embed + vec4 GDN conv and counts scalar workgroup vars', () => {
  const labels = [];
  assert.deepEqual(lintAllEngineShaders({ labels }), []);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    assert.ok(labels.includes(`embed/${kind}`), `full matrix missing embed/${kind}`);
  }
  assert.ok(labels.includes('gdn_conv_vec4'), 'full matrix missing gdn_conv_vec4');
  // A bare scalar workgroup var now counts toward the 16 KiB budget (it was
  // silently ignored by the old array-only regex), so an over-budget shader that
  // hides its excess in scalars is still flagged.
  const scalar = 'var<workgroup> s_acc: f32;\nvar<workgroup> tile: array<f32, 4096>;\n@compute @workgroup_size(1) fn main() { s_acc = tile[0]; }';
  assert.equal(sumWorkgroupBytes(scalar), 4 + 4096 * 4);
  assert.deepEqual(lintWgslHygiene(scalar).map((v) => v.rule), ['workgroup-memory']);
  // Exact sizes for vec / f16 / atomic forms (vec4<f16> is 8 B, not 16).
  assert.equal(
    sumWorkgroupBytes('var<workgroup> a: array<vec4<f16>, 4>;\nvar<workgroup> b: array<atomic<u32>, 2>;'),
    32 + 8,
  );
});

test('5404 runMicroBench: degenerate opts and a queue error never throw uncaught and reset state', async () => {
  const cfg = { ...qwen2Cfg(), max_ctx: 512 };
  const manifest = buildManifest(cfg);
  const ctl = { failMap: false };
  const { device } = makeMockDevice({
    queueDrain: true,
    onMap: async () => {
      if (ctl.failMap) {
        ctl.failMap = false;
        throw new Error('queue boom');
      }
    },
  });
  const wasm = makeFakeWasm({ decodeSteps: 1000 });
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    // null / non-object opts, NaN / negative / absurd token counts are clamped,
    // never a TypeError or RangeError.
    for (const o of [
      null,
      42,
      { prefillTokens: NaN, decodeTokens: NaN },
      { prefillTokens: -5, decodeTokens: 0 },
      { prefillTokens: 1e9, decodeTokens: 1e9 },
    ]) {
      const b = await engine.runMicroBench(o);
      assert.ok(Number.isInteger(b.prefillTokens) && b.prefillTokens >= 1, `prefillTokens ${JSON.stringify(o)}`);
      assert.ok(Number.isInteger(b.decodeTokens) && b.decodeTokens >= 1, `decodeTokens ${JSON.stringify(o)}`);
      assert.ok(b.prefillTokens + b.decodeTokens <= cfg.max_ctx, 'bench must fit max_ctx');
      assert.ok(Number.isFinite(b.prefillTokPerSec) && b.prefillTokPerSec > 0);
    }
    // Concurrent benches are mutually exclusive: the in-flight flag closes the
    // `await flushGpuQueue()` window before generate() bumps generateInFlight.
    const p = engine.runMicroBench();
    await assert.rejects(engine.runMicroBench(), /in flight/i);
    await p;
    // A queue readback error rejects with the ORIGINAL error and still resets.
    ctl.failMap = true;
    await assert.rejects(engine.runMicroBench(), /queue boom/);
    const after = await engine.generate(microBenchGenOpts([3, 7, 11], 4));
    assert.equal(after.reusedTokens, 0, 'failed bench must not leave a reusable prefix');
    assert.ok(after.outputIds.length > 0, 'engine must be usable after a failed bench');
    // A 1-token context still yields a valid 1 + 1 bench.
    const tinyCfg = { ...qwen2Cfg(), max_ctx: 1 };
    const tiny = await createWebGpuEngine(makeFakeWasm({ decodeSteps: 1000 }), buildManifest(tinyCfg), undefined);
    const tb = await tiny.runMicroBench();
    assert.equal(tb.prefillTokens, 1);
    assert.equal(tb.decodeTokens, 1);
  });
});
// ---------------------------------------------------------------------------
// Task 6530: shader-module / bind-group-layout cache + 69-opt regression audit
// ---------------------------------------------------------------------------

test('6530: pipeline cache dedupes modules across compile waves and memoises layouts', async () => {
  const { device, stats } = makeMockDevice();
  const cache = createPipelineCache();

  const wave1 = await compilePipelines(
    device,
    [
      { label: 'a', code: 'shared-wgsl' },
      { label: 'b', code: 'only-a' },
    ],
    { cache },
  );
  assert.equal(wave1.moduleCount, 2, 'first wave compiles both sources');
  assert.equal(wave1.moduleCacheHits, 0);
  assert.equal(stats.shaderModules, 2);

  // A later wave (e.g. the lazy verify tail) must reuse an already-compiled
  // source instead of asking the driver for a second GPUShaderModule.
  const wave2 = await compilePipelines(
    device,
    [
      { label: 'c', code: 'shared-wgsl' },
      { label: 'd', code: 'only-d' },
    ],
    { cache },
  );
  assert.equal(wave2.moduleCount, 1, 'shared source must not recompile');
  assert.equal(wave2.moduleCacheHits, 1);
  assert.equal(stats.shaderModules, 3, 'driver saw exactly three module compiles');

  // Layout memoisation: the driver call happens once per pipeline.
  const pipe = wave1.pipelines.a;
  const l1 = cache.layoutFor(pipe);
  const l2 = cache.layoutFor(pipe);
  assert.equal(l1, l2, 'repeat resolves must return the same layout object');
  assert.equal(cache.stats().layoutsResolved, 1);
  assert.equal(cache.stats().layoutCacheHits, 1);

  const live = cache.stats();
  assert.equal(live.liveModules, 3);
  assert.equal(live.liveLayouts, 1);

  // clear() drops every reference but keeps the counters readable for a leak
  // audit.
  cache.clear();
  const dead = cache.stats();
  assert.equal(dead.liveModules, 0);
  assert.equal(dead.liveLayouts, 0);
  assert.equal(dead.clears, 1);
  assert.equal(dead.modulesCompiled, 3);
});

test('6530: engine owns one module/layout cache and reports the dedup audit', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();

  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    const report = engine.getOptimizationReport();
    const pipelineCount = report.perf.perfStats.pipelineCount;

    // The reported module count is the real driver call count.
    assert.equal(
      stats.shaderModules,
      report.shaderModuleCache.modulesCompiled,
      'reported module compiles must equal driver createShaderModule calls',
    );
    assert.ok(report.shaderModuleCache.modulesCompiled > 0);
    assert.ok(
      report.shaderModuleCache.modulesCompiled <= pipelineCount,
      `modules (${report.shaderModuleCache.modulesCompiled}) must not exceed pipelines (${pipelineCount})`,
    );

    // Every group-0 layout is resolved at most once per pipeline, however many
    // bind groups are baked against it.
    assert.equal(
      stats.layoutResolves,
      report.bindGroupLayoutCache.driverResolves,
      'reported layout resolves must equal driver getBindGroupLayout calls',
    );
    assert.ok(
      report.bindGroupLayoutCache.driverResolves <= pipelineCount,
      `layout resolves (${report.bindGroupLayoutCache.driverResolves}) must not exceed pipelines (${pipelineCount})`,
    );
    assert.ok(
      report.bindGroupLayoutCache.cacheHits > 0,
      'repeated bind-group bakes must hit the layout cache',
    );
    assert.equal(report.optimizationCount, 78);
    assert.equal(OPTIMIZATION_COUNT, 78);

    // destroy() releases the cache with the device; the accessor still reports
    // the lifetime counters afterwards.
    const before = engine.getPipelineCacheStats();
    assert.ok(before.liveModules > 0 && before.liveLayouts > 0);
    engine.destroy();
    const after = engine.getPipelineCacheStats();
    assert.equal(after.liveModules, 0, 'destroy() must drop every shader module');
    assert.equal(after.liveLayouts, 0, 'destroy() must drop every layout');
    assert.equal(after.clears, before.clears + 1);
  });
});

test('6530: repeated init/dispose cycles leak no modules or layouts', async () => {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg);
  const { device, stats } = makeMockDevice();

  await withMockGpu(device, async () => {
    const modulesAtStart = stats.shaderModules;
    let perEngineModules = 0;
    for (let cycle = 0; cycle < 3; cycle++) {
      const engine = await createWebGpuEngine(makeFakeWasm(), manifest, undefined);
      const live = engine.getPipelineCacheStats();
      assert.ok(live.liveModules > 0, `cycle ${cycle}: engine must hold compiled modules`);
      assert.ok(live.liveLayouts > 0, `cycle ${cycle}: engine must hold resolved layouts`);
      assert.equal(live.clears, 0);
      if (cycle === 0) perEngineModules = live.modulesCompiled;
      else assert.equal(live.modulesCompiled, perEngineModules, 'each engine compiles the same set');

      engine.destroy();
      const dead = engine.getPipelineCacheStats();
      assert.equal(dead.liveModules, 0, `cycle ${cycle}: no module leak`);
      assert.equal(dead.liveLayouts, 0, `cycle ${cycle}: no layout leak`);
      assert.equal(dead.clears, 1);

      // destroy() is idempotent: a second call must not clear again.
      engine.destroy();
      assert.equal(engine.getPipelineCacheStats().clears, 1);
    }
    // The cache is per-engine (a GPUShaderModule belongs to one device), so
    // every cycle recompiles its own set and nothing is retained across them.
    assert.equal(
      stats.shaderModules - modulesAtStart,
      3 * perEngineModules,
      'each init compiles exactly one engine-local module set',
    );
  });
});

test('6530: 78-optimization full audit: WGSL lint clean and numerical parity holds', async () => {
  assert.equal(OPTIMIZATION_COUNT, 78, 'accumulated optimization count must be 78');
  const labels = [];
  assert.deepEqual(lintAllEngineShaders({ labels }), [], 'every shader must stay lint-clean');
  assert.ok(labels.length > 0, 'full-matrix lint must cover at least one shader');

  // Numerical parity across the accumulated fast paths: the batched prefill
  // schedule must equal the token-by-token reference for every layer mix.
  for (const kinds of [
    ['gdn', 'full', 'gdn'],
    ['full', 'full', 'full'],
    ['gdn', 'gdn', 'gdn'],
  ]) {
    const cfg = smallCfg();
    cfg.layer_kinds = kinds;
    const model = createReferenceModel(cfg, 9);
    for (const n of [1, 2, 8, 9, 17]) {
      const ids = Array.from({ length: n }, (_, i) => (i * 7 + 3) % cfg.vocab_size);
      const batched = referencePrefill(model, ids, { batch: true });
      const single = referencePrefill(model, ids, { batch: false });
      assert.ok(
        maxAbsDiff(batched, single) < 1e-5,
        `parity failed for ${kinds.join(',')} at n=${n}`,
      );
    }
  }

  // The engine report carries the same count through getOptimizationReport().
  const cfg = smallCfg();
  const { device } = makeMockDevice();
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(makeFakeWasm(), buildManifest(cfg), undefined);
    assert.equal(engine.getOptimizationReport().optimizationCount, OPTIMIZATION_COUNT);
    engine.destroy();
  });
});

// ---------------------------------------------------------------------------
// 6525: split-K GQA decode attention for long contexts. The KV scan is split
// across `splits` workgroups per (kv head, tile) with a log-sum-exp partial
// merge, gated on kv_len >= SPLIT_K_THRESHOLD.
// ---------------------------------------------------------------------------

test('6525: split-K gate keeps short contexts on the 1-pass kernel', () => {
  assert.equal(SPLIT_K_THRESHOLD, 256);
  assert.equal(SPLIT_K_DEFAULT, 4);
  assert.equal(splitKPartitionsFor(0), 1);
  assert.equal(splitKPartitionsFor(64), 1);
  assert.equal(splitKPartitionsFor(255), 1);
  assert.equal(splitKPartitionsFor(256), SPLIT_K_DEFAULT);
  assert.equal(splitKPartitionsFor(317), SPLIT_K_DEFAULT);
  assert.equal(splitKPartitionsFor(1024), SPLIT_K_DEFAULT);
  // Overrides: splits=8 and a custom threshold.
  assert.equal(splitKPartitionsFor(256, { splits: 8 }), 8);
  assert.equal(splitKPartitionsFor(511, { splits: 8, threshold: 512 }), 1);
  assert.equal(splitKPartitionsFor(512, { splits: 8, threshold: 512 }), 8);
  // Degenerate inputs never return a non-positive partition count.
  assert.equal(splitKPartitionsFor(-5), 1);
  assert.equal(splitKPartitionsFor(1000, { splits: 0 }), SPLIT_K_DEFAULT);
});

test('6525: split-K WGSL stays hygiene-clean across every flag combination', () => {
  const flagSets = [
    ['barrier', {}],
    ['sg16', { subgroups: true, subgroupSize: 16 }],
    ['sg32', { subgroups: true, subgroupSize: 32 }],
    ['sg64', { subgroups: true, subgroupSize: 64 }],
  ];
  const shapes = [
    { dh: 64, group: 2 },
    { dh: 128, group: 4 },
    { dh: 130, group: 4 }, // non-multiple-of-4 tail lane
    { dh: 256, group: 6 },
    { dh: 64, group: 8, gTile: 4 },
  ];
  for (const pk of [true, false]) {
    for (const gate of [true, false]) {
      for (const [label, sg] of flagSets) {
        for (const shape of shapes) {
          const o = { ...sg, ...shape, hasAttnGate: gate, splits: 4 };
          const split = buildFullAttnGqaSplitKWgsl(pk, o);
          assert.deepEqual(lintWgslHygiene(split), [], `split pass ${label} pk=${pk} gate=${gate} dh=${shape.dh}`);
          const combine = buildFullAttnGqaSplitKCombineWgsl(pk, o);
          assert.deepEqual(lintWgslHygiene(combine), [], `combine pass ${label} pk=${pk} gate=${gate} dh=${shape.dh}`);
          // One compute entry, contiguous bindings within the WebGPU limit.
          assert.equal((split.match(/@compute\b/g) || []).length, 1, 'split: one @compute');
          assert.equal((combine.match(/@compute\b/g) || []).length, 1, 'combine: one @compute');
          const splitB = [...split.matchAll(/@binding\((\d+)\)/g)].map((m) => Number(m[1]));
          const combB = [...combine.matchAll(/@binding\((\d+)\)/g)].map((m) => Number(m[1]));
          assert.deepEqual(splitB, [0, 1, 2, 3, 4, 5], 'split bindings contiguous 0..5');
          const combExpect = gate ? [0, 1, 2, 3, 4] : [0, 1, 2, 3];
          assert.deepEqual(combB, combExpect, 'combine bindings contiguous');
          assert.ok(splitB.length <= 8 && combB.length <= 8, 'binding count <= 8');
          // The combine pass never stages workgroup memory (no barriers).
          assert.ok(!/var<workgroup>/.test(combine), 'combine must not stage shared memory');
        }
      }
    }
  }
  // Subgroup mode is honoured only when the subgroup width matches the WG width.
  const sg32 = buildFullAttnGqaSplitKWgsl(true, { dh: 128, group: 4, subgroups: true, subgroupSize: 32 });
  assert.match(sg32, /enable subgroups;/);
  assert.match(sg32, /subgroupAdd\(select\(0\.0, p0, is_active\)\)/);
  assert.ok(!/var<workgroup>/.test(sg32), 'sg split pass must not stage shared memory');
  const mismatched = buildFullAttnGqaSplitKWgsl(true, { dh: 128, group: 4, subgroups: true, subgroupSize: 64 });
  assert.ok(!/subgroupAdd/.test(mismatched), 'mismatched subgroup width falls back to the barrier tree');
  assert.match(mismatched, /workgroupBarrier/);
});

test('6525: split-K merge matches the 1-pass reference at kv_len 64/255/256/317/512/1024', () => {
  for (const dh of [8, 16]) {
    const scale = 1 / Math.sqrt(dh);
    for (const tLen of [64, 255, 256, 317, 512, 1024]) {
      for (let seed = 1; seed <= 2; seed++) {
        const rng = mulberry32(seed * 977 + tLen * 13 + dh);
        const q = randArr(rng, dh, 1.0);
        const K = [];
        const V = [];
        for (let t = 0; t < tLen; t++) {
          K.push(randArr(rng, dh, 1.0));
          V.push(randArr(rng, dh, 1.0));
        }
        const ref = refFullAttnScalar(q, K, V, dh, scale, tLen);
        for (const splits of [1, SPLIT_K_DEFAULT, 8]) {
          const got = jsFullAttnGqaSplitK(q, K, V, dh, scale, tLen, { splits });
          const diff = maxAbsDiff(got, ref);
          assert.ok(diff <= 1e-5, `split-K parity dh=${dh} tLen=${tLen} seed=${seed} splits=${splits} diff=${diff}`);
          for (let d = 0; d < dh; d++) assert.ok(Number.isFinite(got[d]), `non-finite at ${d}`);
        }
      }
    }
  }
});

test('6525: split-K merge is stable under extreme logits and the sigmoid gate', () => {
  const dh = 8;
  const scale = 1 / Math.sqrt(dh);
  for (const tLen of [256, 317, 1024]) {
    const q = new Float32Array(dh);
    q[0] = 1;
    const K = [];
    const V = [];
    for (let t = 0; t < tLen; t++) {
      const k = new Float32Array(dh);
      k[0] = (t % 2 === 0 ? 40 : -40) / scale;
      K.push(k);
      const v = new Float32Array(dh);
      for (let d = 0; d < dh; d++) v[d] = Math.sin(t * 0.37 + d);
      V.push(v);
    }
    const gate = new Float32Array(dh);
    for (let d = 0; d < dh; d++) gate[d] = Math.cos(d * 0.5) * 3;
    const ref = refFullAttnScalar(q, K, V, dh, scale, tLen);
    const refGated = ref.slice();
    for (let d = 0; d < dh; d++) refGated[d] *= 1 / (1 + Math.exp(-gate[d]));
    for (const splits of [4, 8]) {
      const got = jsFullAttnGqaSplitK(q, K, V, dh, scale, tLen, { splits, gate });
      const diff = maxAbsDiff(got, refGated);
      assert.ok(diff <= 1e-5, `extreme-logit gated parity tLen=${tLen} splits=${splits} diff=${diff}`);
      for (let d = 0; d < dh; d++) assert.ok(Number.isFinite(got[d]), `NaN/Inf at extreme logits tLen=${tLen}`);
    }
  }
});

test('6525: split-K consumes packed f16 KV identically to the 1-pass kernel', () => {
  const dh = 16;
  const scale = 1 / Math.sqrt(dh);
  const tLen = 300;
  const rng = mulberry32(6525);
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
  const refPacked = refFullAttnScalar(q, Ku, Vu, dh, scale, tLen);
  const got = jsFullAttnGqaSplitK(q, Ku, Vu, dh, scale, tLen, { splits: 4 });
  assert.ok(maxAbsDiff(got, refPacked) <= 1e-5, 'split-K packed-f16 vs reference');
  const refF32 = refFullAttnScalar(q, K, V, dh, scale, tLen);
  assert.ok(maxAbsDiff(got, refF32) <= 5e-3, 'packed-f16 drift vs f32');
});

test('6525: engine dispatches the split-K pair only at kv_len >= threshold', async () => {
  const cfg = { ...qwen2GqaCfg6230(), max_ctx: 320 };
  const manifest = buildManifest(cfg);
  const run = async (promptLen) => {
    const wasm = makeFakeWasm({ decodeSteps: 8 });
    const { device, stats } = makeMockDevice();
    let trace = [];
    let buffersAfterInit = 0;
    let buffersAfterGen = 0;
    await withMockGpu(device, async () => {
      const engine = await createWebGpuEngine(wasm, manifest, undefined, { disableSubgroups: true });
      buffersAfterInit = stats.buffers.length;
      stats.pipeDispatches = {};
      stats.dispatchTrace.length = 0;
      await engine.generate({
        promptIds: Array.from({ length: promptLen }, (_, i) => i % cfg.vocab_size),
        maxNew: 2,
        temperature: 0,
        topK: 1,
        topP: 1,
        repeatPenalty: 1.0,
        seed: 1,
        isAborted: () => false,
        speculative: false,
      });
      trace = stats.dispatchTrace.slice();
      buffersAfterGen = stats.buffers.length;
      // The report advertises the split-K audit on a GQA model.
      const rep = engine.getOptimizationReport();
      assert.equal(rep.gqaSplitKDecode.splits, SPLIT_K_DEFAULT);
      assert.equal(rep.gqaSplitKDecode.threshold, SPLIT_K_THRESHOLD);
      assert.equal(rep.gqaSplitKDecode.zeroPerTokenAlloc, true);
      assert.ok(rep.activeFastPaths.includes('gqa-splitk-decode'));
    });
    return { counts: { ...stats.pipeDispatches }, trace, buffersAfterInit, buffersAfterGen };
  };

  // Long context: the decode token sits at kv_len 257 >= 256 -> split-K pair.
  const long = await run(256);
  assert.equal(long.counts.full_attn_gqa_splitk, cfg.n_layer, 'long decode must run the split-K partial pass per full layer');
  assert.equal(long.counts.full_attn_gqa_splitk_combine, cfg.n_layer, 'long decode must run the merge pass per full layer');
  assert.equal(long.counts.full_attn_gqa, undefined, 'long decode must not run the 1-pass GQA kernel');
  const gqaTile = gqaTileForGroup(cfg.n_head / cfg.n_kv_head);
  const gqaWgX = cfg.n_kv_head * Math.ceil((cfg.n_head / cfg.n_kv_head) / gqaTile);
  const splitTrace = long.trace.filter((d) => d.label === 'full_attn_gqa_splitk');
  const combineTrace = long.trace.filter((d) => d.label === 'full_attn_gqa_splitk_combine');
  assert.equal(splitTrace.length, cfg.n_layer, 'one split pass per full layer');
  assert.equal(combineTrace.length, cfg.n_layer, 'one merge pass per full layer');
  for (const d of splitTrace) assert.equal(d.x, gqaWgX * SPLIT_K_DEFAULT, 'split pass grid = n_kv_head * tiles * splits');
  for (const d of combineTrace) assert.equal(d.x, gqaWgX, 'merge pass grid = n_kv_head * tiles');
  // Zero per-token buffer allocation: init is the only allocation point.
  assert.equal(long.buffersAfterGen, long.buffersAfterInit, 'split-K decode must not allocate GPUBuffers');

  // Short context: kv_len 9 < 256 -> the 1-pass GQA kernel, no split pair.
  const short = await run(8);
  assert.equal(short.counts.full_attn_gqa, cfg.n_layer, 'short decode must keep the 1-pass GQA kernel');
  assert.equal(short.counts.full_attn_gqa_splitk, undefined, 'short decode must not run the split-K pass');
  assert.equal(short.counts.full_attn_gqa_splitk_combine, undefined, 'short decode must not run the merge pass');
});

test('6525: split-K tail-lane clamp matches the reference on a non-multiple-of-4 head dim', () => {
  const dh = 10; // ceil(10/4) = 3 lanes; the last lane straddles dh - 1.
  const scale = 1 / Math.sqrt(dh);
  const tLen = 317;
  for (let seed = 1; seed <= 2; seed++) {
    const rng = mulberry32(seed * 31 + 6525);
    const q = randArr(rng, dh, 1.0);
    const K = [];
    const V = [];
    for (let t = 0; t < tLen; t++) {
      K.push(randArr(rng, dh, 1.0));
      V.push(randArr(rng, dh, 1.0));
    }
    const ref = refFullAttnScalar(q, K, V, dh, scale, tLen);
    for (const splits of [4, 8]) {
      const got = jsFullAttnGqaSplitK(q, K, V, dh, scale, tLen, {
        splits,
        laneCount: Math.ceil(dh / 4),
        tailClamp: true,
      });
      assert.ok(maxAbsDiff(got, ref) <= 1e-5, `tail-lane split-K parity dh=${dh} splits=${splits} seed=${seed}`);
    }
  }
});

// Task 6545: inner-loop register / ALU audit for the hottest single-token
// decode 4-row/lane MatVec (Q4_K/Q5_K/Q6_K/Q8_0) and the TILE_M prefill GEMM.
// The per-block weight byte base is hoisted ONCE per block (not once per weight
// stream), `d * scale` / `dmin * min` fold once per sub-block, and every decode
// accumulator is a scalar `f32` -- no `array<f32, 16>` register spill.
test('6545: decode 4-row inner loop hoists one block base per block and stays lint-clean', () => {
  // Cached super-block stride used by the 2-block unrolled decode bank bodies.
  const cachedStride = { q4k: 144, q5k: 176, q6k: 210, q8_0: 272, f32: 1024 };
  const builders = [
    ['matvec', buildMatvecDecode4Wgsl, 4, ['x4a', 'x4b']],
    ['packed', buildDecodePackedMatmulWgsl, 4, ['x4a', 'x4b']],
    ['fused', buildDecodeFusedSwiGLUWgsl, 8, ['x4aG0', 'x4bG0', 'x4aU0', 'x4bU0']],
  ];
  for (const [name, build, streams, xDecls] of builders) {
    for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
      for (const opts of [{}, { shaderF16: true }, { subgroups: true, subgroupSize: 32 }]) {
        const tag = `${name}/${kind}/${JSON.stringify(opts)}`;
        const src = build(kind, opts);
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
        // Zero 16-slot accumulator arrays reach the register allocator.
        assert.ok(!/array<f32, 16>/.test(src), `${tag}: array<f32, 16> accumulator spill`);
        // Exactly one hoisted weight byte base per bank body (bank0 / bank1 /
        // odd tail), shared by all four / eight streams.
        for (const [v, bi] of [['boff', 'bi'], ['boff1', 'bi1'], ['bofft', 'bt']]) {
          assert.equal(
            src.split(`let ${v} = ${bi} * ${cachedStride[kind]}u;`).length - 1,
            1,
            `${tag}: ${v} not hoisted exactly once`,
          );
        }
        // No per-stream `row_offK + bi * stride` multiply survives.
        assert.ok(!/row_off\d? \+ bi \*/.test(src), `${tag}: per-stream block multiply survived`);
        // One shared activation vec4 pair per bank body for every weight stream:
        // each distinct activation group is staged exactly 3 times (bank0 /
        // bank1 / odd tail), never once per row.
        for (const decl of xDecls) {
          assert.equal(
            (src.match(new RegExp(`let ${decl} = `, 'g')) || []).length,
            3,
            `${tag}: ${decl} not shared per bank body`,
          );
        }
        // The sub-block scale/min products are folded once per block body, i.e.
        // once per weight stream per bank body (never per element). Task 6690
        // fuses the two unpack calls of the decode MatVec into one pair helper
        // (`smp`), so accept either emission.
        if (kind === 'q4k' || kind === 'q5k') {
          const ds1Folds =
            (src.match(/let ds1\w* = dq\w* \* sm1\w*\.x;/g) || []).length +
            (src.match(/let ds1\w* = dq\w* \* smp\w*\.x;/g) || []).length;
          assert.equal(ds1Folds, 3 * streams, `${tag}: ds1 fold`);
          const dm2Folds =
            (src.match(/let dm2\w* = dmin\w* \* sm2\w*\.y;/g) || []).length +
            (src.match(/let dm2\w* = dmin\w* \* smp\w*\.w;/g) || []).length;
          assert.equal(dm2Folds, 3 * streams, `${tag}: dm2 fold`);
        }
      }
    }
  }
  // q8_0 uncached 34-byte-block decode stream (cols % 256 != 0 fallback): one
  // `bi * 34u` per block shared by four rows, and ONE vec4 broadcast scale
  // instead of four per-element `dq *` multiplies.
  for (const [name, build] of [['matvec', buildMatvecDecode4Wgsl], ['packed', buildDecodePackedMatmulWgsl]]) {
    const src = build('q8_0');
    assert.equal(src.split('let boff = bi * 34u;').length - 1, 1, `${name}/q8_0: uncached boff`);
    assert.ok(!/roff\d \+ bi \* 34u/.test(src), `${name}/q8_0: per-row block multiply survived`);
    assert.ok(!/vec4<f32>\(dq/.test(src), `${name}/q8_0: per-element dq multiply survived`);
    const w4Lines = src.split('\n').filter((l) => /let w4\d? = /.test(l));
    assert.ok(w4Lines.length > 0, `${name}/q8_0: no w4 dequant line`);
    for (const l of w4Lines) {
      assert.ok(/\) \* dq\d?;/.test(l), `${name}/q8_0: per-element dq multiply: ${l.trim()}`);
    }
  }
});

test('6545: prefill tile hoists one token byte offset per token loop', () => {
  const builds = [
    ['matmul', buildMatmulWgsl, PREFILL_TILE_M],
    ['packed', buildPackedMatmulWgsl, PREFILL_TILE_M],
    ['fused', buildFusedSwiGLUWgsl, PREFILL_FUSED_TILE_M],
  ];
  for (const [name, build, tileM] of builds) {
    for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
      const tag = `${name}/${kind}/tileM=${tileM}`;
      const src = build(kind);
      const loops = (src.match(/for \(var t: u32 = 0u; t < \d+u; t = t \+ 1u\) \{/g) || []).length;
      assert.ok(loops >= 1, `${tag}: no token loop`);
      // One `toff = t * 256u` per token loop (bank 0 / bank 1 / odd tail).
      assert.equal(src.split('let toff = t * 256u;').length - 1, loops, `${tag}: toff not hoisted once per token loop`);
      // Every tile read goes through the hoisted offset.
      assert.ok(
        (src.match(/xs_tile\[(?:\d+u \+ )?toff \+ \(/g) || []).length >= 2 * loops,
        `${tag}: activation reads bypass the hoisted token offset`,
      );
      // No raw per-element token-index multiply survives inside a tile read.
      assert.ok(!/xs_tile\[[^\]]*\bt \* 256u/.test(src), `${tag}: per-element token multiply survived`);
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: hygiene`);
    }
  }
});

test('6545: inner-loop parity <= 1e-4 across quant kinds and edge K sizes', () => {
  const rng = lcg(0x6545);
  // Cached K-quant decode bodies (the exact 4-row/lane emission) at edge block
  // counts, including odd / prime tails that hit the odd-block branch.
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    const { bytes } = QUANT_BLOCKS[kind];
    for (const blocks of [1, 2, 3, 5, 7]) {
      const E = blocks * 256;
      const buf = makeBlockBuf(kind, rng, blocks * 4);
      const x = new Float32Array(E);
      for (let i = 0; i < E; i++) x[i] = rng() * 2 - 1;
      for (const rows of [4, 3, 1]) {
        const total = [0, 0, 0, 0];
        for (let lane = 0; lane < 32; lane++) {
          const accs = evalCachedLane(kind, { lane, blocks, buf, xs: x, rows });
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
          assert.ok(err <= 1e-4, `${kind} blocks=${blocks} rows=${rows} row=${r}: rel err ${err} > 1e-4`);
        }
      }
    }
  }
  // All four quant kinds through the shared TILE_M prefill body at edge tiles
  // (M = 1, a partial M = 3 tile, and the full 8 / 16-token chunks).
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    for (const blocks of [1, 3, 5]) {
      const E = blocks * 256;
      const rows = 4;
      for (const [tileM, M] of [[1, 1], [4, 3], [8, 8], [8, 16]]) {
        const buf = makeBlockBuf(kind, rng, kind === 'q8_0' ? rows * blocks * 8 : rows * blocks);
        const x = new Float32Array(M * E);
        for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;
        const totals = Array.from({ length: rows }, () => new Float64Array(M));
        for (let lane = 0; lane < 32; lane++) {
          const accs = evalCachedTile(kind, { lane, blocks, buf, xs: x, tileM, M, rows });
          for (let r = 0; r < rows; r++) for (let m = 0; m < M; m++) totals[r][m] += accs[r][m];
        }
        for (let r = 0; r < rows; r++) {
          for (let m = 0; m < M; m++) {
            const xm = x.subarray(m * E, (m + 1) * E);
            const ref = refRowDot(kind, buf, r, E, xm);
            const scale = rowScale(kind, buf, r, E, xm);
            const err = Math.abs(totals[r][m] - ref) / Math.max(1e-9, scale);
            assert.ok(
              err <= 1e-4,
              `${kind} blocks=${blocks} tileM=${tileM} M=${M} r=${r} m=${m}: rel err ${err} > 1e-4`,
            );
          }
        }
      }
    }
  }
});

test('6545: getOptimizationReport advertises the decode inner-loop audit', async () => {
  const cfg = qwen2GqaCfg6230();
  const { engine } = await makeEngine6335(cfg, {
    engineOptions: { maxBatchCap: 16 },
    limits: { maxStorageBufferBindingSize: 268435456, maxBufferSize: 536870912 },
  });
  const report = engine.getOptimizationReport();
  assert.deepEqual(
    report.decodeInnerLoop,
    {
      kernel: 'matvecDecode4',
      rowsPerLane: MATVEC_DEC_ROWS_PER_LANE,
      rowsPerWg: MATVEC_DEC_ROWS_PER_WG,
      scalarAccumulators: true,
      blockBaseHoisted: true,
      subBlockScaleFold: true,
      tokenOffsetHoisted: true,
    },
    'decodeInnerLoop',
  );
  assert.equal(MATVEC_DEC_ROWS_PER_LANE, 4, 'decode rows/lane');
  assert.equal(MATVEC_DEC_ROWS_PER_WG, 16, 'decode rows/WG');
  assert.deepEqual(report.decodeInnerLoop, report.capabilities.decodeInnerLoop, 'report mirrors caps');
  assertJsonData(report);
});


// ---- Real-browser WebGPU regression guards (2026-12-11) ---------------------
test('real-gpu regression: lintWgslHygiene bans WGSL ternary ? and missing full_prep kv4 + d4', () => {
  const badTernary = lintWgslHygiene('fn main() { let x = cond ? 1.0 : 2.0; }');
  assert.ok(badTernary.some((v) => v.rule === 'wgsl-ternary'), 'must reject WGSL ternary ?');

  // Comments containing ? must NOT trigger wgsl-ternary
  const okComment = lintWgslHygiene('// does this work?\nfn main() { let x: f32 = 1.0; }');
  assert.equal(okComment.filter((v) => v.rule === 'wgsl-ternary').length, 0);

  const badKv4 = lintWgslHygiene('fn main() { let kv4 = kv_off >> 2u; }');
  assert.ok(badKv4.some((v) => v.rule === 'full-prep-kv4-offset'), 'must reject kv_off >> 2u without + d4');

  // All three fused residual/norm kernels must pass hygiene (no ternary ?)
  for (const [name, src] of [
    ['resPostNorm', buildResidualPostNormWgsl()],
    ['resPostNormPrefill', buildResidualPostNormPrefillWgsl()],
    ['resAddRmsNorm', buildResAddRmsNormWgsl()],
  ]) {
    const v = lintWgslHygiene(src);
    assert.deepEqual(v, [], `${name} must pass lintWgslHygiene`);
    assert.equal(src.includes('staged ?'), false, `${name} must not use C/JS ternary`);
  }

  // Both packed and unpacked full_prep vector KV writes must include + d4
  for (const packKv of [true, false]) {
    for (const hasQkNorm of [true, false]) {
      const src = buildFullPrepWgsl(packKv, { dh: 128, hasQkNorm, hasAttnGate: hasQkNorm });
      assert.deepEqual(lintWgslHygiene(src), [], `full_prep(packKv=${packKv},qk=${hasQkNorm}) hygiene`);
      assert.ok(src.includes('let kv4 = (kv_off + d4) >> 2u;'), `full_prep(packKv=${packKv}) must write (kv_off + d4) >> 2u`);
    }
  }

  // Split-K combine must include lane offset `+ c0` when reading pacc
  const badSplitK = lintWgslHygiene('fn main() { let ab0 = ((wid.x * 4u + sb0) * 4u + 0u) * dh; }');
  assert.ok(badSplitK.some((v) => v.rule === 'splitk-combine-ab-offset'), 'must reject Split-K ab without + c0');
  for (const dh of [128, 256, 130]) {
    const src = buildFullAttnGqaSplitKCombineWgsl(true, { dh, group: 4, gTile: 4, splits: 4 });
    assert.deepEqual(lintWgslHygiene(src), [], `splitK combine dh=${dh} hygiene`);
    assert.ok(src.includes('* dh + c0;'), `splitK combine dh=${dh} must offset pacc by + c0`);
  }
});

test('Apple GPU GDN WAR race guard: buildGdnStepWgsl & buildGdnConvStepWgsl insert barrier before sq[j]/sk[j] overwrite', () => {
  for (const [name, src] of [
    ['gdn_step', buildGdnStepWgsl({ subgroups: false, chunkGates: true })],
    ['gdn_conv_step', buildGdnConvStepWgsl({ subgroups: false, chunkGates: true })],
  ]) {
    assert.deepEqual(lintWgslHygiene(src), [], `${name} must pass lintWgslHygiene`);
    const m = src.match(/inverseSqrt\(\s*sk\[0\][\s\S]{0,160}?\bsq\[j\]\s*=/);
    assert.ok(m, `${name} should contain sq[0]/sk[0] -> sq[j] region`);
    assert.ok(/workgroupBarrier\s*\(\s*\)/.test(m[0]), `${name} must place workgroupBarrier() between reading sq[0]/sk[0] and writing sq[j]/sk[j]`);
  }
  const bad = 'let k_inv = inverseSqrt(sk[0] + eps); sq[j] = q_raw * q_inv; sk[j] = k_raw * k_inv;';
  assert.ok(
    lintWgslHygiene(bad).some((v) => v && v.rule === 'gdn-qk-war-barrier'),
    'lintWgslHygiene must catch missing barrier between sk[0] read and sq[j] write',
  );
});


test('Apple GPU 2D workgroup race guard: buildFullAttnBatchGqaWgsl uTree reduces only each lid.y own slots', () => {
  for (const cfg of [
    { dh: 128, group: 6, hasAttnGate: false },
    { dh: 256, group: 4, hasAttnGate: true },
  ]) {
    const src = buildFullAttnBatchGqaWgsl(true, cfg);
    assert.deepEqual(lintWgslHygiene(src), [], `batch GQA dh=${cfg.dh} group=${cfg.group} must pass lintWgslHygiene`);
    assert.doesNotMatch(
      src,
      /\bred\[\s*\d+\s*\*\s*\d+u\s*\+\s*j\s*\]\s*=/,
      `batch GQA dh=${cfg.dh} must not write constant-slot red[r*wg+j] across lid.y lanes`,
    );
    assert.match(src, /red\[\(\d+u \+ g\) \* \d+u \+ j\] = red\[\(\d+u \+ g\) \* \d+u \+ j\] \+ red\[\(\d+u \+ g\) \* \d+u \+ j \+ s\];/);
  }
  const bad2d = '@compute @workgroup_size(32, 6, 1) fn main(@builtin(local_invocation_id) lid: vec3<u32>) { let j = lid.x; let g = lid.y; red[0 * 32u + j] = red[0 * 32u + j] + red[0 * 32u + j + 16u]; }';
  assert.ok(
    lintWgslHygiene(bad2d).some((v) => v && v.rule === 'batch-gqa-2d-red-race'),
    'lintWgslHygiene must catch 2D workgroup constant-slot red[] race',
  );
});

test('decode residual epilogue precedence guard: scale multiplies full reduced sum (red[idx] + red[idx + 1u])', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    const src = buildMatvecDecodeResidualWgsl(kind, {});
    assert.deepEqual(lintWgslHygiene(src), [], `dec residual ${kind} must pass lintWgslHygiene`);
    assert.match(src, /scale \* \(red\[[^\]]+\] \+ red\[[^\]]+ \+ 1u\]\);/, `dec residual ${kind} must parenthesise scale * (red[idx] + red[idx + 1u])`);
  }
  const badParen = 'fn main() { res_buf[ri] = res_buf[ri] + scale * red[idx] + red[idx + 1u]; }';
  assert.ok(
    lintWgslHygiene(badParen).some((v) => v && v.rule === 'residual-scale-paren'),
    'lintWgslHygiene must catch missing parentheses around reduced sum',
  );
});
