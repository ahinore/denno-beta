// Task 6565: WebGPU decode flat-plan command-encoder micro-overhead audit.
//
// Covers (CPU-only mock WebGPU device, no GPU required):
//   * the exact per-token WebGPU command budget of the frozen flat decode plan
//     (`setPipeline` / `setBindGroup` / `dispatchWorkgroups` / `writeBuffer`),
//     measured on the mock device and cross-checked against the engine telemetry,
//     at kv_len = 16 (flat 1-pass GQA attention) and kv_len = 512 (split-K);
//   * dispatch-for-dispatch + output-token parity against the legacy graph walk
//     (`disableFlatDecodePlan`) at both context lengths;
//   * zero per-token typed-array allocation: the readback window views are cached
//     per mapped range (`mappedViewAllocs` does not advance), the plan entries are
//     frozen at init (no per-token mutation / grid resolution) and the decode
//     piece view is cached per byte length;
//   * the sampler / verifier index sort runs in place over the reusable scratch
//     arrays (no `subarray` view, no per-call comparator closure) with identical
//     selections.
import test from 'node:test';
import assert from 'node:assert/strict';

import { createWebGpuEngine, sampleTopCandidates } from './game_webgpu_engine.mjs';

globalThis.GPUBufferUsage = {
  STORAGE: 1,
  COPY_DST: 2,
  COPY_SRC: 4,
  UNIFORM: 8,
  MAP_READ: 16,
};
globalThis.GPUShaderStage = { COMPUTE: 4 };
globalThis.GPUMapMode = { READ: 1 };

// ---------------------------------------------------------------------------
// Mock WebGPU device: counts every command the encoder issues.
// ---------------------------------------------------------------------------
function makeMockDevice() {
  const stats = {
    setPipeline: 0,
    setBindGroup: 0,
    dispatch: 0,
    writeBuffer: 0,
    clears: 0,
    computePasses: 0,
    encoderCreates: 0,
    commandBuffers: 0,
    bindGroupCreates: 0,
    shaderModules: 0,
    submits: 0,
    mapAsync: 0,
    dispatchTrace: [],
  };
  const makeBuffer = (desc) => {
    const size = Math.max(16, desc.size | 0);
    const ab = new ArrayBuffer(size);
    if ((desc.usage & GPUBufferUsage.MAP_READ) !== 0) new Float32Array(ab).fill(1.0);
    const buf = {
      size,
      usage: desc.usage,
      _ab: ab,
      destroyed: false,
      mapAsync: async () => { stats.mapAsync += 1; },
      unmap() {},
      getMappedRange: () => ab,
      destroy() { buf.destroyed = true; },
    };
    return buf;
  };
  let curLabel = null;
  let curBg = null;
  const pass = {
    setPipeline(p) { stats.setPipeline += 1; curLabel = (p && p.label) || null; },
    setBindGroup(index, bg) { stats.setBindGroup += 1; if (index === 0) curBg = bg || null; },
    dispatchWorkgroups(x, y, z) {
      stats.dispatch += 1;
      stats.dispatchTrace.push({
        label: curLabel,
        x: x | 0,
        y: y === undefined ? 1 : y | 0,
        z: z === undefined ? 1 : z | 0,
        bg: curBg,
      });
    },
    end() {},
  };
  const encoder = {
    beginComputePass: () => { stats.computePasses += 1; return pass; },
    copyBufferToBuffer() {},
    clearBuffer() { stats.clears += 1; },
    finish: () => { stats.commandBuffers += 1; return {}; },
  };
  const device = {
    lost: new Promise(() => {}),
    features: new Set(),
    limits: { maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456 },
    createBuffer: makeBuffer,
    createShaderModule: (d) => {
      stats.shaderModules += 1;
      return { code: (d && d.code) || '', label: d && d.label };
    },
    createComputePipelineAsync: async (d) => {
      const code = (d && d.compute && d.compute.module && d.compute.module.code) || '';
      return { getBindGroupLayout: () => ({}), label: d && d.label, code };
    },
    createBindGroup: () => { stats.bindGroupCreates += 1; return {}; },
    createCommandEncoder: () => { stats.encoderCreates += 1; return encoder; },
    pushErrorScope() {},
    popErrorScope: async () => null,
    queue: {
      writeBuffer() { stats.writeBuffer += 1; },
      submit() { stats.submits += 1; },
      onSubmittedWorkDone: async () => {},
    },
  };
  return { device, stats };
}

function makeFakeWasm() {
  const MEM = new ArrayBuffer(8 * 1024 * 1024);
  let heap = 1024;
  return {
    memory: { buffer: MEM },
    denno_model_data_ptr() { return 0; },
    denno_alloc(n) { const p = heap; heap += Math.max(16, (n + 15) & ~15); return p; },
    denno_dealloc() {},
    denno_read_controls(ptr, n) {
      const a = new Float32Array(MEM, ptr, n * 4);
      for (let i = 0; i < n; i++) { a[i * 4] = 1.0; a[i * 4 + 1] = 1.0; a[i * 4 + 2] = 0.0; a[i * 4 + 3] = 0.0; }
      return n;
    },
    denno_embed_row(id, ptr, e) {
      const a = new Float32Array(MEM, ptr, e);
      for (let i = 0; i < e; i++) a[i] = ((id * 13 + i) % 7) / 7;
    },
    denno_decode_token_piece() { return 1; },
  };
}

function buildManifest(cfg) {
  const E = cfg.n_embd;
  const FF = cfg.n_ff;
  const QKV = cfg.ssm_nk * cfg.ssm_dk * 2 + cfg.ssm_nv * cfg.ssm_dv;
  const VD = cfg.ssm_nv * cfg.ssm_dv;
  const KV = cfg.n_kv_head * cfg.head_dim;
  const QD = cfg.n_head * cfg.head_dim;
  let off = 0;
  let ptr = 4096;
  const w = (rows, cols, ty = 0) => {
    const o = { off, bytes: rows * cols * 4, ty, rows, cols };
    off += rows * cols * 4;
    off = (off + 3) & ~3;
    return o;
  };
  const ptrAlloc = (bytes) => { const p = ptr; ptr += (bytes + 15) & ~15; return p; };
  const layers = [];
  for (let li = 0; li < cfg.n_layer; li++) {
    const kind = cfg.layer_kinds[li];
    const base = {
      attn_norm_ptr: ptrAlloc(E * 4),
      post_norm_ptr: ptrAlloc(E * 4),
      ffn_gate: w(FF, E),
      ffn_up: w(FF, E),
      ffn_down: w(E, FF),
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
      if (cfg.has_qk_norm === false) {
        base.q_bias_ptr = cfg.has_qkv_bias ? ptrAlloc(QD * 4) : 0;
        base.k_bias_ptr = cfg.has_qkv_bias ? ptrAlloc(KV * 4) : 0;
        base.v_bias_ptr = cfg.has_qkv_bias ? ptrAlloc(KV * 4) : 0;
      }
    }
    layers.push(base);
  }
  return {
    cfg,
    lm_head: w(cfg.vocab_size, E),
    output_norm_ptr: ptrAlloc(E * 4),
    layers,
  };
}

// Hybrid GDN + full-attention stack with GQA (n_head 4 / n_kv_head 2) so the
// split-K decode path is available at kv_len >= 256. max_ctx is large enough for
// a 512-token context plus a few generated tokens.
function hybridCfg() {
  return {
    arch: 'qwen35',
    n_layer: 4,
    layer_kinds: ['gdn', 'full', 'gdn', 'full'],
    n_embd: 64,
    n_ff: 128,
    n_head: 4,
    n_kv_head: 2,
    head_dim: 64,
    n_rot: 64,
    rope_theta: 10000,
    rms_eps: 1e-6,
    vocab_size: 128,
    max_ctx: 640,
    ssm_d_conv: 3,
    ssm_dk: 8,
    ssm_dv: 8,
    ssm_nk: 2,
    ssm_nv: 2,
  };
}

const TIGHT_LIMITS = { maxStorageBufferBindingSize: 16384, maxBufferSize: 268435456 };

function withMockGpu(device, fn, limits = TIGHT_LIMITS) {
  const prev = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    value: {
      gpu: {
        requestAdapter: async () => ({
          limits: { ...limits },
          info: { vendor: 'mock' },
          features: new Set(),
          requestDevice: async () => device,
        }),
      },
    },
    configurable: true,
    writable: true,
  });
  return Promise.resolve().then(fn).finally(() => {
    if (prev) Object.defineProperty(globalThis, 'navigator', prev);
    else delete globalThis.navigator;
  });
}

async function makeEngine(cfg, engineOptions) {
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  let engine = null;
  await withMockGpu(device, async () => {
    engine = await createWebGpuEngine(wasm, manifest, undefined, engineOptions);
  }, TIGHT_LIMITS);
  return { engine, stats, wasm };
}

function resetStats(stats) {
  for (const k of ['setPipeline', 'setBindGroup', 'dispatch', 'writeBuffer', 'clears',
    'computePasses', 'encoderCreates', 'commandBuffers', 'bindGroupCreates', 'submits', 'mapAsync']) {
    stats[k] = 0;
  }
  stats.dispatchTrace.length = 0;
}

const GEN = {
  temperature: 0,
  topK: 1,
  topP: 1,
  repeatPenalty: 1.0,
  seed: 6565,
  isAborted: () => false,
  speculative: false,
  speculativeNgram: false,
};

function gen(engine, promptIds, maxNew) {
  return engine.generate({ ...GEN, promptIds, maxNew });
}

function promptIds(n, seed, vocab) {
  const out = new Array(n);
  let x = (seed >>> 0) || 1;
  for (let i = 0; i < n; i++) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    out[i] = x % vocab;
  }
  return out;
}

function traceSig(stats) {
  return stats.dispatchTrace.map((t) => ({ label: t.label, x: t.x, y: t.y, z: t.z }));
}

function countTransitions(trace, key) {
  let n = 0;
  for (let i = 0; i < trace.length; i++) {
    if (i === 0 || trace[i][key] !== trace[i - 1][key]) n += 1;
  }
  return n;
}

// Drive exactly ONE steady-state M == 1 flat decode encode:
//   turn 1 warms the GPU prefix (prompt + 1 decoded token),
//   turn 2 extends it by one token, so its 1-token delta prefill IS the flat
//   decode encode (M == 1, needLogits, fused single-pass head) and maxNew = 1
//   stops right after it.
async function oneSteadyToken(engine, stats, promptLen, seed) {
  const cfg = hybridCfg();
  const p1 = promptIds(promptLen, seed, cfg.vocab_size);
  const t1 = await gen(engine, p1, 2);
  assert.equal(t1.outputTokens, 2, 'warm-up turn must emit 2 tokens');
  const p2 = p1.concat([t1.outputIds[0], 5]);
  resetStats(stats);
  engine.resetPerfStats();
  const before = engine.getOptimizationReport();
  const t2 = await gen(engine, p2, 1);
  assert.equal(t2.outputTokens, 1, 'steady turn must emit exactly one token');
  assert.equal(t2.reusedTokens, p1.length + 1, 'steady turn must reuse the warmed prefix');
  const after = engine.getOptimizationReport();
  return { t1, t2, before, after, perf: engine.getPerfSummary().perfStats };
}

// ---------------------------------------------------------------------------
// 1. kv_len = 16: the frozen flat plan issues the exact per-token budget.
// ---------------------------------------------------------------------------
test('6565: flat decode token (kv_len=16) issues the frozen plan command budget', async () => {
  const { engine, stats } = await makeEngine(hybridCfg());
  const walk = engine.getOptimizationReport().flatDecodeWalk;
  assert.ok(walk.dispatchCount > 0, 'flat decode plan must be built');
  assert.equal(walk.staticGrid, true);
  assert.equal(walk.perTokenMutations, 0);
  // The plan-level totals must add up: every dispatch is either a setPipeline or
  // an elided one (same for bind groups).
  assert.equal(walk.pipeSets + walk.pipeElided, walk.dispatchCount);
  assert.equal(walk.bgSets + walk.bgElided, walk.dispatchCount);
  assert.ok(walk.pipeElided >= 1, 'the lm_head chunk walk must elide its repeated setPipeline');

  const { before, after, perf } = await oneSteadyToken(engine, stats, 15, 6565);
  assert.equal(after.perf.perfStats.mappedViewAllocs, before.perf.perfStats.mappedViewAllocs,
    'readback views must be cached, not re-created');
  assert.equal(perf.flatPlanDispatches, walk.dispatchCount, 'exactly one flat decode encode ran');

  // Mock device == plan: the walk is a pure read of the frozen entries.
  assert.equal(stats.dispatch, walk.dispatchCount, 'dispatch count must equal the plan length');
  assert.equal(stats.setPipeline, walk.pipeSets, 'setPipeline calls must equal the frozen transitions');
  assert.equal(stats.setBindGroup, walk.bgSets, 'setBindGroup calls must equal the frozen bg transitions');
  assert.equal(stats.setPipeline, perf.setPipelineCalls, 'engine telemetry must match the device');
  assert.equal(stats.setBindGroup, perf.setBindGroupCalls, 'engine telemetry must match the device');
  assert.equal(perf.setPipelineSkipped, walk.dispatchCount - walk.pipeSets);
  assert.equal(perf.setBindGroupSkipped, walk.dispatchCount - walk.bgSets);

  // Independent check from the recorded trace: one setPipeline per pipeline run.
  assert.equal(stats.setPipeline, countTransitions(stats.dispatchTrace, 'label'));
  assert.equal(stats.setBindGroup, countTransitions(stats.dispatchTrace, 'bg'));

  // One command buffer / compute pass / submit, ONE uniform upload (step header),
  // and zero per-token bind-group creation (every group is baked at init).
  assert.equal(stats.encoderCreates, 1);
  assert.equal(stats.computePasses, 1);
  assert.equal(stats.commandBuffers, 1);
  assert.equal(stats.submits, 1);
  // Untied embeddings: the host uploads the token row (one 64-float write) plus
  // the shared step header -- exactly two writes, and no cached uniform re-send.
  assert.equal(stats.writeBuffer, 2, 'only the embed row + step header are uploaded per token');
  assert.equal(perf.stepHeaderWriteCalls, 1);
  assert.equal(stats.bindGroupCreates, 0, 'no per-token bind group creation');

  engine.destroy();
});

// ---------------------------------------------------------------------------
// 2. kv_len = 16 parity: flat plan vs the legacy graph walk.
// ---------------------------------------------------------------------------
test('6565: kv_len=16 flat plan is dispatch- and token-identical to the legacy walk', async () => {
  const cfg = hybridCfg();
  const flat = await makeEngine(cfg);
  const legacy = await makeEngine(cfg, { disableFlatDecodePlan: true });
  assert.equal(legacy.engine.getOptimizationReport().flatDecodeWalk.dispatchCount, 0,
    'legacy engine must not build the flat plan');

  const p1 = promptIds(15, 77, cfg.vocab_size);
  const a1 = await gen(flat.engine, p1, 2);
  const b1 = await gen(legacy.engine, p1, 2);
  assert.deepEqual(a1.outputIds, b1.outputIds, 'warm-up tokens must match');

  const p2 = p1.concat([a1.outputIds[0], 5]);
  resetStats(flat.stats);
  resetStats(legacy.stats);
  const a2 = await gen(flat.engine, p2, 3);
  const b2 = await gen(legacy.engine, p2, 3);
  assert.deepEqual(a2.outputIds, b2.outputIds, 'steady tokens must match exactly');
  assert.deepEqual(traceSig(flat.stats), traceSig(legacy.stats), 'dispatch sequence must match');
  assert.equal(flat.stats.dispatch, legacy.stats.dispatch, 'same dispatch count');
  // The flat plan reaches the same setPipeline count as the hand-written generic
  // walk (which already hoists the lm_head chunk loop) but gets there from the
  // frozen `samePipe` flags with no per-dispatch branching, and it reports the
  // elided calls as telemetry the generic walk never produces.
  assert.equal(flat.stats.setPipeline, legacy.stats.setPipeline, 'same pipeline-transition count');
  const fw = flat.engine.getOptimizationReport().flatDecodeWalk;
  assert.equal(fw.pipeSets, flat.stats.setPipeline / 3, 'three flat encodes ran');
  assert.ok(fw.pipeElided >= 1, 'the plan elided at least one redundant setPipeline per token');
  assert.equal(flat.stats.writeBuffer, legacy.stats.writeBuffer, 'same uniform upload count');

  flat.engine.destroy();
  legacy.engine.destroy();
});

// ---------------------------------------------------------------------------
// 3. kv_len = 512: split-K decode keeps exact counts + parity.
// ---------------------------------------------------------------------------
test('6565: kv_len=512 split-K decode keeps exact counts and legacy parity', async () => {
  const cfg = hybridCfg();
  const nFull = cfg.layer_kinds.filter((k) => k === 'full').length;
  const flat = await makeEngine(cfg);
  const legacy = await makeEngine(cfg, { disableFlatDecodePlan: true });
  const report = flat.engine.getOptimizationReport();
  assert.ok(report.gqaSplitKDecode && report.gqaSplitKDecode.threshold === 256,
    'split-K decode must be available at the 256-position gate');

  const p1 = promptIds(511, 91, cfg.vocab_size);
  const a1 = await gen(flat.engine, p1, 2);
  const b1 = await gen(legacy.engine, p1, 2);
  assert.deepEqual(a1.outputIds, b1.outputIds, 'long-context warm-up tokens must match');

  const p2 = p1.concat([a1.outputIds[0], 5]);
  resetStats(flat.stats);
  resetStats(legacy.stats);
  flat.engine.resetPerfStats();
  const beforeAlloc = flat.engine.getPerfSummary().perfStats.mappedViewAllocs;
  const a2 = await gen(flat.engine, p2, 1);
  const b2 = await gen(legacy.engine, p2, 1);
  const perf = flat.engine.getPerfSummary().perfStats;

  assert.equal(a2.outputTokens, 1);
  assert.deepEqual(a2.outputIds, b2.outputIds, 'split-K decode tokens must match the legacy walk');
  assert.deepEqual(traceSig(flat.stats), traceSig(legacy.stats), 'split-K dispatch sequence must match');

  // The flat plan is skipped at this kv_len (it cannot express the split pair), so
  // the generic walk issues one setPipeline per dispatch -- but exactly TWO
  // attention dispatches per full-attention layer (split + combine).
  assert.equal(perf.flatPlanDispatches, 0, 'the flat plan must not run at kv_len >= 256');
  // The generic walk hoists the lm_head pipeline out of its chunk loop, so it
  // issues one setPipeline per dispatch EXCEPT the repeated head chunks.
  assert.equal(flat.stats.setPipeline, countTransitions(flat.stats.dispatchTrace, 'label'));
  assert.ok(flat.stats.setPipeline <= flat.stats.dispatch);
  const splitK = flat.stats.dispatchTrace.filter((t) => t.label === 'full_attn_gqa_splitk').length;
  const combine = flat.stats.dispatchTrace.filter((t) => t.label === 'full_attn_gqa_splitk_combine').length;
  assert.equal(splitK, nFull, 'one split-K pass per full-attention layer');
  assert.equal(combine, nFull, 'one split-K merge pass per full-attention layer');
  assert.equal(flat.stats.writeBuffer, 2, 'still only the embed row + step header per token');
  assert.equal(perf.stepHeaderWriteCalls, 1);
  assert.equal(flat.stats.encoderCreates, 1);
  assert.equal(flat.stats.bindGroupCreates, 0);
  assert.equal(perf.mappedViewAllocs, beforeAlloc, 'no per-token readback view allocation at long context');

  flat.engine.destroy();
  legacy.engine.destroy();
});

// ---------------------------------------------------------------------------
// 4. Several steady tokens: linear counts, zero allocations, stable plan shape.
// ---------------------------------------------------------------------------
test('6565: 5 steady decode tokens scale linearly with zero per-token allocation', async () => {
  const cfg = hybridCfg();
  const { engine, stats } = await makeEngine(cfg);
  const walk = engine.getOptimizationReport().flatDecodeWalk;
  const p1 = promptIds(15, 123, cfg.vocab_size);
  const t1 = await gen(engine, p1, 2);
  const p2 = p1.concat([t1.outputIds[0], 5]);

  resetStats(stats);
  engine.resetPerfStats();
  const before = engine.getOptimizationReport();
  const t2 = await gen(engine, p2, 5);
  const after = engine.getOptimizationReport();
  const perf = engine.getPerfSummary().perfStats;

  assert.equal(t2.outputTokens, 5);
  // 1-token delta prefill + 4 decode steps, all M == 1 flat-plan encodes.
  assert.equal(perf.flatPlanDispatches, 5 * walk.dispatchCount);
  assert.equal(stats.dispatch, 5 * walk.dispatchCount);
  assert.equal(stats.setPipeline, 5 * walk.pipeSets);
  assert.equal(stats.setBindGroup, 5 * walk.bgSets);
  assert.equal(stats.writeBuffer, 10, 'exactly two uploads (embed row + step header) per token');
  assert.equal(stats.computePasses, 5);
  assert.equal(stats.commandBuffers, 5);
  assert.equal(stats.bindGroupCreates, 0, 'zero bind groups created during decode');

  // Frozen plan: the walk shape does not drift and no view is allocated per token.
  assert.deepEqual(after.flatDecodeWalk, before.flatDecodeWalk, 'plan shape must stay frozen');
  assert.equal(after.readbackViewAllocs, before.readbackViewAllocs, 'no readback view allocated per token');
  assert.equal(perf.mappedViewAllocs, before.readbackViewAllocs);

  engine.destroy();
});

// ---------------------------------------------------------------------------
// 5. Sampler / verifier index sort: in-place, no subarray view, same selections.
// ---------------------------------------------------------------------------
test('6565: sampler index sort is allocation-free and selection-identical', () => {
  const n = 64;
  const ids = new Uint32Array(n);
  const vals = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    ids[i] = (i * 37 + 11) % 1000;
    vals[i] = Math.sin(i * 1.7) * 4;
  }
  // Non-finite / degenerate candidates exercise the invalid-tail path.
  vals[3] = NaN;
  vals[9] = -Infinity;
  vals[17] = -2e20;

  const scratch = { ids: null, vals: null, order: null, probs: null };
  sampleTopCandidates(ids, vals, 0.8, 16, 0.95, () => 0.5, scratch);
  const idsRef = scratch.ids;
  const orderRef = scratch.order;
  const probsRef = scratch.probs;

  // Independent reference: copy the valid candidates, sort objects, same f32
  // probability storage and the same nucleus rule.
  const refPick = (r) => {
    const cand = [];
    for (let i = 0; i < n; i++) {
      if (Number.isFinite(vals[i]) && vals[i] > -1e20) cand.push({ id: ids[i], v: vals[i] });
    }
    cand.sort((a, b) => b.v - a.v);
    const k = Math.min(cand.length, 16);
    const probs = new Float32Array(k);
    const maxV = cand[0].v;
    let sum = 0;
    for (let i = 0; i < k; i++) { probs[i] = Math.exp((cand[i].v - maxV) / 0.8); sum += probs[i]; }
    for (let i = 0; i < k; i++) probs[i] /= sum;
    let cum = 0;
    let cut = k;
    for (let i = 0; i < k; i++) { cum += probs[i]; if (cum >= 0.95) { cut = i + 1; break; } }
    let pSum = 0;
    for (let i = 0; i < cut; i++) pSum += probs[i];
    let rem = r * pSum;
    for (let i = 0; i < cut; i++) { rem -= probs[i]; if (rem <= 0) return cand[i].id; }
    return cand[cut - 1].id;
  };

  for (let step = 0; step < 500; step++) {
    const r = ((step * 2654435761) >>> 0) / 4294967296;
    const got = sampleTopCandidates(ids, vals, 0.8, 16, 0.95, () => r, scratch);
    assert.equal(got, refPick(r), `step ${step}: selection diverged`);
  }
  // Scratch buffers are reused in place (no per-call allocation).
  assert.equal(scratch.ids, idsRef, 'candidate id buffer must be reused');
  assert.equal(scratch.order, orderRef, 'order buffer must be reused');
  assert.equal(scratch.probs, probsRef, 'probability buffer must be reused');

  // The invalid tail never leaks into a later call with a different value set.
  for (let i = 0; i < n; i++) vals[i] = (i * 3) % 7;
  const a = sampleTopCandidates(ids, vals, 0.9, 8, 1.0, () => 0.42, scratch);
  const b = sampleTopCandidates(ids, vals, 0.9, 8, 1.0, () => 0.42, scratch);
  assert.equal(a, b, 'deterministic for a fixed RNG draw');
  assert.equal(scratch.order, orderRef, 'order buffer still reused');
});
