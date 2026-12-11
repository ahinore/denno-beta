// Task 6590: WebGPU steady-state decode zero-allocation host dispatch path &
// pre-baked per-layer encoder tables.
//
// Covers (CPU-only mock WebGPU device, no GPU required):
//   * the flat numeric / descriptor command table baked by `freezePlan`: the
//     steady walk reads parallel typed-array tables (pipeline / bind-group
//     descriptor arrays, two u32 grid words, two u8 transition flags) instead of
//     boxed entry objects, and the plan shape stays frozen across tokens;
//   * the exact per-token host allocation budget on the steady decode loop: zero
//     redundant `setPipeline` transitions, zero `createBindGroup` after bake,
//     a bounded (constant) `writeBuffer` count per token, and ZERO readback
//     result / history-plan object allocations;
//   * full dispatch- and token-level parity of the flat table walk against the
//     legacy graph walk (`disableFlatDecodePlan`) for the three target
//     topologies: TinySwallow-1.5B, Qwen3.5-0.8B and Qwen3.5-2B;
//   * `HistoryUploader.plan(total, out)` reuses the caller's object with
//     byte-identical plans to the allocating form (including the max_ctx wrap);
//   * every emitted shader stays `lintWgslHygiene` clean.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  createWebGpuEngine,
  HistoryUploader,
  lintWgslHygiene,
  shaderSources,
} from './game_webgpu_engine.mjs';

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

// ---------------------------------------------------------------------------
// Three target topologies (real layer counts / hybrid ratios, scaled widths so
// the mock device never allocates production-sized buffers).
// ---------------------------------------------------------------------------
function tinySwallowCfg() {
  return {
    arch: 'qwen2',
    label: 'TinySwallow-1.5B',
    n_layer: 28,
    layer_kinds: Array(28).fill('full'),
    n_embd: 48,
    n_ff: 128,
    n_head: 2,
    n_kv_head: 1,
    head_dim: 16,
    n_rot: 16,
    rope_theta: 10000,
    rms_eps: 1e-6,
    vocab_size: 64,
    max_ctx: 128,
    ssm_d_conv: 3,
    ssm_dk: 8,
    ssm_dv: 8,
    ssm_nk: 2,
    ssm_nv: 2,
    has_attn_gate: false,
    has_qk_norm: false,
    has_qkv_bias: true,
  };
}

function qwen35Cfg(nEmbd, nFf, label) {
  return {
    arch: 'qwen35',
    label,
    n_layer: 24,
    layer_kinds: Array.from({ length: 24 }, (_, i) => (i % 4 === 3 ? 'full' : 'gdn')),
    n_embd: nEmbd,
    n_ff: nFf,
    n_head: 2,
    n_kv_head: 1,
    head_dim: 16,
    n_rot: 16,
    rope_theta: 10000,
    rms_eps: 1e-6,
    vocab_size: 64,
    max_ctx: 128,
    ssm_d_conv: 3,
    ssm_dk: 8,
    ssm_dv: 8,
    ssm_nk: 2,
    ssm_nv: 2,
  };
}

function modelConfigs() {
  return [
    tinySwallowCfg(),
    qwen35Cfg(32, 96, 'Qwen3.5-0.8B'),
    qwen35Cfg(64, 160, 'Qwen3.5-2B'),
  ];
}

const LIMITS = { maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456 };

function withMockGpu(device, fn) {
  const prev = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    value: {
      gpu: {
        requestAdapter: async () => ({
          limits: { ...LIMITS },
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
  });
  return { engine, stats, wasm };
}

function resetStats(stats) {
  for (const k of ['setPipeline', 'setBindGroup', 'dispatch', 'writeBuffer', 'clears',
    'computePasses', 'encoderCreates', 'commandBuffers', 'bindGroupCreates', 'submits', 'mapAsync']) {
    stats[k] = 0;
  }
  stats.dispatchTrace.length = 0;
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

function gen(engine, promptIdsIn, maxNew, extra = {}) {
  return engine.generate({
    temperature: 0,
    topK: 1,
    topP: 1,
    repeatPenalty: 1.0,
    seed: 6590,
    isAborted: () => false,
    speculative: false,
    speculativeNgram: false,
    ...extra,
    promptIds: promptIdsIn,
    maxNew,
  });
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

// Warm the GPU prefix (turn 1: prompt + 2 tokens), then extend it by one token so
// the 1-token delta prefill of turn 2 IS a steady M == 1 flat decode encode.
async function warmSteady(engine, stats, promptLen, seed, extra) {
  const cfg = { vocab_size: 64 };
  const p1 = promptIds(promptLen, seed, cfg.vocab_size);
  const t1 = await gen(engine, p1, 2, extra);
  assert.equal(t1.outputTokens, 2, 'warm-up turn must emit 2 tokens');
  const p2 = p1.concat([t1.outputIds[0], 5]);
  resetStats(stats);
  engine.resetPerfStats();
  const before = engine.getOptimizationReport();
  const t2 = await gen(engine, p2, 1, extra);
  assert.equal(t2.outputTokens, 1, 'steady turn must emit exactly one token');
  assert.equal(t2.reusedTokens, p1.length + 1, 'steady turn must reuse the warmed prefix');
  const after = engine.getOptimizationReport();
  return { p1, p2, t1, t2, before, after, perf: engine.getPerfSummary().perfStats };
}

// ---------------------------------------------------------------------------
// 1. The frozen numeric / descriptor table is baked and the steady walk issues
//    exactly the table's transitions with no redundant state changes.
// ---------------------------------------------------------------------------
test('6590: flat decode table drives a zero-redundant steady decode walk', async () => {
  const cfg = tinySwallowCfg();
  const { engine, stats } = await makeEngine(cfg);
  const walk = engine.getOptimizationReport().flatDecodeWalk;
  assert.ok(walk.dispatchCount > 0, 'flat decode plan must be built');
  assert.equal(walk.numericTable, true, 'walk must use the flat numeric table');
  assert.equal(walk.tableEntries, walk.dispatchCount);
  assert.equal(walk.tableBytes, walk.dispatchCount * 10, '2 u32 + 2 u8 per entry');
  assert.equal(walk.pipeSets + walk.pipeElided, walk.dispatchCount);
  assert.equal(walk.bgSets + walk.bgElided, walk.dispatchCount);

  const { before, after, perf } = await warmSteady(engine, stats, 15, 6590);

  // Zero redundant setPipeline / setBindGroup transitions: the device count is
  // exactly the number of transitions in the recorded dispatch trace.
  assert.equal(stats.setPipeline, countTransitions(stats.dispatchTrace, 'label'),
    'no redundant setPipeline: one call per pipeline transition');
  assert.equal(stats.setBindGroup, countTransitions(stats.dispatchTrace, 'bg'),
    'no redundant setBindGroup: one call per bind-group transition');
  assert.equal(stats.setPipeline, walk.pipeSets);
  assert.equal(stats.setBindGroup, walk.bgSets);
  assert.equal(stats.setPipeline, perf.setPipelineCalls);
  assert.equal(stats.setBindGroup, perf.setBindGroupCalls);

  // Zero createBindGroup after bake.
  assert.equal(stats.bindGroupCreates, 0, 'no bind group created during steady decode');
  assert.equal(after.perf.perfStats.bindGroupCreates, before.perf.perfStats.bindGroupCreates);

  // Bounded writeBuffer: exactly the embed row + step header per token.
  assert.equal(stats.writeBuffer, 2, 'steady token uploads exactly 2 buffers');
  assert.equal(perf.stepHeaderWriteCalls, 1);

  // Zero host allocations on the steady path.
  assert.equal(perf.flatPlanDispatches, walk.dispatchCount, 'exactly one flat decode encode ran');
  assert.equal(after.perf.perfStats.readbackResultAllocs, before.perf.perfStats.readbackResultAllocs,
    'no readback result object allocated per token');
  assert.equal(after.perf.perfStats.historyPlanAllocs, before.perf.perfStats.historyPlanAllocs,
    'no history plan object allocated per token');
  assert.equal(after.perf.perfStats.mappedViewAllocs, before.perf.perfStats.mappedViewAllocs,
    'no readback view allocated per token');
  assert.equal(stats.encoderCreates, 1);
  assert.equal(stats.commandBuffers, 1);
  assert.equal(stats.submits, 1);

  // The baked table never mutates: the reported shape is stable across tokens.
  assert.deepEqual(after.flatDecodeWalk, before.flatDecodeWalk, 'table shape must stay frozen');

  engine.destroy();
});

// ---------------------------------------------------------------------------
// 2. Several steady tokens: the per-token budget is constant (linear totals),
//    including the sampling readback path and an active repeat penalty.
// ---------------------------------------------------------------------------
test('6590: per-token command + allocation budget is constant over 5 tokens', async () => {
  const cfg = qwen35Cfg(32, 96, 'Qwen3.5-0.8B');
  const { engine, stats } = await makeEngine(cfg);
  const walk = engine.getOptimizationReport().flatDecodeWalk;
  const p1 = promptIds(15, 321, 64);
  const t1 = await gen(engine, p1, 2);
  const p2 = p1.concat([t1.outputIds[0], 5]);

  // Sampling (temperature > 0) exercises the ranked readback result object; a
  // repeat penalty > 1 exercises the history plan object. Both are reused.
  const extra = { temperature: 0.8, topK: 8, topP: 0.9, repeatPenalty: 1.12 };
  resetStats(stats);
  engine.resetPerfStats();
  const before = engine.getOptimizationReport();
  const t2 = await gen(engine, p2, 5, extra);
  const after = engine.getOptimizationReport();
  const perf = engine.getPerfSummary().perfStats;

  assert.equal(t2.outputTokens, 5);
  // The active penalty inserts one extra dispatch per token into the Pen plan, so
  // derive the per-token budget from the measured total and assert it is uniform.
  const perTokenDispatch = perf.flatPlanDispatches / 5;
  assert.ok(Number.isInteger(perTokenDispatch), 'flat dispatch total must divide evenly');
  assert.ok(perTokenDispatch >= walk.dispatchCount, 'the Pen plan adds at least the penalty entry');
  assert.equal(stats.dispatch, perf.flatPlanDispatches, 'one flat encode per steady token');
  assert.equal(stats.setPipeline, countTransitions(stats.dispatchTrace, 'label'),
    'no redundant setPipeline over five tokens');
  assert.equal(stats.setBindGroup, countTransitions(stats.dispatchTrace, 'bg'),
    'no redundant setBindGroup over five tokens');
  assert.equal(stats.setPipeline, perf.setPipelineCalls);
  assert.equal(stats.setBindGroup, perf.setBindGroupCalls);
  // embed row + 4-byte history append + step header, every token. The first
  // steady turn pays a few one-time cached uniform writes (fused-head penalty
  // scale / output-norm row / flags); a second warm turn proves the steady budget.
  assert.ok(stats.writeBuffer >= 5 * 3 && stats.writeBuffer <= 5 * 3 + 4,
    `bounded uploads on the first steady turn (${stats.writeBuffer})`);
  // The final emitted token of a turn is never fed back (the loop breaks before
  // encoding it), so the warm prefix is p2 + all but the last emitted token.
  const fedCount = t2.outputIds.length - 1;
  const p3 = p2.concat(t2.outputIds.slice(0, fedCount), [5]);
  resetStats(stats);
  engine.resetPerfStats();
  const t3 = await gen(engine, p3, 5, extra);
  assert.equal(t3.outputTokens, 5);
  assert.equal(t3.reusedTokens, p2.length + fedCount,
    `second steady turn must reuse the full prefix (writeBuffer=${stats.writeBuffer})`);
  assert.equal(stats.writeBuffer, 5 * 3, 'exactly three uploads per fully warm steady token');
  assert.equal(engine.getPerfSummary().perfStats.historyBytesUploaded, 5 * 4,
    'exactly one 4-byte history append per steady token');
  assert.equal(stats.computePasses, 5);
  assert.equal(stats.commandBuffers, 5);
  assert.equal(stats.bindGroupCreates, 0, 'zero bind groups created during decode');
  assert.equal(perf.readbackResultAllocs, before.perf.perfStats.readbackResultAllocs,
    'zero readback result objects over five tokens');
  assert.equal(perf.historyPlanAllocs, before.perf.perfStats.historyPlanAllocs,
    'zero history plan objects over five tokens');
  assert.equal(perf.mappedViewAllocs, before.perf.perfStats.mappedViewAllocs,
    'zero readback views over five tokens');
  assert.deepEqual(after.flatDecodeWalk, before.flatDecodeWalk);

  engine.destroy();
});

// ---------------------------------------------------------------------------
// 3. Full parity across the three target topologies: the flat table walk is
//    dispatch- and token-identical to the legacy graph walk.
// ---------------------------------------------------------------------------
for (const cfg of modelConfigs()) {
  test(`6590: ${cfg.label} flat table walk is parity-identical to the legacy walk`, async () => {
    const flat = await makeEngine(cfg);
    const legacy = await makeEngine(cfg, { disableFlatDecodePlan: true });
    assert.equal(legacy.engine.getOptimizationReport().flatDecodeWalk.dispatchCount, 0,
      'legacy engine must not build the flat plan');
    assert.ok(flat.engine.getOptimizationReport().flatDecodeWalk.numericTable);

    const p1 = promptIds(15, 42, cfg.vocab_size);
    const a1 = await gen(flat.engine, p1, 2);
    const b1 = await gen(legacy.engine, p1, 2);
    assert.deepEqual(a1.outputIds, b1.outputIds, `${cfg.label}: warm-up tokens must match`);

    const p2 = p1.concat([a1.outputIds[0], 5]);
    resetStats(flat.stats);
    resetStats(legacy.stats);
    const a2 = await gen(flat.engine, p2, 3);
    const b2 = await gen(legacy.engine, p2, 3);

    assert.deepEqual(a2.outputIds, b2.outputIds, `${cfg.label}: steady tokens must match exactly`);
    assert.deepEqual(traceSig(flat.stats), traceSig(legacy.stats), `${cfg.label}: dispatch sequence must match`);
    assert.equal(flat.stats.dispatch, legacy.stats.dispatch, `${cfg.label}: same dispatch count`);
    assert.equal(flat.stats.setPipeline, legacy.stats.setPipeline, `${cfg.label}: same pipeline transitions`);
    assert.equal(flat.stats.setBindGroup, legacy.stats.setBindGroup, `${cfg.label}: same bind-group transitions`);
    assert.equal(flat.stats.writeBuffer, legacy.stats.writeBuffer, `${cfg.label}: same upload count`);

    flat.engine.destroy();
    legacy.engine.destroy();
  });
}

// ---------------------------------------------------------------------------
// 4. HistoryUploader.plan(total, out) reuses the caller's object and produces
//    byte-identical plans to the allocating form, including the max_ctx wrap.
// ---------------------------------------------------------------------------
test('6590: HistoryUploader.plan reuses the caller object with identical plans', () => {
  const alloc = new HistoryUploader(8);
  const reuse = new HistoryUploader(8);
  const out = { mode: 'x', histStart: -1, count: -1, bufferOffset: -1, histLen: -1 };
  const totals = [0, 1, 2, 3, 7, 8, 9, 10, 12, 20];
  for (const total of totals) {
    const a = alloc.plan(total);
    const b = reuse.plan(total, out);
    assert.equal(b, out, 'reuse form must return the caller object');
    assert.deepEqual(b, a, `plan(${total}) must be identical`);
  }
  assert.equal(reuse.planAllocs, 0, 'reuse form allocates no plan objects');
  assert.ok(alloc.planAllocs >= totals.length, 'allocating form counts every plan');
});

// ---------------------------------------------------------------------------
// 5. Every emitted shader stays lint-clean (the plan-bake work must not touch
//    WGSL, but this pins the 100% hygiene gate).
// ---------------------------------------------------------------------------
test('6590: every emitted shader passes lintWgslHygiene', () => {
  for (const [name, src] of Object.entries(shaderSources())) {
    assert.deepEqual(lintWgslHygiene(src), [], `shader ${name} must be lint-clean`);
  }
});
