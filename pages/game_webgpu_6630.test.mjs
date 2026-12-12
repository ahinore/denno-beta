// Task 6630: CPU-only end-to-end streaming memory-pressure, device-lost
// recovery, mobile pacing & 87-optimization certification audit.
//
// One explicit 87-cell matrix: 3 shipping topologies (TinySwallow-1.5B all-Full,
// Qwen3.5-0.8B / Qwen3.5-2B hybrid) x 2 worker profiles (desktop maxBatchCap 16
// / prefillPaceChunks 2, mobile maxBatchCap 4 / prefillPaceChunks 1) x 14
// checks, plus 3 cross-profile checks. Each cell records
// {model, profile, id, ok, detail} so a regression names the exact
// topology/profile/check that drifted.
//
// The 14 per-profile checks cover:
//   * the frozen { disableSubgroups: true, disableShaderF16: true } shipping
//     defaults and that this engine instance honours them;
//   * 100% WGSL hygiene across every shipped shader source and the full
//     quant x subgroup x f16 x gate x packKv variant matrix;
//   * the deterministic getEngineAuditSummary() + getOptimizationReport()
//     telemetry contract (catalog count, active-path union, JSON shape);
//   * getMemorySummary() exact decomposition + the live mobile batch cap;
//   * mobile maxBatchCap / prefillPaceChunks pacing (desktop 16/2, mobile 4/1);
//   * the 6615 decode FFN ILP and 6625 prefill partial-chunk tail signatures;
//   * zero steady-state bind-group AND buffer allocations across prefill +
//     decode + a multi-turn reuse turn;
//   * exact multi-turn prefix reuse (only the delta is prefilled, telemetry
//     matches, the redundant prefix dispatches are not issued);
//   * Hard Mode needle steering fail-closes the prefix (full re-prefill) and the
//     engine still audits green / disposes cleanly;
//   * clean destroy(): 0 live modules/layouts, every buffer destroyed, memory
//     summary zeroed, and generate() rejects.
//
// Two focused tests follow the matrix: device-lost recovery (an in-flight
// readback rejects and the engine fails closed) and memory pressure (the mobile
// cap shrinks VRAM and destroy frees 100% of it).
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  createWebGpuEngine,
  lintAllEngineShaders,
  lintWgslHygiene,
  shaderSources,
  SHIPPING_WORKER_GPU_DEFAULTS,
  OPTIMIZATION_CATALOG,
  OPTIMIZATION_COUNT,
  auditNewestKernelIlp,
} from './game_webgpu_engine.mjs';
import { gpuEngineOptions } from './game_wasm_worker.mjs';

globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8, MAP_READ: 16 };
globalThis.GPUMapMode = { READ: 1 };

// ---------------------------------------------------------------------------
// Mock WebGPU device (records buffers / bind groups / dispatches / submits)
// ---------------------------------------------------------------------------
function makeMockDevice(opts = {}) {
  const stats = {
    submits: 0,
    writes: 0,
    dispatches: 0,
    maps: 0,
    clears: 0,
    computePasses: 0,
    buffers: [],
    bindGroups: [],
    copies: [],
    dispatchTrace: [],
    pipeDispatches: {},
    destroyedBuffers: 0,
    shaderModules: 0,
    layoutResolves: 0,
    bindGroupCreates: 0,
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
      mapAsync: async () => {
        stats.maps += 1;
        if (opts.hangMaps) return new Promise(() => {});
      },
      unmap() {},
      getMappedRange: () => ab,
      destroy() {
        if (buf.destroyed) return;
        buf.destroyed = true;
        stats.destroyedBuffers += 1;
      },
    };
    stats.buffers.push(buf);
    return buf;
  };
  let curLabel = null;
  const pass = {
    setPipeline(p) {
      curLabel = p && p.label ? p.label : null;
    },
    setBindGroup() {},
    dispatchWorkgroups(x, y, z) {
      stats.dispatches += 1;
      if (curLabel) stats.pipeDispatches[curLabel] = (stats.pipeDispatches[curLabel] || 0) + 1;
      stats.dispatchTrace.push({ label: curLabel, x: x | 0, y: y === undefined ? 1 : y | 0, z: z === undefined ? 1 : z | 0 });
    },
    end() {},
  };
  const encoder = {
    beginComputePass: () => {
      stats.computePasses += 1;
      return pass;
    },
    copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
      stats.copies.push({ src, srcOff, dst, dstOff, size });
    },
    clearBuffer(buffer) {
      stats.clears += 1;
      if (buffer && buffer._ab) new Uint8Array(buffer._ab).fill(0);
    },
    finish: () => ({}),
  };
  const device = {
    lost: opts.lost || new Promise(() => {}),
    features: new Set(),
    createBuffer: makeBuffer,
    createShaderModule: (d) => {
      stats.shaderModules += 1;
      return { code: (d && d.code) || '', label: d && d.label };
    },
    createComputePipelineAsync: async (d) => {
      stats.layoutResolves += 1;
      return {
        getBindGroupLayout: () => {
          stats.layoutResolves += 1;
          return {};
        },
        label: d && d.label,
        code: d && d.compute && d.compute.module && d.compute.module.code,
      };
    },
    createBindGroup: (desc) => {
      stats.bindGroupCreates += 1;
      const entries = ((desc && desc.entries) || []).map((e) => ({
        binding: e.binding,
        buffer: e.resource && e.resource.buffer ? e.resource.buffer : null,
        offset: (e.resource && e.resource.offset) || 0,
        size: e.resource && e.resource.size,
      }));
      const bg = { entries };
      stats.bindGroups.push(bg);
      return bg;
    },
    createCommandEncoder: () => encoder,
    pushErrorScope() {},
    popErrorScope: async () => null,
    queue: {
      writeBuffer(buffer, offset, data) {
        stats.writes += 1;
        if (buffer && buffer._ab && data && data.buffer) {
          const el = data.BYTES_PER_ELEMENT || 1;
          const src = new Uint8Array(data.buffer, data.byteOffset, data.length * el);
          if (offset + src.length <= buffer._ab.byteLength) new Uint8Array(buffer._ab).set(src, offset);
        }
      },
      submit() {
        stats.submits += 1;
      },
    },
  };
  if (opts.hangDrain) device.queue.onSubmittedWorkDone = () => new Promise(() => {});
  return { device, stats };
}

function makeFakeWasm(opts = {}) {
  const MEM = new ArrayBuffer(32 * 1024 * 1024);
  let heap = 2 * 1024 * 1024;
  const controls = opts.controls || null;
  const embeds = [];
  return {
    memory: { buffer: MEM },
    embeds,
    denno_model_data_ptr() {
      return 0;
    },
    denno_alloc(n) {
      const p = heap;
      heap += Math.max(16, (n + 15) & ~15);
      return p;
    },
    denno_dealloc() {},
    denno_read_controls(ptr, n) {
      const a = new Float32Array(MEM, ptr, n * 4);
      if (controls && controls.length >= n * 4) {
        a.set(controls.subarray(0, n * 4));
        return n;
      }
      for (let i = 0; i < n; i++) {
        a[i * 4] = 1.0;
        a[i * 4 + 1] = 1.0;
        a[i * 4 + 2] = 0.0;
        a[i * 4 + 3] = 0.0;
      }
      return n;
    },
    denno_embed_row(id, ptr, e) {
      embeds.push(id >>> 0);
      const a = new Float32Array(MEM, ptr, e);
      for (let i = 0; i < e; i++) a[i] = ((id * 13 + i) % 7) / 7;
    },
    denno_decode_token_piece(id, first, ptr, cap) {
      new Uint8Array(MEM, ptr, 1)[0] = 0x61; // 'a'
      return 1;
    },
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
  let ptr = 2 * 1024 * 1024;
  const w = (rows, cols, ty = 0) => {
    const o = { off, bytes: rows * cols * 4, ty, rows, cols };
    off += rows * cols * 4;
    off = (off + 3) & ~3;
    return o;
  };
  const ptrAlloc = (bytes) => {
    const p = ptr;
    ptr += (bytes + 15) & ~15;
    return p;
  };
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
  return { cfg, lm_head: w(cfg.vocab_size, E), output_norm_ptr: ptrAlloc(E * 4), layers };
}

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
    max_ctx: 384,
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
    max_ctx: 384,
    ssm_d_conv: 3,
    ssm_dk: 8,
    ssm_dv: 8,
    ssm_nk: 2,
    ssm_nv: 2,
  };
}

function modelConfigs() {
  return [tinySwallowCfg(), qwen35Cfg(32, 96, 'Qwen3.5-0.8B'), qwen35Cfg(64, 160, 'Qwen3.5-2B')];
}

function withMockGpu(device, fn) {
  const prev = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    value: {
      gpu: {
        requestAdapter: async () => ({
          limits: { maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456 },
          info: { vendor: 'mock' },
          features: new Set(),
          requestDevice: async () => device,
        }),
      },
    },
    configurable: true,
    writable: true,
  });
  return Promise.resolve()
    .then(fn)
    .finally(() => {
      if (prev) Object.defineProperty(globalThis, 'navigator', prev);
      else delete globalThis.navigator;
    });
}

const GEN_BASE = {
  temperature: 0,
  topK: 1,
  topP: 1,
  repeatPenalty: 1.0,
  seed: 1,
  isAborted: () => false,
  speculative: false,
  speculativeNgram: false,
};

const countKind = (cfg, kind) => cfg.layer_kinds.filter((k) => k === kind).length;

function buildHygieneEvidence() {
  const sources = shaderSources();
  const sourceNames = Object.keys(sources);
  const sourceViolations = [];
  for (const name of sourceNames) {
    const v = lintWgslHygiene(sources[name]);
    if (v.length) sourceViolations.push({ name, violations: v });
  }
  const labels = [];
  const matrixViolations = lintAllEngineShaders({ labels });
  return {
    sourceCount: sourceNames.length,
    sourceViolations,
    variantCount: labels.length,
    matrixViolations,
  };
}

// ---------------------------------------------------------------------------
// One engine run captures every datum the 14 per-profile checks need.
// ---------------------------------------------------------------------------
async function runProfile(cfg, profile) {
  const manifest = buildManifest(cfg);
  const controls = new Float32Array(cfg.n_layer * 4);
  for (let i = 0; i < cfg.n_layer; i++) {
    controls[i * 4] = 1.0; // attn needle scale
    controls[i * 4 + 1] = 1.0; // ffn needle scale
  }
  const wasm = makeFakeWasm({ controls });
  const { device, stats } = makeMockDevice();
  const opts = gpuEngineOptions(profile.isMobile, manifest);
  const engine = await withMockGpu(device, () => createWebGpuEngine(wasm, manifest, undefined, opts));

  const audit0 = engine.getEngineAuditSummary({ lint: false });
  const audit0b = engine.getEngineAuditSummary({ lint: false });
  const report0 = engine.getOptimizationReport();
  const bgInit = stats.bindGroupCreates;
  const bufInit = stats.buffers.length;

  const prompt = Array.from({ length: 24 }, (_, i) => (i * 7 + 3) % cfg.vocab_size);
  const r1 = await engine.generate({ ...GEN_BASE, promptIds: prompt, maxNew: 5 });
  const d1 = stats.dispatches;
  const bg1 = stats.bindGroupCreates;
  const buf1 = stats.buffers.length;

  // The last emitted token of turn 1 was never encoded, so it belongs to the
  // turn-2 delta together with the two new tokens.
  const delta2 = [r1.outputIds[r1.outputIds.length - 1], 5, 6];
  const turn2 = prompt.concat(r1.outputIds, [5, 6]);
  wasm.embeds.length = 0;
  stats.submits = 0;
  engine.resetPerfStats();
  const r2 = await engine.generate({ ...GEN_BASE, promptIds: turn2, maxNew: 2 });
  const d2 = stats.dispatches;
  const bg2 = stats.bindGroupCreates;
  const buf2 = stats.buffers.length;
  const submits2 = stats.submits;
  const embeds2 = wasm.embeds.slice();
  const perf2 = engine.getOptimizationReport().perf.perfStats;

  // Hard Mode needle steering must fail-close the reusable prefix.
  controls[0] = 1.5;
  engine.syncControlsFromWasm();
  const turn3 = turn2.concat(r2.outputIds, [7]);
  wasm.embeds.length = 0;
  stats.submits = 0;
  engine.resetPerfStats();
  const r3 = await engine.generate({ ...GEN_BASE, promptIds: turn3, maxNew: 2 });
  const d3 = stats.dispatches;
  const submits3 = stats.submits;
  const embeds3 = wasm.embeds.slice();
  const auditSteer = engine.getEngineAuditSummary({ lint: false });

  engine.destroy();
  const deadCache = engine.getPipelineCacheStats();
  const auditDead = engine.getEngineAuditSummary({ lint: false });
  const memoryDead = engine.getMemorySummary();
  const allBuffersDestroyed = stats.buffers.every((b) => b.destroyed);
  let destroyedRejects = false;
  try {
    await engine.generate({ ...GEN_BASE, promptIds: [1], maxNew: 1 });
  } catch (err) {
    destroyedRejects = /destroyed/i.test(String((err && err.message) || err));
  }

  return {
    cfg,
    profile,
    opts,
    audit0,
    audit0b,
    report0,
    bgInit,
    bg1,
    bg2,
    bufInit,
    buf1,
    buf2,
    d1,
    d2,
    d3,
    submits2,
    submits3,
    embeds2,
    embeds3,
    delta2,
    turn2,
    turn3,
    r2,
    r3,
    perf2,
    auditSteer,
    auditDead,
    deadCache,
    memoryDead,
    allBuffersDestroyed,
    destroyedRejects,
  };
}

function matrixEntry(model, profile, id, fn) {
  try {
    const detail = fn();
    return { model, profile, id, ok: true, detail: String(detail == null ? 'ok' : detail) };
  } catch (err) {
    return { model, profile, id, ok: false, detail: String((err && err.message) || err) };
  }
}

// ---------------------------------------------------------------------------
// The 87-cell certification matrix.
// ---------------------------------------------------------------------------
test('6630 87-cell certification matrix: 3 topologies x 2 profiles x 14 + 3 global', async () => {
  assert.equal(OPTIMIZATION_COUNT, 78);
  assert.equal(OPTIMIZATION_CATALOG.length, 78);
  assert.equal(new Set(OPTIMIZATION_CATALOG).size, 78, 'catalog entries must be unique');

  const hygiene = buildHygieneEvidence();
  const newest = auditNewestKernelIlp();
  const matrix = [];
  const runs = [];
  const desktopActive = new Map();

  for (const cfg of modelConfigs()) {
    for (const profile of [
      { name: 'desktop', isMobile: false },
      { name: 'mobile', isMobile: true },
    ]) {
      const run = await runProfile(cfg, profile);
      runs.push(run);
      if (!profile.isMobile) desktopActive.set(cfg.label, new Set(run.audit0.activeFastPaths));

      matrix.push(
        matrixEntry(cfg.label, profile.name, 'shipping-defaults-frozen', () => {
          assert.equal(run.opts.disableSubgroups, SHIPPING_WORKER_GPU_DEFAULTS.disableSubgroups);
          assert.equal(run.opts.disableShaderF16, SHIPPING_WORKER_GPU_DEFAULTS.disableShaderF16);
          assert.equal(run.opts.disableSubgroups, true);
          assert.equal(run.opts.disableShaderF16, true);
          assert.deepEqual(run.audit0.shippingWorkerDefaults, { ...SHIPPING_WORKER_GPU_DEFAULTS });
          return 'disableSubgroups=true disableShaderF16=true';
        }),
        matrixEntry(cfg.label, profile.name, 'shipping-defaults-honoured', () => {
          const declared = run.audit0.checks.find((c) => c.id === 'shipping-defaults-declared');
          const respected = run.audit0.checks.find((c) => c.id === 'shipping-defaults-respected');
          assert.ok(declared && declared.ok, 'declared check');
          assert.ok(respected && respected.ok, `respected check: ${respected && respected.detail}`);
          return respected.detail;
        }),
        matrixEntry(cfg.label, profile.name, 'wgsl-hygiene-100pct', () => {
          assert.equal(hygiene.sourceViolations.length, 0, JSON.stringify(hygiene.sourceViolations.slice(0, 3)));
          assert.equal(hygiene.matrixViolations.length, 0, JSON.stringify(hygiene.matrixViolations.slice(0, 3)));
          assert.ok(hygiene.sourceCount >= 100, `source count ${hygiene.sourceCount}`);
          assert.ok(hygiene.variantCount > 100, `variant count ${hygiene.variantCount}`);
          return `${hygiene.sourceCount} sources, ${hygiene.variantCount} variants clean`;
        }),
        matrixEntry(cfg.label, profile.name, 'audit-summary-green', () => {
          assert.equal(run.audit0.ok, true, JSON.stringify(run.audit0.checks.filter((c) => !c.ok)));
          assert.equal(run.audit0.checksPassed, run.audit0.checksTotal);
          assert.ok(run.audit0.checksTotal >= 15, `checksTotal ${run.audit0.checksTotal}`);
          assert.equal(run.audit0.model.batchCap, profile.isMobile ? 4 : 16);
          return `${run.audit0.checksPassed}/${run.audit0.checksTotal} checks, batchCap=${run.audit0.model.batchCap}`;
        }),
        matrixEntry(cfg.label, profile.name, 'memory-summary-exact', () => {
          const m = run.report0.memory;
          assert.equal(
            m.totalBytes,
            m.weightBytes + m.kvStateBytes + m.scratchBytes + m.lazyBytes + m.uniformBytes + m.readbackBytes,
            'memory decomposition must sum to total',
          );
          assert.ok(m.weightBytes > 0, 'weight bytes positive');
          assert.ok(m.totalBytes > 0, 'total bytes positive');
          assert.ok(m.scratchBytes >= 0, 'scratch non-negative');
          assert.equal(m.batchCap, profile.isMobile ? 4 : 16);
          return `total=${m.totalBytes} weight=${m.weightBytes} scratch=${m.scratchBytes}`;
        }),
        matrixEntry(cfg.label, profile.name, 'mobile-pacing', () => {
          const wantCap = profile.isMobile ? 4 : 16;
          const wantPace = profile.isMobile ? 1 : 2;
          assert.equal(run.opts.maxBatchCap, wantCap);
          assert.equal(run.opts.prefillPaceChunks, wantPace);
          assert.equal(run.audit0.pacing.batchCap, wantCap);
          assert.equal(run.audit0.pacing.maxBatchCap, wantCap);
          assert.equal(run.audit0.pacing.prefillPaceChunks, wantPace);
          assert.equal(run.report0.pacing.batchCap, wantCap);
          assert.equal(run.report0.pacing.prefillPaceChunks, wantPace);
          assert.equal(run.audit0.pacing.mobileCapApplied, profile.isMobile);
          return `batchCap=${wantCap} pace=${wantPace}`;
        }),
        matrixEntry(cfg.label, profile.name, 'optimization-catalog-exact', () => {
          const active = run.audit0.activeFastPaths;
          assert.equal(new Set(active).size, active.length, 'active paths unique');
          assert.deepEqual(
            active.filter((p) => !OPTIMIZATION_CATALOG.includes(p)),
            [],
            'no uncatalogued fast path',
          );
          assert.equal(run.report0.optimizationCount, OPTIMIZATION_COUNT);
          return `${active.length} active paths catalogued`;
        }),
        matrixEntry(cfg.label, profile.name, 'report-telemetry-consistent', () => {
          const report = run.report0;
          assert.equal(report.optimizationCount, OPTIMIZATION_COUNT);
          assert.deepEqual(report.optimizationCatalog, [...OPTIMIZATION_CATALOG]);
          assert.deepEqual(report.activeFastPaths, report.perf.activeFastPaths);
          for (const key of [
            'activeFastPaths',
            'bindGroupCreates',
            'capabilities',
            'decodeFfnIlp',
            'flatDecodeWalk',
            'gdnChunkGates',
            'lmHeadPackedReduce',
            'memory',
            'optimizationCatalog',
            'optimizationCount',
            'pacing',
            'perf',
            'prebakedBindGroups',
            'prefillCausalKvSkip',
            'prefillPartialChunk',
            'quantInnerLoopAudit',
          ]) {
            assert.ok(key in report, `report key ${key}`);
          }
          for (const key of ['prefixReuseHits', 'prefixTokensSkipped', 'historyBytesUploaded', 'bindGroupCreates']) {
            assert.ok(key in report.perf.perfStats, `perfStats key ${key}`);
          }
          assert.equal(report.lmHeadPackedReduce.packedVec4Reduction, true);
          assert.equal(report.lmHeadPackedReduce.reductionStages, 5);
          assert.equal(report.gdnChunkGates.chunkMaxTokens, 128);
          assert.equal(report.gdnChunkGates.active, countKind(cfg, 'gdn') > 0);
          assert.deepEqual(JSON.parse(JSON.stringify(report)), report, 'report JSON-clean');
          return 'catalog + perf keys match';
        }),
        matrixEntry(cfg.label, profile.name, 'newest-kernel-audit', () => {
          const ilp = run.audit0.checks.find((c) => c.id === 'decode-ffn-ilp');
          const tail = run.audit0.checks.find((c) => c.id === 'prefill-partial-chunk');
          assert.ok(ilp && ilp.ok, `decode-ffn-ilp: ${ilp && ilp.detail}`);
          assert.ok(tail && tail.ok, `prefill-partial-chunk: ${tail && tail.detail}`);
          assert.equal(run.report0.decodeFfnIlp.dualAccumulators, true);
          assert.equal(run.report0.decodeFfnIlp.singleScaleUnpack, true);
          assert.equal(run.report0.prefillPartialChunk.hoistedMrem, true);
          assert.equal(run.report0.prefillPartialChunk.uniformBreak, true);
          assert.equal(run.report0.prefillPartialChunk.perElementTokGuard, false);
          assert.equal(newest.decodeFfnIlp.kernels, run.report0.decodeFfnIlp.kernels);
          assert.ok(newest.decodeFfnIlp.kernels >= 20, `decode kernels ${newest.decodeFfnIlp.kernels}`);
          assert.ok(newest.prefillPartialChunk.kernels >= 5, `prefill kernels ${newest.prefillPartialChunk.kernels}`);
          return `${ilp.detail}; ${tail.detail}`;
        }),
        matrixEntry(cfg.label, profile.name, 'bindgroups-zero-steady-state', () => {
          assert.equal(run.bg1, run.bgInit, 'first prefill+decode turn allocates no bind groups');
          assert.equal(run.bg2, run.bg1, 'reuse prefill+decode turn allocates no bind groups');
          return `${run.bgInit} init-baked bind groups, 0 added`;
        }),
        matrixEntry(cfg.label, profile.name, 'zero-steady-state-buffers', () => {
          assert.equal(run.buf1, run.bufInit, 'first turn allocates no GPU buffers');
          assert.equal(run.buf2, run.buf1, 'reuse turn allocates no GPU buffers');
          return `${run.bufInit} init buffers, 0 added across 3 turns`;
        }),
        matrixEntry(cfg.label, profile.name, 'prefix-reuse-exact-telemetry', () => {
          assert.equal(run.r2.reusedTokens, run.turn2.length - run.delta2.length);
          assert.ok(run.r2.reusedTokens > 0);
          assert.equal(run.perf2.prefixReuseHits, 1);
          assert.equal(run.perf2.prefixTokensSkipped, run.r2.reusedTokens);
          assert.deepEqual(run.embeds2.slice(0, run.delta2.length), run.delta2);
          assert.equal(run.submits2, 2, 'one delta prefill submit + one decode submit');
          return `reused ${run.r2.reusedTokens}/${run.turn2.length}, delta ${run.delta2.length}, 2 submits`;
        }),
        matrixEntry(cfg.label, profile.name, 'hard-mode-invalidates-prefix', () => {
          const reuseTurn = run.d2 - run.d1;
          const fullTurn = run.d3 - run.d2;
          assert.ok(reuseTurn > 0, 'reuse turn still dispatches the delta + decode');
          assert.ok(fullTurn > 0, 'steered turn dispatches a full re-prefill + decode');
          assert.ok(reuseTurn < fullTurn, `reuse ${reuseTurn} must be below full ${fullTurn}`);
          assert.equal(run.r3.reusedTokens, 0);
          assert.deepEqual(run.embeds3.slice(0, run.turn3.length), run.turn3);
          assert.ok(run.submits3 >= 2, 'reset + full re-prefill + decode');
          assert.equal(run.auditSteer.ok, true, JSON.stringify(run.auditSteer.checks.filter((c) => !c.ok)));
          return `re-prefilled ${run.turn3.length} tokens, reuse=${reuseTurn} full=${fullTurn}`;
        }),
        matrixEntry(cfg.label, profile.name, 'destroy-clean', () => {
          assert.equal(run.deadCache.liveModules, 0);
          assert.equal(run.deadCache.liveLayouts, 0);
          assert.equal(run.allBuffersDestroyed, true);
          assert.equal(run.auditDead.ok, true, JSON.stringify(run.auditDead.checks.filter((c) => !c.ok)));
          assert.equal(run.auditDead.wgsl.skipped, true);
          assert.equal(run.memoryDead.totalBytes, 0, 'destroy must free every buffer');
          assert.equal(run.memoryDead.weightBytes, 0, 'destroy must free every weight buffer');
          assert.equal(run.destroyedRejects, true);
          return '0 live modules/layouts, memory zeroed, audit green after dispose';
        }),
      );
    }
  }

  // ---- 3 cross-profile checks --------------------------------------------
  const desktopRuns = runs.filter((r) => !r.profile.isMobile);
  const mobileRuns = runs.filter((r) => r.profile.isMobile);

  matrix.push(
    matrixEntry('all', 'global', 'catalog-derived-unique', () => {
      assert.equal(OPTIMIZATION_COUNT, OPTIMIZATION_CATALOG.length);
      assert.equal(OPTIMIZATION_COUNT, 78);
      assert.equal(new Set(OPTIMIZATION_CATALOG).size, OPTIMIZATION_CATALOG.length);
      return `${OPTIMIZATION_COUNT} unique catalogued optimizations`;
    }),
    matrixEntry('all', 'global', 'profiles-distinct', () => {
      assert.equal(desktopRuns.length, 3);
      assert.equal(mobileRuns.length, 3);
      for (const run of desktopRuns) {
        assert.equal(run.audit0.model.batchCap, 16);
        assert.equal(run.opts.prefillPaceChunks, 2);
      }
      for (const run of mobileRuns) {
        assert.equal(run.audit0.model.batchCap, 4);
        assert.equal(run.opts.prefillPaceChunks, 1);
      }
      return 'desktop cap 16 / pace 2, mobile cap 4 / pace 1';
    }),
    matrixEntry('all', 'global', 'reports-json-clean-deterministic', () => {
      for (const run of runs) {
        assert.deepEqual(JSON.parse(JSON.stringify(run.report0)), run.report0, run.cfg.label);
        assert.deepEqual(run.audit0, run.audit0b, `${run.cfg.label}/${run.profile.name}: audit deterministic`);
      }
      return `${runs.length} reports JSON-clean, ${runs.length} audits deterministic`;
    }),
  );

  const failures = matrix.filter((m) => !m.ok);
  assert.equal(matrix.length, 87, `certification matrix must have exactly 87 cells, got ${matrix.length}`);
  assert.deepEqual(
    failures.map((f) => `${f.model}/${f.profile}/${f.id}: ${f.detail}`),
    [],
    'every certification cell must pass',
  );
  assert.equal(new Set(matrix.map((m) => `${m.model}/${m.profile}/${m.id}`)).size, matrix.length, 'matrix ids unique');

  const perProfile = matrix.filter((m) => m.profile !== 'global');
  assert.equal(perProfile.length, 84);
  assert.equal(new Set(perProfile.map((m) => `${m.model}/${m.profile}`)).size, 6);
});

// ---------------------------------------------------------------------------
// Focused: device-lost recovery. A pending readback must reject (not hang) and
// the engine must fail closed on every subsequent call.
// ---------------------------------------------------------------------------
test('6630 device-lost recovery: in-flight readback rejects and engine fails closed', async () => {
  const cfg = tinySwallowCfg();
  const manifest = buildManifest(cfg);
  let lose;
  const lost = new Promise((resolve) => {
    lose = resolve;
  });
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice({ lost, hangMaps: true });
  const opts = gpuEngineOptions(false, manifest);
  const engine = await withMockGpu(device, () => createWebGpuEngine(wasm, manifest, undefined, opts));

  const pending = engine.generate({ ...GEN_BASE, promptIds: [3, 4, 5, 6], maxNew: 1 });
  // Let generate reach the readback mapAsync before the device is declared lost.
  await new Promise((r) => setTimeout(r, 5));
  lose({ message: 'gpu reset' });

  await assert.rejects(pending, /device lost/i, 'in-flight generate must reject on device loss');

  let failClosed = false;
  try {
    await engine.generate({ ...GEN_BASE, promptIds: [1], maxNew: 1 });
  } catch (err) {
    failClosed = /device lost/i.test(String((err && err.message) || err));
  }
  assert.equal(failClosed, true, 'post-loss generate must fail closed with device-lost');

  const audit = engine.getEngineAuditSummary({ lint: false });
  assert.equal(audit.ok, true, JSON.stringify(audit.checks.filter((c) => !c.ok)));

  engine.destroy();
  const cache = engine.getPipelineCacheStats();
  assert.equal(cache.liveModules, 0);
  assert.equal(cache.liveLayouts, 0);
  assert.equal(stats.buffers.every((b) => b.destroyed), true, 'device-lost destroy frees every buffer');
});

// ---------------------------------------------------------------------------
// Focused: memory pressure. The mobile cap must shrink VRAM vs desktop for the
// same topology, and destroy must free 100% of it.
// ---------------------------------------------------------------------------
test('6630 memory pressure: mobile cap shrinks VRAM and destroy frees 100%', async () => {
  for (const cfg of modelConfigs()) {
    const manifest = buildManifest(cfg);
    const desktop = await withMockGpu(makeMockDevice().device, () =>
      createWebGpuEngine(makeFakeWasm(), manifest, undefined, gpuEngineOptions(false, manifest)),
    );
    const mobile = await withMockGpu(makeMockDevice().device, () =>
      createWebGpuEngine(makeFakeWasm(), manifest, undefined, gpuEngineOptions(true, manifest)),
    );

    const dm = desktop.getMemorySummary();
    const mm = mobile.getMemorySummary();
    assert.equal(dm.batchCap, 16, `${cfg.label}: desktop cap`);
    assert.equal(mm.batchCap, 4, `${cfg.label}: mobile cap`);
    assert.ok(mm.totalBytes <= dm.totalBytes, `${cfg.label}: mobile total ${mm.totalBytes} <= desktop ${dm.totalBytes}`);
    assert.ok(mm.scratchBytes < dm.scratchBytes, `${cfg.label}: mobile scratch must be smaller`);
    for (const m of [dm, mm]) {
      assert.equal(
        m.totalBytes,
        m.weightBytes + m.kvStateBytes + m.scratchBytes + m.lazyBytes + m.uniformBytes + m.readbackBytes,
        `${cfg.label}: decomposition`,
      );
    }

    desktop.destroy();
    mobile.destroy();
    const dmDead = desktop.getMemorySummary();
    const mmDead = mobile.getMemorySummary();
    assert.equal(dmDead.totalBytes, 0, `${cfg.label}: desktop destroy frees all`);
    assert.equal(mmDead.totalBytes, 0, `${cfg.label}: mobile destroy frees all`);
  }
});
