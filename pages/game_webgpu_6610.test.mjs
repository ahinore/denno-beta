// Task 6610: CPU-only WebGPU certification matrix after tasks 6575-6605.
//
// One explicit 83-cell matrix: 3 shipping topologies (TinySwallow-1.5B all-Full,
// Qwen3.5-0.8B / Qwen3.5-2B hybrid) x 2 worker profiles (desktop maxBatchCap 16,
// mobile maxBatchCap 4) x 13 checks, plus 5 cross-profile checks. Each cell
// records {model, profile, id, ok, detail} so a regression names the exact
// topology/profile/check that drifted.
//
// The 13 per-profile checks cover:
//   * the frozen { disableSubgroups: true, disableShaderF16: true } shipping
//     defaults and that this engine instance honours them;
//   * 100% WGSL hygiene across every shipped shader source and the full
//     quant x subgroup x f16 x gate x packKv variant matrix;
//   * the deterministic getEngineAuditSummary() + getOptimizationReport()
//     telemetry contract (catalog count, active-path union, JSON shape);
//   * zero steady-state bind-group allocations across prefill + decode + a
//     multi-turn reuse turn;
//   * exact multi-turn prefix reuse: only the delta is prefilled, the reuse
//     telemetry matches, and the redundant prefix dispatches are not issued;
//   * Hard Mode needle steering fail-closes the prefix (full re-prefill) and
//     the engine still audits green / disposes cleanly.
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

// Full WGSL hygiene is topology-independent; build it once so the 6 matrix
// cells can assert the same 136-source / >100-variant evidence.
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
// One engine run captures every datum the 13 per-profile checks need.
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

  const prompt = Array.from({ length: 24 }, (_, i) => (i * 7 + 3) % cfg.vocab_size);
  const r1 = await engine.generate({ ...GEN_BASE, promptIds: prompt, maxNew: 5 });
  const d1 = stats.dispatches;
  const bg1 = stats.bindGroupCreates;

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
// The certification matrix.
// ---------------------------------------------------------------------------
test('6610 83-cell certification matrix: 3 topologies x 2 profiles + 5 global', async () => {
  assert.equal(OPTIMIZATION_COUNT, 78);
  assert.equal(OPTIMIZATION_CATALOG.length, 78);
  assert.equal(new Set(OPTIMIZATION_CATALOG).size, 78, 'catalog entries must be unique');

  const hygiene = buildHygieneEvidence();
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

      const tag = `${cfg.label}/${profile.name}`;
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
          assert.ok(run.audit0.checksTotal >= 12);
          assert.equal(run.audit0.model.batchCap, profile.isMobile ? 4 : 16);
          return `${run.audit0.checksPassed}/${run.audit0.checksTotal} checks, batchCap=${run.audit0.model.batchCap}`;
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
            'flatDecodeWalk',
            'gdnChunkGates',
            'lmHeadPackedReduce',
            'memory',
            'optimizationCatalog',
            'optimizationCount',
            'perf',
            'prebakedBindGroups',
            'prefillCausalKvSkip',
            'quantInnerLoopAudit',
          ]) {
            assert.ok(key in report, `report key ${key}`);
          }
          for (const key of ['prefixReuseHits', 'prefixTokensSkipped', 'historyBytesUploaded', 'bindGroupCreates']) {
            assert.ok(key in report.perf.perfStats, `perfStats key ${key}`);
          }
          // Task 6600 / 6605 telemetry surfaces the newest kernel-internal
          // fast paths without inventing new per-token catalog labels.
          assert.equal(report.lmHeadPackedReduce.packedVec4Reduction, true);
          assert.equal(report.lmHeadPackedReduce.reductionStages, 5);
          assert.equal(report.lmHeadPackedReduce.penMaskLoadsPerPass, 1);
          assert.equal(report.lmHeadPackedReduce.active, true);
          assert.equal(report.gdnChunkGates.chunkMaxTokens, 128);
          assert.equal(report.gdnChunkGates.workgroupBytes, 2568);
          assert.equal(report.gdnChunkGates.active, countKind(cfg, 'gdn') > 0);
          assert.deepEqual(JSON.parse(JSON.stringify(report)), report, 'report JSON-clean');
          return 'catalog + perf keys match';
        }),
        matrixEntry(cfg.label, profile.name, 'bindgroups-zero-steady-state', () => {
          assert.equal(run.bg1, run.bgInit, 'first prefill+decode turn allocates no bind groups');
          assert.equal(run.bg2, run.bg1, 'reuse prefill+decode turn allocates no bind groups');
          return `${run.bgInit} init-baked bind groups, 0 added`;
        }),
        matrixEntry(cfg.label, profile.name, 'prefix-reuse-exact', () => {
          assert.equal(run.r2.reusedTokens, run.turn2.length - run.delta2.length);
          assert.ok(run.r2.reusedTokens > 0);
          return `reused ${run.r2.reusedTokens}/${run.turn2.length}`;
        }),
        matrixEntry(cfg.label, profile.name, 'prefix-reuse-telemetry', () => {
          assert.equal(run.perf2.prefixReuseHits, 1);
          assert.equal(run.perf2.prefixTokensSkipped, run.r2.reusedTokens);
          return `hits=${run.perf2.prefixReuseHits} skipped=${run.perf2.prefixTokensSkipped}`;
        }),
        matrixEntry(cfg.label, profile.name, 'prefix-delta-only-prefill', () => {
          assert.deepEqual(run.embeds2.slice(0, run.delta2.length), run.delta2);
          assert.equal(run.submits2, 2, 'one delta prefill submit + one decode submit');
          return `delta ${run.delta2.length} tokens, 2 submits`;
        }),
        matrixEntry(cfg.label, profile.name, 'prefix-skips-redundant-dispatches', () => {
          const reuseTurn = run.d2 - run.d1;
          const fullTurn = run.d3 - run.d2;
          assert.ok(reuseTurn > 0, 'reuse turn still dispatches the delta + decode');
          assert.ok(fullTurn > 0, 'steered turn dispatches a full re-prefill + decode');
          assert.ok(
            reuseTurn < fullTurn,
            `reuse turn ${reuseTurn} dispatches must be below full re-prefill ${fullTurn}`,
          );
          return `reuse=${reuseTurn} full=${fullTurn}`;
        }),
        matrixEntry(cfg.label, profile.name, 'hard-mode-invalidates-prefix', () => {
          assert.equal(run.r3.reusedTokens, 0);
          assert.deepEqual(run.embeds3.slice(0, run.turn3.length), run.turn3);
          assert.ok(run.submits3 >= 2, 'reset + full re-prefill + decode');
          assert.equal(run.auditSteer.ok, true, JSON.stringify(run.auditSteer.checks.filter((c) => !c.ok)));
          return `re-prefilled ${run.turn3.length} tokens, submits=${run.submits3}`;
        }),
        matrixEntry(cfg.label, profile.name, 'destroy-clean', () => {
          assert.equal(run.deadCache.liveModules, 0);
          assert.equal(run.deadCache.liveLayouts, 0);
          assert.equal(run.allBuffersDestroyed, true);
          assert.equal(run.auditDead.ok, true, JSON.stringify(run.auditDead.checks.filter((c) => !c.ok)));
          assert.equal(run.auditDead.wgsl.skipped, true);
          assert.equal(run.destroyedRejects, true);
          return '0 live modules/layouts, audit green after dispose';
        }),
      );
    }
  }

  // ---- 5 cross-profile checks --------------------------------------------
  const desktopRuns = runs.filter((r) => !r.profile.isMobile);
  const mobileRuns = runs.filter((r) => r.profile.isMobile);

  matrix.push(
    matrixEntry('all', 'global', 'catalog-derived-unique', () => {
      assert.equal(OPTIMIZATION_COUNT, OPTIMIZATION_CATALOG.length);
      assert.equal(OPTIMIZATION_COUNT, 78);
      assert.equal(new Set(OPTIMIZATION_CATALOG).size, OPTIMIZATION_CATALOG.length);
      return `${OPTIMIZATION_COUNT} unique catalogued optimizations`;
    }),
    matrixEntry('all', 'global', 'catalog-union-live', () => {
      const union = new Set();
      for (const set of desktopActive.values()) for (const p of set) union.add(p);
      const expected = OPTIMIZATION_CATALOG.filter((id) => id !== 'verify-topk-telemetry-dealias');
      assert.deepEqual(expected.filter((id) => !union.has(id)), [], 'catalogued fast paths not live on any model');
      assert.deepEqual([...union].filter((id) => !OPTIMIZATION_CATALOG.includes(id)), [], 'live fast path missing from catalog');
      return `${union.size} live paths cover the catalog`;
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
    matrixEntry('all', 'global', 'report-json-clean', () => {
      for (const run of runs) {
        assert.deepEqual(JSON.parse(JSON.stringify(run.report0)), run.report0, run.cfg.label);
      }
      return `${runs.length} reports JSON-clean`;
    }),
    matrixEntry('all', 'global', 'audit-deterministic', () => {
      for (const run of runs) {
        assert.deepEqual(run.audit0, run.audit0b, run.cfg.label);
      }
      return `${runs.length} audit summaries deterministic`;
    }),
  );

  const failures = matrix.filter((m) => !m.ok);
  assert.equal(matrix.length, 83, `certification matrix must have exactly 83 cells, got ${matrix.length}`);
  assert.deepEqual(
    failures.map((f) => `${f.model}/${f.profile}/${f.id}: ${f.detail}`),
    [],
    'every certification cell must pass',
  );
  assert.equal(new Set(matrix.map((m) => `${m.model}/${m.profile}/${m.id}`)).size, matrix.length, 'matrix ids unique');

  // Every per-profile cell must be present exactly once per model/profile.
  const perProfile = matrix.filter((m) => m.profile !== 'global');
  assert.equal(perProfile.length, 78);
  assert.equal(new Set(perProfile.map((m) => `${m.model}/${m.profile}`)).size, 6);
});
