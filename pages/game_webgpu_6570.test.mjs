// Task 6570: multi-model real-config telemetry + 77-item certification audit.
//
// Covers:
//   * getEngineAuditSummary() is deterministic and green on all three shipping
//     topologies (TinySwallow-1.5B all-Full, Qwen3.5-0.8B and Qwen3.5-2B hybrid):
//     shipping worker defaults locked, every active fast path catalogued and
//     matching its dispatch/readback budget, full WGSL variant x flag matrix
//     lint-clean, JSON-serializable, safe before generate() and after destroy();
//   * the canonical SHIPPING_WORKER_GPU_DEFAULTS pair still matches
//     gpuEngineOptions() on desktop and mobile (defaults must never drift);
//   * multi-turn decode whose kv_len crosses SPLIT_K_THRESHOLD (256) on every
//     model: the split-K pair dispatches once per full-attention layer per long
//     decode step, allocates zero GPUBuffers, and the next turn reuses the
//     prefix exactly;
//   * Hard Mode needle steering invalidates the prefix cache (full reset) and a
//     clean destroy()/dispose() leaves zero live modules / layouts and an audit
//     summary that still certifies the init-time budget;
//   * estimateModelVramBytes() still tracks engine.getMemorySummary() across all
//     three models (pre-flight VRAM audit).
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  createWebGpuEngine,
  estimateModelVramBytes,
  SHIPPING_WORKER_GPU_DEFAULTS,
  OPTIMIZATION_CATALOG,
  OPTIMIZATION_COUNT,
  SPLIT_K_THRESHOLD,
  SPLIT_K_DEFAULT,
} from './game_webgpu_engine.mjs';

globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8, MAP_READ: 16 };
globalThis.GPUMapMode = { READ: 1 };

// ---------------------------------------------------------------------------
// Mock WebGPU device (records buffers / bind groups / copies / dispatch trace)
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

// ---------------------------------------------------------------------------
// The three shipping topologies (real layer counts / hybrid ratios, scaled
// widths so the mock device never allocates production-sized buffers). max_ctx
// is large enough for a kv_len that crosses the 256-position split-K gate.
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

async function makeEngine(cfg, wasmOpts = {}) {
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm(wasmOpts);
  const { device, stats } = makeMockDevice();
  const engine = await withMockGpu(device, () => createWebGpuEngine(wasm, manifest, undefined));
  return { engine, stats, wasm, device, manifest };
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

// ---------------------------------------------------------------------------
// 1. Audit summary: deterministic, green, JSON-serializable on all 3 models.
// ---------------------------------------------------------------------------
test('6570 audit summary is deterministic and green on all 3 shipping models', async () => {
  assert.equal(OPTIMIZATION_COUNT, 75);
  assert.equal(new Set(OPTIMIZATION_CATALOG).size, 75);

  for (const cfg of modelConfigs()) {
    const { engine } = await makeEngine(cfg);
    const a = engine.getEngineAuditSummary();
    const b = engine.getEngineAuditSummary();

    assert.deepEqual(a, b, `${cfg.label}: audit summary must be deterministic`);
    assert.equal(a.ok, true, `${cfg.label}: audit must be green: ${JSON.stringify(a.checks.filter((c) => !c.ok))}`);
    assert.equal(a.checksPassed, a.checksTotal, `${cfg.label}: every check must pass`);
    assert.ok(a.checksTotal >= 12, `${cfg.label}: expected >= 12 checks, got ${a.checksTotal}`);

    // (a) shipping worker defaults locked.
    assert.deepEqual(a.shippingWorkerDefaults, { ...SHIPPING_WORKER_GPU_DEFAULTS });
    assert.equal(a.shippingWorkerDefaults.disableSubgroups, true);
    assert.equal(a.shippingWorkerDefaults.disableShaderF16, true);
    const declared = a.checks.find((c) => c.id === 'shipping-defaults-declared');
    const respected = a.checks.find((c) => c.id === 'shipping-defaults-respected');
    assert.ok(declared && declared.ok, `${cfg.label}: shipping defaults declared`);
    assert.ok(respected && respected.ok, `${cfg.label}: shipping defaults respected`);

    // (b) catalog + dispatch/readback budgets.
    assert.equal(a.optimizationCount, 75);
    assert.deepEqual(
      a.activeFastPaths.filter((p) => !OPTIMIZATION_CATALOG.includes(p)),
      [],
      `${cfg.label}: no uncatalogued fast path`,
    );
    assert.equal(a.dispatch.matches, true, `${cfg.label}: dispatch budget must match`);
    assert.equal(a.dispatch.perTokenDispatches, a.dispatch.expectedPerTokenDispatches);
    assert.equal(a.dispatch.perTokenDispatches, engine.getPerfSummary().perTokenDispatches);
    assert.ok(a.dispatch.perTokenDispatches > 0);
    assert.equal(a.readback.verifyTelemetryRowBytes, 4096);
    assert.equal(a.readback.verifyTelemetryCandidates, 512);
    assert.equal(a.readback.greedyFinalBytes, 4);
    const budgets = a.checks.find((c) => c.id === 'fastpath-budgets');
    assert.ok(budgets && budgets.ok, `${cfg.label}: fast-path budgets`);
    const mem = a.checks.find((c) => c.id === 'readback-memory-decomposition');
    assert.ok(mem && mem.ok, `${cfg.label}: memory decomposition`);

    // (c) full WGSL variant x flag matrix.
    const lint = a.checks.find((c) => c.id === 'wgsl-lint');
    assert.ok(lint && lint.ok, `${cfg.label}: wgsl lint must be clean`);
    assert.equal(a.wgsl.skipped, false);
    assert.ok(a.wgsl.variants > 100, `${cfg.label}: full-matrix lint coverage (${a.wgsl.variants})`);
    assert.deepEqual(a.wgsl.violations, []);

    // Model geometry mirrors the manifest.
    assert.equal(a.model.arch, cfg.arch);
    assert.equal(a.model.layers, cfg.n_layer);
    assert.equal(a.model.fullLayers, countKind(cfg, 'full'));
    assert.equal(a.model.gdnLayers, countKind(cfg, 'gdn'));
    assert.equal(a.model.batchCap, 16);
    assert.ok(a.model.headChunkCount >= 1);

    // JSON-serializable round trip.
    assert.deepEqual(JSON.parse(JSON.stringify(a)), a, `${cfg.label}: audit must be JSON-clean`);

    // Safe (and still green) after destroy(); the lighter lint:false path.
    engine.destroy();
    const dead = engine.getEngineAuditSummary({ lint: false });
    assert.equal(dead.ok, true, `${cfg.label}: audit after destroy: ${JSON.stringify(dead.checks.filter((c) => !c.ok))}`);
    assert.equal(dead.wgsl.skipped, true);
    assert.equal(dead.dispatch.perTokenDispatches, a.dispatch.perTokenDispatches, `${cfg.label}: init budget survives destroy`);
  }
});

// ---------------------------------------------------------------------------
// 2. Shipping worker defaults must stay locked on desktop and mobile.
// ---------------------------------------------------------------------------
test('6570 shipping worker defaults match the engine constant on desktop and mobile', async () => {
  const { gpuEngineOptions } = await import('./game_wasm_worker.mjs');
  const cfg = qwen35Cfg(32, 96, 'Qwen3.5-0.8B');
  const manifest = buildManifest(cfg);
  for (const [isMobile, m] of [
    [false, undefined],
    [false, manifest],
    [true, undefined],
    [true, manifest],
  ]) {
    const opts = gpuEngineOptions(isMobile, m);
    assert.equal(opts.disableSubgroups, SHIPPING_WORKER_GPU_DEFAULTS.disableSubgroups);
    assert.equal(opts.disableShaderF16, SHIPPING_WORKER_GPU_DEFAULTS.disableShaderF16);
    assert.equal(opts.disableSubgroups, true);
    assert.equal(opts.disableShaderF16, true);
  }
});

// ---------------------------------------------------------------------------
// 3. Multi-turn decode whose kv_len crosses the split-K threshold on all models.
// ---------------------------------------------------------------------------
test('6570 multi-turn decode crosses the split-K gate on all 3 models', async () => {
  assert.equal(SPLIT_K_THRESHOLD, 256);
  assert.equal(SPLIT_K_DEFAULT, 4);
  for (const cfg of modelConfigs()) {
    const { engine, stats } = await makeEngine(cfg);
    const nFull = countKind(cfg, 'full');
    const prompt = Array.from({ length: 256 }, (_, i) => (i * 7 + 1) % cfg.vocab_size);
    const turn1 = await engine.generate({ ...GEN_BASE, promptIds: prompt, maxNew: 6 });
    assert.equal(turn1.promptTokens, prompt.length, `${cfg.label}: full prefill`);

    // A greedy decode of N tokens issues N - 1 decode encodes (the last emitted
    // token needs no forward pass). Every one of them sits at kv_len >= 256, so
    // each runs the split-K partial pass + merge once per full-attention layer.
    const split = stats.pipeDispatches.full_attn_gqa_splitk || 0;
    const combine = stats.pipeDispatches.full_attn_gqa_splitk_combine || 0;
    assert.equal(
      split,
      nFull * (turn1.outputTokens - 1),
      `${cfg.label}: split-K pass per full layer per decode step`,
    );
    assert.equal(combine, split, `${cfg.label}: one merge per split pass`);
    assert.equal(stats.pipeDispatches.full_attn_gqa, undefined, `${cfg.label}: no 1-pass GQA kernel at long kv_len`);
    for (const d of stats.dispatchTrace.filter((t) => t.label === 'full_attn_gqa_splitk')) {
      assert.equal(d.x % SPLIT_K_DEFAULT, 0, `${cfg.label}: split grid includes the split axis`);
    }

    // Zero per-token buffer allocation: init is the only allocation point.
    const buffersAfterGen = stats.buffers.length;
    const turn2Prompt = prompt.concat(turn1.outputIds, [3, 4]);
    const turn2 = await engine.generate({ ...GEN_BASE, promptIds: turn2Prompt, maxNew: 2 });
    assert.equal(
      turn2.reusedTokens,
      turn2Prompt.length - 3,
      `${cfg.label}: turn 2 must reuse the long prefix exactly`,
    );
    assert.equal(stats.buffers.length, buffersAfterGen, `${cfg.label}: multi-turn long decode allocates no buffers`);
    assert.ok((stats.pipeDispatches.full_attn_gqa_splitk || 0) > split, `${cfg.label}: turn 2 still uses split-K`);
    engine.destroy();
  }
});

// ---------------------------------------------------------------------------
// 4. Prefix reuse, Hard Mode needle steering, and clean destroy/dispose.
// ---------------------------------------------------------------------------
test('6570 prefix reuse + Hard Mode steering + destroy on all 3 models', async () => {
  for (const cfg of modelConfigs()) {
    const controls = new Float32Array(cfg.n_layer * 4);
    for (let i = 0; i < cfg.n_layer; i++) {
      controls[i * 4] = 1.0; // attn needle scale
      controls[i * 4 + 1] = 1.0; // ffn needle scale
    }
    const { engine, stats, wasm } = await makeEngine(cfg, { controls });

    const prompt = Array.from({ length: 12 }, (_, i) => (i * 3 + 1) % cfg.vocab_size);
    const r1 = await engine.generate({ ...GEN_BASE, promptIds: prompt, maxNew: 6 });
    assert.equal(r1.promptTokens, prompt.length);

    // The last emitted token of turn 1 was never encoded (it came from the
    // previous step's logits), so it is part of turn 2's delta alongside [5,6].
    const delta2 = [r1.outputIds[r1.outputIds.length - 1], 5, 6];
    const turn2 = prompt.concat(r1.outputIds, [5, 6]);
    wasm.embeds.length = 0;
    stats.submits = 0;
    const r2 = await engine.generate({ ...GEN_BASE, promptIds: turn2, maxNew: 2 });
    assert.equal(r2.reusedTokens, turn2.length - delta2.length, `${cfg.label}: exact prefix reuse`);
    // The delta is prefilled first; any trailing embeds are the decode tokens the
    // turn itself emitted (untied embeddings embed every token on the CPU).
    assert.deepEqual(wasm.embeds.slice(0, delta2.length), delta2, `${cfg.label}: only the delta is prefilled`);
    // Exact reuse skips resetState: one prefill submit for the delta + one decode
    // submit for the (maxNew - 1) encoded tokens.
    assert.equal(stats.submits, 2, `${cfg.label}: exact reuse skips resetState`);

    // Hard Mode steering: move a needle -> the prefix must fail-close to a full
    // reset and re-prefill the whole prompt.
    controls[0] = 1.5;
    engine.syncControlsFromWasm();
    const turn3 = turn2.concat(r2.outputIds, [7]);
    wasm.embeds.length = 0;
    stats.submits = 0;
    const r3 = await engine.generate({ ...GEN_BASE, promptIds: turn3, maxNew: 2 });
    assert.equal(r3.reusedTokens, 0, `${cfg.label}: needle steering must invalidate the prefix`);
    assert.deepEqual(wasm.embeds.slice(0, turn3.length), turn3, `${cfg.label}: full re-prefill after steering`);
    assert.ok(stats.submits >= 2, `${cfg.label}: steering does resetState + full prefill`);

    // Clean dispose: zero live modules / layouts, idempotent destroy, and the
    // audit summary still certifies the init-time dispatch budget.
    engine.destroy();
    const dead = engine.getPipelineCacheStats();
    assert.equal(dead.liveModules, 0, `${cfg.label}: no module leak`);
    assert.equal(dead.liveLayouts, 0, `${cfg.label}: no layout leak`);
    assert.equal(dead.clears, 1);
    engine.destroy();
    assert.equal(engine.getPipelineCacheStats().clears, 1, `${cfg.label}: destroy is idempotent`);
    assert.equal(stats.buffers.every((b) => b.destroyed), true, `${cfg.label}: every GPUBuffer destroyed`);
    assert.equal(engine.getEngineAuditSummary({ lint: false }).ok, true, `${cfg.label}: audit after dispose`);
    await assert.rejects(engine.generate({ ...GEN_BASE, promptIds: [1], maxNew: 1 }), /destroyed/i);
  }
});

// ---------------------------------------------------------------------------
// 5. Pre-flight VRAM estimator tracks the live engine on all 3 models.
// ---------------------------------------------------------------------------
test('6570 estimateModelVramBytes tracks getMemorySummary on all 3 models', async () => {
  for (const cfg of modelConfigs()) {
    const manifest = buildManifest(cfg);
    const { engine } = await makeEngine(cfg);
    const actual = engine.getMemorySummary();
    const est = estimateModelVramBytes(manifest, { maxBatchCap: 16 });
    const margin = Math.max(1024, Math.floor(est.totalBytes * 0.01));
    assert.equal(actual.batchCap, 16, `${cfg.label}: batch cap`);
    for (const key of ['totalBytes', 'weightBytes', 'kvStateBytes', 'scratchBytes']) {
      assert.ok(
        Math.abs(est[key] - actual[key]) <= margin,
        `${cfg.label}: ${key} estimate ${est[key]} vs actual ${actual[key]}`,
      );
    }
    assert.ok(Number.isFinite(est.totalBytes) && est.totalBytes > 0);
    assert.equal(est.recommendedMobileBatchCap, 4, `${cfg.label}: small mock model -> mobile cap 4`);
    engine.destroy();
  }
});
