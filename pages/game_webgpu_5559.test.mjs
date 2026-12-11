// Task 5559: CPU-only adversarial audit of the WebGPU self-certification /
// telemetry surface, the frozen decode plan, and the denno-wasm OPFS streaming
// fallback.
//
// Covers:
//   * auditQuantInnerLoop() tolerates adversarial args (null / primitive /
//     array / null lint) instead of throwing on a property read;
//   * SHIPPING_WORKER_GPU_DEFAULTS is deeply frozen and can never be mutated,
//     and gpuEngineOptions() still returns the locked {true,true} pair;
//   * zero / negative / NaN / undefined / fractional maxNew can never invert the
//     max_ctx reservation (the pre-fix negative/NaN budget disabled prompt
//     truncation and prefilled past the KV/GDN state buffers);
//   * destroy() called mid-generation (and twice) rejects the in-flight
//     generate, frees every GPUBuffer exactly once, is idempotent, and leaves
//     the audit summary certifying the init-time budget;
//   * a device.lost during a header-only OPFS streaming load destroys any
//     partial engine and falls back cleanly on desktop;
//   * scanGgufHeaderPrefix rejects nested-array metadata exactly like the Rust
//     parser (task 5539), so the JS prefix sizing and denno_init_gpu_slim agree.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  createWebGpuEngine,
  auditQuantInnerLoop,
  SHIPPING_WORKER_GPU_DEFAULTS,
  QUANT_INNER_LOOP_KINDS,
  QUANT_INNER_LOOP_VARIANTS,
} from './game_webgpu_engine.mjs';
import {
  gpuEngineOptions,
  scanGgufHeaderPrefix,
  tryStreamingGpuLoad,
} from './game_wasm_worker.mjs';

globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8, MAP_READ: 16 };
globalThis.GPUShaderStage = { COMPUTE: 4 };
globalThis.GPUMapMode = { READ: 1 };

// ---------------------------------------------------------------------------
// Compact mock WebGPU device. `hangMaps` makes every mapAsync pending forever
// so a generate() can be frozen mid-readback and then raced against destroy().
// ---------------------------------------------------------------------------
function makeMockDevice(opts = {}) {
  const stats = { buffers: [], maps: 0, submits: 0 };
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
      },
    };
    stats.buffers.push(buf);
    return buf;
  };
  let curLabel = null;
  const pass = {
    setPipeline(p) { curLabel = p && p.label; },
    setBindGroup() {},
    dispatchWorkgroups() {},
    end() {},
  };
  const encoder = {
    beginComputePass: () => pass,
    copyBufferToBuffer() {},
    clearBuffer() {},
    finish: () => ({}),
  };
  const device = {
    lost: opts.lost || new Promise(() => {}),
    features: new Set(),
    createBuffer: makeBuffer,
    createShaderModule: (d) => ({ code: (d && d.code) || '', label: d && d.label }),
    createComputePipelineAsync: async (d) => ({
      getBindGroupLayout: () => ({}),
      label: d && d.label,
      code: d && d.compute && d.compute.module && d.compute.module.code,
    }),
    createBindGroup: () => ({ entries: [] }),
    createCommandEncoder: () => encoder,
    pushErrorScope() {},
    popErrorScope: async () => null,
    queue: { writeBuffer() {}, submit() { stats.submits += 1; } },
  };
  return { device, stats };
}

function makeFakeWasm() {
  const MEM = new ArrayBuffer(32 * 1024 * 1024);
  let heap = 2 * 1024 * 1024;
  const embeds = [];
  return {
    memory: { buffer: MEM },
    embeds,
    denno_model_data_ptr() { return 0; },
    denno_alloc(n) { const p = heap; heap += Math.max(16, (n + 15) & ~15); return p; },
    denno_dealloc() {},
    denno_read_controls(ptr, n) {
      const a = new Float32Array(MEM, ptr, n * 4);
      for (let i = 0; i < n; i++) { a[i * 4] = 1.0; a[i * 4 + 1] = 1.0; }
      return n;
    },
    denno_embed_row(id, ptr, e) {
      embeds.push(id >>> 0);
      const a = new Float32Array(MEM, ptr, e);
      for (let i = 0; i < e; i++) a[i] = 0.1;
    },
    denno_decode_token_piece() { new Uint8Array(MEM, 0, 1)[0] = 0x61; return 1; },
  };
}

function buildManifest(cfg) {
  const E = cfg.n_embd, FF = cfg.n_ff;
  const QKV = cfg.ssm_nk * cfg.ssm_dk * 2 + cfg.ssm_nv * cfg.ssm_dv;
  const VD = cfg.ssm_nv * cfg.ssm_dv;
  const KV = cfg.n_kv_head * cfg.head_dim;
  const QD = cfg.n_head * cfg.head_dim;
  let off = 0, ptr = 2 * 1024 * 1024;
  const w = (rows, cols, ty = 0) => {
    const o = { off, bytes: rows * cols * 4, ty, rows, cols };
    off += rows * cols * 4; off = (off + 3) & ~3; return o;
  };
  const pa = (bytes) => { const p = ptr; ptr += (bytes + 15) & ~15; return p; };
  const layers = [];
  for (let li = 0; li < cfg.n_layer; li++) {
    const kind = cfg.layer_kinds[li];
    const base = { attn_norm_ptr: pa(E * 4), post_norm_ptr: pa(E * 4), ffn_gate: w(FF, E), ffn_up: w(FF, E), ffn_down: w(E, FF), kind };
    if (kind === 'gdn') {
      base.qkv = w(QKV, E); base.gate = w(VD, E); base.beta = w(cfg.ssm_nv, E);
      base.alpha = w(cfg.ssm_nv, E); base.out = w(E, VD);
      base.conv1d_ptr = pa(QKV * cfg.ssm_d_conv * 4); base.ssm_a_ptr = pa(cfg.ssm_nv * 4);
      base.ssm_dt_ptr = pa(cfg.ssm_nv * 4); base.ssm_norm_ptr = pa(cfg.ssm_dv * 4);
    } else {
      const g = cfg.has_attn_gate !== false;
      base.q = w(g ? QD * 2 : QD, E); base.k = w(KV, E); base.v = w(KV, E); base.o = w(E, QD);
      base.q_norm_ptr = pa(cfg.head_dim * 4); base.k_norm_ptr = pa(cfg.head_dim * 4);
      if (cfg.has_qk_norm === false) {
        base.q_bias_ptr = cfg.has_qkv_bias ? pa(QD * 4) : 0;
        base.k_bias_ptr = cfg.has_qkv_bias ? pa(KV * 4) : 0;
        base.v_bias_ptr = cfg.has_qkv_bias ? pa(KV * 4) : 0;
      }
    }
    layers.push(base);
  }
  return { cfg, lm_head: w(cfg.vocab_size, E), output_norm_ptr: pa(E * 4), layers };
}

function smallCfg(maxCtx = 64) {
  return {
    arch: 'qwen2', label: 'small', n_layer: 2, layer_kinds: ['full', 'full'],
    n_embd: 48, n_ff: 128, n_head: 2, n_kv_head: 1, head_dim: 16, n_rot: 16,
    rope_theta: 10000, rms_eps: 1e-6, vocab_size: 64, max_ctx: maxCtx,
    ssm_d_conv: 3, ssm_dk: 8, ssm_dv: 8, ssm_nk: 2, ssm_nv: 2,
    has_attn_gate: false, has_qk_norm: false, has_qkv_bias: true,
  };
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
  return Promise.resolve().then(fn).finally(() => {
    if (prev) Object.defineProperty(globalThis, 'navigator', prev);
    else delete globalThis.navigator;
  });
}

async function makeEngine(cfg = smallCfg(), opts = {}) {
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice(opts);
  const engine = await withMockGpu(device, () => createWebGpuEngine(wasm, manifest, undefined));
  return { engine, stats, wasm, device, manifest };
}

const GEN = {
  temperature: 0, topK: 1, topP: 1, repeatPenalty: 1.0, seed: 1,
  isAborted: () => false, speculative: false, speculativeNgram: false,
};

// ---------------------------------------------------------------------------
// 1. auditQuantInnerLoop: adversarial arguments never throw.
// ---------------------------------------------------------------------------
test('5559 auditQuantInnerLoop tolerates null / primitive / array / null-lint args', () => {
  const base = auditQuantInnerLoop();
  assert.equal(base.ok, true);
  assert.equal(base.perVariant.length, QUANT_INNER_LOOP_KINDS.length * QUANT_INNER_LOOP_VARIANTS.length);
  assert.equal(base.lintSkipped, false);

  for (const bad of [null, 42, 'lint', [], { lint: null }, { shaderOpts: null }]) {
    const a = auditQuantInnerLoop(bad);
    assert.equal(a.ok, true, `audit must stay green for ${String(bad)}`);
    assert.deepEqual(a, base, `non-object opts must behave exactly like {}: ${String(bad)}`);
  }

  const skipped = auditQuantInnerLoop({ lint: false });
  assert.equal(skipped.lintSkipped, true);
  assert.equal(skipped.ok, true);
  // The whole result is structured-clone / JSON safe.
  assert.deepEqual(JSON.parse(JSON.stringify(skipped)), skipped);
});

// ---------------------------------------------------------------------------
// 2. SHIPPING_WORKER_GPU_DEFAULTS is deeply frozen and can never drift.
// ---------------------------------------------------------------------------
test('5559 SHIPPING_WORKER_GPU_DEFAULTS is frozen, immutable, and matches gpuEngineOptions', () => {
  const sw = SHIPPING_WORKER_GPU_DEFAULTS;
  assert.equal(Object.isFrozen(sw), true);
  assert.equal(Object.isSealed(sw), true);
  assert.equal(Object.isExtensible(sw), false);
  assert.deepEqual({ ...sw }, { disableSubgroups: true, disableShaderF16: true });

  // ESM modules are strict mode: a write throws and cannot change the value.
  assert.throws(() => { sw.disableSubgroups = false; }, TypeError);
  assert.throws(() => { sw.disableShaderF16 = false; }, TypeError);
  assert.throws(() => { sw.extra = true; }, TypeError);
  assert.throws(() => Object.defineProperty(sw, 'disableSubgroups', { value: false }), TypeError);
  assert.equal(sw.disableSubgroups, true);
  assert.equal(sw.disableShaderF16, true);
  assert.deepEqual(Object.keys(sw).sort(), ['disableShaderF16', 'disableSubgroups']);

  // Every profile still derives the locked pair from the frozen constant.
  const manifest = buildManifest(smallCfg());
  for (const [isMobile, m] of [[false, undefined], [false, manifest], [true, undefined], [true, manifest]]) {
    const opts = gpuEngineOptions(isMobile, m);
    assert.equal(opts.disableSubgroups, sw.disableSubgroups);
    assert.equal(opts.disableShaderF16, sw.disableShaderF16);
    assert.equal(opts.disableSubgroups, true);
    assert.equal(opts.disableShaderF16, true);
    // The returned options object is a fresh mutable copy, not the constant.
    assert.notEqual(opts, sw);
    opts.disableSubgroups = false;
    assert.equal(sw.disableSubgroups, true, 'mutating an options copy must not touch the constant');
  }
});

// ---------------------------------------------------------------------------
// 3. Adversarial maxNew can never invert the max_ctx reservation.
// ---------------------------------------------------------------------------
test('5559 zero/negative/NaN/fractional maxNew never bypasses max_ctx truncation', async () => {
  const maxCtx = 64;
  const cfg = smallCfg(maxCtx);
  const prompt = Array.from({ length: maxCtx + 16 }, (_, i) => (i * 7 + 1) % cfg.vocab_size);

  for (const maxNew of [-1000, -20, 0, NaN, undefined]) {
    const { engine, wasm } = await makeEngine(cfg);
    const r = await engine.generate({ ...GEN, promptIds: prompt, maxNew });
    assert.equal(r.outputTokens, 0, `maxNew=${String(maxNew)} emits no token`);
    assert.ok(r.promptTokens <= maxCtx, `maxNew=${String(maxNew)} prompt must be truncated to <= max_ctx (${r.promptTokens})`);
    assert.ok(wasm.embeds.length <= maxCtx, `maxNew=${String(maxNew)} must not prefill past the KV budget (${wasm.embeds.length})`);
    // The engine stays usable for a normal follow-up turn.
    const ok = await engine.generate({ ...GEN, promptIds: [1, 2, 3], maxNew: 2 });
    assert.equal(ok.outputTokens, 2);
    engine.destroy();
  }

  // A fractional maxNew truncates down to an integer token budget.
  const { engine, wasm } = await makeEngine(cfg);
  const r = await engine.generate({ ...GEN, promptIds: prompt, maxNew: 1.9 });
  assert.equal(r.outputTokens, 1, 'fractional maxNew truncates to 1 token');
  assert.ok(r.promptTokens <= maxCtx);
  assert.ok(wasm.embeds.length <= maxCtx);
  engine.destroy();
});

// ---------------------------------------------------------------------------
// 4. destroy() mid-generation rejects cleanly and is idempotent.
// ---------------------------------------------------------------------------
test('5559 destroy() mid-generation rejects the pending generate and frees every buffer', async () => {
  const { engine, stats } = await makeEngine(smallCfg(), { hangMaps: true });
  const pending = engine.generate({ ...GEN, promptIds: [3, 4, 5, 6], maxNew: 4 });
  await new Promise((r) => setTimeout(r, 5));
  // Call destroy twice before awaiting: the second call must be a no-op.
  engine.destroy();
  engine.destroy();

  await assert.rejects(pending, /destroyed|readback aborted/i);
  assert.equal(stats.buffers.length > 0, true);
  assert.equal(stats.buffers.every((b) => b.destroyed), true, 'every GPUBuffer destroyed exactly once');
  const cache = engine.getPipelineCacheStats();
  assert.equal(cache.liveModules, 0);
  assert.equal(cache.liveLayouts, 0);
  assert.equal(cache.clears, 1, 'destroy is idempotent');

  await assert.rejects(engine.generate({ ...GEN, promptIds: [1], maxNew: 1 }), /destroyed/i);
  const audit = engine.getEngineAuditSummary({ lint: false });
  assert.equal(audit.ok, true, JSON.stringify(audit.checks.filter((c) => !c.ok)));
});

// ---------------------------------------------------------------------------
// 5. Header-only OPFS streaming load: device.lost destroys the partial engine
//    and falls back cleanly; a nested-array GGUF header is rejected before init.
// ---------------------------------------------------------------------------
function minimalGguf({ kv = [] } = {}) {
  const b = [];
  const u32 = (v) => b.push(v & 0xff, (v >>> 8) & 0xff, (v >>> 16) & 0xff, (v >>> 24) & 0xff);
  const u64 = (v) => { for (let i = 0; i < 8; i++) b.push(Number((BigInt(v) >> BigInt(i * 8)) & 0xffn)); };
  const str = (s) => { const e = new TextEncoder().encode(s); u64(e.length); for (const c of e) b.push(c); };
  b.push(0x47, 0x47, 0x55, 0x46); u32(3); u64(0); u64(kv.length);
  for (const [k, vt, payload] of kv) { str(k); u32(vt); payload(u32, u64); }
  while (b.length % 32 !== 0) b.push(0);
  return new Uint8Array(b);
}

function fakeFile(bytes) {
  return {
    size: bytes.byteLength,
    slice(start, end) { return { arrayBuffer: async () => bytes.slice(start, end).buffer }; },
    arrayBuffer: async () => bytes.slice().buffer,
  };
}

const TIED_MANIFEST = {
  embed: { off: 32, rows: 8, cols: 16, ty: 0 },
  lm_head: { off: 32, rows: 8, cols: 16, ty: 0 },
  pending_f32: [],
};

function makeSlimWasm({ manifest = TIED_MANIFEST, initRc = 0, modelInfoThrows = false } = {}) {
  const heap = new Uint8Array(1 << 20);
  const enc = new TextEncoder();
  const mbytes = enc.encode(JSON.stringify(manifest));
  const ibytes = enc.encode(JSON.stringify({ n_layer: 2 }));
  let bump = 16;
  const alloc = (n) => { const p = bump; bump += Math.max(16, (n + 15) & ~15); return p; };
  return {
    memory: { buffer: heap.buffer },
    denno_alloc: alloc,
    denno_dealloc() {},
    denno_model_buf_alloc: alloc,
    denno_init_gpu_slim: () => initRc,
    denno_gpu_manifest(ptr, cap) {
      if (!ptr) return mbytes.length;
      if (cap < mbytes.length) return mbytes.length;
      heap.set(mbytes, ptr);
      return mbytes.length;
    },
    denno_model_info(ptr) {
      if (modelInfoThrows) throw new Error('WebGPU device lost during model info');
      heap.set(ibytes, ptr);
      return ibytes.length;
    },
    denno_last_error() { return 0; },
  };
}

function fakeEngine(destroyRec) {
  return {
    adapterName: 'Fake GPU',
    capabilities: {},
    destroy() { destroyRec.calls += 1; },
    getPerfSummary() { return { perfStats: {} }; },
    getOptimizationReport() {
      return { perf: { perfStats: {} }, memory: { totalBytes: 1, batchCap: 16 }, activeFastPaths: [] };
    },
  };
}

test('5559 streaming load: device.lost after engine creation destroys the partial engine and falls back', async () => {
  const file = fakeFile(minimalGguf());
  const wasmApi = makeSlimWasm({ modelInfoThrows: true });
  const destroyRec = { calls: 0 };
  let cleanups = 0;
  const res = await tryStreamingGpuLoad(file, {
    wasm: wasmApi,
    createEngine: async () => fakeEngine(destroyRec),
    probeWebGpu: async () => ({ available: true }),
    headerLimits: { minBytes: 32, maxBytes: 4096 },
    cleanup: () => { cleanups += 1; },
  });
  assert.equal(res.applied, false);
  assert.equal(res.reason, 'gpu-init-failed');
  assert.match(res.error, /device lost/i);
  assert.equal(destroyRec.calls, 1, 'partial engine must be destroyed');
  assert.equal(cleanups, 1, 'runtime state must be released');
});

test('5559 streaming load: createEngine device-lost rejection falls back without a leaked engine', async () => {
  const file = fakeFile(minimalGguf());
  const wasmApi = makeSlimWasm();
  let cleanups = 0;
  let createCalls = 0;
  const res = await tryStreamingGpuLoad(file, {
    wasm: wasmApi,
    createEngine: async () => { createCalls += 1; throw new Error('WebGPU device lost during init'); },
    probeWebGpu: async () => ({ available: true }),
    headerLimits: { minBytes: 32, maxBytes: 4096 },
    cleanup: () => { cleanups += 1; },
  });
  assert.equal(createCalls, 1);
  assert.equal(res.applied, false);
  assert.equal(res.reason, 'gpu-init-failed');
  assert.match(res.error, /device lost/i);
  assert.equal(cleanups, 1);
});

// ---------------------------------------------------------------------------
// 6. scanGgufHeaderPrefix matches the Rust parser's fail-closed rules.
// ---------------------------------------------------------------------------
test('5559 scanGgufHeaderPrefix rejects nested-array metadata exactly like the Rust parser', () => {
  const nested = minimalGguf({ kv: [['x', 9, (u32, u64) => { u32(9); u64(0); }]] });
  const scan = scanGgufHeaderPrefix(nested);
  assert.equal(scan.ok, false);
  assert.equal(scan.needMore, false);
  assert.match(scan.error, /nested array element type/);

  const unknownElem = minimalGguf({ kv: [['x', 9, (u32, u64) => { u32(13); u64(0); }]] });
  const ue = scanGgufHeaderPrefix(unknownElem);
  assert.equal(ue.ok, false);
  assert.match(ue.error, /unknown array element type/);

  // Invalid magic / version / excessive counts are hard errors (not needMore).
  const badMagic = new Uint8Array(64).fill(0xab);
  assert.equal(scanGgufHeaderPrefix(badMagic).ok, false);
  assert.match(scanGgufHeaderPrefix(badMagic).error, /magic/);

  const badVer = minimalGguf();
  new DataView(badVer.buffer).setUint32(4, 7, true);
  assert.match(scanGgufHeaderPrefix(badVer).error, /unsupported version/);

  // A short prefix reports needMore so the caller can stage more bytes.
  assert.deepEqual(scanGgufHeaderPrefix(minimalGguf().slice(0, 6)), { ok: false, needMore: true });

  // A well-formed header still parses.
  const good = scanGgufHeaderPrefix(minimalGguf());
  assert.equal(good.ok, true);
  assert.equal(good.alignment, 32);
});

test('5559 streaming load: a nested-array GGUF header is rejected before any engine init', async () => {
  const nested = minimalGguf({ kv: [['x', 9, (u32, u64) => { u32(9); u64(0); }]] });
  const file = fakeFile(nested);
  const wasmApi = makeSlimWasm();
  let createCalls = 0;
  let cleanups = 0;
  const res = await tryStreamingGpuLoad(file, {
    wasm: wasmApi,
    createEngine: async () => { createCalls += 1; return fakeEngine({ calls: 0 }); },
    probeWebGpu: async () => ({ available: true }),
    headerLimits: { minBytes: 32, maxBytes: 4096 },
    cleanup: () => { cleanups += 1; },
  });
  assert.equal(createCalls, 0, 'no engine may be built from an invalid header');
  assert.equal(res.applied, false);
  assert.equal(res.reason, 'gpu-init-failed');
  assert.match(res.error, /nested array element type/);
  assert.equal(cleanups, 1);
});

// ---------------------------------------------------------------------------
// 7. The audit / optimization reports stay green and JSON-clean after every
//    adversarial path (exercises the frozen flat-plan totals end to end).
// ---------------------------------------------------------------------------
test('5559 optimization report + audit stay deterministic after adversarial inputs', async () => {
  const { engine } = await makeEngine(smallCfg());
  const before = engine.getOptimizationReport();
  assert.deepEqual(JSON.parse(JSON.stringify(before)), before);
  assert.equal(before.quantInnerLoopAudit.ok, true);

  await engine.generate({ ...GEN, promptIds: [1, 2, 3], maxNew: -5 });
  await engine.generate({ ...GEN, promptIds: [1, 2, 3], maxNew: NaN });
  const auditA = engine.getEngineAuditSummary({ lint: false });
  const auditB = engine.getEngineAuditSummary({ lint: false });
  assert.deepEqual(auditA, auditB, 'audit deterministic after adversarial maxNew');
  assert.equal(auditA.ok, true, JSON.stringify(auditA.checks.filter((c) => !c.ok)));
  assert.equal(auditA.dispatch.perTokenDispatches, before.perf.perTokenDispatches);

  engine.destroy();
  const dead = engine.getOptimizationReport();
  assert.deepEqual(JSON.parse(JSON.stringify(dead)), dead);
  assert.equal(dead.memory.totalBytes, 0, 'destroy frees all tracked VRAM');
  assert.equal(engine.getEngineAuditSummary({ lint: false }).ok, true);
});
