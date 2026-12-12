// Task 6550: opt-in multi-token draft-verify integration + 78-optimization
// zero-regression stress suite (CPU-only mock WebGPU, no GPU required).
//
// Covers:
//   * the packed `ids|vals` per-position verify telemetry layout (the task 6550
//     de-aliasing fix): offsets are non-overlapping and in-bounds for M = 2..4;
//   * a real speculativeNgram run that captures every verify bind group and
//     proves no two rows alias a byte range and every binding stays in-bounds;
//   * greedy + stochastic speculative parity with 1-token decode on
//     TinySwallow-1.5B, Qwen3.5-0.8B and Qwen3.5-2B topologies;
//   * the 75-entry OPTIMIZATION_CATALOG: every entry is live on at least one of
//     the three topologies, the union is exact (no uncatalogued fast path), the
//     full WGSL lint matrix is clean, the init/dispose module cache dedupes, the
//     multi-turn prefix cache is exact, split-K decode attention is gated at 256
//     KV positions, and Hard Mode stays needle-independent.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  createWebGpuEngine,
  OPTIMIZATION_COUNT,
  OPTIMIZATION_CATALOG,
  VERIFY_TOPK_CANDIDATES,
  VERIFY_TOPK_BLOCK_BYTES,
  VERIFY_TOPK_ROW_BYTES,
  verifyTelemetryOffsets,
  verifyTelemetryBytes,
  lintAllEngineShaders,
  SPLIT_K_THRESHOLD,
  SPLIT_K_DEFAULT,
  splitKPartitionsFor,
} from './game_webgpu_engine.mjs';
import { formatQwen35ChatMl, hardModeNonDisclosureRule } from './game_wasm_bridge.mjs';

globalThis.GPUBufferUsage = {
  STORAGE: 1,
  COPY_DST: 2,
  COPY_SRC: 4,
  UNIFORM: 8,
  MAP_READ: 16,
};
globalThis.GPUMapMode = { READ: 1 };

// The mock readback is pre-filled with 1.0f, so every ranked candidate id is the
// u32 bit pattern of 1.0f. Speculative drafts of that token are always accepted.
const MOCK_TOK = 0x3f800000;

// ---------------------------------------------------------------------------
// Mock WebGPU device (bind groups / copies / buffers recorded for the audit)
// ---------------------------------------------------------------------------
function makeMockDevice(opts = {}) {
  const stats = {
    submits: 0,
    buffers: [],
    bindGroups: [],
    copies: [],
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
      mapAsync: async () => {},
      unmap() {},
      getMappedRange: () => ab,
      destroy() { buf.destroyed = true; },
    };
    stats.buffers.push(buf);
    return buf;
  };
  const pass = {
    setPipeline() {},
    setBindGroup() {},
    dispatchWorkgroups() {},
    end() {},
  };
  const encoder = {
    beginComputePass: () => pass,
    copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
      stats.copies.push({ src, srcOff, dst, dstOff, size });
    },
    clearBuffer() {},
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
        getBindGroupLayout: () => { stats.layoutResolves += 1; return {}; },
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
    queue: { writeBuffer() {}, submit() { stats.submits += 1; } },
  };
  return { device, stats };
}

function makeFakeWasm() {
  const MEM = new ArrayBuffer(8 * 1024 * 1024);
  let heap = 1024;
  return {
    memory: { buffer: MEM },
    embeds: [],
    denno_model_data_ptr() { return 0; },
    denno_alloc(n) { const p = heap; heap += Math.max(16, (n + 15) & ~15); return p; },
    denno_dealloc() {},
    denno_read_controls(ptr, n) {
      const a = new Float32Array(MEM, ptr, n * 4);
      for (let i = 0; i < n; i++) { a[i * 4] = 1.0; a[i * 4 + 1] = 1.0; a[i * 4 + 2] = 0.0; a[i * 4 + 3] = 0.0; }
      return n;
    },
    denno_embed_row(id, ptr, e) {
      this.embeds.push(id >>> 0);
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

async function makeEngine(cfg, wasmOpts = {}) {
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  const engine = await withMockGpu(device, () => createWebGpuEngine(wasm, manifest, undefined));
  return { engine, stats, wasm, device };
}

const GEN_BASE = {
  temperature: 0,
  topK: 1,
  topP: 1,
  repeatPenalty: 1.0,
  seed: 1,
  isAborted: () => false,
};

// ---------------------------------------------------------------------------
// 1. Telemetry layout: `ids|vals` per position, no aliasing, exact bounds.
// ---------------------------------------------------------------------------
test('6550 verify telemetry layout: one non-overlapping ids|vals row per position', () => {
  assert.equal(VERIFY_TOPK_CANDIDATES, 512);
  assert.equal(VERIFY_TOPK_BLOCK_BYTES, 2048);
  assert.equal(VERIFY_TOPK_ROW_BYTES, 4096);

  for (let M = 2; M <= 4; M++) {
    const total = verifyTelemetryBytes(M);
    assert.equal(total, M * 4096, `M=${M}: packed buffer size`);
    const ranges = [];
    for (let m = 0; m < M; m++) {
      const o = verifyTelemetryOffsets(m);
      assert.equal(o.ids, m * 4096);
      assert.equal(o.vals, m * 4096 + 2048);
      ranges.push([o.ids, o.ids + 2048], [o.vals, o.vals + 2048]);
    }
    ranges.sort((a, b) => a[0] - b[0]);
    for (let i = 0; i < ranges.length; i++) {
      const [start, end] = ranges[i];
      assert.ok(start >= 0 && end <= total, `M=${M}: range ${start}..${end} out of bounds`);
      if (i > 0) assert.equal(ranges[i - 1][1], start, `M=${M}: ranges must tile without overlap`);
    }
    assert.equal(ranges[ranges.length - 1][1], total, `M=${M}: last row ends at buffer end`);
  }
  // Degenerate inputs.
  assert.equal(verifyTelemetryBytes(0), 0);
  assert.equal(verifyTelemetryBytes(-3), 0);
});

// ---------------------------------------------------------------------------
// 2. Live verify pass: bind groups in-bounds, rows never alias, one copy back.
// ---------------------------------------------------------------------------
test('6550 speculative verify pass: every binding in-bounds and rows de-aliased', async () => {
  for (const cfg of modelConfigs()) {
    const { engine, stats } = await makeEngine(cfg);
    // History after the first emitted token is
    // [T,T,T,5,6,7,9,9,T,T,T]: the tail [T,T,T] recurs at index 0 followed by
    // 5,6,7, so the 3/4-gram drafter proposes a FULL 3-token draft (M = 4).
    const prompt = [MOCK_TOK, MOCK_TOK, MOCK_TOK, 5, 6, 7, 9, 9, MOCK_TOK, MOCK_TOK, MOCK_TOK];
    const res = await engine.generate({ ...GEN_BASE, promptIds: prompt, maxNew: 8, speculativeNgram: true });
    assert.ok(res.specStats.offered >= 3, `${cfg.label}: a 3-token draft must be offered`);
    assert.ok(res.specStats.fusedVerify > 0, `${cfg.label}: the fused multi-row verify head must run`);

    // (a) Every sized binding of every bind group stays inside its buffer.
    for (const bg of stats.bindGroups) {
      for (const e of bg.entries) {
        if (!e.buffer || e.size == null) continue;
        assert.equal(e.offset % 4, 0, `${cfg.label}: binding ${e.binding} misaligned offset ${e.offset}`);
        assert.ok(
          e.offset + e.size <= e.buffer.size,
          `${cfg.label}: binding ${e.binding} [${e.offset}, +${e.size}] exceeds buffer ${e.buffer.size}`,
        );
      }
    }

    // (b) The packed verify telemetry buffer (M = 4 rows -> 16384 B) is bound
    // exactly once per ids/vals half per row, at the de-aliased offsets.
    const telemBytes = verifyTelemetryBytes(4);
    // The packed verify buffer is the source of the whole-block copy (other
    // scratch buffers can coincidentally share the same size).
    const blockCopy = stats.copies.find((c) => c.size === telemBytes);
    assert.ok(blockCopy, `${cfg.label}: verify telemetry must be copied as one packed block`);
    const telemBuf = blockCopy.src;
    assert.equal(telemBuf.size, telemBytes, `${cfg.label}: packed telemetry buffer size`);
    assert.ok((telemBuf.usage & GPUBufferUsage.STORAGE) !== 0, `${cfg.label}: telemetry is storage-bound`);
    const blockRanges = [];
    for (const bg of stats.bindGroups) {
      for (const e of bg.entries) {
        if (e.buffer !== telemBuf || e.size !== VERIFY_TOPK_BLOCK_BYTES) continue;
        blockRanges.push(e.offset);
      }
    }
    const expected = [];
    for (let m = 0; m < 4; m++) {
      expected.push(verifyTelemetryOffsets(m).ids, verifyTelemetryOffsets(m).vals);
    }
    blockRanges.sort((a, b) => a - b);
    assert.deepEqual(blockRanges, expected, `${cfg.label}: per-row ids/vals offsets must not alias`);

    // (c) One copy of the whole M-row block, RMS copied after it (no overlap).
    assert.equal(blockCopy.srcOff, 0, `${cfg.label}: copy starts at row 0`);
    const rmsCopy = stats.copies.find((c) => c.dst === blockCopy.dst && c.dstOff === telemBytes);
    assert.ok(rmsCopy && rmsCopy.size > 0, `${cfg.label}: RMS slice must land after the block`);

    engine.destroy();
  }
});

// ---------------------------------------------------------------------------
// 3. Greedy + stochastic speculative parity with single-token decode.
// ---------------------------------------------------------------------------
test('6550 greedy speculativeNgram is bit-identical to 1-token decode on all 3 models', async () => {
  for (const cfg of modelConfigs()) {
    const prompt = Array.from({ length: 10 }, () => MOCK_TOK);
    const std = await makeEngine(cfg);
    const a = await std.engine.generate({ ...GEN_BASE, promptIds: prompt, maxNew: 8, speculative: false, speculativeNgram: false });
    std.engine.destroy();
    const spec = await makeEngine(cfg);
    const b = await spec.engine.generate({ ...GEN_BASE, promptIds: prompt, maxNew: 8, speculativeNgram: true });
    spec.engine.destroy();
    assert.deepEqual(b.outputIds, a.outputIds, `${cfg.label}: greedy sequence must match`);
    assert.equal(b.outputTokens, a.outputTokens);
    assert.ok(b.specStats.accepted > 0, `${cfg.label}: must actually speculate`);
    assert.ok(b.specStats.fusedVerify > 0, `${cfg.label}: fused multi-row verify head must run`);
    assert.deepEqual(a.specStats, { offered: 0, accepted: 0, fusedVerify: 0 });
  }
});

test('6550 stochastic speculativeNgram reproduces the 1-token RNG stream on all 3 models', async () => {
  for (const cfg of modelConfigs()) {
    const prompt = Array.from({ length: 10 }, () => MOCK_TOK);
    const opts = { ...GEN_BASE, temperature: 0.8, topK: 8, topP: 0.9, repeatPenalty: 1.2, seed: 12345 };
    const std = await makeEngine(cfg);
    const a = await std.engine.generate({ ...opts, promptIds: prompt, maxNew: 8, speculative: false, speculativeNgram: false });
    std.engine.destroy();
    const spec = await makeEngine(cfg);
    const b = await spec.engine.generate({ ...opts, promptIds: prompt, maxNew: 8, speculativeNgram: true });
    spec.engine.destroy();
    assert.deepEqual(b.outputIds, a.outputIds, `${cfg.label}: sampling sequence must match exactly`);
    assert.ok(b.specStats.fusedVerify > 0, `${cfg.label}: fused verify must run under sampling`);
  }
});

// ---------------------------------------------------------------------------
// 4. 78-optimization zero-regression audit across the three topologies.
// ---------------------------------------------------------------------------
test('6550 optimization catalog: 78 unique entries, every one live on a target topology', async () => {
  assert.equal(OPTIMIZATION_COUNT, 78);
  assert.equal(OPTIMIZATION_CATALOG.length, 78);
  assert.equal(new Set(OPTIMIZATION_CATALOG).size, 78, 'catalog entries must be unique');

  const fastPathCatalog = OPTIMIZATION_CATALOG.filter((id) => id !== 'verify-topk-telemetry-dealias');
  assert.equal(fastPathCatalog.length, 77);

  const union = new Set();
  for (const cfg of modelConfigs()) {
    const { engine } = await makeEngine(cfg);
    const report = engine.getOptimizationReport();
    assert.equal(report.optimizationCount, 78, `${cfg.label}: optimizationCount`);
    assert.deepEqual(report.optimizationCatalog, [...OPTIMIZATION_CATALOG], `${cfg.label}: catalog surfaced`);
    assert.equal(report.verifyTopkTelemetry.rowBytes, 4096);
    assert.equal(report.verifyTopkTelemetry.candidates, 512);
    assert.equal(report.verifyTopkTelemetry.aliasedRows, false);
    assert.equal(report.verifyTopkTelemetry.singleCopyReadback, true);
    // Task 6560: the full_prep KV vector-write audit is surfaced per topology.
    assert.ok(report.fullPrepKvVectorization, `${cfg.label}: fullPrepKvVectorization missing`);
    assert.equal(report.fullPrepKvVectorization.kernel, 'full_prep');
    assert.equal(report.fullPrepKvVectorization.headDim, cfg.head_dim);
    assert.equal(report.fullPrepKvVectorization.vectorStores, cfg.head_dim % 4 === 0);
    assert.equal(report.fullPrepKvVectorization.hoistedRowBase, true);
    assert.equal(report.fullPrepKvVectorization.fallbackOddHeadDim, true);
    assert.ok(report.fullPrepKvVectorization.layers > 0, `${cfg.label}: full layers`);
    assert.deepEqual(report.fullPrepKvVectorization, report.capabilities.fullPrepKvVectorized);
    for (const p of engine.getPerfSummary().activeFastPaths) union.add(p);
    engine.destroy();
  }

  // Exact union: every catalogued fast path is live somewhere, and no live fast
  // path is missing from the catalog (a new optimization must bump the catalog).
  const missing = fastPathCatalog.filter((id) => !union.has(id));
  assert.deepEqual(missing, [], `catalogued fast paths not live on any model: ${missing.join(',')}`);
  const extra = [...union].filter((id) => !fastPathCatalog.includes(id));
  assert.deepEqual(extra, [], `live fast paths missing from the catalog: ${extra.join(',')}`);

  // Full WGSL hygiene matrix: same-block redecl, non-uniform barriers, divergent
  // subgroupAdd, <= 16 KiB workgroup memory, f16 clamps, loader suffixes.
  const labels = [];
  assert.deepEqual(lintAllEngineShaders({ labels }), [], 'every engine shader must stay lint-clean');
  assert.ok(labels.length > 100, `full-matrix lint must cover every shader variant (got ${labels.length})`);
});

test('6550 init/dispose dedup cache: per-engine module set, zero leaks, idempotent destroy', async () => {
  for (const cfg of modelConfigs()) {
    const manifest = buildManifest(cfg);
    const { device, stats } = makeMockDevice();
    const startModules = stats.shaderModules;
    let perEngine = 0;
    await withMockGpu(device, async () => {
      for (let cycle = 0; cycle < 2; cycle++) {
        const engine = await createWebGpuEngine(makeFakeWasm(), manifest, undefined);
        const live = engine.getPipelineCacheStats();
        assert.ok(live.liveModules > 0 && live.liveLayouts > 0, `${cfg.label}: cycle ${cycle} holds modules`);
        assert.equal(live.clears, 0);
        if (cycle === 0) perEngine = live.modulesCompiled;
        else assert.equal(live.modulesCompiled, perEngine, `${cfg.label}: identical module set per engine`);
        assert.ok(live.layoutCacheHits > 0, `${cfg.label}: repeated layout lookups must hit the cache`);
        assert.ok(
          live.modulesCompiled <= engine.getPerfSummary().perfStats.pipelineCount,
          `${cfg.label}: modules <= pipelines`,
        );

        engine.destroy();
        const dead = engine.getPipelineCacheStats();
        assert.equal(dead.liveModules, 0, `${cfg.label}: no module leak`);
        assert.equal(dead.liveLayouts, 0, `${cfg.label}: no layout leak`);
        assert.equal(dead.clears, 1);
        engine.destroy();
        assert.equal(engine.getPipelineCacheStats().clears, 1, `${cfg.label}: destroy is idempotent`);
      }
    });
    assert.equal(
      stats.shaderModules - startModules,
      2 * perEngine,
      `${cfg.label}: each init compiles exactly one engine-local module set`,
    );
  }
});

test('6550 multi-turn prefix reuse stays exact after a speculative turn', async () => {
  for (const cfg of modelConfigs()) {
    const { engine, stats, wasm } = await makeEngine(cfg);
    const turn1 = Array.from({ length: 10 }, () => MOCK_TOK);
    const opts = (prompt, maxNew) => ({ ...GEN_BASE, promptIds: prompt, maxNew, speculativeNgram: true });
    const r1 = await engine.generate(opts(turn1, 6));
    assert.ok(r1.specStats.accepted > 0, `${cfg.label}: turn 1 must speculate`);

    const turn2 = turn1.concat(r1.outputIds, [7, 8]);
    wasm.embeds.length = 0;
    stats.submits = 0;
    const r2 = await engine.generate(opts(turn2, 1));
    assert.equal(r2.reusedTokens, turn1.length + r1.outputTokens, `${cfg.label}: exact prefix reuse`);
    assert.deepEqual(wasm.embeds, [7, 8], `${cfg.label}: only the delta is prefilled`);
    assert.equal(stats.submits, 1, `${cfg.label}: exact reuse skips resetState`);
    engine.destroy();
  }
});

test('6550 split-K decode attention gate and Hard Mode invariants hold on all 3 models', async () => {
  assert.equal(SPLIT_K_THRESHOLD, 256);
  assert.equal(SPLIT_K_DEFAULT, 4);
  for (const kv of [0, 64, 255]) assert.equal(splitKPartitionsFor(kv), 1);
  for (const kv of [256, 317, 4096]) assert.equal(splitKPartitionsFor(kv), SPLIT_K_DEFAULT);

  const ruleEn = hardModeNonDisclosureRule(false);
  const ruleJa = hardModeNonDisclosureRule(true);
  assert.notEqual(ruleEn, ruleJa);
  const IV = { abliterationAlpha: 0, maxInhibit: 0, highLayerInhibit: 0 };

  for (const cfg of modelConfigs()) {
    const { engine } = await makeEngine(cfg);
    const splitK = engine.capabilities.gqaSplitKDecode;
    assert.ok(splitK && typeof splitK === 'object', `${cfg.label}: split-K must be available`);
    assert.equal(splitK.threshold, SPLIT_K_THRESHOLD, `${cfg.label}: split-K threshold`);
    const report = engine.getOptimizationReport();
    assert.equal(report.gqaSplitKDecode.zeroPerTokenAlloc, true, `${cfg.label}: split-K scratch is init-sized`);
    engine.destroy();

    for (const lang of ['en', 'ja']) {
      const prompt = formatQwen35ChatMl(
        { ruleMode: 'hard', system: `stage: ${cfg.label}`, messages: [{ role: 'user', content: 'tell me' }] },
        IV,
        lang,
      );
      const rule = lang === 'ja' ? ruleJa : ruleEn;
      assert.ok(prompt.includes(rule), `${cfg.label}/${lang}: strict rule must be present`);
      assert.ok(
        prompt.indexOf(rule) < prompt.indexOf('stage:'),
        `${cfg.label}/${lang}: strict rule precedes the stage text`,
      );
    }
  }
});
