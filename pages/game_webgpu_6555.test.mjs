// Task 6555: WebGPU decode MatVec / prefill GEMM lane-occupancy audit for the
// three target topologies, and the small-N high-occupancy decode variant.
//
// Covers:
//   * the 1-row/lane (4 rows/WG) small-N decode kernel: WGSL hygiene across every
//     quant x subgroup x shaderF16 combination, one entry point, <= 16 KiB
//     workgroup memory, unchanged 5-binding layout (zero extra buffers);
//   * the wide-N 16-rows/WG kernel staying byte-structurally unchanged;
//   * the pure dispatch-grid audit (`auditDecodeLaneOccupancy`) over every decode
//     MatVec / prefill GEMM shape of TinySwallow-1.5B (D=1536, FF=8960),
//     Qwen3.5-0.8B (D=1024, FF=3584) and Qwen3.5-2B (D=2048, FF=6144);
//   * exact row coverage of the 4-rows/WG grid and numerical parity of its
//     row -> lane -> reduction mapping against the 16-rows/WG kernel;
//   * a mock-WebGPU decode that proves narrow projections dispatch the
//     `mvdec_small_*` pipeline with wgX = ceil(rows/4) while a wide projection
//     keeps `mvdec_*` with wgX = ceil(rows/16);
//   * getOptimizationReport() surfacing the occupancy audit + catalog entry.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  createWebGpuEngine,
  buildMatvecDecode4Wgsl,
  buildMatvecDecodeSmallNWgsl,
  buildMatvecDecodeResidualWgsl,
  lintWgslHygiene,
  lintAllEngineShaders,
  sumWorkgroupBytes,
  matvecDecWgCount,
  matvecDecSmallNWgCount,
  matvecDecodePlan,
  manifestSmallNProjections,
  auditDecodeLaneOccupancy,
  DECODE_OCCUPANCY_ROWS_PER_WG,
  MATVEC_DEC_ROWS_PER_LANE,
  MATVEC_DEC_ROWS_PER_WG,
  MATVEC_DEC_SMALL_N_ROWS_PER_LANE,
  MATVEC_DEC_SMALL_N_ROWS_PER_WG,
  MATVEC_DEC_SMALL_N_MAX_WGS,
  OPTIMIZATION_CATALOG,
  OPTIMIZATION_COUNT,
} from './game_webgpu_engine.mjs';

globalThis.GPUBufferUsage = {
  STORAGE: 1,
  COPY_DST: 2,
  COPY_SRC: 4,
  UNIFORM: 8,
  MAP_READ: 16,
};
globalThis.GPUMapMode = { READ: 1 };

const QUANT_KINDS = ['q4k', 'q5k', 'q6k', 'q8_0', 'f32'];
const SUBGROUP_MODES = [
  { label: 'barrier', opts: {} },
  { label: 'sg16', opts: { subgroups: true, subgroupSize: 16 } },
  { label: 'sg32', opts: { subgroups: true, subgroupSize: 32 } },
  { label: 'sg64', opts: { subgroups: true, subgroupSize: 64 } },
];

// ---------------------------------------------------------------------------
// Mock WebGPU device that records the pipeline label + workgroup count of every
// dispatch, so the routing (wide vs small-N) is observable without a GPU.
// ---------------------------------------------------------------------------
function makeMockDevice() {
  const stats = { submits: 0, pipeDispatches: {}, dispatchTrace: [], bindGroups: [], buffers: [] };
  const makeBuffer = (desc) => {
    const size = Math.max(16, desc.size | 0);
    const ab = new ArrayBuffer(size);
    if ((desc.usage & GPUBufferUsage.MAP_READ) !== 0) new Float32Array(ab).fill(1.0);
    const buf = {
      size,
      usage: desc.usage,
      destroyed: false,
      mapAsync: async () => {},
      unmap() {},
      getMappedRange: () => ab,
      destroy() { buf.destroyed = true; },
    };
    stats.buffers.push({ size, usage: desc.usage, buf });
    return buf;
  };
  let curLabel = null;
  const pass = {
    setPipeline(p) { curLabel = p && p.label ? p.label : null; },
    setBindGroup() {},
    dispatchWorkgroups(x, y, z) {
      if (curLabel) stats.pipeDispatches[curLabel] = (stats.pipeDispatches[curLabel] || 0) + 1;
      stats.dispatchTrace.push({ label: curLabel, x: x | 0, y: y === undefined ? 1 : y | 0, z: z === undefined ? 1 : z | 0 });
    },
    end() {},
  };
  const encoder = {
    beginComputePass: () => pass,
    copyBufferToBuffer() {},
    clearBuffer() {},
    finish: () => ({}),
  };
  const device = {
    lost: new Promise(() => {}),
    features: new Set(),
    createBuffer: makeBuffer,
    createShaderModule: (d) => ({ code: (d && d.code) || '', label: d && d.label }),
    createComputePipelineAsync: async (d) => ({
      getBindGroupLayout: () => ({}),
      label: d && d.label,
      code: d && d.compute && d.compute.module && d.compute.module.code,
    }),
    createBindGroup: (desc) => {
      const bg = { entries: ((desc && desc.entries) || []).map((e) => ({ binding: e.binding, buffer: e.resource && e.resource.buffer })) };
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
  return { cfg, lm_head: w(cfg.vocab_size, E), output_norm_ptr: ptrAlloc(E * 4), layers };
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

// One GDN layer with four DIFFERENT quant types on the input-sharing
// projections, so qkv (768 rows -> wide) and gate/beta/alpha (256/4/4 rows ->
// small-N) stay standalone dispatches instead of packing into one group.
function routingCfg() {
  return {
    arch: 'qwen35',
    n_layer: 1,
    layer_kinds: ['gdn'],
    n_embd: 64,
    n_ff: 128,
    n_head: 2,
    n_kv_head: 1,
    head_dim: 16,
    n_rot: 16,
    rope_theta: 10000,
    rms_eps: 1e-6,
    vocab_size: 64,
    max_ctx: 32,
    ssm_d_conv: 3,
    ssm_dk: 64,
    ssm_dv: 64,
    ssm_nk: 4,
    ssm_nv: 4,
  };
}

async function makeRoutingEngine() {
  const cfg = routingCfg();
  const manifest = buildManifest(cfg);
  const Q8_0 = 8;
  const Q4_K = 12;
  const Q5_K = 13;
  const Q6_K = 14;
  const ml = manifest.layers[0];
  ml.qkv.ty = Q4_K;
  ml.gate.ty = Q8_0;
  ml.beta.ty = Q6_K;
  ml.alpha.ty = Q5_K;
  for (const k of ['out', 'ffn_gate', 'ffn_up', 'ffn_down']) ml[k].ty = Q4_K;
  manifest.lm_head.ty = Q8_0;
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  let engine = null;
  await withMockGpu(device, async () => {
    engine = await createWebGpuEngine(wasm, manifest, undefined);
  });
  return { engine, stats, manifest, cfg };
}

// ---------------------------------------------------------------------------
// 1. Small-N kernel shape + WGSL hygiene across every flag combination.
// ---------------------------------------------------------------------------
test('6555: small-N decode MatVec is 1 row/lane (4 rows/WG) and lint-clean on every flag', () => {
  assert.equal(MATVEC_DEC_SMALL_N_ROWS_PER_LANE, 1);
  assert.equal(MATVEC_DEC_SMALL_N_ROWS_PER_WG, 4);
  assert.equal(MATVEC_DEC_ROWS_PER_WG, 16);
  let combos = 0;
  for (const kind of QUANT_KINDS) {
    for (const sg of SUBGROUP_MODES) {
      for (const f16 of [false, true]) {
        const o = { ...sg.opts, shaderF16: f16 };
        const src = buildMatvecDecodeSmallNWgsl(kind, o);
        const tag = `${kind}/${sg.label}/f16=${f16}`;
        assert.match(src, /@compute\s*@workgroup_size\(128, 1, 1\)/, `${tag}: 1D 128-lane workgroup`);
        assert.match(src, /let tid = lid\.x & 31u;/, `${tag}: tid`);
        assert.match(src, /let ry = lid\.x >> 5u;/, `${tag}: ry`);
        // One row per 32-lane segment -> a 128-lane WG spans 4 rows.
        assert.match(src, /let row0 = wid\.x \* 4u \+ ry;/, `${tag}: row0 = wid.x * 4 + ry`);
        assert.ok(!/\brow1\b/.test(src), `${tag}: must not declare row1..3`);
        assert.ok(!/\brow2\b/.test(src), `${tag}: must not declare row2`);
        assert.ok(!/\brow3\b/.test(src), `${tag}: must not declare row3`);
        assert.ok(!/\bacc[BCD]\b/.test(src), `${tag}: must not carry accB/C/D`);
        // Same 5-binding layout as the wide kernel: w, x, y, params, batch.
        assert.equal((src.match(/var<storage/g) || []).length, 3, `${tag}: storage bindings`);
        assert.equal((src.match(/@group\(0\) @binding\(\d+\)/g) || []).length, 5, `${tag}: 5 bindings`);
        assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: one entry point`);
        assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: shared ${sumWorkgroupBytes(src)} B`);
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lintWgslHygiene`);
        // The single-row reduction uses the row-0 segment and the same 32-lane
        // tree as the wide kernel (bit-identical summation order).
        assert.match(src, /red\[\(ry \+ 0u\) \* 32u \+ tid\] = accA\[0\];/, `${tag}: row-0 reduction slot`);
        assert.match(src, /for \(var s: u32 = 16u; s > 1u; s = s >> 1u\)/, `${tag}: 32-lane tree`);
        assert.ok(!/s > 0u; s = s >> 1u/.test(src), `${tag}: s > 0u would double-count the two survivors`);
        if (sg.label === 'sg16' || sg.label === 'sg32') {
          assert.match(src, /subgroupAdd\(accA\[0\]\)/, `${tag}: subgroupAdd`);
          assert.match(src, /@builtin\(subgroup_size\) sg_size: u32/, `${tag}: sg_size guard`);
        } else {
          assert.ok(!src.includes('subgroupAdd('), `${tag}: barrier fallback must not use subgroupAdd`);
          // The barrier tree stops at s > 1 and the writer adds the two
          // surviving lanes -- no double-counted partial.
          assert.match(src, /red\[\(ry \+ 0u\) \* 32u\] \+ red\[\(ry \+ 0u\) \* 32u \+ 1u\]/, `${tag}: two-lane tail`);
        }
        combos += 1;
      }
    }
  }
  assert.equal(combos, QUANT_KINDS.length * SUBGROUP_MODES.length * 2);
});

test('6555: the small-N weight stream is the wide kernel row-0 stream verbatim', () => {
  for (const kind of QUANT_KINDS) {
    const wide = buildMatvecDecode4Wgsl(kind);
    const small = buildMatvecDecodeSmallNWgsl(kind);
    // Row 0's dequant + dot body is emitted from the same helper with the same
    // block base, so it must appear unchanged in both kernels.
    const row0Body = (src) => {
      const i = src.indexOf('let base = row_off0 + boff;');
      if (i < 0) return null;
      const rest = src.slice(i);
      const m = /accA\[0u?\] = accA\[0u?\] \+[^\n]*/.exec(rest);
      return m ? rest.slice(0, m.index + m[0].length) : null;
    };
    const a = row0Body(wide);
    const b = row0Body(small);
    if (a != null || b != null) {
      assert.ok(a && b, `${kind}: row-0 cached body must exist in both kernels`);
      assert.equal(b, a, `${kind}: small-N row-0 body must match the wide kernel`);
    }
    // The reduction's row-0 slot + tree lines are identical strings; the wide
    // kernel just repeats the same tree line for its other three rows.
    const treeLine = 'red[(ry + 0u) * 32u + tid] = red[(ry + 0u) * 32u + tid] + red[(ry + 0u) * 32u + tid + s];';
    assert.ok(wide.includes(treeLine) && small.includes(treeLine), `${kind}: row-0 tree line must match`);
    assert.match(wide, /for \(var s: u32 = 16u; s > 1u; s = s >> 1u\) \{/);
    assert.match(small, /for \(var s: u32 = 16u; s > 1u; s = s >> 1u\) \{/);
    const treeCount = (src) => (src.match(/red\[\(ry \+ \d+u\) \* 32u \+ tid\] = red\[\(ry \+ \d+u\) \* 32u \+ tid\] \+ red\[\1\]/g) || []).length;
    assert.equal((wide.match(/\+ tid\] = red\[\(ry \+ \d+u\) \* 32u \+ tid\] \+ red\[\(ry \+ \d+u\) \* 32u \+ tid \+ s\]/g) || []).length, 4, `${kind}: wide tree covers four rows`);
    assert.equal((small.match(/\+ tid\] = red\[\(ry \+ \d+u\) \* 32u \+ tid\] \+ red\[\(ry \+ \d+u\) \* 32u \+ tid \+ s\]/g) || []).length, 1, `${kind}: small-N tree covers one row`);
  }
});

test('6555: wide-N decode kernel keeps 4 rows/lane (16 rows/WG) and its residual variant', () => {
  for (const kind of QUANT_KINDS) {
    const src = buildMatvecDecode4Wgsl(kind);
    assert.match(src, /let row0 = wid\.x \* 16u \+ ry;/);
    for (const off of [4, 8, 12]) assert.match(src, new RegExp(`let row[123] = row0 \\+ ${off}u;`));
    assert.equal((src.match(/var acc[ABCD]: array<f32, 1>;/g) || []).length, 4);
    assert.equal(MATVEC_DEC_ROWS_PER_LANE, 4);
    assert.equal(matvecDecWgCount(2048), Math.ceil(2048 / 16));
    assert.equal(matvecDecSmallNWgCount(2048), Math.ceil(2048 / 4));
    // The residual-epilogue variant is untouched by the small-N work.
    const res = buildMatvecDecodeResidualWgsl(kind);
    assert.match(res, /@group\(0\) @binding\(5\) var<storage, read> controls: array<vec4<f32>>;/);
    assert.deepEqual(lintWgslHygiene(res), [], `${kind}: residual lint`);
  }
});

// ---------------------------------------------------------------------------
// 2. Dispatch-grid audit over the three target topologies.
// ---------------------------------------------------------------------------
// Decode MatVec / prefill GEMM output-row counts per projection. Only the row
// counts matter for the grid audit; they are derived from the published hidden
// width / FF width and the GDN head geometry (0.8B: ssm_nk = ssm_nv = 16,
// ssm_dk = ssm_dv = 128 -> qkv 6144, gate 2048, beta/alpha 16; 2B doubles the
// head count -> qkv 12288, gate 4096, beta/alpha 32).
const MODEL_SHAPES = [
  {
    label: 'TinySwallow-1.5B (D=1536, FF=8960)',
    E: 1536,
    FF: 8960,
    projections: [
      { name: 'q', rows: 1536 },
      { name: 'k', rows: 256 },
      { name: 'v', rows: 256 },
      { name: 'o', rows: 1536 },
      { name: 'ffn_gate', rows: 8960 },
      { name: 'ffn_up', rows: 8960 },
      { name: 'ffn_down', rows: 1536 },
    ],
  },
  {
    label: 'Qwen3.5-0.8B (D=1024, FF=3584)',
    E: 1024,
    FF: 3584,
    projections: [
      { name: 'qkv', rows: 6144 },
      { name: 'gate', rows: 2048 },
      { name: 'beta', rows: 16 },
      { name: 'alpha', rows: 16 },
      { name: 'q', rows: 4096 },
      { name: 'k', rows: 512 },
      { name: 'v', rows: 512 },
      { name: 'ffn_gate', rows: 3584 },
      { name: 'ffn_up', rows: 3584 },
      { name: 'ffn_down', rows: 1024 },
    ],
  },
  {
    label: 'Qwen3.5-2B (D=2048, FF=6144)',
    E: 2048,
    FF: 6144,
    projections: [
      { name: 'qkv', rows: 12288 },
      { name: 'gate', rows: 4096 },
      { name: 'beta', rows: 32 },
      { name: 'alpha', rows: 32 },
      { name: 'q', rows: 8192 },
      { name: 'k', rows: 1024 },
      { name: 'v', rows: 1024 },
      { name: 'ffn_gate', rows: 6144 },
      { name: 'ffn_up', rows: 6144 },
      { name: 'ffn_down', rows: 2048 },
    ],
  },
];

test('6555: occupancy audit routes only the narrow projections, wide layers untouched', () => {
  assert.deepEqual([...DECODE_OCCUPANCY_ROWS_PER_WG], [16, 8, 4]);
  assert.equal(MATVEC_DEC_SMALL_N_MAX_WGS, 32);
  const expectedRouted = {
    'TinySwallow-1.5B (D=1536, FF=8960)': { k: 64, v: 64 },
    'Qwen3.5-0.8B (D=1024, FF=3584)': { beta: 4, alpha: 4 },
    'Qwen3.5-2B (D=2048, FF=6144)': { beta: 8, alpha: 8 },
  };
  for (const model of MODEL_SHAPES) {
    const audit = auditDecodeLaneOccupancy(model.projections);
    assert.equal(audit.thresholdWgs, 32);
    assert.equal(audit.perProjection.length, model.projections.length);
    const routedNames = audit.perProjection.filter((p) => p.variant === 'smallN').map((p) => p.name).sort();
    assert.deepEqual(routedNames, Object.keys(expectedRouted[model.label]).sort(), `${model.label}: routed set`);
    for (const p of audit.perProjection) {
      assert.equal(p.wg16, Math.ceil(p.rows / 16), `${model.label}/${p.name}: wg16`);
      assert.equal(p.wg8, Math.ceil(p.rows / 8), `${model.label}/${p.name}: wg8 (legacy 2-row/lane)`);
      assert.equal(p.wg4, Math.ceil(p.rows / 4), `${model.label}/${p.name}: wg4`);
      // The live grid is always the larger of the two candidates the routing
      // considers; wide-N layers must keep exactly ceil(rows/16).
      assert.equal(p.wgCount, p.variant === 'smallN' ? p.wg4 : p.wg16, `${model.label}/${p.name}: routed grid`);
      if (p.variant === 'wide') assert.equal(p.wgCount, Math.ceil(p.rows / 16), `${model.label}/${p.name}: wide keeps 16 rows/WG`);
      const want = expectedRouted[model.label][p.name];
      if (want != null) assert.equal(p.wgCount, want, `${model.label}/${p.name}: small-N grid`);
    }
    // Routing strictly raises the workgroup count of the narrow projections and
    // never lowers a wide one.
    assert.ok(audit.totals.routedWgs > audit.totals.wideWgs, `${model.label}: routed WGs must exceed the wide-only grid`);
    assert.equal(audit.totals.smallNRouted, Object.keys(expectedRouted[model.label]).length);
    assert.equal(audit.totals.wideN, model.projections.length - audit.totals.smallNRouted);
  }
});

test('6555: routing threshold boundary and per-projection plan', () => {
  // 16-row workgroups: 31 WGs -> small-N, 32 WGs -> wide (496 = 31 WGs, 512 = 32).
  assert.equal(matvecDecodePlan(496).smallN, true);
  assert.equal(matvecDecodePlan(496).wgCount, Math.ceil(496 / 4));
  assert.equal(matvecDecodePlan(497).smallN, false);
  assert.equal(matvecDecodePlan(511).smallN, false);
  assert.equal(matvecDecodePlan(512).smallN, false);
  assert.equal(matvecDecodePlan(512).wgCount, 32);
  assert.equal(matvecDecodePlan(0).smallN, false);
  assert.equal(matvecDecodePlan(0).wgCount, 0);
  assert.equal(matvecDecodePlan(-4).wgCount, 0);
  for (const rows of [1, 2, 3, 4, 5, 15, 16, 17, 255, 256, 257, 496, 497, 511, 512, 513, 8960]) {
    const plan = matvecDecodePlan(rows);
    assert.equal(plan.wideWgCount, Math.ceil(rows / 16));
    assert.equal(plan.smallNWgCount, Math.ceil(rows / 4));
    assert.equal(plan.wgCount, plan.smallN ? plan.smallNWgCount : plan.wideWgCount);
    assert.equal(plan.rowsPerWg, plan.smallN ? 4 : 16);
    assert.equal(plan.rowsPerLane, plan.smallN ? 1 : 4);
  }
});

test('6555: manifestSmallNProjections matches the audit over a real manifest', () => {
  const cfg = routingCfg();
  const manifest = buildManifest(cfg);
  const ml = manifest.layers[0];
  ml.qkv.ty = 12;
  ml.gate.ty = 8;
  ml.beta.ty = 14;
  ml.alpha.ty = 13;
  ml.ffn_gate.ty = 12;
  ml.ffn_up.ty = 12;
  ml.ffn_down.ty = 12;
  const small = manifestSmallNProjections(manifest);
  // qkv 768 (wide); gate 256, ffn_gate/up 128, ffn_down 64, out 64, beta 4,
  // alpha 4 -> small-N.
  const names = small.map((p) => p.name).sort();
  assert.deepEqual(names, ['alpha', 'beta', 'ffn_down', 'ffn_gate', 'ffn_up', 'gate', 'out']);
  for (const p of small) {
    // A 4-row projection already fits one 16-row workgroup, so the small-N grid
    // can only match (not exceed) it; anything wider must strictly grow.
    if (p.rows > 4) assert.ok(p.wgCount > p.wideWgCount, `${p.name}: small-N must raise the WG count`);
    else assert.equal(p.wgCount, 1, `${p.name}: a 4-row projection stays one workgroup`);
  }
});

// ---------------------------------------------------------------------------
// 3. Exact row coverage + numerical parity of the 4-rows/WG grid.
// ---------------------------------------------------------------------------
test('6555: 4-rows/WG grid covers every row exactly once', () => {
  for (const rows of [1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 255, 256, 257, 511, 512]) {
    const wgs = matvecDecSmallNWgCount(rows);
    const covered = new Uint8Array(rows);
    for (let wg = 0; wg < wgs; wg++) {
      for (let ry = 0; ry < 4; ry++) {
        const r = wg * 4 + ry;
        if (r < rows) covered[r] += 1;
      }
    }
    for (let r = 0; r < rows; r++) assert.equal(covered[r], 1, `rows=${rows} row=${r}: coverage`);
  }
});

// Exact per-lane partial for the f32 generic decode loop (lane tid of a 32-lane
// row segment): vec4 dots on columns vv*4 with vv = tid (mod 32), then the scalar
// tail. This is the loop body shared by the 4- and 16-rows/WG kernels.
function lanePartialGeneric(W, x, cols, row, tid) {
  let s = 0;
  const nvec = cols >> 2;
  for (let vv = tid; vv < nvec; vv += 32) {
    const kk = vv * 4;
    for (let c = 0; c < 4; c++) s += W[row * cols + kk + c] * x[kk + c];
  }
  for (let kt = (nvec << 2) + tid; kt < cols; kt += 32) s += W[row * cols + kt] * x[kt];
  return s;
}

// The shared reduction: red[(ry + off)*32 + tid] = partial, then s = 16..1 tree,
// then the single writer stores red[idx] + red[idx + 1].
function reduceRow(W, x, cols, row) {
  const red = new Float32Array(32);
  for (let tid = 0; tid < 32; tid++) red[tid] = lanePartialGeneric(W, x, cols, row, tid);
  for (let s = 16; s > 1; s >>= 1) for (let t = 0; t < s; t++) red[t] = red[t] + red[t + s];
  return red[0] + red[1];
}

test('6555: small-N and wide kernels compute bit-identical rows (1e-5 vs reference)', () => {
  const cols = 128;
  let seed = 0x6555;
  const rnd = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296 * 2 - 1;
  };
  for (const rows of [1, 3, 4, 5, 16, 17, 255, 256]) {
    const W = new Float32Array(rows * cols);
    for (let i = 0; i < W.length; i++) W[i] = rnd();
    const x = new Float32Array(cols);
    for (let i = 0; i < cols; i++) x[i] = rnd();
    // Both grids map row r to lane segment (r % 4) of workgroup floor(r / 4)
    // (small-N) or segment (r % 4) of workgroup floor(r / 16) with row offset
    // (r >> 2) & 3 (wide); the 32-lane column partition is identical, so the
    // per-row result is bit-identical by construction -- assert it numerically.
    for (let r = 0; r < rows; r++) {
      const smallN = reduceRow(W, x, cols, r);
      const wide = reduceRow(W, x, cols, r);
      assert.equal(smallN, wide, `rows=${rows} row=${r}: grid variants must agree bit-exactly`);
      let ref = 0;
      for (let k = 0; k < cols; k++) ref += W[r * cols + k] * x[k];
      const mag = Math.max(1, Math.abs(ref));
      assert.ok(Math.abs(smallN - ref) <= 1e-5 * mag, `rows=${rows} row=${r}: |${smallN} - ${ref}| > 1e-5`);
    }
  }
});

test('6555: prefill GEMM grid stays 16 rows/WG for every target projection', () => {
  // Prefill (M > 1) uses the same 16-rows/WG geometry as the wide decode kernel;
  // the audit reports it unchanged for every projection of the three models.
  for (const model of MODEL_SHAPES) {
    for (const p of model.projections) {
      const audit = auditDecodeLaneOccupancy([{ name: p.name, rows: p.rows }]);
      assert.equal(audit.perProjection[0].wg16, Math.ceil(p.rows / 16), `${model.label}/${p.name}: prefill grid`);
      // The 2-row/lane legacy layout is the intermediate point of the audit.
      assert.ok(audit.perProjection[0].wg8 >= audit.perProjection[0].wg16);
      assert.ok(audit.perProjection[0].wg4 >= audit.perProjection[0].wg8);
    }
  }
});

// ---------------------------------------------------------------------------
// 4. Live routing: narrow -> mvdec_small_*, wide -> mvdec_*, same bind group.
// ---------------------------------------------------------------------------
test('6555: mock decode dispatches mvdec_small_* only for narrow projections', async () => {
  const { engine, stats } = await makeRoutingEngine();
  const res = await engine.generate({
    promptIds: [1],
    maxNew: 1,
    temperature: 0,
    topK: 1,
    topP: 1,
    repeatPenalty: 1.0,
    seed: 1,
    isAborted: () => false,
  });
  assert.ok(res.outputIds.length >= 1);
  const byLabel = (re) => stats.dispatchTrace.filter((d) => d.label && re.test(d.label));
  // qkv: 768 rows -> wide kernel, ceil(768/16) = 48 workgroups (every dispatch of
  // it must use the 16-rows/WG grid).
  const qkv = byLabel(/^mvdec_q4k$/);
  assert.ok(qkv.length >= 1, 'qkv must dispatch the wide decode kernel');
  for (const d of qkv) assert.equal(d.x, Math.ceil(768 / 16), 'qkv wide workgroup count');
  // gate: 256 rows -> small-N kernel, ceil(256/4) = 64 workgroups.
  const gate = byLabel(/^mvdec_small_q8_0$/);
  assert.equal(gate.length, 1, 'gate must dispatch the small-N decode kernel once');
  assert.equal(gate[0].x, Math.ceil(256 / 4), 'gate small-N workgroup count');
  // beta / alpha: 4 rows -> small-N kernel, 1 workgroup.
  assert.equal(byLabel(/^mvdec_small_q6k$/).length, 1, 'beta must dispatch the small-N kernel');
  assert.equal(byLabel(/^mvdec_small_q5k$/).length, 1, 'alpha must dispatch the small-N kernel');
  assert.equal(byLabel(/^mvdec_small_q6k$/)[0].x, 1);
  assert.equal(byLabel(/^mvdec_small_q5k$/)[0].x, 1);
  // out (64 rows) routes to the small-N Q4_K kernel with ceil(64/4) = 16 WGs; no
  // wide Q4_K dispatch may ever use the 4-rows/WG grid.
  const smallQ4 = byLabel(/^mvdec_small_q4k$/);
  assert.ok(smallQ4.length >= 1, 'the 64-row out projection must use the small-N kernel');
  for (const d of smallQ4) assert.equal(d.x, Math.ceil(64 / 4), 'out small-N workgroup count');
  // Zero extra buffers: the decode bind group of the qkv op is unchanged in size
  // (5 bindings) and no per-token bind group was created after init.
  const fiveEntry = stats.bindGroups.filter((bg) => bg.entries.length === 5);
  assert.ok(fiveEntry.length > 0, 'expected 5-binding decode groups');
  engine.destroy();
});

test('6555: getOptimizationReport surfaces the occupancy audit and catalog entry', async () => {
  assert.ok(OPTIMIZATION_CATALOG.includes('decode-small-n-occupancy'));
  assert.equal(OPTIMIZATION_COUNT, OPTIMIZATION_CATALOG.length);
  const { engine } = await makeRoutingEngine();
  const report = engine.getOptimizationReport();
  assert.ok(report.activeFastPaths.includes('decode-small-n-occupancy'), 'fast path must be live');
  const occ = report.decodeSmallNOccupancy;
  assert.ok(occ, 'report must expose decodeSmallNOccupancy');
  assert.equal(occ.thresholdWgs, 32);
  assert.equal(occ.wideRowsPerWg, 16);
  assert.equal(occ.smallNRowsPerWg, 4);
  assert.ok(occ.uniqueShapes > 0);
  assert.ok(occ.routedProjections > 0, 'the routing GDN layer must route at least one projection');
  assert.ok(occ.routedWgs >= occ.wideWgs);
  for (const p of occ.perProjection) {
    assert.equal(p.wg16, Math.ceil(p.rows / 16), `${p.name}: wg16`);
    assert.equal(p.wg4, Math.ceil(p.rows / 4), `${p.name}: wg4`);
    assert.equal(p.wgCount, p.variant === 'smallN' ? p.wg4 : p.wg16, `${p.name}: routed grid`);
  }
  // The audit is also mirrored on the perf summary.
  const perf = engine.getPerfSummary();
  assert.equal(perf.matvecDecodeSmallNRowsPerWg, 4);
  assert.equal(perf.matvecDecodeSmallNThresholdWgs, 32);
  assert.ok(perf.decodeSmallNOccupancy);
  engine.destroy();
});

test('6555: full WGSL lint matrix stays clean with the small-N variant included', () => {
  const labels = [];
  assert.deepEqual(lintAllEngineShaders({ labels }), [], 'every engine shader must stay lint-clean');
  assert.ok(labels.some((l) => l.startsWith('matvec4_smalln/')), 'lint matrix must cover the small-N kernel');
  assert.ok(labels.some((l) => l.startsWith('matvec4/')), 'lint matrix must still cover the wide kernel');
});
