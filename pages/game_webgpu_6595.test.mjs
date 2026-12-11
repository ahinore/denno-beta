// Task 6595: WebGPU M>1 prefill GQA / full-attention strict-causal block skipping
// and KV early-exit.
//
// Covers (CPU-only, no GPU required):
//   * the audit model `fullAttnCausalSkipPlan`: a tile of m queries at absolute
//     position pos0 attends [0, pos0 + m); the shared prefix [0, pos0) is
//     attended by every slot and the diagonal block [pos0, pos0 + m) is a lower
//     triangle, so the mask-only upper-triangle updates (m * (m - 1) / 2) are
//     skipped;
//   * the emitted WGSL of `buildFullAttnBatchWgsl` and
//     `buildFullAttnBatchGqaWgsl`: an unmasked prefix loop `t < base_pos`, a
//     diagonal loop starting at `mi = t - base_pos`, the KV loop bound still
//     exactly `pos0 + mi_tile_end` (`t_end = base_pos + m`), the old
//     `t <= base_pos + mi` mask gone, and the GQA tail loop's `mi0` start
//     workgroup-uniform;
//   * numerical parity of the strict-causal mirror
//     (`jsFullAttnBatchPrefillCausalSkip`) against the full-scan mirror
//     (`jsFullAttnBatchPrefill`) and the independent scalar reference
//     (`refFullAttnScalar`) for TinySwallow-1.5B, Qwen3.5-0.8B and Qwen3.5-2B,
//     over a short prompt, a full 16-row chunk and multi-turn `pos0 > 0`
//     prefixes, with the qwen35 output gate;
//   * the issued dot-product count equals the plan's kept updates (so the
//     upper-triangle work is provably gone) while results stay bit-identical to
//     the mask-only path;
//   * `lintWgslHygiene` stays clean across gate / packKv / subgroup / odd head-dim
//     variants, and `getOptimizationReport().prefillCausalKvSkip` is present,
//     deterministic and JSON-clean on all three topologies.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  buildFullAttnBatchWgsl,
  buildFullAttnBatchGqaWgsl,
  fullAttnCausalSkipPlan,
  jsFullAttnBatchPrefill,
  jsFullAttnBatchPrefillCausalSkip,
  refFullAttnScalar,
  lintWgslHygiene,
  countStorageBindings,
  sumWorkgroupBytes,
  createWebGpuEngine,
} from './game_webgpu_engine.mjs';

globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8, MAP_READ: 16 };
globalThis.GPUShaderStage = { COMPUTE: 4 };
globalThis.GPUMapMode = { READ: 1 };

// ---------------------------------------------------------------------------
// Helpers: deterministic RNG, row builders, error metric.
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

function randRows(rng, n, dh) {
  const rows = [];
  for (let i = 0; i < n; i++) {
    const row = new Float32Array(dh);
    for (let d = 0; d < dh; d++) row[d] = (rng() * 2 - 1) * 0.5;
    rows.push(row);
  }
  return rows;
}

function maxAbsDiff(a, b) {
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
}

// The three shipping GQA topologies (n_head / n_kv_head / head_dim).
const TOPOLOGIES = [
  { label: 'TinySwallow-1.5B', nHead: 12, nKvHead: 2, dh: 128, group: 6, gate: false },
  { label: 'Qwen3.5-0.8B', nHead: 8, nKvHead: 2, dh: 128, group: 4, gate: true },
  { label: 'Qwen3.5-2B', nHead: 8, nKvHead: 2, dh: 256, group: 4, gate: true },
];

// basePos / m shapes: short prompt, a full 16-row chunk, and multi-turn prefixes.
const SHAPES = [
  { label: 'short-prompt', basePos: 0, m: 3 },
  { label: 'full-chunk', basePos: 0, m: 16 },
  { label: 'multi-turn-7', basePos: 7, m: 5 },
  { label: 'multi-turn-33', basePos: 33, m: 16 },
];

// ---------------------------------------------------------------------------
// 1. Pure audit model.
// ---------------------------------------------------------------------------
test('6595: fullAttnCausalSkipPlan skips exactly the causal upper triangle', () => {
  const fresh = fullAttnCausalSkipPlan(0, 16);
  assert.equal(fresh.kvEnd, 16, 'KV bound is pos0 + mi_tile_end');
  assert.equal(fresh.prefixUpdates, 0);
  assert.equal(fresh.diagUpdates, 136, '16 * 17 / 2 lower triangle');
  assert.equal(fresh.keptUpdates, 136);
  assert.equal(fresh.naiveUpdates, 256, 'mask-only tile is m * m');
  assert.equal(fresh.skippedUpdates, 120, '16 * 15 / 2 upper triangle');
  assert.equal(fresh.savedFraction, 120 / 256);
  assert.ok(fresh.savedFraction < 0.5, 'fresh chunk skips ~47% of the tile work');

  const multi = fullAttnCausalSkipPlan(64, 16);
  assert.equal(multi.kvEnd, 80, 'multi-turn bound is still pos0 + mi_tile_end');
  assert.equal(multi.prefixUpdates, 1024, 'every slot attends the 64-row prefix');
  assert.equal(multi.diagUpdates, 136);
  assert.equal(multi.keptUpdates, 1160);
  assert.equal(multi.naiveUpdates, 1280);
  assert.equal(multi.skippedUpdates, 120, 'prefix rows are never skipped');
  assert.ok(multi.savedFraction > 0 && multi.savedFraction < 0.1);

  assert.deepEqual(fullAttnCausalSkipPlan(0, 1), {
    pos0: 0,
    m: 1,
    kvEnd: 1,
    prefixUpdates: 0,
    diagUpdates: 1,
    keptUpdates: 1,
    naiveUpdates: 1,
    skippedUpdates: 0,
    savedFraction: 0,
  });
  assert.equal(fullAttnCausalSkipPlan(5, 0).keptUpdates, 0);
  assert.equal(fullAttnCausalSkipPlan(5, 0).savedFraction, 0);
  // A chunk larger than the M <= 16 tile is clamped like the shader's `min(m, 16)`.
  assert.equal(fullAttnCausalSkipPlan(0, 40).m, 16);
});

// ---------------------------------------------------------------------------
// 2. Emitted WGSL: strict-causal structure in both batch kernels.
// ---------------------------------------------------------------------------
test('6595: per-head batch kernel splits the KV scan into prefix + diagonal', () => {
  for (const dh of [64, 128, 256]) {
    const src = buildFullAttnBatchWgsl(true, { dh });
    const tag = `dh=${dh}`;
    assert.match(src, /let t_end = base_pos \+ m;/, `${tag}: bound is pos0 + mi_tile_end`);
    assert.match(src, /for \(var t: u32 = 0u; t < base_pos; t = t \+ 1u\)/, `${tag}: shared prefix loop`);
    assert.match(src, /for \(var t: u32 = base_pos; t < t_end; t = t \+ 1u\)/, `${tag}: diagonal loop`);
    assert.match(src, /for \(var mi: u32 = t - base_pos; mi < m; mi = mi \+ 1u\)/, `${tag}: diagonal early-exit`);
    // The unmasked prefix still runs every slot.
    assert.match(src, /for \(var mi: u32 = 0u; mi < m; mi = mi \+ 1u\)/, `${tag}: prefix runs all slots`);
    assert.ok(!/t <= base_pos \+ mi/.test(src), `${tag}: causal mask must be gone`);
    assert.ok(!/\bq_ok\b/.test(src), `${tag}: no masked weight guard`);
    // Both loops load KV exactly once per position (one K + one V site).
    assert.equal((src.match(/kv_k\[base >> 2u\]/g) || []).length, 2, `${tag}: K load per loop`);
    assert.equal((src.match(/kv_v\[base >> 2u\]/g) || []).length, 2, `${tag}: V load per loop`);
    assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: workgroup budget`);
    assert.ok(countStorageBindings(src) <= 8, `${tag}: storage bindings`);
  }
  // Odd head dim: the clamped tail lane keeps the same split structure.
  const tail = buildFullAttnBatchWgsl(true, { dh: 130 });
  assert.match(tail, /for \(var mi: u32 = t - base_pos; mi < m; mi = mi \+ 1u\)/, 'tail: early-exit');
  assert.ok(!/t <= base_pos \+ mi/.test(tail), 'tail: mask gone');
  assert.deepEqual(lintWgslHygiene(tail), [], `tail: ${JSON.stringify(lintWgslHygiene(tail))}`);
});

test('6595: GQA batch kernel early-exits the diagonal block with a uniform mi0', () => {
  for (const [dh, group] of [[64, 2], [128, 4], [128, 6], [256, 4], [256, 8]]) {
    const src = buildFullAttnBatchGqaWgsl(true, { dh, group });
    const tag = `dh=${dh}/g=${group}`;
    assert.match(src, /let t_end = base_pos \+ m;/, `${tag}: bound is pos0 + mi_tile_end`);
    assert.match(src, /let mi0 = select\(0u, t - base_pos, t >= base_pos\);/, `${tag}: uniform mi0`);
    assert.match(src, /for \(var mi: u32 = mi0; mi < m; mi = mi \+ 1u\)/, `${tag}: early-exit loop`);
    assert.ok(!/t <= base_pos \+ mi/.test(src), `${tag}: causal mask must be gone`);
    assert.ok(!/\bq_ok\b/.test(src), `${tag}: no masked weight guard`);
    // The unrolled prefix only covers positions every slot attends.
    const step = (() => {
      const m = src.match(/for \(var t: u32 = 0u; t \+ (\d+)u <= base_pos;/);
      return m ? Number(m[1]) : 1;
    })();
    assert.match(
      src,
      new RegExp(`for \\(var t: u32 = 0u; t \\+ ${step}u <= base_pos;`),
      `${tag}: prefix unroll bound is base_pos`,
    );
    assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: workgroup budget`);
  }
});

test('6595: lint stays clean for every gate / kv / subgroup / odd-dim variant', () => {
  let combos = 0;
  const wgFor = (dh) => (dh <= 128 ? 32 : dh <= 256 ? 64 : 256);
  for (const dh of [64, 128, 130, 256]) {
    for (const hasAttnGate of [true, false]) {
      for (const packKv of [true, false]) {
        for (const sg of [false, true]) {
          const opts = { dh, hasAttnGate, group: 4 };
          if (sg) {
            opts.subgroups = true;
            opts.subgroupSize = wgFor(dh);
          }
          const tag = `dh${dh}/gate=${hasAttnGate}/kv=${packKv}/sg=${sg}`;
          const perHead = buildFullAttnBatchWgsl(packKv, opts);
          const gqa = buildFullAttnBatchGqaWgsl(packKv, opts);
          assert.deepEqual(lintWgslHygiene(perHead), [], `${tag} per-head: ${JSON.stringify(lintWgslHygiene(perHead))}`);
          assert.deepEqual(lintWgslHygiene(gqa), [], `${tag} gqa: ${JSON.stringify(lintWgslHygiene(gqa))}`);
          assert.ok(!/t <= base_pos \+ mi/.test(perHead), `${tag}: per-head mask gone`);
          assert.ok(!/t <= base_pos \+ mi/.test(gqa), `${tag}: gqa mask gone`);
          combos += 1;
        }
      }
    }
  }
  assert.equal(combos, 4 * 2 * 2 * 2);
});

// ---------------------------------------------------------------------------
// 3. Numerical parity: strict-causal mirror vs full-scan mirror vs scalar ref.
// ---------------------------------------------------------------------------
test('6595: strict-causal prefill is numerically identical to the full scan', () => {
  for (const topo of TOPOLOGIES) {
    const dh = topo.dh;
    const scale = 1 / Math.sqrt(dh);
    for (const shape of SHAPES) {
      const { basePos, m } = shape;
      const tLen = basePos + m;
      const rng = mulberry32(0x6595 ^ (dh * 131 + basePos * 17 + m));
      const qRows = randRows(rng, m, dh);
      const K = randRows(rng, tLen, dh);
      const V = randRows(rng, tLen, dh);
      const gate = topo.gate ? randRows(rng, m, dh) : null;

      const fast = jsFullAttnBatchPrefillCausalSkip(qRows, K, V, dh, scale, basePos, { gate });
      const full = jsFullAttnBatchPrefill(qRows, K, V, dh, scale, basePos, { gate });
      const tag = `${topo.label}/${shape.label}`;

      // Bit-identical to the full-scan mirror: dropping masked iterations is exact.
      assert.equal(fast.out.length, m, `${tag}: rows`);
      for (let mi = 0; mi < m; mi++) {
        const d = maxAbsDiff(fast.out[mi], full[mi]);
        assert.ok(d <= 1e-6, `${tag}: mi=${mi} full-scan diff ${d}`);
      }

      // Independent scalar reference, per row with tLen = basePos + mi + 1.
      for (let mi = 0; mi < m; mi++) {
        const ref = refFullAttnScalar(qRows[mi], K, V, dh, scale, basePos + mi + 1);
        if (gate) {
          for (let d = 0; d < dh; d++) ref[d] *= 1 / (1 + Math.exp(-gate[mi][d]));
        }
        const d = maxAbsDiff(fast.out[mi], ref);
        assert.ok(d <= 1e-5, `${tag}: mi=${mi} scalar-ref diff ${d}`);
      }

      // Work accounting: exactly the kept updates were issued, no masked dots.
      const plan = fullAttnCausalSkipPlan(basePos, m);
      assert.equal(fast.stats.dots, plan.keptUpdates, `${tag}: dot count`);
      assert.equal(fast.stats.kvRowsLoaded, plan.kvEnd, `${tag}: KV rows`);
      assert.equal(plan.naiveUpdates - fast.stats.dots, plan.skippedUpdates, `${tag}: skipped dots`);
      assert.equal(fast.stats.dots + plan.skippedUpdates, plan.naiveUpdates, `${tag}: total`);
      if (basePos === 0 && m === 16) {
        assert.ok(plan.skippedUpdates > 0, `${tag}: fresh chunk must skip work`);
        // 136 of 256 dots: the upper triangle (120) is gone, i.e. < 60% of naive.
        assert.ok(fast.stats.dots < plan.naiveUpdates * 0.6, `${tag}: upper triangle skipped`);
        assert.ok(plan.savedFraction > 0.4, `${tag}: ~47% of the tile work saved`);
      }
    }
  }
});

test('6595: a 1-row chunk is the plain decode and skips nothing', () => {
  const dh = 128;
  const scale = 1 / Math.sqrt(dh);
  const rng = mulberry32(0x6595);
  const qRows = randRows(rng, 1, dh);
  const K = randRows(rng, 9, dh);
  const V = randRows(rng, 9, dh);
  const fast = jsFullAttnBatchPrefillCausalSkip(qRows, K, V, dh, scale, 8, {});
  const ref = refFullAttnScalar(qRows[0], K, V, dh, scale, 9);
  assert.ok(maxAbsDiff(fast.out[0], ref) <= 1e-5);
  assert.equal(fast.stats.dots, 9);
  assert.equal(fast.stats.kvRowsLoaded, 9);
  assert.equal(fullAttnCausalSkipPlan(8, 1).skippedUpdates, 0);
});

// ---------------------------------------------------------------------------
// 4. getOptimizationReport surfaces the strict-causal audit on all 3 topologies.
// ---------------------------------------------------------------------------
function makeMockDevice() {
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
      destroy() {
        buf.destroyed = true;
      },
    };
    return buf;
  };
  const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} };
  const encoder = { beginComputePass: () => pass, copyBufferToBuffer() {}, clearBuffer() {}, finish: () => ({}) };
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
    createBindGroup: () => ({}),
    createCommandEncoder: () => encoder,
    pushErrorScope() {},
    popErrorScope: async () => null,
    queue: { writeBuffer() {}, submit() {} },
  };
  return device;
}

function makeFakeWasm() {
  const MEM = new ArrayBuffer(8 * 1024 * 1024);
  let heap = 1024;
  return {
    memory: { buffer: MEM },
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
      for (let i = 0; i < n; i++) {
        a[i * 4] = 1.0;
        a[i * 4 + 1] = 1.0;
        a[i * 4 + 2] = 0.0;
        a[i * 4 + 3] = 0.0;
      }
      return n;
    },
    denno_embed_row(id, ptr, e) {
      const a = new Float32Array(MEM, ptr, e);
      for (let i = 0; i < e; i++) a[i] = ((id * 13 + i) % 7) / 7;
    },
    denno_decode_token_piece() {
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
  let ptr = 4096;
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

function tinySwallowCfg() {
  return {
    arch: 'qwen2',
    n_layer: 4,
    layer_kinds: Array(4).fill('full'),
    n_embd: 48,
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
    ssm_dk: 8,
    ssm_dv: 8,
    ssm_nk: 2,
    ssm_nv: 2,
    has_attn_gate: false,
    has_qk_norm: false,
    has_qkv_bias: true,
  };
}

function qwen35Cfg(nEmbd, nFf) {
  return {
    arch: 'qwen35',
    n_layer: 4,
    layer_kinds: ['gdn', 'gdn', 'gdn', 'full'],
    n_embd: nEmbd,
    n_ff: nFf,
    n_head: 2,
    n_kv_head: 1,
    head_dim: 16,
    n_rot: 16,
    rope_theta: 10000,
    rms_eps: 1e-6,
    vocab_size: 64,
    max_ctx: 32,
    ssm_d_conv: 3,
    ssm_dk: 8,
    ssm_dv: 8,
    ssm_nk: 2,
    ssm_nv: 2,
  };
}

test('6595: getOptimizationReport surfaces the strict-causal audit deterministically', async () => {
  const configs = [
    ['TinySwallow-1.5B', tinySwallowCfg()],
    ['Qwen3.5-0.8B', qwen35Cfg(32, 96)],
    ['Qwen3.5-2B', qwen35Cfg(64, 160)],
  ];
  for (const [label, cfg] of configs) {
    const device = makeMockDevice();
    const engine = await withMockGpu(device, () =>
      createWebGpuEngine(makeFakeWasm(), buildManifest(cfg), undefined),
    );
    const r1 = engine.getOptimizationReport();
    const r2 = engine.getOptimizationReport();
    const a = r1.prefillCausalKvSkip;
    assert.ok(a, `${label}: prefillCausalKvSkip missing`);
    assert.deepEqual(a, r2.prefillCausalKvSkip, `${label}: must be deterministic`);
    assert.deepEqual(JSON.parse(JSON.stringify(a)), a, `${label}: must be JSON-clean`);
    assert.deepEqual(a.kernels, ['full_attn_batch', 'full_attn_batch_gqa'], `${label}: kernels`);
    assert.equal(a.strictCausalBound, true, `${label}: strict causal bound`);
    assert.equal(a.diagBlockStart, 'mi = t - pos0', `${label}: diagonal start`);
    assert.equal(a.uniformBarriers, true, `${label}: barriers stay uniform`);
    assert.equal(a.freshChunk.keptUpdates, 136, `${label}: fresh chunk kept`);
    assert.equal(a.freshChunk.skippedUpdates, 120, `${label}: fresh chunk skipped`);
    assert.equal(a.multiTurnChunk.prefixUpdates, 64 * 16, `${label}: multi-turn prefix`);
    assert.equal(a.multiTurnChunk.skippedUpdates, 120, `${label}: multi-turn skipped`);
    engine.destroy();
  }
});
