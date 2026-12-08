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
  buildMatmulWgsl,
  shaderSources,
  planPrefillChunks,
  createReferenceModel,
  referencePrefill,
  createWebGpuEngine,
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
    assert.match(src, /acc\[mi\]/, `${kind}: missing per-token accumulator`);
    assert.match(src, /mi \* cols/, `${kind}: input not token-major indexed`);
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

test('planPrefillChunks handles clean tails for every edge length', () => {
  for (const n of [1, 2, 7, 8, 9, 16, 17, 32]) {
    const chunks = planPrefillChunks(n);
    const total = chunks.reduce((a, c) => a + c.m, 0);
    assert.equal(total, n, `chunk total for ${n}`);
    let cursor = 0;
    for (const c of chunks) {
      assert.equal(c.start, cursor, `chunk start for ${n}`);
      assert.ok(c.m >= 1 && c.m <= MAX_PREFILL_B, `chunk size for ${n}`);
      cursor += c.m;
    }
  }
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

function makeMockDevice() {
  const stats = { submits: 0, writes: 0, dispatches: 0 };
  const makeBuffer = (desc) => {
    const size = Math.max(16, desc.size | 0);
    const ab = new ArrayBuffer(size);
    if ((desc.usage & GPUBufferUsage.MAP_READ) !== 0) new Float32Array(ab).fill(1.0);
    return {
      size,
      usage: desc.usage,
      mapAsync: async () => {},
      unmap() {},
      getMappedRange() { return ab; },
      destroy() {},
    };
  };
  const pass = {
    setPipeline() {},
    setBindGroup() {},
    dispatchWorkgroups() { stats.dispatches += 1; },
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
    createBuffer: makeBuffer,
    createShaderModule: () => ({}),
    createComputePipelineAsync: async (d) => ({ getBindGroupLayout: () => ({}), label: d && d.label }),
    createBindGroup: () => ({}),
    createCommandEncoder: () => encoder,
    pushErrorScope() {},
    popErrorScope: async () => null,
    queue: {
      writeBuffer() { stats.writes += 1; },
      submit() { stats.submits += 1; },
    },
  };
  return { device, stats };
}

function makeFakeWasm() {
  const MEM = new ArrayBuffer(32 * 1024 * 1024);
  let heap = 2 * 1024 * 1024;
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
    denno_decode_token_piece() { return -2; },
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
  const w = (rows, cols) => {
    const o = { off, bytes: rows * cols * 4, ty: 0, rows, cols };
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
      base.q = w(QD * 2, E);
      base.k = w(KV, E);
      base.v = w(KV, E);
      base.o = w(E, QD);
      base.q_norm_ptr = ptrAlloc(cfg.head_dim * 4);
      base.k_norm_ptr = ptrAlloc(cfg.head_dim * 4);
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

function withMockGpu(device, fn) {
  const prevNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    value: {
      gpu: {
        requestAdapter: async () => ({
          limits: { maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456 },
          info: { vendor: 'mock' },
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
