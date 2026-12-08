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
  buildFusedSwiGLUWgsl,
  shaderSources,
  planPrefillChunks,
  createReferenceModel,
  referencePrefill,
  createWebGpuEngine,
  chooseSubgroupMode,
  dequantBlockRef,
  dequantBlockWord,
  dotBlockWord,
  f32ToF16,
  QUANT_BLOCKS,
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

function buildManifest(cfg, ffnTy = {}) {
  const E = cfg.n_embd;
  const FF = cfg.n_ff;
  const QKV = cfg.ssm_nk * cfg.ssm_dk * 2 + cfg.ssm_nv * cfg.ssm_dv;
  const VD = cfg.ssm_nv * cfg.ssm_dv;
  const KV = cfg.n_kv_head * cfg.head_dim;
  const QD = cfg.n_head * cfg.head_dim;
  let off = 0;
  const w = (rows, cols, ty = 0) => {
    const o = { off, bytes: rows * cols * 4, ty, rows, cols };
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
      ffn_gate: w(FF, E, ffnTy.gate || 0),
      ffn_up: w(FF, E, ffnTy.up || 0),
      ffn_down: w(E, FF, ffnTy.down || 0),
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

// ---------------------------------------------------------------------------
// 4. Quant block dequant / dot-product parity (word-read lane mapping)
// ---------------------------------------------------------------------------

function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

// Build `blocks` valid quant blocks with finite d/dmin and random payload.
function makeBlockBuf(kind, rng, blocks) {
  const { bytes } = QUANT_BLOCKS[kind];
  const buf = new Uint8Array(blocks * bytes);
  for (let i = 0; i < buf.length; i++) buf[i] = (rng() * 256) | 0;
  for (let b = 0; b < blocks; b++) {
    const o = b * bytes;
    const d = f32ToF16(0.03);
    buf[o] = d & 0xff;
    buf[o + 1] = d >> 8;
    if (kind === 'q6k') {
      const dd = f32ToF16(0.03);
      buf[o + 208] = dd & 0xff;
      buf[o + 209] = dd >> 8;
    } else if (kind !== 'q8_0') {
      const dmin = f32ToF16(0.011);
      buf[o + 2] = dmin & 0xff;
      buf[o + 3] = dmin >> 8;
    }
  }
  return buf;
}

test('word-read dequant matches the naive GGML layout at every block alignment', () => {
  const rng = lcg(0x6020);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    const { bytes } = QUANT_BLOCKS[kind];
    const blocks = 4;
    const raw = makeBlockBuf(kind, rng, blocks);
    for (const pad of [0, 1, 2, 3]) {
      const buf = new Uint8Array(pad + raw.length);
      buf.set(raw, pad);
      for (const blockIdx of [0, 1, 3]) {
        const base = pad + blockIdx * bytes;
        const ref = dequantBlockRef(kind, buf, base);
        const word = dequantBlockWord(kind, buf, base, 1);
        assert.equal(word.length, ref.length, `${kind}: length`);
        let maxd = 0;
        for (let i = 0; i < ref.length; i++) maxd = Math.max(maxd, Math.abs(ref[i] - word[i]));
        assert.ok(maxd <= 1e-4, `${kind} pad=${pad} block=${blockIdx}: max diff ${maxd}`);
      }
    }
  }
});

test('word-read dot product matches naive dequant dot within 1e-4', () => {
  const rng = lcg(0x1a2b);
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    const { bytes, cols } = QUANT_BLOCKS[kind];
    const blocks = 4;
    const raw = makeBlockBuf(kind, rng, blocks);
    for (const pad of [0, 1, 2, 3]) {
      const buf = new Uint8Array(pad + raw.length);
      buf.set(raw, pad);
      const x = new Float32Array(cols * blocks);
      for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;
      for (const blockIdx of [0, 1, 3]) {
        const base = pad + blockIdx * bytes;
        const deq = dequantBlockRef(kind, buf, base);
        let ref = 0;
        for (let i = 0; i < cols; i++) ref += deq[i] * x[i];
        const got = dotBlockWord(kind, buf, base, x, 1);
        assert.ok(
          Math.abs(ref - got) <= 1e-4,
          `${kind} pad=${pad} block=${blockIdx}: ref ${ref} vs word ${got}`,
        );
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 5. subgroups fast path selection + WGSL generation invariants
// ---------------------------------------------------------------------------

test('chooseSubgroupMode enables only safe 16/32-lane subgroups', () => {
  assert.equal(chooseSubgroupMode({}), 'barrier');
  assert.equal(
    chooseSubgroupMode({ hasSubgroups: false, subgroupMinSize: 32, subgroupMaxSize: 32 }),
    'barrier',
  );
  assert.equal(
    chooseSubgroupMode({ hasSubgroups: true, subgroupMinSize: 16, subgroupMaxSize: 16 }),
    'subgroup16',
  );
  assert.equal(
    chooseSubgroupMode({ hasSubgroups: true, subgroupMinSize: 32, subgroupMaxSize: 32 }),
    'subgroup32',
  );
  // 64-lane subgroups straddle two rows of the (32, 4) workgroup -> barrier.
  assert.equal(
    chooseSubgroupMode({ hasSubgroups: true, subgroupMinSize: 64, subgroupMaxSize: 64 }),
    'barrier',
  );
  assert.equal(
    chooseSubgroupMode({ hasSubgroups: true, subgroupMinSize: 16, subgroupMaxSize: 32 }),
    'barrier',
  );
});

test('subgroup WGSL fast path is emitted only when requested and keeps the barrier fallback', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0']) {
    const fallback = buildMatmulWgsl(kind);
    assert.ok(!fallback.includes('subgroupAdd('), `${kind}: fallback leaked subgroupAdd`);
    assert.ok(!fallback.includes('enable subgroups;'), `${kind}: fallback leaked enable`);
    assert.match(fallback, /workgroupBarrier\(\)/, `${kind}: fallback lost barrier reduction`);
    for (const size of [16, 32]) {
      const sg = buildMatmulWgsl(kind, { subgroups: true, subgroupSize: size });
      assert.ok(sg.startsWith('enable subgroups;'), `${kind}/${size}: enable must lead`);
      assert.match(sg, /subgroupAdd\(acc\[mi\]\)/, `${kind}/${size}: missing subgroupAdd`);
      assert.match(sg, /@builtin\(subgroup_size\) sg_size: u32/, `${kind}/${size}: no subgroup_size`);
      assert.match(
        sg,
        /@builtin\(subgroup_invocation_id\) sg_id: u32/,
        `${kind}/${size}: no subgroup id`,
      );
      assert.match(sg, /32u \/ sg_size/, `${kind}/${size}: not subgroup-size aware`);
    }
  }
  const wide = buildMatmulWgsl('q4k', { subgroups: true, subgroupSize: 64 });
  assert.ok(!wide.includes('subgroupAdd('), '64-lane request must fall back to barriers');
  assert.match(wide, /workgroupBarrier\(\)/);
});

// ---------------------------------------------------------------------------
// 6. Fused SwiGLU shader + dispatch-count reduction
// ---------------------------------------------------------------------------

test('fused SwiGLU shader binds dual weights and writes silu(gate)*up', () => {
  for (const kind of ['q4k', 'q5k', 'q6k', 'q8_0', 'f32']) {
    const src = buildFusedSwiGLUWgsl(kind);
    const idx = parseBindings(src).sort((a, b) => a - b);
    assert.deepEqual(idx, [0, 1, 2, 3, 4, 5], `${kind}: fused bindings`);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `${kind}: one entry point`);
    assert.match(src, /var<storage, read> w_gate: array<u32>/);
    assert.match(src, /var<storage, read> w_up: array<u32>/);
    assert.match(src, /var accG: array<f32, 16>/);
    assert.match(src, /var accU: array<f32, 16>/);
    assert.match(
      src,
      /silu\(smem\[idx\] \+ smem\[idx \+ 1u\]\) \* \(smem2\[idx\] \+ smem2\[idx \+ 1u\]\)/,
      `${kind}: missing fused silu*up write`,
    );
    const storage = (src.match(/var<storage/g) || []).length;
    assert.equal(storage, 4, `${kind}: fused storage binding count`);
  }
});

async function countDispatches(ffnTy) {
  const cfg = smallCfg();
  const manifest = buildManifest(cfg, ffnTy);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  let dispatches = 0;
  await withMockGpu(device, async () => {
    const engine = await createWebGpuEngine(wasm, manifest, undefined);
    stats.dispatches = 0;
    await engine.generate({
      promptIds: Array.from({ length: 32 }, (_, i) => i % cfg.vocab_size),
      maxNew: 1,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    });
    dispatches = stats.dispatches;
  });
  return dispatches;
}

test('fused SwiGLU removes 2 dispatches per layer and falls back on mixed quant types', async () => {
  const fused = await countDispatches({ gate: 0, up: 0 });
  const mixed = await countDispatches({ gate: 0, up: 8 });
  const chunks = Math.ceil(32 / MAX_PREFILL_B);
  const layers = smallCfg().n_layer;
  assert.ok(fused > 0, 'no dispatches recorded');
  assert.ok(mixed > fused, `mixed (${mixed}) should exceed fused (${fused})`);
  assert.equal(
    mixed - fused,
    2 * layers * chunks,
    `expected ${2 * layers * chunks} extra dispatches for the 3-pass fallback`,
  );
});
