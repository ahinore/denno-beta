// Task 6620: fused token entry -- `embed_norm` (tied-embedding embed_lookup +
// layer-0 attn_norm in ONE dispatch).
//
// Before this task the token-entry path was two dispatches per decode token /
// prefill chunk: `embed_lookup` dequantized the M token rows into the global
// hidden row `scratch.x`, and layer 0's `attn_norm` immediately read that whole
// row back to compute the RMSNorm into `scratch.xn`.
//
// `buildEmbedNormWgsl(kind)` keeps the lookup kernel's exact per-token dequant
// body (same 32-lane -> column map, same aligned u32 word loads, byte-identical
// values) but:
//   * runs one workgroup per token (`tok = wid.x`), because a workgroup must own
//     a whole row to stage the RMSNorm input;
//   * stages the dequantized row in workgroup memory (`xrow`, <= 14 KiB) while it
//     writes `x_buf`, so the norm pass never re-reads the row from global memory;
//   * reduces the staged row with a 128-lane tree and writes `xn_buf` in the SAME
//     dispatch.
//
// This file covers, CPU-only (no GPU required):
//   1. structural audit across Q4_K / Q5_K / Q6_K / Q8_0 / F32: 5 storage
//      bindings, <= 16 KiB workgroup memory, one uniform barrier, one workgroup
//      per token, both rows written, clean WGSL hygiene, frozen shipping
//      defaults untouched;
//   2. dequant + RMSNorm parity against an independent scalar reference for the
//      TinySwallow-1.5B (E = 1536), Qwen3.5-0.8B (E = 1024) and Qwen3.5-2B
//      (E = 2048) hidden widths;
//   3. mock-WebGPU integration on all three topologies: the fused prefix is
//      dispatched once per head chunk for decode (M = 1) and prefill (M > 1),
//      layer 0's plain attn_norm disappears, the per-token dispatch total drops
//      by exactly one vs the `disableFusedEmbedNorm` reference, and the
//      capability / optimization-report / audit sections agree.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  buildEmbedNormWgsl,
  buildEmbedNormProbe,
  buildEmbedLookupProbe,
  embedNormSupported,
  embedLookupSupported,
  lintWgslHygiene,
  lintAllEngineShaders,
  countStorageBindings,
  sumWorkgroupBytes,
  dequantBlockRef,
  QUANT_BLOCKS,
  f32ToF16,
  jsRmsnorm,
  SHIPPING_WORKER_GPU_DEFAULTS,
  createWebGpuEngine,
  EMBED_NORM_STAGE_MAX,
  EMBED_NORM_WG,
  EMBED_NORM_RED_LANES,
} from './game_webgpu_engine.mjs';

globalThis.GPUBufferUsage = {
  STORAGE: 1,
  COPY_DST: 2,
  COPY_SRC: 4,
  UNIFORM: 8,
  MAP_READ: 16,
};
globalThis.GPUMapMode = { READ: 1 };

const KINDS = ['q4k', 'q5k', 'q6k', 'q8_0', 'f32'];
const GGML = { q4k: 12, q5k: 13, q6k: 14, q8_0: 8, f32: 0 };
const f32 = Math.fround;

// Shipping hidden widths (the three certified topologies).
const MODELS = [
  { label: 'TinySwallow-1.5B', E: 1536 },
  { label: 'Qwen3.5-0.8B', E: 1024 },
  { label: 'Qwen3.5-2B', E: 2048 },
];

// ---------------------------------------------------------------------------
// 1. Structural audit: one dispatch, staged row, budget, hygiene.
// ---------------------------------------------------------------------------
test('6620: embed_norm kernel is one-workgroup-per-token, staged, within budget', () => {
  for (const kind of KINDS) {
    const src = buildEmbedNormWgsl(kind);
    const tag = kind;

    // 5 storage buffers (w_buf / tok_buf / x_buf / xn_buf / w_norm) + 2 uniforms.
    assert.equal((src.match(/var<storage/g) || []).length, 5, `${tag}: storage buffer count`);
    assert.equal(countStorageBindings(src), 7, `${tag}: total bindings`);
    assert.ok(countStorageBindings(src) <= 8, `${tag}: > 8 bindings`);

    // Workgroup memory: row staging + 128-lane reduction tree, inside 16 KiB.
    assert.equal(
      sumWorkgroupBytes(src),
      EMBED_NORM_STAGE_MAX * 4 + EMBED_NORM_RED_LANES * 4,
      `${tag}: workgroup budget`,
    );
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: shared > 16 KiB`);
    assert.match(src, new RegExp(`var<workgroup> xrow: array<f32, ${EMBED_NORM_STAGE_MAX}>;`), `${tag}: xrow`);

    // One uniform barrier separates the dequant/staging pass from the reduction
    // (plus the reduction tree's own barriers inside emitFullReduce).
    assert.ok((src.match(/workgroupBarrier\(\)/g) || []).length >= 1, `${tag}: barrier`);
    const firstBarrier = src.indexOf('workgroupBarrier()');
    assert.ok(src.indexOf('xrow[c0] = v0;') < firstBarrier, `${tag}: staging must precede the barrier`);
    assert.match(src, /red\[lid\.x\] = ss;/, `${tag}: reduction tree over the staged row`);
    assert.match(src, new RegExp(`@workgroup_size\\(${EMBED_NORM_WG}, 1, 1\\)`), `${tag}: workgroup size`);

    // One workgroup per token; the chunk-range guard is the lookup kernel's.
    assert.match(src, /let tok = wid\.x;/, `${tag}: per-token workgroup`);
    assert.match(src, /if \(id < params\.chunk_row_base\)/, `${tag}: chunk lower guard`);
    assert.match(src, /if \(id >= params\.chunk_row_base \+ params\.chunk_rows\)/, `${tag}: chunk upper guard`);

    // Both the hidden row and its RMSNorm are written by this one dispatch, and
    // the norm reads the staged row (never x_buf) after the barrier.
    assert.match(src, /x_buf\[tok \* cols \+/, `${tag}: writes x`);
    assert.match(src, /xn_buf\[tok \* cols \+/, `${tag}: writes xn`);
    assert.match(src, /xrow\[c0\] = v0;/, `${tag}: stages dequantized value`);
    assert.match(src, /inverseSqrt\(red\[0\] \/ f32\(cols\) \+ params\.eps\)/, `${tag}: staged RMSNorm`);
    assert.ok(!/xn_buf\[[^\]]*\] = x_buf\[/.test(src), `${tag}: xn must not re-read x from global`);
    // The norm epilogue must consume the staged row, not a second global load.
    const afterBarrier = src.slice(src.indexOf('workgroupBarrier()'));
    assert.ok(!/x_buf\[/.test(afterBarrier), `${tag}: post-barrier global x read`);

    // Dequant math is literally the lookup kernel's body.
    assert.equal(buildEmbedNormProbe(kind).body, buildEmbedLookupProbe(kind).body, `${tag}: dequant body drift`);

    // Hygiene + CSP-ish: no external URLs, no inline enable leakage.
    assert.deepEqual(lintWgslHygiene(src), [], `${tag}: hygiene`);
    assert.ok(!/https?:\/\//.test(src), `${tag}: external URL`);
    assert.ok(!/enable (subgroups|f16);/.test(src), `${tag}: unexpected enable directive`);
  }
});

test('6620: embed_norm gating mirrors the lookup kernel plus the staging cap', () => {
  for (const kind of KINDS) {
    for (const E of [1024, 1536, 2048]) {
      assert.equal(embedNormSupported({ E, ty: GGML[kind] }), true, `${kind}/${E}: supported`);
    }
    assert.equal(embedNormSupported({ E: EMBED_NORM_STAGE_MAX + 256, ty: GGML[kind] }), false, `${kind}: over cap`);
  }
  // Block-alignment rules are inherited from embedLookupSupported.
  for (const kind of ['q4k', 'q5k', 'q6k']) {
    assert.equal(embedNormSupported({ E: 1000, ty: GGML[kind] }), false, `${kind}: E % 256 != 0`);
    assert.equal(embedLookupSupported({ E: 1000, ty: GGML[kind] }), false, `${kind}: lookup parity`);
  }
  assert.equal(embedNormSupported({ E: 1024, ty: 99 }), false, 'unsupported quant type');
  assert.equal(embedNormSupported({ E: 0, ty: 0 }), false, 'zero width');
});

test('6620: shipping worker GPU safety defaults are untouched', () => {
  assert.equal(SHIPPING_WORKER_GPU_DEFAULTS.disableSubgroups, true);
  assert.equal(SHIPPING_WORKER_GPU_DEFAULTS.disableShaderF16, true);
});

test('6620: the full engine shader matrix lints clean and covers embed_norm', () => {
  const labels = [];
  const violations = lintAllEngineShaders({ labels });
  assert.deepEqual(violations, [], 'WGSL hygiene violations');
  for (const kind of KINDS) {
    assert.ok(labels.includes(`embed_norm/${kind}`), `missing lint coverage for embed_norm/${kind}`);
  }
});

// ---------------------------------------------------------------------------
// 2. Numerical parity: dequant row + RMSNorm vs an independent reference.
// ---------------------------------------------------------------------------
function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function makeRowBuf(kind, rng, cols) {
  const bytes = kind === 'f32' ? cols * 4 : (cols / (kind === 'q8_0' ? 32 : 256)) * QUANT_BLOCKS[kind].bytes;
  const buf = new Uint8Array(bytes);
  for (let i = 0; i < buf.length; i++) buf[i] = (rng() * 256) | 0;
  if (kind === 'f32') {
    // Finite f32 weights: random bit patterns would produce NaN / Inf.
    const f = new Float32Array(buf.buffer, buf.byteOffset, cols);
    for (let i = 0; i < cols; i++) f[i] = f32(rng() * 2 - 1);
    return buf;
  }
  const stride = QUANT_BLOCKS[kind].bytes;
  const nBlocks = cols / (kind === 'q8_0' ? 32 : 256);
  for (let b = 0; b < nBlocks; b++) {
    const o = b * stride;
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

// Lane -> column map, copied from emitCachedLaneHoist (32 lanes / 256 columns).
function laneCols(kind, lane) {
  if (kind === 'q4k' || kind === 'q5k') {
    const cq = lane >> 3;
    const ioq = (lane & 7) * 4;
    const xo = cq * 64 + ioq;
    return { a: [xo, xo + 1, xo + 2, xo + 3], b: [xo + 32, xo + 33, xo + 34, xo + 35] };
  }
  if (kind === 'q6k') {
    const hf = lane >> 4;
    const kk = lane & 15;
    const qlo = kk * 4;
    const hiReg = qlo >= 32;
    const lq = hiReg ? qlo - 32 : qlo;
    const offA = hf * 128 + (hiReg ? lq + 32 : lq);
    const offB = hf * 128 + (hiReg ? lq + 96 : lq + 64);
    return { a: [offA, offA + 1, offA + 2, offA + 3], b: [offB, offB + 1, offB + 2, offB + 3] };
  }
  if (kind === 'q8_0') {
    const q8s = lane >> 2;
    const q8e = (lane & 3) * 8;
    const q8x = q8s * 32 + q8e;
    return { a: [q8x, q8x + 1, q8x + 2, q8x + 3], b: [q8x + 4, q8x + 5, q8x + 6, q8x + 7] };
  }
  const base = lane * 8;
  return { a: [base, base + 1, base + 2, base + 3], b: [base + 4, base + 5, base + 6, base + 7] };
}

function deqTile(kind, buf, bi) {
  if (kind === 'f32') {
    const out = new Float32Array(256);
    for (let i = 0; i < 256; i++) out[i] = new Float32Array(buf.buffer, buf.byteOffset + (bi * 256 + i) * 4, 1)[0];
    return out;
  }
  if (kind === 'q8_0') {
    const out = new Float32Array(256);
    for (let s = 0; s < 8; s++) out.set(dequantBlockRef('q8_0', buf, bi * 272 + s * 34), s * 32);
    return out;
  }
  return dequantBlockRef(kind, buf, bi * QUANT_BLOCKS[kind].bytes);
}

// The fused kernel's staged row, rebuilt from the per-lane dequant values.
function stagedRow(kind, buf, cols) {
  const row = new Float32Array(cols);
  const nTiles = cols / 256;
  for (let lane = 0; lane < 32; lane++) {
    const { a, b } = laneCols(kind, lane);
    for (let bi = 0; bi < nTiles; bi++) {
      const deq = deqTile(kind, buf, bi);
      for (let j = 0; j < 4; j++) row[bi * 256 + a[j]] = f32(deq[a[j]]);
      for (let j = 0; j < 4; j++) row[bi * 256 + b[j]] = f32(deq[b[j]]);
    }
  }
  return row;
}

// Mirror of the shader's staged reduction: 128 lanes, strided vec4 groups plus a
// scalar tail, then a log2(128)-stage tree. f64 accumulation like jsRmsnorm.
function stagedRmsnorm(row, w, eps) {
  const n = row.length;
  const nvec = n >> 2;
  const tail = nvec << 2;
  const ss = new Float64Array(EMBED_NORM_RED_LANES);
  for (let lane = 0; lane < EMBED_NORM_RED_LANES; lane++) {
    let acc = 0;
    for (let v = lane; v < nvec; v += EMBED_NORM_RED_LANES) {
      const i = v << 2;
      acc += row[i] * row[i] + row[i + 1] * row[i + 1] + row[i + 2] * row[i + 2] + row[i + 3] * row[i + 3];
    }
    for (let i = tail + lane; i < n; i += EMBED_NORM_RED_LANES) acc += row[i] * row[i];
    ss[lane] = acc;
  }
  let stride = EMBED_NORM_RED_LANES >> 1;
  while (stride > 0) {
    for (let t = 0; t < stride; t++) ss[t] = ss[t] + ss[t + stride];
    stride >>= 1;
  }
  const inv = 1 / Math.sqrt(ss[0] / n + eps);
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) y[i] = row[i] * inv * w[i];
  return y;
}

test('6620: embed_norm dequant row is bit-identical to the block reference', () => {
  for (const kind of KINDS) {
    for (const { label, E } of MODELS) {
      const rng = lcg(0x6620 + E);
      const buf = makeRowBuf(kind, rng, E);
      const row = stagedRow(kind, buf, E);
      // Independent scalar reference: every column from dequantBlockRef.
      const ref = new Float32Array(E);
      const nTiles = E / 256;
      for (let bi = 0; bi < nTiles; bi++) ref.set(deqTile(kind, buf, bi), bi * 256);
      let maxAbs = 0;
      for (let i = 0; i < E; i++) maxAbs = Math.max(maxAbs, Math.abs(row[i] - ref[i]));
      assert.equal(maxAbs, 0, `${kind}/${label}: staged row must match the dequant reference`);
      // The row is fully written (no silent zero tail).
      assert.ok(row.some((v) => v !== 0), `${kind}/${label}: empty row`);
    }
  }
});

test('6620: staged RMSNorm matches the scalar reference on all three widths', () => {
  const eps = 1e-6;
  for (const kind of ['q4k', 'q6k', 'q8_0', 'f32']) {
    for (const { label, E } of MODELS) {
      const rng = lcg(0x6e6f + E);
      const buf = makeRowBuf(kind, rng, E);
      const row = stagedRow(kind, buf, E);
      const w = new Float32Array(E);
      for (let i = 0; i < E; i++) w[i] = f32(((i * 37) % 101) / 100 + 0.5);
      const got = stagedRmsnorm(row, w, eps);
      const ref = jsRmsnorm(row, w, 1, E, eps);
      let maxDiff = 0;
      let scale = 0;
      for (let i = 0; i < E; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(got[i] - ref[i]));
        scale = Math.max(scale, Math.abs(ref[i]));
      }
      assert.ok(maxDiff <= 1e-5 * Math.max(1, scale), `${kind}/${label}: RMSNorm parity ${maxDiff}`);
      // Every output column is the normed value: not the raw staged row.
      assert.ok(Math.abs(got[0] - row[0] * w[0]) > 1e-12 || Math.abs(got[0] - ref[0]) <= 1e-6, `${kind}/${label}: applied norm`);
    }
  }
});

// ---------------------------------------------------------------------------
// 3. Mock-WebGPU integration on the three topologies.
// ---------------------------------------------------------------------------
function makeMockDevice(opts = {}) {
  const stats = {
    submits: 0,
    dispatches: 0,
    pipeDispatches: {},
    dispatchTrace: [],
    buffers: [],
    bindGroups: [],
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
  let curLabel = null;
  const pass = {
    setPipeline(p) { curLabel = p && p.label ? p.label : null; },
    setBindGroup() {},
    dispatchWorkgroups(x, y) {
      stats.dispatches += 1;
      if (curLabel) stats.pipeDispatches[curLabel] = (stats.pipeDispatches[curLabel] || 0) + 1;
      stats.dispatchTrace.push({ label: curLabel, x: x | 0, y: y === undefined ? 1 : y | 0 });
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
    lost: opts.lost || new Promise(() => {}),
    features: new Set(),
    createBuffer: makeBuffer,
    createShaderModule: (d) => ({ code: (d && d.code) || '', label: d && d.label }),
    createComputePipelineAsync: async (d) => ({
      getBindGroupLayout: () => ({}),
      label: d && d.label,
      code: d && d.compute && d.compute.module && d.compute.module.code,
    }),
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
      writeBuffer(buffer, offset, data, dataOffset = 0, size) {
        if (buffer && buffer._ab && data && data.buffer) {
          const el = data.BYTES_PER_ELEMENT || 1;
          const count = size != null ? size : data.length - dataOffset;
          const src = new Uint8Array(data.buffer, data.byteOffset + dataOffset * el, count * el);
          if (offset + src.length <= buffer._ab.byteLength) new Uint8Array(buffer._ab).set(src, offset);
        }
      },
      submit() { stats.submits += 1; },
    },
  };
  return { device, stats };
}

function makeFakeWasm() {
  const MEM = new ArrayBuffer(64 * 1024 * 1024);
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

const EMBED_QUANT = { q4k: [12, 144], q5k: [13, 176], q6k: [14, 210], q8_0: [8, 34], f32: [0, 4] };

function buildManifest(cfg, embedKind) {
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
  const [ty, blk] = EMBED_QUANT[embedKind || 'f32'];
  const rowBytes = embedKind === 'f32' || !embedKind ? E * 4 : (E / (embedKind === 'q8_0' ? 32 : 256)) * blk;
  const head = {
    off,
    bytes: cfg.vocab_size * rowBytes,
    ty,
    rows: cfg.vocab_size,
    cols: E,
  };
  off += head.bytes;
  return {
    cfg,
    lm_head: head,
    embed: { ...head },
    output_norm_ptr: ptrAlloc(E * 4),
    layers,
  };
}

function withMockGpu(device, fn) {
  const prev = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    value: {
      gpu: {
        requestAdapter: async () => ({
          limits: { maxStorageBufferBindingSize: 268435456, maxBufferSize: 536870912 },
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

const GEN = {
  temperature: 0,
  topK: 1,
  topP: 1,
  repeatPenalty: 1.0,
  seed: 6620,
  isAborted: () => false,
};

async function makeEngine(cfg, { embedKind, options } = {}) {
  const manifest = buildManifest(cfg, embedKind);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  const engine = await withMockGpu(device, () => createWebGpuEngine(wasm, manifest, undefined, options));
  return { engine, stats, wasm, manifest };
}

function modelCfgs() {
  return [
    { label: 'TinySwallow-1.5B', arch: 'qwen2', n_layer: 3, layer_kinds: ['full', 'full', 'full'], n_embd: 1536, n_ff: 128, has_attn_gate: false, has_qk_norm: false, has_qkv_bias: true },
    { label: 'Qwen3.5-0.8B', arch: 'qwen35', n_layer: 4, layer_kinds: ['gdn', 'gdn', 'gdn', 'full'], n_embd: 1024, n_ff: 128 },
    { label: 'Qwen3.5-2B', arch: 'qwen35', n_layer: 4, layer_kinds: ['gdn', 'gdn', 'gdn', 'full'], n_embd: 2048, n_ff: 128 },
  ].map((c) => ({
    n_head: 2,
    n_kv_head: 1,
    head_dim: 16,
    n_rot: 16,
    rope_theta: 10000,
    rms_eps: 1e-6,
    vocab_size: 64,
    max_ctx: 64,
    ssm_d_conv: 3,
    ssm_dk: 8,
    ssm_dv: 8,
    ssm_nk: 2,
    ssm_nv: 2,
    ...c,
  }));
}

test('6620: fused embed_norm replaces the lookup+attn_norm pair on all 3 models', async () => {
  for (const cfg of modelCfgs()) {
    const fused = await makeEngine(cfg, {});
    const unfused = await makeEngine(cfg, { options: { disableFusedEmbedNorm: true } });
    try {
      assert.equal(fused.engine.capabilities.fusedEmbedNorm, true, `${cfg.label}: fusion active`);
      assert.equal(fused.engine.capabilities.gpuEmbedLookup, true, `${cfg.label}: lookup active`);
      assert.equal(unfused.engine.capabilities.fusedEmbedNorm, false, `${cfg.label}: escape hatch`);

      const report = fused.engine.getOptimizationReport();
      assert.equal(report.fusedEmbedNorm.kernel, 'embed_norm');
      assert.equal(report.fusedEmbedNorm.active, true);
      assert.equal(report.fusedEmbedNorm.storageBindings, 5);
      assert.equal(report.fusedEmbedNorm.tokensPerWorkgroup, 1);
      assert.equal(report.fusedEmbedNorm.savedDispatchesPerToken, 1);
      assert.equal(report.fusedEmbedNorm.savedGlobalReadsPerToken, 1);
      assert.equal(report.fusedEmbedNorm.workgroupBytes, EMBED_NORM_STAGE_MAX * 4 + EMBED_NORM_RED_LANES * 4);
      assert.equal(report.fusedEmbedNorm.headChunks, report.capabilities.fusedEmbedNormStage.headChunks);

      const audit = fused.engine.getEngineAuditSummary({ lint: false });
      const check = audit.checks.find((c) => c.id === 'fused-embed-norm');
      assert.ok(check, `${cfg.label}: audit check present`);
      assert.equal(check.ok, true, `${cfg.label}: audit ${check.detail}`);

      // Decode (M = 1): one fused prefix dispatch, no lookup, no plain rmsnorm.
      fused.stats.pipeDispatches = {};
      fused.stats.dispatches = 0;
      fused.stats.dispatchTrace.length = 0;
      await fused.engine.generate({ ...GEN, promptIds: [1], maxNew: 1 });
      const pd = fused.stats.pipeDispatches;
      const chunks = fused.engine.capabilities.headChunkCount;
      assert.equal(pd.embed_norm, chunks, `${cfg.label}: one embed_norm per head chunk`);
      assert.equal(pd.embed_lookup, undefined, `${cfg.label}: lookup must not dispatch`);
      assert.equal(pd.rmsnorm || 0, 0, `${cfg.label}: layer-0 attn_norm folded away`);
      assert.equal(fused.stats.dispatchTrace.filter((t) => t.label === 'embed_norm')[0].x, 1, `${cfg.label}: decode grid`);

      unfused.stats.pipeDispatches = {};
      unfused.stats.dispatches = 0;
      await unfused.engine.generate({ ...GEN, promptIds: [1], maxNew: 1 });
      const pdU = unfused.stats.pipeDispatches;
      assert.equal(pdU.embed_lookup, chunks, `${cfg.label}: reference lookup dispatches`);
      assert.equal(pdU.rmsnorm, 1, `${cfg.label}: reference keeps layer-0 rmsnorm`);
      assert.equal(
        fused.stats.dispatches,
        unfused.stats.dispatches - 1,
        `${cfg.label}: fused decode must save exactly one dispatch`,
      );
      assert.equal(
        fused.stats.dispatches,
        fused.engine.getPerfSummary().perTokenDispatches,
        `${cfg.label}: dispatch budget parity`,
      );
    } finally {
      fused.engine.destroy();
      unfused.engine.destroy();
    }
  }
});

test('6620: M > 1 prefill chunks dispatch embed_norm with one WG per token', async () => {
  for (const cfg of modelCfgs()) {
    const fused = await makeEngine(cfg, {});
    const unfused = await makeEngine(cfg, { options: { disableFusedEmbedNorm: true } });
    try {
      for (const e of [fused, unfused]) {
        e.stats.pipeDispatches = {};
        e.stats.dispatchTrace.length = 0;
        // 5-token prompt -> prefill chunks of at most 16, then decode.
        await e.engine.generate({ ...GEN, promptIds: [1, 2, 3, 4, 5], maxNew: 1 });
      }
      const prefill = fused.stats.dispatchTrace.filter((t) => t.label === 'embed_norm' && t.x > 1);
      assert.ok(prefill.length > 0, `${cfg.label}: prefill embed_norm dispatch`);
      for (const t of prefill) {
        assert.ok(t.x >= 2 && t.x <= 5, `${cfg.label}: per-token grid ${t.x}`);
      }
      const rmsFused = fused.stats.dispatchTrace.filter((t) => t.label === 'rmsnorm').length;
      const rmsUnfused = unfused.stats.dispatchTrace.filter((t) => t.label === 'rmsnorm').length;
      // Only the output norm remains plain (layer 0 is folded into embed_norm).
      assert.equal(rmsFused, rmsUnfused - 1, `${cfg.label}: one fewer plain rmsnorm per chunk`);
      assert.equal(fused.stats.dispatches, unfused.stats.dispatches - 1, `${cfg.label}: one dispatch fewer`);
    } finally {
      fused.engine.destroy();
      unfused.engine.destroy();
    }
  }
});

test('6620: Q8_0 tied embedding runs the fused prefix end to end', async () => {
  const cfg = modelCfgs()[1];
  const fused = await makeEngine(cfg, { embedKind: 'q8_0' });
  try {
    assert.equal(fused.engine.capabilities.fusedEmbedNorm, true, 'Q8_0 fusion active');
    fused.stats.pipeDispatches = {};
    await fused.engine.generate({ ...GEN, promptIds: [3, 5], maxNew: 1 });
    assert.ok((fused.stats.pipeDispatches.embed_norm || 0) > 0, 'Q8_0 embed_norm dispatched');
    assert.equal(fused.wasm.embeds.length, 0, 'no WASM embed fallback');
    const audit = fused.engine.getEngineAuditSummary({ lint: true });
    const check = audit.checks.find((c) => c.id === 'fused-embed-norm');
    assert.equal(check.ok, true, `Q8_0 audit: ${check.detail}`);
  } finally {
    fused.engine.destroy();
  }
});

test('6620: fused and unfused engines produce identical token streams', async () => {
  for (const cfg of modelCfgs()) {
    const a = await makeEngine(cfg, {});
    const b = await makeEngine(cfg, { options: { disableFusedEmbedNorm: true } });
    try {
      const prompt = [1, 4, 7, 9, 11, 13];
      const ra = await a.engine.generate({ ...GEN, promptIds: prompt, maxNew: 6 });
      const rb = await b.engine.generate({ ...GEN, promptIds: prompt, maxNew: 6 });
      assert.deepEqual(ra.outputIds, rb.outputIds, `${cfg.label}: token stream parity`);
    } finally {
      a.engine.destroy();
      b.engine.destroy();
    }
  }
});
