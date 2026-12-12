// Task 6575: WebGPU Q4_K / Q6_K / Q8_0 decode & prefill inner-loop audit --
// workgroup-staged vec4 activation caching, 2-block super-block unroll, and
// numerical parity against the scalar JS reference across the three target
// topologies.
//
// Covers:
//   * auditQuantInnerLoop() over every (kind x 7-variant) inner loop: the
//     activation is staged in workgroup memory, the body builds vec4<f32>
//     activation loads, all decode variants carry the 2-block super-block
//     unroll, the prefill token loop is dot-only, and every variant stays inside
//     the 16 KiB workgroup / 8 storage-binding budget and lints clean;
//   * structural assertions on the emitted WGSL: the `bi + 1u < n_blocks` unroll
//     with compile-time constant LDS banks is present on the decode kernels and
//     the fused prefill kernel, while the plain prefill tile uses the documented
//     single-bank two-barrier path when the doubled f32 tile would exceed 16 KiB;
//   * numerical parity of the staged / unrolled accumulation order
//     (dotBlockWord, which mirrors the WGSL lane order) against the scalar
//     reference dequantisation (dequantBlockRef) at the exact hidden / FF widths
//     of TinySwallow-1.5B (E=1536, FF=8960 -> 35 odd super-blocks),
//     Qwen3.5-0.8B (E=1024, FF=3584) and Qwen3.5-2B (E=2048, FF=6144);
//   * getOptimizationReport().quantInnerLoopAudit + the getEngineAuditSummary
//     `quant-inner-loop-staging` check are deterministic, JSON-clean and green
//     on all three shipping topologies.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  createWebGpuEngine,
  auditQuantInnerLoop,
  QUANT_INNER_LOOP_KINDS,
  QUANT_INNER_LOOP_VARIANTS,
  dequantBlockRef,
  dotBlockWord,
  QUANT_BLOCKS,
  f32ToF16,
  sumWorkgroupBytes,
  lintWgslHygiene,
  buildMatvecDecode4Wgsl,
  buildMatvecDecodeResidualWgsl,
  buildDecodePackedMatmulWgsl,
  buildDecodeFusedSwiGLUWgsl,
  buildMatmulWgsl,
  buildPackedMatmulWgsl,
  buildFusedSwiGLUWgsl,
} from './game_webgpu_engine.mjs';

globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8, MAP_READ: 16 };
globalThis.GPUMapMode = { READ: 1 };

const KINDS = ['q4k', 'q5k', 'q6k', 'q8_0'];

// ---------------------------------------------------------------------------
// 1. Pure inner-loop audit: shape + budgets.
// ---------------------------------------------------------------------------
test('6575: auditQuantInnerLoop covers 4 kinds x 7 variants and is green', () => {
  const a = auditQuantInnerLoop();
  assert.deepEqual(a.kinds, ['q4k', 'q5k', 'q6k', 'q8_0']);
  assert.deepEqual(a.variants, [
    'decode',
    'decodeResidual',
    'decodePacked',
    'decodeFusedSwiGLU',
    'prefill',
    'prefillPacked',
    'prefillFusedSwiGLU',
  ]);
  assert.equal(a.perVariant.length, KINDS.length * QUANT_INNER_LOOP_VARIANTS.length);
  assert.equal(a.perVariant.length, 28);

  assert.equal(a.lintSkipped, false);
  assert.equal(a.allWithinBudget, true, `budget: ${JSON.stringify(a.perVariant.filter((v) => v.workgroupBytes > 16384 || v.storageBindings > 8))}`);
  assert.equal(a.allLintClean, true, `lint: ${JSON.stringify(a.perVariant.filter((v) => !v.lintClean))}`);
  assert.equal(a.allStaged, true);
  assert.equal(a.ok, true);
  assert.equal(a.decodeUnroll2, true, 'every decode variant must carry the 2-block unroll');

  assert.ok(a.maxWorkgroupBytes <= 16 * 1024, `max workgroup bytes ${a.maxWorkgroupBytes}`);
  assert.ok(a.maxStorageBindings <= 8, `max storage bindings ${a.maxStorageBindings}`);

  for (const v of a.perVariant) {
    const tag = `${v.kind}/${v.variant}`;
    assert.equal(v.workgroupStaged, true, `${tag}: activation must be staged in workgroup memory`);
    assert.ok(v.vec4ActivationLoads > 0, `${tag}: needs vec4<f32> activation loads`);
    assert.ok(v.workgroupBytes <= 16 * 1024, `${tag}: ${v.workgroupBytes} B > 16 KiB`);
    assert.ok(v.storageBindings <= 8, `${tag}: ${v.storageBindings} storage bindings > 8`);
    assert.equal(v.lintClean, true, `${tag}: lintWgslHygiene must be clean`);
    if (v.stage === 'decode') {
      assert.equal(v.unrollFactor, 2, `${tag}: decode must unroll the block loop by 2`);
    } else {
      assert.equal(v.tokenLoopDotOnly, true, `${tag}: prefill token loop must be dot-only`);
      // The plain / packed prefill tile uses the single-bank path at the default
      // tileM=8 f32 (doubled tile exceeds 16 KiB); the fused tile unrolls by 2.
      if (v.variant === 'prefillFusedSwiGLU') assert.equal(v.unrollFactor, 2, `${tag}: fused prefill unrolls by 2`);
      else assert.equal(v.unrollFactor, 1, `${tag}: plain prefill tile is single-bank at tileM=8 f32`);
    }
  }
});

test('6575: emitted WGSL structurally stages vec4 activations and unrolls by 2', () => {
  const variants = [
    ['decode', (k, o) => buildMatvecDecode4Wgsl(k, o)],
    ['decodeResidual', (k, o) => buildMatvecDecodeResidualWgsl(k, o)],
    ['decodePacked', (k, o) => buildDecodePackedMatmulWgsl(k, o)],
    ['decodeFusedSwiGLU', (k, o) => buildDecodeFusedSwiGLUWgsl(k, o)],
    ['prefill', (k, o) => buildMatmulWgsl(k, o)],
    ['prefillPacked', (k, o) => buildPackedMatmulWgsl(k, o)],
    ['prefillFusedSwiGLU', (k, o) => buildFusedSwiGLUWgsl(k, o)],
  ];
  for (const kind of KINDS) {
    for (const [name, build] of variants) {
      const src = build(kind);
      const tag = `${kind}/${name}`;
      assert.match(src, /var<workgroup>\s+xs(?:_tile)?\s*:\s*array</, `${tag}: workgroup activation stage`);
      assert.ok((src.match(/vec4<f32>\(/g) || []).length > 0, `${tag}: vec4 activation loads`);
      // Exactly one workgroupBarrier per block in the unrolled path; the
      // single-bank prefill path has the two-step barrier pair instead.
      if (name !== 'prefill' && name !== 'prefillPacked') {
        assert.match(src, /for \(var bi: u32 = 0u; bi \+ 1u < n_blocks; bi = bi \+ 2u\)/, `${tag}: 2-block unroll`);
        assert.match(src, /if \(\(n_blocks & 1u\) != 0u\)/, `${tag}: odd-block tail`);
        // Task 6800: the bank-1 staging store carries the hoisted per-token tile
        // base (`tbase1`), so the constant bank offset is followed by it.
        assert.match(
          src,
          /xs\[256u \+ lt\]|xs_tile\[1024u \+ (?:tbase1 \+ )?lt\]|xs_tile\[2048u \+ (?:tbase1 \+ )?lt\]/,
          `${tag}: constant bank-1 LDS offset`,
        );
      }
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lintWgslHygiene`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: workgroup bytes`);
    }
  }
});

// ---------------------------------------------------------------------------
// 2. Numerical parity: staged/unrolled accumulation vs scalar reference, at the
//    exact hidden / FF widths of the three target topologies.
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

// Per-row byte stride of one 256-column cached super-block.
const superStride = (kind) => (kind === 'q8_0' ? 272 : QUANT_BLOCKS[kind].bytes);

// Scalar reference: full dequantised row dotted against x.
function refRowDot(kind, buf, rowBase, nbSuper, x) {
  if (kind === 'q8_0') {
    // q8_0 dequantBlockRef returns one 32-element block; a 256-column super-block
    // is eight 34-byte blocks.
    let acc = 0;
    const nBlocks = nbSuper * 8;
    for (let b = 0; b < nBlocks; b++) {
      const deq = dequantBlockRef('q8_0', buf, rowBase + b * 34);
      for (let i = 0; i < 32; i++) acc += deq[i] * x[b * 32 + i];
    }
    return acc;
  }
  const stride = superStride(kind);
  let acc = 0;
  for (let b = 0; b < nbSuper; b++) {
    const deq = dequantBlockRef(kind, buf, rowBase + b * stride);
    for (let i = 0; i < 256; i++) acc += deq[i] * x[b * 256 + i];
  }
  return acc;
}

// Sum of |dequant * x| over a row, for relative-error normalisation.
function rowAbsScale(kind, buf, rowBase, nbSuper, x) {
  if (kind === 'q8_0') {
    let s = 0;
    const nBlocks = nbSuper * 8;
    for (let b = 0; b < nBlocks; b++) {
      const deq = dequantBlockRef('q8_0', buf, rowBase + b * 34);
      for (let i = 0; i < 32; i++) s += Math.abs(deq[i] * x[b * 32 + i]);
    }
    return s;
  }
  const stride = superStride(kind);
  let s = 0;
  for (let b = 0; b < nbSuper; b++) {
    const deq = dequantBlockRef(kind, buf, rowBase + b * stride);
    for (let i = 0; i < 256; i++) s += Math.abs(deq[i] * x[b * 256 + i]);
  }
  return s;
}

// Staged / unrolled mirror: dotBlockWord sums in the exact WGSL lane order
// (32 lanes x two vec4 per 256-column block), i.e. the 2-block unrolled
// super-block accumulation the kernels emit.
function stagedRowDot(kind, buf, rowBase, nbSuper, x) {
  if (kind === 'q8_0') return dotBlockWord('q8_0', buf, rowBase, x, nbSuper * 8);
  const stride = superStride(kind);
  let acc = 0;
  for (let b = 0; b < nbSuper; b++) {
    acc += dotBlockWord(kind, buf, rowBase + b * stride, x.subarray(b * 256, (b + 1) * 256), 1);
  }
  return acc;
}

const TOPOLOGIES = [
  { label: 'TinySwallow-1.5B', widths: [1536, 8960] }, // 6, 35 (odd) super-blocks
  { label: 'Qwen3.5-0.8B', widths: [1024, 3584] }, // 4, 14
  { label: 'Qwen3.5-2B', widths: [2048, 6144] }, // 8, 24
];

test('6575: staged vec4 accumulation matches the scalar reference on all 3 topologies', () => {
  for (const topo of TOPOLOGIES) {
    for (const width of topo.widths) {
      assert.equal(width % 256, 0, `${topo.label}: width ${width} must be 256-aligned`);
      const nbSuper = width / 256;
      for (const kind of KINDS) {
        const rows = 4;
        const blocksPerRow = kind === 'q8_0' ? nbSuper * 8 : nbSuper;
        const rng = lcg(0x6575 ^ (width * 7) ^ (kind.length << 8));
        const buf = makeBlockBuf(kind, rng, rows * blocksPerRow);
        const x = new Float32Array(width);
        for (let i = 0; i < width; i++) x[i] = rng() * 2 - 1;
        const stride = superStride(kind);
        for (let r = 0; r < rows; r++) {
          const rowBase = r * nbSuper * stride;
          const staged = stagedRowDot(kind, buf, rowBase, nbSuper, x);
          const ref = refRowDot(kind, buf, rowBase, nbSuper, x);
          const scale = rowAbsScale(kind, buf, rowBase, nbSuper, x);
          const err = Math.abs(staged - ref) / Math.max(1e-9, scale);
          assert.ok(
            err <= 1e-5,
            `${topo.label} width=${width} nbSuper=${nbSuper} ${kind} row=${r}: rel err ${err}`,
          );
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 3. getOptimizationReport telemetry + audit check on the three topologies.
// ---------------------------------------------------------------------------
function makeMockDevice() {
  const stats = { submits: 0, buffers: [] };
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
    stats.buffers.push(buf);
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
    queue: { writeBuffer() {}, submit() { stats.submits += 1; } },
  };
  return { device, stats };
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

test('6575: report telemetry + audit check are green on all 3 shipping topologies', async () => {
  const configs = [
    ['TinySwallow-1.5B', tinySwallowCfg()],
    ['Qwen3.5-0.8B', qwen35Cfg(32, 96)],
    ['Qwen3.5-2B', qwen35Cfg(64, 160)],
  ];
  for (const [label, cfg] of configs) {
    const { device } = makeMockDevice();
    const engine = await withMockGpu(device, () =>
      createWebGpuEngine(makeFakeWasm(), buildManifest(cfg), undefined),
    );
    const r1 = engine.getOptimizationReport();
    const r2 = engine.getOptimizationReport();
    const q = r1.quantInnerLoopAudit;
    assert.ok(q, `${label}: quantInnerLoopAudit missing`);
    assert.deepEqual(q, r2.quantInnerLoopAudit, `${label}: audit must be deterministic`);
    assert.deepEqual(JSON.parse(JSON.stringify(q)), q, `${label}: audit must be JSON-clean`);
    assert.equal(q.ok, true, `${label}: audit must be green`);
    assert.equal(q.lintSkipped, true, `${label}: report uses the hot lint-skipped audit`);
    assert.equal(q.perVariant.length, 28, `${label}: 4 kinds x 7 variants`);
    assert.deepEqual(q.kinds, ['q4k', 'q5k', 'q6k', 'q8_0'], `${label}: kinds`);

    const audit = engine.getEngineAuditSummary();
    const check = audit.checks.find((c) => c.id === 'quant-inner-loop-staging');
    assert.ok(check, `${label}: quant-inner-loop-staging check missing`);
    assert.equal(check.ok, true, `${label}: quant-inner-loop-staging must pass: ${check.detail}`);
    assert.equal(audit.ok, true, `${label}: audit summary green`);

    engine.destroy();
  }
});
