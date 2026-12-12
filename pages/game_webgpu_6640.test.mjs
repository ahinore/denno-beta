// Task 6640: Q5_K / Q6_K single-token decode MatVec + fused-SwiGLU throughput
// audit and parity for the TinySwallow-1.5B decode hot path.
//
// What changed (see emitCachedBlock / emitCachedLaneHoist / emitEmbedBlock):
//   * Q5_K is now part of QUANT_INNER_LOOP_KINDS, so the inner-loop audit covers
//     its decode MatVec / residual / packed / fused-SwiGLU variants (previously
//     only q4k / q6k / q8_0 were audited).
//   * The Q5_K 5th-bit (`qh`) extraction no longer issues two 8-way
//     `select(0u, 16u, ...)` masks per block. The lane's bit position
//     (cq*2 for the low nibble, cq*2+1 for the high) is hoisted once as
//     `q5sh = cq * 2u`, and each weight is recovered with a right shift + mask
//     shifted back into the 16s place: `(hw >> (t*8 + q5sh)) & 1u << 4u`. This
//     removes the compare + select per weight and one hoisted register pair
//     (u1/u2 -> q5sh) with no extra shared memory.
//   * The existing Task 6615 decode ILP (single `unpack2x16float` + dual
//     partial-product accumulators) and Task 6400 2-block constant-bank
//     ping-pong (`bi` / `bi1`) already apply to every cached kind; adding q5k to
//     the audit set proves both are emitted for Q5_K too.
//
// This file covers, CPU-only (no GPU required):
//   1. Exact numerical parity of the word-mapped Q5_K / Q6_K dequant against
//      dequantBlockRef, including an exhaustive 5-bit (0..31) / 6-bit (-32..31)
//      code sweep, negative and positive scales, and multiple blocks.
//   2. Staged/unrolled dot parity at K = 256 / 512 / 1536 / 8960 (odd 35-block
//      FF) against the scalar reference.
//   3. WGSL hygiene + budget across every q5k/q6k shader variant (decode,
//      residual, packed, fused SwiGLU, prefill) and the audit set.
//   4. A strict `layout: 'auto'` pipeline/bind-group exclusivity pass on the
//      TinySwallow-1.5B, Qwen3.5-0.8B and Qwen3.5-2B topologies.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import {
  createWebGpuEngine,
  auditQuantInnerLoop,
  QUANT_INNER_LOOP_KINDS,
  buildMatvecDecode4Wgsl,
  buildMatvecDecodeResidualWgsl,
  buildDecodePackedMatmulWgsl,
  buildDecodeFusedSwiGLUWgsl,
  buildMatmulWgsl,
  buildPackedMatmulWgsl,
  buildFusedSwiGLUWgsl,
  dequantBlockRef,
  dequantBlockWord,
  dotBlockWord,
  lintWgslHygiene,
  countStorageBindings,
  sumWorkgroupBytes,
  QUANT_BLOCKS,
  f32ToF16,
  SHIPPING_WORKER_GPU_DEFAULTS,
} from './game_webgpu_engine.mjs';

globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8, MAP_READ: 16 };
globalThis.GPUMapMode = { READ: 1 };

const KINDS = ['q5k', 'q6k'];
const f32 = Math.fround;

// ---------------------------------------------------------------------------
// Deterministic RNG + block buffer helpers.
// ---------------------------------------------------------------------------
function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function randBuf(kind, rng, blocks) {
  const { bytes } = QUANT_BLOCKS[kind];
  const buf = new Uint8Array(blocks * bytes);
  for (let i = 0; i < buf.length; i++) buf[i] = (rng() * 256) | 0;
  for (let b = 0; b < blocks; b++) {
    const o = b * bytes;
    // Alternate the sign of d so both positive and negative scales are covered.
    const d = f32ToF16((b & 1 ? -1 : 1) * (0.02 + rng() * 0.05));
    buf[o] = d & 0xff;
    buf[o + 1] = d >> 8;
    if (kind === 'q6k') {
      const dd = f32ToF16((b & 1 ? 1 : -1) * (0.01 + rng() * 0.03));
      buf[o + 208] = dd & 0xff;
      buf[o + 209] = dd >> 8;
    } else {
      const dmin = f32ToF16((b & 2 ? -1 : 1) * (0.005 + rng() * 0.02));
      buf[o + 2] = dmin & 0xff;
      buf[o + 3] = dmin >> 8;
    }
  }
  return buf;
}

function writeF16(buf, off, v) {
  const h = f32ToF16(v);
  buf[off] = h & 0xff;
  buf[off + 1] = h >> 8;
}

// Build one Q5_K block whose 256 weights sweep all 5-bit codes 0..31. `group`
// varies the code per 32-value sub-block so every group is distinct.
function makeQ5kSweepBlock(seed = 1) {
  const buf = new Uint8Array(176);
  writeF16(buf, 0, -0.375);
  writeF16(buf, 2, 0.21875);
  // 12 scale/min bytes: low 6 bits used, high bits must be masked away.
  for (let j = 0; j < 12; j++) buf[4 + j] = (((j * 13 + 7) & 0x3f) | (j >= 6 ? 0xc0 : 0)) & 0xff;
  for (let i = 0; i < 32; i++) buf[16 + i] = 0; // qh
  for (let c = 0; c < 4; c++) {
    for (let i = 0; i < 32; i++) {
      const vLow = (i + c * 3 + seed) & 31;
      const vHigh = (i * 5 + c * 7 + seed) & 31;
      buf[48 + c * 32 + i] = (vLow & 0x0f) | ((vHigh & 0x0f) << 4);
      let hb = buf[16 + i];
      if (vLow >> 4) hb |= 1 << (c * 2);
      if (vHigh >> 4) hb |= 1 << (c * 2 + 1);
      buf[16 + i] = hb & 0xff;
    }
  }
  return buf;
}

// Build one Q6_K block whose 256 weights sweep all 6-bit codes -32..31.
function makeQ6kSweepBlock(seed = 1) {
  const buf = new Uint8Array(210);
  writeF16(buf, 208, 0.046875);
  // 8 signed int8 scales, both signs.
  for (let s = 0; s < 8; s++) buf[192 + s] = (s * 37 + 11 + seed) & 0xff;
  for (let i = 0; i < 128; i++) buf[i] = 0;
  for (let i = 0; i < 64; i++) buf[128 + i] = 0;
  for (let half = 0; half < 2; half++) {
    for (let l = 0; l < 32; l++) {
      const v1 = ((half * 128 + l + seed) % 64) - 32;
      const v2 = ((half * 128 + l * 3 + seed) % 64) - 32;
      const v3 = ((half * 128 + l * 5 + seed) % 64) - 32;
      const v4 = ((half * 128 + l * 7 + seed) % 64) - 32;
      const ql0 = half * 64 + l;
      const ql1 = half * 64 + 32 + l;
      const qhI = 128 + half * 32 + l;
      buf[ql0] = ((v1 & 0x0f) | ((v3 & 0x0f) << 4)) & 0xff;
      buf[ql1] = ((v2 & 0x0f) | ((v4 & 0x0f) << 4)) & 0xff;
      buf[qhI] = (((v1 >> 4) & 3) | (((v2 >> 4) & 3) << 2) | (((v3 >> 4) & 3) << 4) | (((v4 >> 4) & 3) << 6)) & 0xff;
    }
  }
  return buf;
}

function relErr(got, ref, scale) {
  return Math.abs(got - ref) / Math.max(1e-9, scale);
}

// ---------------------------------------------------------------------------
// 1. Word-mapped dequant parity: exhaustive code sweep + random blocks.
// ---------------------------------------------------------------------------
test('6640: Q5_K dequant covers all 5-bit codes 0..31 vs dequantBlockRef', () => {
  const buf = makeQ5kSweepBlock(0);
  const word = dequantBlockWord('q5k', buf, 0, 1);
  const ref = dequantBlockRef('q5k', buf, 0);
  assert.equal(word.length, 256);
  for (let i = 0; i < 256; i++) {
    const scale = Math.abs(ref[i]) + 1e-6;
    assert.ok(
      relErr(word[i], ref[i], scale) <= 1e-5,
      `q5k sweep col=${i}: word ${word[i]} vs ref ${ref[i]}`,
    );
  }
  // Sanity: the sweep really exercised the high 5th bit (|value| >= 16 codes).
  assert.ok(ref.some((v) => Math.abs(v) > 0.2), 'q5k sweep did not produce any large weight');
});

test('6640: Q6_K dequant covers all 6-bit codes -32..31 vs dequantBlockRef', () => {
  const buf = makeQ6kSweepBlock(0);
  const word = dequantBlockWord('q6k', buf, 0, 1);
  const ref = dequantBlockRef('q6k', buf, 0);
  assert.equal(word.length, 256);
  for (let i = 0; i < 256; i++) {
    const scale = Math.abs(ref[i]) + 1e-6;
    assert.ok(
      relErr(word[i], ref[i], scale) <= 1e-5,
      `q6k sweep col=${i}: word ${word[i]} vs ref ${ref[i]}`,
    );
  }
  assert.ok(ref.some((v) => v > 0) && ref.some((v) => v < 0), 'q6k sweep must span both signs');
});

test('6640: Q5_K / Q6_K random multi-block dequant parity', () => {
  for (const kind of KINDS) {
    for (const blocks of [1, 3, 7]) {
      const rng = lcg(0x6640 + blocks + kind.length);
      const buf = randBuf(kind, rng, blocks);
      for (let b = 0; b < blocks; b++) {
        const base = b * QUANT_BLOCKS[kind].bytes;
        const word = dequantBlockWord(kind, buf, base, 1);
        const ref = dequantBlockRef(kind, buf, base);
        for (let i = 0; i < 256; i++) {
          const scale = Math.abs(ref[i]) + 1e-6;
          assert.ok(
            relErr(word[i], ref[i], scale) <= 1e-5,
            `${kind} blocks=${blocks} b=${b} col=${i}: ${word[i]} vs ${ref[i]}`,
          );
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 2. Staged / unrolled dot parity at the K sizes that matter for decode.
// ---------------------------------------------------------------------------
function refRowDot(kind, buf, rowBase, nbSuper, x) {
  const stride = QUANT_BLOCKS[kind].bytes;
  let acc = 0;
  for (let b = 0; b < nbSuper; b++) {
    const deq = dequantBlockRef(kind, buf, rowBase + b * stride);
    for (let i = 0; i < 256; i++) acc += deq[i] * x[b * 256 + i];
  }
  return acc;
}

function stagedRowDot(kind, buf, rowBase, nbSuper, x) {
  const stride = QUANT_BLOCKS[kind].bytes;
  let acc = 0;
  for (let b = 0; b < nbSuper; b++) {
    acc += dotBlockWord(kind, buf, rowBase + b * stride, x.subarray(b * 256, (b + 1) * 256), 1);
  }
  return acc;
}

function rowAbsScale(kind, buf, rowBase, nbSuper, x) {
  const stride = QUANT_BLOCKS[kind].bytes;
  let s = 0;
  for (let b = 0; b < nbSuper; b++) {
    const deq = dequantBlockRef(kind, buf, rowBase + b * stride);
    for (let i = 0; i < 256; i++) s += Math.abs(deq[i] * x[b * 256 + i]);
  }
  return s;
}

test('6640: Q5_K / Q6_K staged dot parity at K = 256/512/1536/8960', () => {
  const widths = [256, 512, 1536, 8960];
  for (const width of widths) {
    const nbSuper = width / 256;
    assert.equal(width % 256, 0, `width ${width} must be 256-aligned`);
    for (const kind of KINDS) {
      const rows = 3;
      const rng = lcg(0x6640d ^ (width * 7) ^ (kind.length << 8));
      const buf = randBuf(kind, rng, rows * nbSuper);
      const x = new Float32Array(width);
      for (let i = 0; i < width; i++) x[i] = rng() * 2 - 1;
      const stride = QUANT_BLOCKS[kind].bytes;
      for (let r = 0; r < rows; r++) {
        const rowBase = r * nbSuper * stride;
        const staged = stagedRowDot(kind, buf, rowBase, nbSuper, x);
        const ref = refRowDot(kind, buf, rowBase, nbSuper, x);
        const scale = rowAbsScale(kind, buf, rowBase, nbSuper, x);
        assert.ok(
          relErr(staged, ref, scale) <= 1e-5,
          `${kind} K=${width} nbSuper=${nbSuper} row=${r}: ${staged} vs ${ref}`,
        );
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 3. Structural: Q5_K 5th-bit extraction uses shift/mask, not select; hygiene
//    and budget across every shader variant.
// ---------------------------------------------------------------------------
const VARIANTS = [
  ['decode', (k, o) => buildMatvecDecode4Wgsl(k, o)],
  ['decodeResidual', (k, o) => buildMatvecDecodeResidualWgsl(k, o)],
  ['decodePacked', (k, o) => buildDecodePackedMatmulWgsl(k, o)],
  ['decodeFusedSwiGLU', (k, o) => buildDecodeFusedSwiGLUWgsl(k, o)],
  ['prefill', (k, o) => buildMatmulWgsl(k, o)],
  ['prefillPacked', (k, o) => buildPackedMatmulWgsl(k, o)],
  ['prefillFusedSwiGLU', (k, o) => buildFusedSwiGLUWgsl(k, o)],
];

test('6640: Q5_K drops the 8-way select() 5th-bit masks for shift/mask', () => {
  for (const [name, build] of VARIANTS) {
    const src = build('q5k');
    assert.ok(!/select\(0u, 16u/.test(src), `${name}: stale select(0u,16u) 5th-bit mask`);
    assert.match(src, /let q5sh\w* = cq\w* \* 2u;/, `${name}: missing hoisted q5sh`);
    // Task 6690 folds the qh shift into a pre-shifted word for the decode
    // MatVec (`(h5 >> k) & 16u`); every other variant keeps `& 1u) << 4u`.
    assert.ok(
      /& 1u\) << 4u/.test(src) || /& 16u\)/.test(src),
      `${name}: missing shift/mask 5th-bit extraction`,
    );
  }
});

test('6640: every q5k/q6k variant lints clean and stays within budget', () => {
  for (const kind of KINDS) {
    for (const [name, build] of VARIANTS) {
      for (const opts of [
        {},
        { shaderF16: true },
        { subgroups: true, subgroupSize: 16 },
        { subgroups: true, subgroupSize: 32 },
      ]) {
        const src = build(kind, opts);
        const tag = `${kind}/${name}/${JSON.stringify(opts)}`;
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lintWgslHygiene`);
        assert.ok(countStorageBindings(src) <= 8, `${tag}: ${countStorageBindings(src)} storage bindings > 8`);
        assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: ${sumWorkgroupBytes(src)} B > 16 KiB`);
        if (name.startsWith('decode')) {
          assert.match(src, /for \(var bi: u32 = 0u; bi \+ 1u < n_blocks; bi = bi \+ 2u\)/, `${tag}: 2-block unroll`);
          assert.match(src, /if \(\(n_blocks & 1u\) != 0u\)/, `${tag}: odd-block tail`);
        }
      }
    }
  }
});

test('6640: auditQuantInnerLoop includes q5k and is green (4 kinds x 7 variants)', () => {
  const a = auditQuantInnerLoop();
  assert.ok(QUANT_INNER_LOOP_KINDS.includes('q5k'), 'QUANT_INNER_LOOP_KINDS must include q5k');
  assert.deepEqual(a.kinds, ['q4k', 'q5k', 'q6k', 'q8_0']);
  assert.equal(a.perVariant.length, 28);
  assert.equal(a.ok, true);
  assert.equal(a.allLintClean, true);
  assert.equal(a.decodeUnroll2, true);
  for (const v of a.perVariant.filter((x) => x.kind === 'q5k')) {
    assert.equal(v.lintClean, true, `q5k/${v.variant}: lint`);
    assert.ok(v.workgroupBytes <= 16 * 1024, `q5k/${v.variant}: workgroup bytes`);
    assert.ok(v.storageBindings <= 8, `q5k/${v.variant}: storage bindings`);
    if (v.stage === 'decode') assert.equal(v.unrollFactor, 2, `q5k/${v.variant}: unroll2`);
  }
});

test('6640: shipping worker GPU defaults stay frozen', () => {
  assert.deepEqual({ ...SHIPPING_WORKER_GPU_DEFAULTS }, { disableSubgroups: true, disableShaderF16: true });
  const workerPath = fileURLToPath(new URL('./game_wasm_worker.mjs', import.meta.url));
  const workerSrc = readFileSync(workerPath, 'utf8');
  assert.match(workerSrc, /disableSubgroups:\s*true,?\s*\n\s*disableShaderF16:\s*true/, 'worker defaults mutated');
});

// ---------------------------------------------------------------------------
// 4. Strict `layout: 'auto'` pipeline / bind-group exclusivity on the three
//    target topologies. The mock throws on (a) a bind-group entry count that
//    disagrees with the shader's declared bindings and (b) a bind group built
//    for one pipeline being bound to a different pipeline at dispatch.
// ---------------------------------------------------------------------------
const Q_TY = { q4k: 12, q5k: 13, q6k: 14, q8_0: 8, f32: 0 };

function parseBindingAccessModes(code) {
  const modes = {};
  if (!code) return modes;
  const re = /@group\(0\)\s*@binding\((\d+)\)\s*var<([a-z_]+)(?:,\s*([a-z_]+))?>/g;
  let m;
  while ((m = re.exec(code)) !== null) {
    const idx = Number(m[1]);
    modes[idx] = m[2] === 'storage' ? (m[3] === 'read_write' ? 'read_write' : 'read') : 'other';
  }
  return modes;
}

function makeStrictDevice() {
  const stats = { dispatches: 0, bindGroups: [], pipeDispatches: {} };
  let curPipe = null;
  let curBg = null;
  const makeBuffer = (desc) => {
    const size = Math.max(16, desc.size | 0);
    const ab = new ArrayBuffer(size);
    if ((desc.usage & GPUBufferUsage.MAP_READ) !== 0) new Float32Array(ab).fill(1.0);
    return {
      size,
      usage: desc.usage,
      destroyed: false,
      mapAsync: async () => {},
      unmap() {},
      getMappedRange: () => ab,
      destroy() { this.destroyed = true; },
    };
  };
  const pass = {
    setPipeline(p) { curPipe = p || null; },
    setBindGroup(index, bg) { if (index === 0) curBg = bg || null; },
    dispatchWorkgroups() {
      if (curPipe && curBg && curBg.pipeline && curBg.pipeline !== curPipe) {
        throw new Error(
          `layout:'auto' mismatch: pipeline "${curPipe.label}" bound a bind group built for "${curBg.pipeline.label}"`,
        );
      }
      stats.dispatches += 1;
      const label = curPipe && curPipe.label;
      if (label) stats.pipeDispatches[label] = (stats.pipeDispatches[label] || 0) + 1;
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
    createComputePipelineAsync: async (d) => {
      const code = (d && d.compute && d.compute.module && d.compute.module.code) || '';
      const modes = parseBindingAccessModes(code);
      const label = d && d.label;
      const pipe = { getBindGroupLayout: () => ({ modes, pipeline: pipe, label }), label, code };
      return pipe;
    },
    createBindGroup: (desc) => {
      const entries = ((desc && desc.entries) || []).map((e) => ({ binding: e.binding }));
      const modes = (desc && desc.layout && desc.layout.modes) || {};
      const expected = Object.keys(modes).length;
      if (expected > 0 && entries.length !== expected) {
        const lbl = desc && desc.layout && desc.layout.label;
        throw new Error(`BindGroup entry count mismatch for "${lbl}": got ${entries.length}, expected ${expected}`);
      }
      const bg = { entries, modes, pipeline: (desc && desc.layout && desc.layout.pipeline) || null };
      stats.bindGroups.push(bg);
      return bg;
    },
    createCommandEncoder: () => encoder,
    pushErrorScope() {},
    popErrorScope: async () => null,
    queue: { writeBuffer() {}, submit() {} },
  };
  return { device, stats };
}

function makeFakeWasm(memBytes = 32 * 1024 * 1024, decodeSteps = 1000) {
  const MEM = new ArrayBuffer(memBytes);
  let heap = 2 * 1024 * 1024;
  let decodeCalls = 0;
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
    denno_decode_token_piece() {
      if (decodeCalls < decodeSteps) { decodeCalls += 1; return 1; }
      return -2;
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
  return { cfg, lm_head: w(cfg.vocab_size, E), output_norm_ptr: ptrAlloc(E * 4), layers, totalBytes: off };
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
  return Promise.resolve()
    .then(fn)
    .finally(() => {
      if (prev) Object.defineProperty(globalThis, 'navigator', prev);
      else delete globalThis.navigator;
    });
}

function cfgForTopology(label, E, FF) {
  const isQwen2 = label.startsWith('TinySwallow');
  return {
    arch: isQwen2 ? 'qwen2' : 'qwen35',
    n_layer: 1,
    layer_kinds: ['full'],
    n_embd: E,
    n_ff: FF,
    n_head: E / 64,
    n_kv_head: 4,
    head_dim: 64,
    n_rot: 64,
    rope_theta: 10000,
    rms_eps: 1e-6,
    vocab_size: 64,
    max_ctx: 64,
    ssm_d_conv: 3,
    ssm_dk: 8,
    ssm_dv: 8,
    ssm_nk: 2,
    ssm_nv: 2,
    has_attn_gate: isQwen2 ? false : true,
    has_qk_norm: false,
    has_qkv_bias: true,
  };
}

const TOPOLOGIES = [
  ['TinySwallow-1.5B', 1536, 8960],
  ['Qwen3.5-0.8B', 1024, 3072],
  ['Qwen3.5-2B', 2048, 6144],
];

function tieEmbed(manifest, kind) {
  const ty = Q_TY[kind];
  for (const ml of manifest.layers) {
    for (const k of ['qkv', 'gate', 'q', 'k', 'v', 'o', 'ffn_gate', 'ffn_up', 'ffn_down']) {
      if (ml[k]) ml[k].ty = ty;
    }
    if (ml.beta) ml.beta.ty = 0;
    if (ml.alpha) ml.alpha.ty = 0;
  }
  manifest.lm_head.ty = ty;
  manifest.embed = { ...manifest.lm_head };
}

test('6640: strict layout:auto pipeline/bind-group exclusivity across 3 topologies', async () => {
  for (const [label, E, FF] of TOPOLOGIES) {
    for (const kind of KINDS) {
      const cfg = cfgForTopology(label, E, FF);
      const manifest = buildManifest(cfg);
      tieEmbed(manifest, kind);
      const wasm = makeFakeWasm(manifest.totalBytes + (4 << 20), 1000);
      const { device, stats } = makeStrictDevice();
      await withMockGpu(device, async () => {
        const engine = await createWebGpuEngine(wasm, manifest, undefined);
        try {
          const prompt = [5, 9, 3, 17, 2];
          const res = await engine.generate({
            promptIds: prompt,
            maxNew: 2,
            temperature: 0,
            topK: 1,
            topP: 1,
            repeatPenalty: 1.0,
            seed: 6640,
            isAborted: () => false,
            speculative: false,
          });
          assert.equal(res.outputTokens, 2, `${label}/${kind}: decode did not run`);
          assert.ok(stats.dispatches > 0, `${label}/${kind}: no dispatches`);
          // Bind groups are per-pipeline: every recorded bg names its owner.
          assert.ok(stats.bindGroups.length > 0, `${label}/${kind}: no bind groups`);
          assert.ok(
            stats.bindGroups.every((bg) => bg.pipeline),
            `${label}/${kind}: a bind group has no owning pipeline`,
          );
        } finally {
          engine.destroy();
        }
      });
    }
  }
});
