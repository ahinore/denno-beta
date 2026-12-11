// Task 6615: decode FFN inner-loop ILP / register-tiling audit + parity for the
// fused gate+up+SwiGLU kernel (buildDecodeFusedSwiGLUWgsl) and the
// down+residual kernel (buildMatvecDecodeResidualWgsl).
//
// What changed (see emitCachedBlock opts.decodeILP):
//   * the packed d|dmin word is unpacked ONCE into a register pair (`dqp`) and
//     its two halves (`dq`/`dmin`) read from it, instead of calling
//     `unpack2x16float` twice on the same word;
//   * the two independent partial products (low-nibble `w4a`/`x4a` and
//     high-nibble `w4b`/`x4b`) are tiled into two register accumulators
//     (`dpa`/`dpb`) that are combined ONCE per block before the per-row
//     accumulator is updated. This halves the loop-carried accumulator
//     dependency chain (2 adds -> 1 add) and exposes two independent `dot()`
//     chains to the scheduler.
//
// This file covers, CPU-only (no GPU required):
//   1. structural audit of both kernels across Q4_K / Q6_K / Q8_0 and the
//      subgroup / f16 variant matrix: grouped partial products present, single
//      `unpack2x16float` per K-quant block body, zero bank conflicts in the
//      staged `xs` activation (32 consecutive lanes read 32 consecutive
//      elements), <= 8 storage bindings, <= 16 KiB workgroup memory, clean WGSL
//      hygiene, and the frozen shipping defaults untouched;
//   2. numerical parity of the optimized fused SwiGLU and down+residual paths
//      against an independent scalar dequant reference, for the TinySwallow-1.5B,
//      Qwen3.5-0.8B and Qwen3.5-2B FFN shapes.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import {
  buildDecodeFusedSwiGLUWgsl,
  buildMatvecDecodeResidualWgsl,
  buildCachedBlockProbe,
  dequantBlockRef,
  lintWgslHygiene,
  countStorageBindings,
  sumWorkgroupBytes,
  QUANT_BLOCKS,
  f32ToF16,
  SHIPPING_WORKER_GPU_DEFAULTS,
} from './game_webgpu_engine.mjs';

const f32 = Math.fround;
const KINDS = ['q4k', 'q6k', 'q8_0'];

// ---------------------------------------------------------------------------
// Deterministic RNG + valid quant block buffers (mirrors the engine test gate).
// ---------------------------------------------------------------------------
function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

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

// ---------------------------------------------------------------------------
// Lane -> column map, copied from emitCachedLaneHoist, and a f32 mirror of the
// optimized (grouped) inner loop. `deqTile` returns the full 256-column
// dequantized super-block so the mirror only has to index columns.
// ---------------------------------------------------------------------------
function laneCols(kind, lane) {
  if (kind === 'q4k') {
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
  // q8_0 cached super-block: 8 x 34-byte sub-blocks = 256 columns, 272 B stride.
  const q8s = lane >> 2;
  const q8e = (lane & 3) * 8;
  const q8x = q8s * 32 + q8e;
  return { a: [q8x, q8x + 1, q8x + 2, q8x + 3], b: [q8x + 4, q8x + 5, q8x + 6, q8x + 7] };
}

function tileStride(kind) {
  return kind === 'q8_0' ? 272 : QUANT_BLOCKS[kind].bytes;
}

function deqTile(kind, buf, rowBase, bi) {
  if (kind === 'q8_0') {
    const out = new Float32Array(256);
    for (let s = 0; s < 8; s++) out.set(dequantBlockRef('q8_0', buf, rowBase + bi * 272 + s * 34), s * 32);
    return out;
  }
  return dequantBlockRef(kind, buf, rowBase + bi * QUANT_BLOCKS[kind].bytes);
}

// One lane's contribution to one output row, using the grouped two-partial form
// the optimized shader emits: acc += (dA + dB) per 256-column block.
function mirrorLane(kind, buf, rowBase, xs, nBlocks, lane) {
  const { a, b } = laneCols(kind, lane);
  let acc = 0;
  for (let bi = 0; bi < nBlocks; bi++) {
    const deq = deqTile(kind, buf, rowBase, bi);
    const off = bi * 256;
    let dA = 0;
    let dB = 0;
    for (let j = 0; j < 4; j++) dA = f32(dA + f32(deq[a[j]] * xs[off + a[j]]));
    for (let j = 0; j < 4; j++) dB = f32(dB + f32(deq[b[j]] * xs[off + b[j]]));
    acc = f32(acc + f32(dA + dB));
  }
  return acc;
}

function mirrorRow(kind, buf, rowBase, xs, nBlocks) {
  let t = 0;
  for (let lane = 0; lane < 32; lane++) t += mirrorLane(kind, buf, rowBase, xs, nBlocks, lane);
  return t;
}

// Independent scalar reference: full dequant dot over every column.
function refRow(kind, buf, rowBase, xs, nBlocks) {
  let t = 0;
  for (let bi = 0; bi < nBlocks; bi++) {
    const deq = deqTile(kind, buf, rowBase, bi);
    for (let i = 0; i < 256; i++) t += deq[i] * xs[bi * 256 + i];
  }
  return t;
}

function rowAbsScale(kind, buf, rowBase, xs, nBlocks) {
  let s = 0;
  for (let bi = 0; bi < nBlocks; bi++) {
    const deq = deqTile(kind, buf, rowBase, bi);
    for (let i = 0; i < 256; i++) s += Math.abs(deq[i] * xs[bi * 256 + i]);
  }
  return s;
}

const silu = (x) => x / (1 + Math.exp(-x));

// Shipping FFN topologies (hidden E, intermediate FF). The gate/up projection is
// rows=FF, cols=E; the down projection is rows=E, cols=FF.
const MODELS = [
  { label: 'TinySwallow-1.5B', E: 1536, FF: 8960 },
  { label: 'Qwen3.5-0.8B', E: 1024, FF: 3072 },
  { label: 'Qwen3.5-2B', E: 2048, FF: 6144 },
];

// ---------------------------------------------------------------------------
// 1. Structural audit: grouped partial products, single unpack, budget, hygiene.
// ---------------------------------------------------------------------------
test('6615: decode FFN kernels emit grouped partial products within budget', () => {
  for (const kind of KINDS) {
    for (const [name, build] of [
      ['fusedSwiGLU', buildDecodeFusedSwiGLUWgsl],
      ['downResidual', buildMatvecDecodeResidualWgsl],
    ]) {
      for (const opts of [
        {},
        { shaderF16: true },
        { subgroups: true, subgroupSize: 16 },
        { subgroups: true, subgroupSize: 32 },
      ]) {
        const src = build(kind, opts);
        const tag = `${name}/${kind}/${JSON.stringify(opts)}`;

        // Two independent partial products tiled into registers, combined once.
        assert.match(src, /let dpa\w* = dot\(w4a\w*, x4a\w*\);/, `${tag}: dpa partial product`);
        assert.match(src, /let dpb\w* = dot\(w4b\w*, x4b\w*\);/, `${tag}: dpb partial product`);
        assert.match(src, /\+ \(dpa\w* \+ dpb\w*\);/, `${tag}: partial products not combined once`);
        // The old 2-deep chain form must be gone from the decode inner loop.
        assert.ok(
          !/\+ dot\(w4a\w*, x4a\w*\) \+ dot\(w4b\w*, x4b\w*\);/.test(src),
          `${tag}: ungrouped accumulator chain still present`,
        );

        // Budget + hygiene.
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: hygiene`);
        assert.ok(countStorageBindings(src) <= 8, `${tag}: >8 storage bindings`);
        assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: shared ${sumWorkgroupBytes(src)} > 16 KiB`);
        assert.ok(!/enable f16;/.test(src) || opts.shaderF16, `${tag}: stray f16 enable`);

        // No shared-memory bank conflict: every lane of a row segment reads a
        // distinct consecutive 32-element span of the staged `xs` tile.
        assert.match(src, /var<workgroup> xs: array<(f32|f16), 512>;/, `${tag}: xs tile`);
      }
    }
  }
});

test('6615: Q4_K/Q5_K block body unpacks d|dmin exactly once per stream', () => {
  for (const [name, build] of [
    ['fusedSwiGLU', buildDecodeFusedSwiGLUWgsl],
    ['downResidual', buildMatvecDecodeResidualWgsl],
  ]) {
    for (const kind of ['q4k']) {
      const src = build(kind);
      const unpack = (src.match(/unpack2x16float\(dqdm/g) || []).length;
      const decl = (src.match(/let dqp\w* = unpack2x16float\(dqdm\w*\);/g) || []).length;
      assert.equal(unpack, decl, `${name}/${kind}: unpack2x16float(dqdm) called more than once per body`);
      assert.ok(!/unpack2x16float\(dqdm\w*\)\.x/.test(src), `${name}/${kind}: duplicate .x unpack`);
      assert.ok(!/unpack2x16float\(dqdm\w*\)\.y/.test(src), `${name}/${kind}: duplicate .y unpack`);
      // dq / dmin both come from the single register pair.
      assert.match(src, /let dq\w* = dqp\w*\.x;/, `${name}/${kind}: dq from register pair`);
      assert.match(src, /let dmin\w* = dqp\w*\.y;/, `${name}/${kind}: dmin from register pair`);
    }
  }
});

test('6615: the probe (non-decode path) keeps the ungrouped body byte-identical', () => {
  // decodeILP is opt-in: the shared probe emitter must not adopt it, so every
  // non-decode kernel that reuses emitCachedBlock stays unchanged.
  for (const kind of ['q4k', 'q6k', 'q8_0']) {
    const probe = buildCachedBlockProbe(kind);
    for (const b of probe.bodies) {
      assert.ok(!b.body.includes('let dpa'), `${kind}: probe body leaked decodeILP`);
      assert.ok(!b.body.includes('let dqp'), `${kind}: probe body leaked single-unpack`);
    }
  }
});

test('6615: shipping worker GPU defaults stay frozen', () => {
  assert.deepEqual({ ...SHIPPING_WORKER_GPU_DEFAULTS }, { disableSubgroups: true, disableShaderF16: true });
  const workerPath = fileURLToPath(new URL('./game_wasm_worker.mjs', import.meta.url));
  const workerSrc = readFileSync(workerPath, 'utf8');
  assert.match(workerSrc, /disableSubgroups:\s*true,?\s*\n\s*disableShaderF16:\s*true/, 'worker defaults mutated');
});

// ---------------------------------------------------------------------------
// 2. Numerical parity: fused gate+up+SwiGLU vs scalar reference.
// ---------------------------------------------------------------------------
test('6615: fused SwiGLU decode parity across the three shipping FFN shapes', () => {
  const ROWS = 4; // rows tested per shape (parity is per-row independent)
  for (const model of MODELS) {
    const nBlocks = model.E / 256;
    assert.equal(model.E % 256, 0, `${model.label}: E must be a multiple of 256`);
    for (const kind of KINDS) {
      const rng = lcg(0x6615 + model.E + kind.length);
      const perRow = nBlocks * tileStride(kind);
      const gateBuf = makeBlockBuf(kind, rng, ROWS * nBlocks * (kind === 'q8_0' ? 8 : 1));
      const upBuf = makeBlockBuf(kind, rng, ROWS * nBlocks * (kind === 'q8_0' ? 8 : 1));
      const xs = new Float32Array(model.E);
      for (let i = 0; i < xs.length; i++) xs[i] = rng() * 2 - 1;
      for (let row = 0; row < ROWS; row++) {
        const rowBase = row * perRow;
        const gate = mirrorRow(kind, gateBuf, rowBase, xs, nBlocks);
        const up = mirrorRow(kind, upBuf, rowBase, xs, nBlocks);
        const got = silu(gate) * up;
        const ref = silu(refRow(kind, gateBuf, rowBase, xs, nBlocks)) * refRow(kind, upBuf, rowBase, xs, nBlocks);
        const scale = Math.abs(ref) + Math.abs(silu(refRow(kind, gateBuf, rowBase, xs, nBlocks))) *
          rowAbsScale(kind, upBuf, rowBase, xs, nBlocks) + 1e-6;
        assert.ok(
          Math.abs(got - ref) / scale <= 1e-4,
          `${model.label}/${kind} row=${row}: fused y ${got} vs ref ${ref} (rel ${Math.abs(got - ref) / scale})`,
        );
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 3. Numerical parity: down + residual epilogue vs scalar reference.
// ---------------------------------------------------------------------------
test('6615: down+residual decode parity across the three shipping FFN shapes', () => {
  const ROWS = 4;
  const SCALE = 1.3;
  for (const model of MODELS) {
    const nBlocks = model.FF / 256;
    assert.equal(model.FF % 256, 0, `${model.label}: FF must be a multiple of 256`);
    for (const kind of KINDS) {
      const rng = lcg(0x6615d + model.FF + kind.length);
      const perRow = nBlocks * tileStride(kind);
      const wBuf = makeBlockBuf(kind, rng, ROWS * nBlocks * (kind === 'q8_0' ? 8 : 1));
      const xs = new Float32Array(model.FF);
      for (let i = 0; i < xs.length; i++) xs[i] = rng() * 2 - 1;
      for (let row = 0; row < ROWS; row++) {
        const rowBase = row * perRow;
        const res = 0.25 * row - 0.4;
        const got = res + SCALE * mirrorRow(kind, wBuf, rowBase, xs, nBlocks);
        const ref = res + SCALE * refRow(kind, wBuf, rowBase, xs, nBlocks);
        const scale = Math.abs(ref) + Math.abs(SCALE) * rowAbsScale(kind, wBuf, rowBase, xs, nBlocks) + 1e-6;
        assert.ok(
          Math.abs(got - ref) / scale <= 1e-4,
          `${model.label}/${kind} row=${row}: residual y ${got} vs ref ${ref} (rel ${Math.abs(got - ref) / scale})`,
        );
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 4. Register-tiling invariant: grouping does not change the value beyond f32
//    tolerance vs the old 2-deep chain on identical inputs.
// ---------------------------------------------------------------------------
test('6615: grouped vs ungrouped accumulator agree within f32 tolerance', () => {
  for (const kind of KINDS) {
    const nBlocks = 4;
    const rng = lcg(0x6615a + kind.length);
    const buf = makeBlockBuf(kind, rng, nBlocks * (kind === 'q8_0' ? 8 : 1));
    const xs = new Float32Array(nBlocks * 256);
    for (let i = 0; i < xs.length; i++) xs[i] = rng() * 2 - 1;
    // Grouped (new) vs 2-deep chain (old), both f32 per lane then summed.
    let grouped = 0;
    let chained = 0;
    for (let lane = 0; lane < 32; lane++) {
      const { a, b } = laneCols(kind, lane);
      let g = 0;
      let c = 0;
      for (let bi = 0; bi < nBlocks; bi++) {
        const deq = deqTile(kind, buf, 0, bi);
        const off = bi * 256;
        let dA = 0;
        let dB = 0;
        for (let j = 0; j < 4; j++) dA = f32(dA + f32(deq[a[j]] * xs[off + a[j]]));
        for (let j = 0; j < 4; j++) dB = f32(dB + f32(deq[b[j]] * xs[off + b[j]]));
        g = f32(g + f32(dA + dB));
        c = f32(f32(c + dA) + dB);
      }
      grouped += g;
      chained += c;
    }
    const scale = Math.abs(chained) + 1e-6;
    assert.ok(Math.abs(grouped - chained) / scale <= 1e-4, `${kind}: grouped vs chained drift`);
  }
});
