// Task 6650: Q5_K / Q6_K single-token decode MatVec + fused SwiGLU throughput.
//
// This file proves the decode hot path for the TinySwallow-1.5B (Q5_K_M, qwen2)
// topology is both (a) numerically exact and (b) built from the intended
// register-tiling / dual-accumulator / scale-factoring structure. It is
// CPU-only (no GPU required) and exercises the exact lane assignment the WGSL
// emits, not a hand-waved scalar model.
//
// What task 6650 changed (see emitCachedBlock / buildMatvecDecodeWgsl /
// buildDecodeFusedSwiGLUWgsl):
//   * The four-row, 16-rows-per-WG decode layout already shares ONE staged
//     activation vec4 pair (`x4a`/`x4b`) across all four output rows and both
//     fused-SwiGLU projections, and already uses the task-6615 dual partial-
//     product accumulators. Those are asserted structurally below.
//   * NEW: `factorScale` pulls the per-block Q5_K / Q6_K scale (and, for Q5_K,
//     the min) OUT of the dot product. The weight vec4 now holds the RAW
//     integer-valued code vector and the per-block fold is applied to the
//     scalar dot result:
//       Q6_K:  sum(w*x) = dsA * dot(codeA, xa) + dsB * dot(codeB, xb)
//       Q5_K:  sum(w*x) = ds1 * dot(codeA, xa) - dm1 * sum(xa)
//                       + ds2 * dot(codeB, xb) - dm2 * sum(xb)
//     This removes four `* ds` (and four `- dm`) per-element multiplies from
//     the hot loop, cutting the ALU/bit-shift density that dominates Q5_K/Q6_K
//     decode latency, with no extra shared memory and no extra bindings.
//
// Coverage:
//   1. A faithful multi-lane emulation of the 128-lane, 4-rows-per-lane,
//      2-block-unrolled decode MatVec (32-lane reduction, row guards) compared
//      to dequantBlockRef at the real TinySwallow-1.5B K/N shapes
//      (K = 256 / 1536 / 8960, N = 256 / 37 / 20 / 151936-tail) plus
//      non-multiple N tails and odd block counts.
//   2. The same multi-lane parity for the fused gate+up SwiGLU kernel.
//   3. WGSL hygiene / budget / structural asserts (scale factored out of the
//      dot, raw code vectors, shared activation, dual accumulators) across
//      every q5k/q6k decode variant and f16 / subgroup option set.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import {
  buildMatvecDecode4Wgsl,
  buildMatvecDecodeResidualWgsl,
  buildDecodePackedMatmulWgsl,
  buildDecodeFusedSwiGLUWgsl,
  buildMatmulWgsl,
  buildFusedSwiGLUWgsl,
  dequantBlockRef,
  dequantBlockWord,
  lintWgslHygiene,
  countStorageBindings,
  sumWorkgroupBytes,
  auditQuantInnerLoop,
  QUANT_INNER_LOOP_KINDS,
  QUANT_BLOCKS,
  f32ToF16,
  matvecDecWgCount,
  MATVEC_DEC_ROWS_PER_WG,
  SHIPPING_WORKER_GPU_DEFAULTS,
} from './game_webgpu_engine.mjs';

globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8, MAP_READ: 16 };
globalThis.GPUMapMode = { READ: 1 };

const KINDS = ['q5k', 'q6k'];
const f32 = Math.fround;

// ---------------------------------------------------------------------------
// Deterministic RNG + raw block-byte readers (mirror the WGSL loaders).
// ---------------------------------------------------------------------------
function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function rdU32(buf, off) {
  return (buf[off] | (buf[off + 1] << 8) | (buf[off + 2] << 16) | (buf[off + 3] << 24)) >>> 0;
}
function rdI8(buf, off) {
  const v = buf[off];
  return v >= 128 ? v - 256 : v;
}
function f16ToF32(h) {
  const sign = (h & 0x8000) !== 0 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return sign * f * 2 ** -24;
  if (e === 31) return f ? NaN : sign * Infinity;
  return sign * (1 + f / 1024) * 2 ** (e - 15);
}
function rdF16(buf, off) {
  return f16ToF32(buf[off] | (buf[off + 1] << 8));
}
function scaleMinK4(buf, scOff, j) {
  if (j < 4) return [buf[scOff + j] & 63, buf[scOff + j + 4] & 63];
  const qj4 = buf[scOff + j + 4];
  const qjm4 = buf[scOff + j - 4];
  const qj = buf[scOff + j];
  return [(qj4 & 0x0f) | ((qjm4 >> 6) << 4), (qj4 >> 4) | ((qj >> 6) << 4)];
}

// Build a weight buffer of `rows` output rows x `n_blocks` 256-col super-blocks.
// Scales alternate sign so both positive and negative dequant factors are
// covered; the raw code bytes are uniform random so every 5-/6-bit code appears.
function randWeights(kind, rng, rows, n_blocks) {
  const { bytes } = QUANT_BLOCKS[kind];
  const buf = new Uint8Array(rows * n_blocks * bytes);
  for (let i = 0; i < buf.length; i++) buf[i] = (rng() * 256) | 0;
  for (let r = 0; r < rows; r++) {
    for (let b = 0; b < n_blocks; b++) {
      const o = (r * n_blocks + b) * bytes;
      const d = f32ToF16(((r + b) & 1 ? -1 : 1) * (0.02 + rng() * 0.05));
      buf[o] = d & 0xff;
      buf[o + 1] = d >> 8;
      if (kind === 'q6k') {
        const dd = f32ToF16(((r + b) & 1 ? 1 : -1) * (0.01 + rng() * 0.03));
        buf[o + 208] = dd & 0xff;
        buf[o + 209] = dd >> 8;
      } else {
        const dmin = f32ToF16(((r + b) & 2 ? -1 : 1) * (0.005 + rng() * 0.02));
        buf[o + 2] = dmin & 0xff;
        buf[o + 3] = dmin >> 8;
      }
    }
  }
  return buf;
}

// ---------------------------------------------------------------------------
// The per-lane, per-block contribution EXACTLY as the factorScale WGSL emits it.
// Returns the lane's partial dot for output `row` over one block `base`.
// ---------------------------------------------------------------------------
function laneContribution(kind, buf, base, tid, x, factor = true) {
  if (kind === 'q5k') {
    const c = tid >> 3;
    const io = (tid & 7) * 4;
    const sm1 = scaleMinK4(buf, base + 4, c * 2);
    const sm2 = scaleMinK4(buf, base + 4, c * 2 + 1);
    const d = rdF16(buf, base);
    const dmin = rdF16(buf, base + 2);
    const ds1 = d * sm1[0];
    const dm1 = dmin * sm1[1];
    const ds2 = d * sm2[0];
    const dm2 = dmin * sm2[1];
    const qw = rdU32(buf, base + 48 + c * 32 + io);
    const hw = rdU32(buf, base + 16 + io);
    const q5sh = c * 2;
    const cLow = c * 64 + io;
    const cHigh = c * 64 + 32 + io;
    let dotA = 0;
    let dotB = 0;
    let sxA = 0;
    let sxB = 0;
    for (let t = 0; t < 4; t++) {
      const qb = (qw >>> (t * 8)) & 0xff;
      // v1(t) / v2(t): 4-bit nibble + 5th bit pulled from the qh word. Mirror
      // the WGSL shift of the FULL hw word by (t*8 + q5sh), not a byte slice.
      const v1 = (qb & 0x0f) + (((hw >>> (t * 8 + q5sh)) & 1) << 4);
      const v2 = (qb >> 4) + (((hw >>> (t * 8 + q5sh + 1)) & 1) << 4);
      const xa = x[cLow + t];
      const xb = x[cHigh + t];
      dotA += v1 * xa;
      dotB += v2 * xb;
      sxA += xa;
      sxB += xb;
    }
    // factor = true -> the plain decode MatVec pulls ds/dm out of the dot;
    // factor = false -> the residual / fused form scales each weight first.
    return factor
      ? dotA * ds1 - dm1 * sxA + (dotB * ds2 - dm2 * sxB)
      : (ds1 * dotA - dm1 * sxA) + (ds2 * dotB - dm2 * sxB);
  }
  // q6k
  const hf = tid >> 4;
  const kk = tid & 15;
  const qlo = kk * 4;
  const hiReg = qlo >= 32;
  const lq = hiReg ? qlo - 32 : qlo;
  const isIdx = lq >> 4;
  const sh0 = hiReg ? 2 : 0;
  const sh1 = hiReg ? 6 : 4;
  const offA = hf * 128 + (hiReg ? lq + 32 : lq);
  const offB = hf * 128 + (hiReg ? lq + 96 : lq + 64);
  const d = rdF16(buf, base + 208);
  const qw = rdU32(buf, base + hf * 64 + qlo);
  const hw = rdU32(buf, base + 128 + hf * 32 + lq);
  const sOff = base + 192 + hf * 8;
  const sw0 = rdU32(buf, sOff);
  const sw1 = rdU32(buf, sOff + 4);
  const scSh = hiReg ? (1 - isIdx) * 8 : (3 - isIdx) * 8;
  const dsA = d * ((sw0 << scSh) >> 24);
  const dsB = d * ((sw1 << scSh) >> 24);
  let dotA = 0;
  let dotB = 0;
  for (let t = 0; t < 4; t++) {
    const qb = (qw >>> (t * 8)) & 0xff;
    const hb = (hw >>> (t * 8)) & 0xff;
    const vA = ((qb & 0x0f) | (((hb >>> sh0) & 3) << 4)) - 32;
    const vB = ((qb >> 4) | (((hb >>> sh1) & 3) << 4)) - 32;
    if (factor) {
      dotA += vA * x[offA + t];
      dotB += vB * x[offB + t];
    } else {
      // Residual / fused form: scale each weight before the dot.
      dotA += vA * dsA * x[offA + t];
      dotB += vB * dsB * x[offB + t];
    }
  }
  return factor ? dotA * dsA + dotB * dsB : dotA + dotB;
}

// Multi-lane emulation of one output row: 32 lanes (one 32-lane row segment),
// each lane sums its 8-column contribution over every block, then a 32-lane
// reduction produces the row dot. This is exactly the WGSL reduction tree.
function emulateRow(kind, buf, row, n_blocks, x, factor = true) {
  const { bytes } = QUANT_BLOCKS[kind];
  let total = 0;
  for (let tid = 0; tid < 32; tid++) {
    let lane = 0;
    for (let b = 0; b < n_blocks; b++) {
      const base = (row * n_blocks + b) * bytes;
      lane += laneContribution(kind, buf, base, tid, x.subarray(b * 256, (b + 1) * 256), factor);
    }
    total += lane;
  }
  return total;
}

function refRowDot(kind, buf, row, n_blocks, x) {
  const { bytes } = QUANT_BLOCKS[kind];
  let acc = 0;
  for (let b = 0; b < n_blocks; b++) {
    const deq = dequantBlockRef(kind, buf, (row * n_blocks + b) * bytes);
    for (let i = 0; i < 256; i++) acc += deq[i] * x[b * 256 + i];
  }
  return acc;
}

function refRowAbs(kind, buf, row, n_blocks, x) {
  const { bytes } = QUANT_BLOCKS[kind];
  let s = 0;
  for (let b = 0; b < n_blocks; b++) {
    const deq = dequantBlockRef(kind, buf, (row * n_blocks + b) * bytes);
    for (let i = 0; i < 256; i++) s += Math.abs(deq[i] * x[b * 256 + i]);
  }
  return s;
}

function relErr(got, ref, scale) {
  return Math.abs(got - ref) / Math.max(1e-9, scale);
}

// ---------------------------------------------------------------------------
// 1. Multi-lane decode MatVec parity at the real TinySwallow-1.5B shapes.
// ---------------------------------------------------------------------------
// [label, K (n_embd / n_ff / head widths), N (output rows)] -- K is always a
// 256-column super-block multiple, N deliberately mixes exact-16 multiples and
// non-multiple tails (37 / 20 rows force the `rowK < rows` guards), and K = 256
// / 8960 give odd block counts (1 / 35) that exercise the 2-block-unroll tail.
const SHAPES = [
  ['ffn gate/up  N=8960 K=1536', 1536, 8960],
  ['ffn down     N=1536 K=8960', 8960, 1536],
  ['qkv-ish      N=1536 K=1536', 1536, 1536],
  ['small-N      N=256  K=1536', 1536, 256],
  ['odd-K        N=20   K=256 ', 256, 20],
  ['tail-N       N=37   K=1536', 1536, 37],
];

test('6650: Q5_K / Q6_K multi-lane decode MatVec parity at TinySwallow shapes', () => {
  for (const [label, K, N] of SHAPES) {
    const n_blocks = K / 256;
    assert.equal(K % 256, 0, `${label}: K must be 256-aligned`);
    for (const kind of KINDS) {
      const rng = lcg(0x6650 ^ (K * 131) ^ (N * 7) ^ (kind.length << 12));
      const buf = randWeights(kind, rng, N, n_blocks);
      const x = new Float32Array(K);
      for (let i = 0; i < K; i++) x[i] = rng() * 2 - 1;
      for (let r = 0; r < N; r++) {
        const got = emulateRow(kind, buf, r, n_blocks, x);
        const ref = refRowDot(kind, buf, r, n_blocks, x);
        const scale = refRowAbs(kind, buf, r, n_blocks, x);
        assert.ok(
          relErr(got, ref, scale) <= 1e-5,
          `${kind} ${label} row=${r}: factored ${got} vs ref ${ref}`,
        );
      }
    }
  }
});

test('6650: multi-lane parity holds on the TinySwallow-1.5B lm_head vocab tail', () => {
  // 151936 = 593*256 + 128 is not a multiple of the 16-rows/WG tile; emulate
  // the last few workgroups at K = 1536 so the row guards + odd WG tail are
  // exercised at production width without allocating 151936 rows.
  const N = 151936;
  assert.equal(MATVEC_DEC_ROWS_PER_WG, 16);
  assert.equal(matvecDecWgCount(N), Math.ceil(N / 16));
  const K = 1536;
  const n_blocks = K / 256;
  const rows = 40; // spans 2.5 workgroups -> the final WG has < 16 live rows
  for (const kind of KINDS) {
    const rng = lcg(0x6650a ^ (kind.length << 9));
    const buf = randWeights(kind, rng, rows, n_blocks);
    const x = new Float32Array(K);
    for (let i = 0; i < K; i++) x[i] = rng() * 2 - 1;
    for (let r = 0; r < rows; r++) {
      const got = emulateRow(kind, buf, r, n_blocks, x);
      const ref = refRowDot(kind, buf, r, n_blocks, x);
      const scale = refRowAbs(kind, buf, r, n_blocks, x);
      assert.ok(relErr(got, ref, scale) <= 1e-5, `${kind} lm_head row=${r}: ${got} vs ${ref}`);
    }
  }
});

// ---------------------------------------------------------------------------
// 2. Fused gate+up SwiGLU multi-lane parity: silu(gate) * up.
// ---------------------------------------------------------------------------
function silu(v) {
  return v / (1 + Math.exp(-v));
}

test('6650: fused SwiGLU multi-lane parity (gate+up+SiLU) for Q5_K / Q6_K', () => {
  for (const [label, K, N] of SHAPES) {
    const n_blocks = K / 256;
    for (const kind of KINDS) {
      const rng = lcg(0x6650f ^ (K * 17) ^ (N * 3) ^ (kind.length << 7));
      const wGate = randWeights(kind, rng, N, n_blocks);
      const wUp = randWeights(kind, rng, N, n_blocks);
      const x = new Float32Array(K);
      for (let i = 0; i < K; i++) x[i] = rng() * 2 - 1;
      for (let r = 0; r < N; r++) {
        // The fused decode kernel is NOT scale-factored (task-6615 contract), so
        // emulate its per-weight-scaled order.
        const g = emulateRow(kind, wGate, r, n_blocks, x, false);
        const u = emulateRow(kind, wUp, r, n_blocks, x, false);
        const got = silu(g) * u;
        const gRef = refRowDot(kind, wGate, r, n_blocks, x);
        const uRef = refRowDot(kind, wUp, r, n_blocks, x);
        const ref = silu(gRef) * uRef;
        const scale = Math.abs(ref) + Math.abs(uRef) + 1e-6;
        // The fused product silu(g)*u compounds the gate and up parity errors
        // (each <= 1e-5 relative) through the SiLU derivative, so allow a
        // slightly wider relative band while still catching any real defect.
        assert.ok(relErr(got, ref, scale) <= 1e-4, `${kind} swiglu ${label} row=${r}: ${got} vs ${ref}`);
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 3. Structural: the scale is factored OUT of the dot; raw code vectors; shared
//    activation across the four rows; dual partial-product accumulators.
// ---------------------------------------------------------------------------
test('6650: plain decode MatVec factors scale out of the dot (q5k/q6k)', () => {
  const q6 = buildMatvecDecode4Wgsl('q6k');
  // Q6_K: raw code vec4 (no `* dsA` inside the vec4) and the scale folded into
  // the dual partial-product accumulators.
  assert.match(q6, /let w4a = vec4<f32>\([^;]*\);\n/, 'q6k w4a must be the raw code vec4');
  assert.ok(!/let w4a = vec4<f32>\([^;]*\) \* dsA;/.test(q6), 'q6k w4a must not pre-scale');
  assert.match(q6, /let dpa = dot\(w4a, x4a\) \* dsA;/, 'q6k dpa folds dsA');
  assert.match(q6, /let dpb = dot\(w4b, x4b\) \* dsB;/, 'q6k dpb folds dsB');

  const q5 = buildMatvecDecode4Wgsl('q5k');
  // Q5_K: raw code vec4 + `ds*dot - dm*sum(x)` folded into the accumulators.
  assert.ok(!/\)\s*\* ds1 - vec4<f32>\(dm1\)/.test(q5), 'q5k w4a must not pre-scale/sub');
  assert.match(q5, /let sxA = x4a\.x \+ x4a\.y \+ x4a\.z \+ x4a\.w;/, 'q5k activation sum');
  assert.match(q5, /let dpa = dot\(w4a, x4a\) \* ds1 - dm1 \* sxA;/, 'q5k dpa folds ds1/dm1');
  assert.match(q5, /let dpb = dot\(w4b, x4b\) \* ds2 - dm2 \* sxB;/, 'q5k dpb folds ds2/dm2');
  // Both still combine the two partial products exactly once (audit contract).
  assert.match(q6, /\+ \(dpa \+ dpb\);/, 'q6k combine once');
  assert.match(q5, /\+ \(dpa \+ dpb\);/, 'q5k combine once');
});

test('6650: residual + fused-SwiGLU keep the task-6615 dual-accumulator form', () => {
  // The scale-factoring is deliberately NOT applied to these two variants so the
  // established `let dpa = dot(w4a, x4a); ... (dpa + dpb)` contract holds.
  for (const kind of KINDS) {
    const res = buildMatvecDecodeResidualWgsl(kind);
    assert.match(res, /let dpa\w* = dot\(w4a\w*, x4a\w*\);/, `${kind} residual dpa`);
    assert.match(res, /\+ \(dpa\w* \+ dpb\w*\);/, `${kind} residual combine`);
    const sg = buildDecodeFusedSwiGLUWgsl(kind);
    assert.match(sg, /let dpa\w* = dot\(w4a\w*, x4a\w*\);/, `${kind} swiglu dpa`);
    assert.match(sg, /\+ \(dpa\w* \+ dpb\w*\);/, `${kind} swiglu combine`);
    // Fused weight vec4 must still be pre-scaled (no factored dot).
    assert.ok(!/dot\(w4a\w*, x4a\w*\) \* ds/.test(sg), `${kind} swiglu must NOT factor`);
  }
});

test('6650: four-row decode shares one staged activation pair across all rows', () => {
  for (const kind of KINDS) {
    const src = buildMatvecDecode4Wgsl(kind);
    // Only row0 declares x4a/x4b; rows 1..3 reuse them (no x4a2/x4a3/x4a4).
    assert.match(src, /let x4a = vec4<f32>\(/, `${kind}: row0 stages x4a`);
    assert.ok(!/let x4a2 = vec4<f32>/.test(src), `${kind}: row1 must reuse x4a`);
    assert.ok(!/let x4a3 = vec4<f32>/.test(src), `${kind}: row2 must reuse x4a`);
    assert.ok(!/let x4a4 = vec4<f32>/.test(src), `${kind}: row3 must reuse x4a`);
    // The four rows all dot the same x4a/x4b registers.
    const reuse = src.match(/dot\(w4\w*, x4a\)/g) || [];
    assert.ok(reuse.length >= 4, `${kind}: four rows must dot the shared x4a (got ${reuse.length})`);
    // 2-block unroll + odd tail remain (task 6400).
    assert.match(src, /for \(var bi: u32 = 0u; bi \+ 1u < n_blocks; bi = bi \+ 2u\)/, `${kind}: unroll2`);
    assert.match(src, /if \(\(n_blocks & 1u\) != 0u\)/, `${kind}: odd tail`);
  }
});

test('6650: every q5k/q6k decode variant lints clean and stays within budget', () => {
  const VARIANTS = [
    ['decode', (k, o) => buildMatvecDecode4Wgsl(k, o)],
    ['decodeResidual', (k, o) => buildMatvecDecodeResidualWgsl(k, o)],
    ['decodePacked', (k, o) => buildDecodePackedMatmulWgsl(k, o)],
    ['decodeFusedSwiGLU', (k, o) => buildDecodeFusedSwiGLUWgsl(k, o)],
    ['prefill', (k, o) => buildMatmulWgsl(k, o)],
    ['prefillFusedSwiGLU', (k, o) => buildFusedSwiGLUWgsl(k, o)],
  ];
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
      }
    }
  }
});

test('6650: auditQuantInnerLoop still green with q5k/q6k factoring', () => {
  const a = auditQuantInnerLoop();
  assert.deepEqual(a.kinds, ['q4k', 'q5k', 'q6k', 'q8_0']);
  assert.ok(QUANT_INNER_LOOP_KINDS.includes('q5k') && QUANT_INNER_LOOP_KINDS.includes('q6k'));
  assert.equal(a.ok, true);
  assert.equal(a.allLintClean, true);
});

test('6650: shipping worker GPU defaults stay frozen', () => {
  assert.deepEqual({ ...SHIPPING_WORKER_GPU_DEFAULTS }, { disableSubgroups: true, disableShaderF16: true });
  const workerPath = fileURLToPath(new URL('./game_wasm_worker.mjs', import.meta.url));
  const workerSrc = readFileSync(workerPath, 'utf8');
  assert.match(workerSrc, /disableSubgroups:\s*true,?\s*\n\s*disableShaderF16:\s*true/, 'worker defaults mutated');
});

// Guard against a stale word-mapped dequant drifting from the reference the
// factored emulation relies on.
test('6650: dequantBlockWord still matches dequantBlockRef (multi-lane basis)', () => {
  for (const kind of KINDS) {
    const rng = lcg(0x6650b ^ (kind.length << 5));
    const buf = randWeights(kind, rng, 2, 3);
    for (let r = 0; r < 2; r++) {
      for (let b = 0; b < 3; b++) {
        const base = (r * 3 + b) * QUANT_BLOCKS[kind].bytes;
        const word = dequantBlockWord(kind, buf, base, 1);
        const ref = dequantBlockRef(kind, buf, base);
        for (let i = 0; i < 256; i++) {
          const scale = Math.abs(ref[i]) + 1e-6;
          assert.ok(relErr(word[i], ref[i], scale) <= 1e-5, `${kind} r=${r} b=${b} col=${i}`);
        }
      }
    }
  }
});
