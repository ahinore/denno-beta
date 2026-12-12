// Task 6655: M>1 prefill Q5_K/Q6_K shared-memory tiled GEMM + causal FullAttn
// prefill tile tuning.
//
// CPU-only (no GPU). This file does two things:
//   1. AUDIT + STRUCTURAL GATES. It pins, on the emitted WGSL text, that the
//      Q5_K/Q6_K prefill weight-reuse tile really is the intended shape:
//        - each 256-column weight sub-block is dequantised ONCE per block,
//          strictly BEFORE the TILE_M token loop (bit-unpack / scale / min all
//          hoisted out of the M inner loop);
//        - the token loop body is dot-only (no f32() cast, no shift, no ds/dm
//          multiply per token) and shares ONE staged activation vec4 pair
//          (`x4a`/`x4b`) across all four output rows;
//        - the staged activation tile is bank-conflict-free (lane `xo` /
//          `offA`/`offB` map 8 lanes onto the 32 LDS banks, token stride 256);
//        - the causal FullAttn prefill splits the KV scan into an unmasked
//          shared prefix plus a strict-causal diagonal block (`mi0 = t - base_pos`)
//          with no mask multiply, and reuses one KV row per GQA tile.
//   2. MULTI-LANE NUMERICAL PARITY. It emulates the exact per-lane, 32-lane
//      reduction the WGSL emits and compares it to a reference GEMM
//      (dequantBlockRef * x) and a reference causal attention, across partial
//      and full M chunks: M = 1, 3, 7, 16, 24 and tileM = 4 / 8.
//
// Plus strict `layout: 'auto'` checks: contiguous 0..n-1 binding slots, no
// duplicate binding index, one @compute entry, lintWgslHygiene() clean, and
// storage / workgroup-memory budgets.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import {
  buildMatmulWgsl,
  buildPackedMatmulWgsl,
  buildFusedSwiGLUWgsl,
  buildFullAttnBatchWgsl,
  buildFullAttnBatchGqaWgsl,
  dequantBlockRef,
  lintWgslHygiene,
  countStorageBindings,
  sumWorkgroupBytes,
  auditQuantInnerLoop,
  f32ToF16,
  fullAttnCausalSkipPlan,
  prefillTileRemainder,
  gqaBatchTileFor,
  PREFILL_TILE_M,
  PREFILL_FUSED_TILE_M,
  QUANT_BLOCKS,
  SHIPPING_WORKER_GPU_DEFAULTS,
} from './game_webgpu_engine.mjs';

globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8, MAP_READ: 16 };
globalThis.GPUMapMode = { READ: 1 };

const KINDS = ['q5k', 'q6k'];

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
// get_scale_min_k4w for the 8-bit packed scale/min group (matches emitCachedBlock).
function scaleMinK4(buf, scOff, j) {
  if (j < 4) return [buf[scOff + j] & 63, buf[scOff + j + 4] & 63];
  const qj4 = buf[scOff + j + 4];
  const qjm4 = buf[scOff + j - 4];
  const qj = buf[scOff + j];
  return [(qj4 & 0x0f) | ((qjm4 >> 6) << 4), (qj4 >> 4) | ((qj >> 6) << 4)];
}

// Build a weight buffer of `rows` output rows x `n_blocks` 256-col super-blocks.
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
// Per-lane weight dequant + activation column map, EXACTLY as the prefill tile
// WGSL emits it (pre-scaled w4a/w4b: the tile path is not scale-factored, so
// each weight is `code * ds - dm` for Q5_K / `code * ds` for Q6_K).
// Returns the four low/high weights and the two 4-column activation offsets.
// ---------------------------------------------------------------------------
function laneTileWeights(kind, buf, base, tid) {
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
    const offA = c * 64 + io;
    const offB = offA + 32;
    const a = [];
    const b = [];
    for (let t = 0; t < 4; t++) {
      const v1 = ((qw >>> (t * 8)) & 0x0f) + (((hw >>> (t * 8 + q5sh)) & 1) << 4);
      const v2 = ((qw >>> (t * 8 + 4)) & 0x0f) + (((hw >>> (t * 8 + q5sh + 1)) & 1) << 4);
      a.push(v1 * ds1 - dm1);
      b.push(v2 * ds2 - dm2);
    }
    return { a, b, offA, offB };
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
  const a = [];
  const b = [];
  for (let t = 0; t < 4; t++) {
    const vA = (((qw >>> (t * 8)) & 0x0f) | (((hw >>> (t * 8 + sh0)) & 3) << 4)) - 32;
    const vB = (((qw >>> (t * 8 + 4)) & 0x0f) | (((hw >>> (t * 8 + sh1)) & 3) << 4)) - 32;
    a.push(vA * dsA);
    b.push(vB * dsB);
  }
  return { a, b, offA, offB };
}

// Multi-lane emulation of the prefill weight-reuse tile: per lane, per tile,
// dequantise each block's 8 weights ONCE, then FMA the same registers across
// every live token of the tile (exactly `emitCachedTile4` / `cachedTilePieces`).
// Returns out[row][m] after the 32-lane row reduction.
function emulateTileGemm(kind, buf, rows, n_blocks, X, M, tileM) {
  const { bytes } = QUANT_BLOCKS[kind];
  const K = n_blocks * 256;
  assert.equal(X.length, M * K);
  const out = Array.from({ length: rows }, () => new Float64Array(M));
  for (let row = 0; row < rows; row++) {
    for (let tid = 0; tid < 32; tid++) {
      const lanePart = new Float64Array(M);
      for (let mb = 0; mb < M; mb += tileM) {
        // `mrem = min(tileM, batch.m - mb)`; the shader `break`s past live slots.
        const mrem = Math.min(tileM, M - mb);
        for (let b = 0; b < n_blocks; b++) {
          const base = (row * n_blocks + b) * bytes;
          // Dequantised ONCE per block, before the token loop.
          const { a, b: wb, offA, offB } = laneTileWeights(kind, buf, base, tid);
          for (let t = 0; t < mrem; t++) {
            const m = mb + t;
            const xoff = m * K + b * 256;
            let s = 0;
            for (let e = 0; e < 4; e++) s += a[e] * X[xoff + offA + e] + wb[e] * X[xoff + offB + e];
            lanePart[m] += s;
          }
        }
      }
      for (let m = 0; m < M; m++) out[row][m] += lanePart[m];
    }
  }
  return out;
}

// Reference GEMM: y[row][m] = sum_k dequant(row,k) * x[m][k].
function refTileGemm(kind, buf, rows, n_blocks, X, M) {
  const { bytes } = QUANT_BLOCKS[kind];
  const K = n_blocks * 256;
  const out = Array.from({ length: rows }, () => new Float64Array(M));
  for (let row = 0; row < rows; row++) {
    for (let b = 0; b < n_blocks; b++) {
      const deq = dequantBlockRef(kind, buf, (row * n_blocks + b) * bytes);
      for (let m = 0; m < M; m++) {
        const xoff = m * K + b * 256;
        for (let c = 0; c < 256; c++) out[row][m] += deq[c] * X[xoff + c];
      }
    }
  }
  return out;
}
function refTileAbs(kind, buf, rows, n_blocks, X, M) {
  const { bytes } = QUANT_BLOCKS[kind];
  const K = n_blocks * 256;
  const out = Array.from({ length: rows }, () => new Float64Array(M));
  for (let row = 0; row < rows; row++) {
    for (let b = 0; b < n_blocks; b++) {
      const deq = dequantBlockRef(kind, buf, (row * n_blocks + b) * bytes);
      for (let m = 0; m < M; m++) {
        const xoff = m * K + b * 256;
        for (let c = 0; c < 256; c++) out[row][m] += Math.abs(deq[c] * X[xoff + c]);
      }
    }
  }
  return out;
}
const relErr = (got, ref, scale) => Math.abs(got - ref) / Math.max(1e-9, scale);

// ---------------------------------------------------------------------------
// 1. Multi-lane prefill GEMM parity for Q5_K / Q6_K across M = 1,3,7,16,24.
// ---------------------------------------------------------------------------
const M_LIST = [1, 3, 7, 16, 24];

test('6655: Q5_K / Q6_K prefill tile GEMM multi-lane parity (M=1,3,7,16,24)', () => {
  const N_ROWS = 8; // two full 16-row workgroups' worth is unnecessary; 8 rows
  const n_blocks = 2; // K = 512, an even block count (ping-pong pair path)
  const K = n_blocks * 256;
  for (const kind of KINDS) {
    for (const tileM of [4, PREFILL_TILE_M]) {
      for (const M of M_LIST) {
        const rng = lcg(0x6655 ^ (M * 131) ^ (tileM * 17) ^ (kind.length << 9));
        const buf = randWeights(kind, rng, N_ROWS, n_blocks);
        const X = new Float64Array(M * K);
        for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
        const got = emulateTileGemm(kind, buf, N_ROWS, n_blocks, X, M, tileM);
        const ref = refTileGemm(kind, buf, N_ROWS, n_blocks, X, M);
        const abs = refTileAbs(kind, buf, N_ROWS, n_blocks, X, M);
        for (let row = 0; row < N_ROWS; row++) {
          for (let m = 0; m < M; m++) {
            assert.ok(
              relErr(got[row][m], ref[row][m], abs[row][m]) <= 1e-6,
              `${kind} tileM=${tileM} M=${M} row=${row} m=${m}: ${got[row][m]} vs ${ref[row][m]}`,
            );
          }
        }
      }
    }
  }
});

test('6655: partial-tile clamp stages exactly mrem live tokens (M=3,7 with tileM=8)', () => {
  assert.equal(prefillTileRemainder(8, 3, 0), 3);
  assert.equal(prefillTileRemainder(8, 7, 0), 7);
  assert.equal(prefillTileRemainder(8, 24, 16), 8);
  assert.equal(prefillTileRemainder(8, 24, 24), 0);
  // A partial tail tile (mrem < tileM) must still match the reference exactly.
  const kind = 'q5k';
  const n_blocks = 2;
  const K = n_blocks * 256;
  const tileM = 8;
  const M = 7;
  const rng = lcg(0x6655c);
  const buf = randWeights(kind, rng, 4, n_blocks);
  const X = new Float64Array(M * K);
  for (let i = 0; i < X.length; i++) X[i] = rng() * 2 - 1;
  const got = emulateTileGemm(kind, buf, 4, n_blocks, X, M, tileM);
  const ref = refTileGemm(kind, buf, 4, n_blocks, X, M);
  const abs = refTileAbs(kind, buf, 4, n_blocks, X, M);
  for (let row = 0; row < 4; row++) {
    for (let m = 0; m < M; m++) {
      assert.ok(relErr(got[row][m], ref[row][m], abs[row][m]) <= 1e-6, `tail ${row}/${m}`);
    }
  }
});

// ---------------------------------------------------------------------------
// 2. Structural gate: dequant once per block, before the token loop; the token
//    loop is dot-only; shared activation; bank-conflict-free staged X tile.
// ---------------------------------------------------------------------------
// Slice the `{ ... }` body of every `for (var t ...)` token loop in `src`.
function tokenLoopBodies(src) {
  const bodies = [];
  const re = /for \(var t: u32 = 0u; t < \d+u; t = t \+ 1u\) \{/g;
  let m;
  while ((m = re.exec(src)) !== null) {
    const start = m.index + m[0].length - 1;
    let depth = 0;
    let i = start;
    for (; i < src.length; i++) {
      if (src[i] === '{') depth += 1;
      else if (src[i] === '}') {
        depth -= 1;
        if (depth === 0) break;
      }
    }
    bodies.push(src.slice(start, i + 1));
  }
  return bodies;
}

test('6655: Q5_K/Q6_K prefill dequant is hoisted once per block, token loop dot-only', () => {
  const VARIANTS = [
    ['matmul', (k, o) => buildMatmulWgsl(k, o)],
    ['packed', (k, o) => buildPackedMatmulWgsl(k, o)],
    ['fused', (k, o) => buildFusedSwiGLUWgsl(k, o)],
  ];
  for (const kind of KINDS) {
    for (const [name, build] of VARIANTS) {
      const tileM = name === 'fused' ? PREFILL_FUSED_TILE_M : PREFILL_TILE_M;
      const src = build(kind, { tileM });
      const bodies = tokenLoopBodies(src);
      assert.ok(bodies.length >= 1, `${name}/${kind}: no token loop`);
      // Every weight dequant (`let w4a...`) must appear BEFORE the first token
      // loop and never inside a token loop body.
      const firstLoop = src.search(/for \(var t: u32 = 0u;/);
      assert.ok(src.indexOf('let w4a') >= 0, `${name}/${kind}: no dequant emitted`);
      assert.ok(src.indexOf('let w4a') < firstLoop, `${name}/${kind}: dequant after token loop`);
      for (const body of bodies) {
        // Bit-unpack, scale and min are all hoisted OUT of the M loop.
        assert.ok(!/f32\(/.test(body), `${name}/${kind}: f32() cast inside token loop`);
        assert.ok(!/>>/.test(body), `${name}/${kind}: bit-shift inside token loop`);
        assert.ok(!/\* ds/.test(body), `${name}/${kind}: scale multiply inside token loop`);
        assert.ok(!/woff/.test(body), `${name}/${kind}: weight word read inside token loop`);
        // Dot-only, shared activation pair (row1..3 reuse x4a/x4b).
        assert.match(body, /dot\(w4a\w*, x4a\) \+ dot\(w4b\w*, x4b\)/, `${name}/${kind}: dot form`);
        assert.ok(!/x4a[2-9]/.test(body), `${name}/${kind}: row redeclares x4a`);
        // Uniform partial-tail early exit (task 6625).
        assert.ok(body.includes('if (t >= mrem) { break; }'), `${name}/${kind}: no mrem break`);
        // Shared token byte offset hoisted once per token (task 6545).
        assert.ok(body.includes('let toff = t * 256u;'), `${name}/${kind}: no toff hoist`);
      }
    }
  }
});

test('6655: staged X tile is bank-conflict-free (8 lanes -> 32 banks, stride 256)', () => {
  for (const kind of KINDS) {
    const src = buildMatmulWgsl(kind);
    // Shared-memory tiled activation buffer.
    assert.match(src, /var<workgroup> xs_tile: array<f32, \d+>;/, `${kind}: no shared xs_tile`);
    // Lane map: q5k `xo = cq*64 + ioq` with 8 lanes/32-column group; q6k
    // `offA/offB = hf*128 + ...`. Both fold 8 lanes onto the 32 banks.
    if (kind === 'q5k') {
      assert.match(src, /let xo = cq \* 64u \+ ioq;/, 'q5k: xo lane map');
    } else {
      // Task 6770: the offA/offB hiReg selects were identities (offA = hf*128 +
      // qlo, offB = offA + 64), so the lane map is emitted as direct arithmetic.
      // It still folds the 8 lanes of a 64-column region onto the 32 banks.
      assert.match(src, /let offA = hf \* 128u \+ qlo;/, 'q6k: offA lane map');
      assert.match(src, /let offB = hf \* 128u \+ qlo \+ 64u;/, 'q6k: offB lane map');
    }
    // One token stride (256 f32 = one 256-column block) shared by all reads.
    const bodies = tokenLoopBodies(src);
    assert.ok(bodies.length >= 1);
    for (const body of bodies) {
      const reads = body.match(/xs_tile\[toff \+ \(/g) || [];
      assert.ok(reads.length >= 8, `${kind}: expected 8 staged X reads per token (got ${reads.length})`);
    }
    // Ping-pong double buffer keeps the tile under the 16 KiB workgroup budget.
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${kind}: workgroup memory over budget`);
  }
});

// ---------------------------------------------------------------------------
// 3. Causal FullAttn prefill: strict-causal split structural gate.
// ---------------------------------------------------------------------------
test('6655: causal FullAttn prefill uses a strict prefix + diagonal early-exit', () => {
  for (const build of [
    ['batch', (o) => buildFullAttnBatchWgsl(true, o)],
    ['batchGqa', (o) => buildFullAttnBatchGqaWgsl(true, { ...o, group: 4 })],
  ]) {
    const [name, fn] = build;
    for (const dh of [64, 128]) {
      const src = fn({ dh });
      const tag = `${name}/dh=${dh}`;
      // Shared prefix (every slot attends) + diagonal block (slot mi starts at
      // t == base_pos + mi) -> no upper-triangle work, no mask multiply. The
      // GQA kernel may unroll the prefix by T_STEP (`t + N u <= base_pos`).
      assert.match(
        src,
        /for \(var t: u32 = 0u; t (?:< base_pos|\+ \d+u <= base_pos); t = t \+ (?:\d+u|1u)\)/,
        `${tag}: prefix loop`,
      );
      assert.ok(/t - base_pos/.test(src) || /mi0 = select\(0u, t - base_pos, t >= base_pos\)/.test(src), `${tag}: diagonal early-exit`);
      assert.ok(!/t <= base_pos \+ mi/.test(src), `${tag}: causal mask must be gone`);
      // Lane-invariant KV row offset hoisted once (task 6580).
      assert.match(src, /let kvOff = kvh \* dh \+ c0;/, `${tag}: kvOff hoist`);
      // One KV load site per scan loop.
      assert.ok((src.match(/kv_k\[base >> 2u\]/g) || []).length >= 1, `${tag}: no vector K load`);
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lint`);
    }
  }
});

// ---------------------------------------------------------------------------
// 4. Multi-lane causal attention parity across partial/full M chunks.
// ---------------------------------------------------------------------------
// Lane-partitioned dot (32 lanes x 4 columns), exactly like the kernel's
// reduction. Returns the score = scale * sum_lane dot4(q, k).
function laneDot(q, k, dh) {
  const wg = dh <= 128 ? 32 : dh <= 256 ? 64 : 256;
  let total = 0;
  let covered = 0;
  for (let j = 0; j < wg; j++) {
    const c0 = j * 4;
    if (c0 >= dh) continue;
    for (let d = 0; d < 4 && c0 + d < dh; d++) {
      total += q[c0 + d] * k[c0 + d];
      covered += 1;
    }
  }
  assert.equal(covered, dh, 'lane partition must cover every head-dim column exactly once');
  return total;
}

// Emulate one prefill chunk of `m` query rows at absolute base_pos: strict
// causal split (prefix [0,base_pos) for every slot, diagonal [base_pos,base_pos+mi]).
function emulateCausalAttnChunk({ Q, K, V, dh, basePos, m, gate }) {
  const scale = 1 / Math.sqrt(dh);
  const out = new Float64Array(m * dh);
  let scoreEvals = 0;
  for (let mi = 0; mi < m; mi++) {
    const q = Q.subarray(mi * dh, mi * dh + dh);
    let max = -1e30;
    let sum = 0;
    const acc = new Float64Array(dh);
    const apply = (t) => {
      const k = K.subarray(t * dh, t * dh + dh);
      const v = V.subarray(t * dh, t * dh + dh);
      const s = laneDot(q, k, dh) * scale;
      scoreEvals += 1;
      const nm = Math.max(max, s);
      const corr = Math.exp(max - nm);
      const w = Math.exp(s - nm);
      sum = sum * corr + w;
      for (let d = 0; d < dh; d++) acc[d] = acc[d] * corr + w * v[d];
      max = nm;
    };
    for (let t = 0; t < basePos; t++) apply(t); // shared prefix
    for (let t = basePos; t <= basePos + mi; t++) apply(t); // strict diagonal
    const inv = sum > 0 ? 1 / sum : 0;
    for (let d = 0; d < dh; d++) {
      const gmul = gate ? 1 / (1 + Math.exp(-gate[mi * dh + d])) : 1;
      out[mi * dh + d] = acc[d] * inv * gmul;
    }
  }
  return { out, scoreEvals };
}

// Reference: plain causal softmax over [0, basePos + mi].
function refCausalAttnChunk({ Q, K, V, dh, basePos, m }) {
  const scale = 1 / Math.sqrt(dh);
  const out = new Float64Array(m * dh);
  for (let mi = 0; mi < m; mi++) {
    const q = Q.subarray(mi * dh, mi * dh + dh);
    const tEnd = basePos + mi + 1;
    const scores = [];
    let max = -1e30;
    for (let t = 0; t < tEnd; t++) {
      const k = K.subarray(t * dh, t * dh + dh);
      let s = 0;
      for (let d = 0; d < dh; d++) s += q[d] * k[d];
      s *= scale;
      scores.push(s);
      if (s > max) max = s;
    }
    let sum = 0;
    const w = scores.map((s) => {
      const e = Math.exp(s - max);
      sum += e;
      return e;
    });
    for (let d = 0; d < dh; d++) {
      let a = 0;
      for (let t = 0; t < tEnd; t++) a += w[t] * V[t * dh + d];
      out[mi * dh + d] = a / sum;
    }
  }
  return out;
}

test('6655: causal FullAttn prefill multi-lane parity (M=1,3,7,16,24)', () => {
  const dh = 32; // wgSize = 32, lane-partitioned reduction exercised
  const CHUNK = 16; // kernel clamps m = min(params.m, 16u); engine splits M > 16
  for (const M of M_LIST) {
    const rng = lcg(0x6655a ^ (M * 53));
    // Build the whole sequence's KV once; queries are chunk-row buffers.
    const totalT = 40 + M; // generous prefix so multi-turn chunks are covered
    const K = new Float64Array(totalT * dh);
    const V = new Float64Array(totalT * dh);
    for (let i = 0; i < K.length; i++) {
      K[i] = rng() * 2 - 1;
      V[i] = rng() * 2 - 1;
    }
    const Q = new Float64Array(M * dh);
    for (let i = 0; i < Q.length; i++) Q[i] = rng() * 2 - 1;

    // Two chunkings: a fresh chunk (base_pos = 0) and a multi-turn chunk
    // (base_pos = 24) exercise both an empty and a long shared prefix.
    for (const basePos of [0, 24]) {
      let qOff = 0;
      let pos = basePos;
      let evals = 0;
      while (qOff < M) {
        const m = Math.min(CHUNK, M - qOff);
        const qChunk = Q.subarray(qOff * dh, (qOff + m) * dh);
        const em = emulateCausalAttnChunk({ Q: qChunk, K, V, dh, basePos: pos, m });
        const ref = refCausalAttnChunk({ Q: qChunk, K, V, dh, basePos: pos, m });
        for (let i = 0; i < m * dh; i++) {
          const scale = Math.abs(ref[i]) + 1e-3;
          assert.ok(
            relErr(em.out[i], ref[i], scale) <= 1e-5,
            `dh=${dh} M=${M} base=${basePos} chunk m=${m} i=${i}: ${em.out[i]} vs ${ref[i]}`,
          );
        }
        evals += em.scoreEvals;
        // The strict-causal split must issue exactly the kept (non-masked) updates.
        assert.equal(em.scoreEvals, fullAttnCausalSkipPlan(pos, m).keptUpdates, `kept updates m=${m}`);
        qOff += m;
        pos += m;
      }
      // Total score work across the chunked prefill equals the per-chunk sums.
      let expected = 0;
      let p = basePos;
      let qo = 0;
      while (qo < M) {
        const m = Math.min(CHUNK, M - qo);
        expected += fullAttnCausalSkipPlan(p, m).keptUpdates;
        qo += m;
        p += m;
      }
      assert.equal(evals, expected, `total kept updates M=${M} base=${basePos}`);
    }
  }
});

test('6655: causal skip plan skips exactly the upper triangle', () => {
  for (const [pos0, m] of [[0, 1], [0, 7], [5, 3], [24, 16], [40, 8]]) {
    const plan = fullAttnCausalSkipPlan(pos0, m);
    assert.equal(plan.keptUpdates, plan.prefixUpdates + plan.diagUpdates);
    assert.equal(plan.diagUpdates, (m * (m + 1)) / 2);
    assert.equal(plan.skippedUpdates, plan.naiveUpdates - plan.keptUpdates);
    assert.ok(plan.skippedUpdates >= 0);
    assert.equal(plan.kvEnd, pos0 + m);
  }
});

// ---------------------------------------------------------------------------
// 5. Strict `layout: 'auto'` checks + hygiene across every prefill variant.
// ---------------------------------------------------------------------------
// Parse @group(0) @binding(N) declarations and return the sorted index list.
function bindingIndices(src) {
  const idx = [];
  const re = /@group\(0\)\s*@binding\((\d+)\)/g;
  let m;
  while ((m = re.exec(src)) !== null) idx.push(Number(m[1]));
  return idx.sort((a, b) => a - b);
}
function assertAutoLayout(tag, src) {
  const idx = bindingIndices(src);
  // layout:'auto' assigns contiguous binding slots 0..n-1; a duplicate or gap is
  // a pipeline-creation failure. Also require a single entry point.
  assert.ok(idx.length > 0, `${tag}: no bindings`);
  for (let i = 0; i < idx.length; i++) assert.equal(idx[i], i, `${tag}: non-contiguous binding ${idx[i]} != ${i}`);
  assert.equal(new Set(idx).size, idx.length, `${tag}: duplicate binding index`);
  assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: multiple entry points`);
  assert.equal((src.match(/@workgroup_size\(/g) || []).length, 1, `${tag}: multiple workgroup_size`);
  assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lintWgslHygiene`);
  assert.ok(countStorageBindings(src) <= 8, `${tag}: ${countStorageBindings(src)} storage > 8`);
  assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: ${sumWorkgroupBytes(src)} B > 16 KiB`);
}

test('6655: q5k/q6k prefill variants pass strict layout:auto + hygiene', () => {
  const VARIANTS = [
    ['prefill', (k, o) => buildMatmulWgsl(k, o), [1, 4, PREFILL_TILE_M]],
    ['prefillPacked', (k, o) => buildPackedMatmulWgsl(k, o), [1, 4, PREFILL_TILE_M]],
    ['prefillFusedSwiGLU', (k, o) => buildFusedSwiGLUWgsl(k, o), [1, 2, PREFILL_FUSED_TILE_M]],
  ];
  const SHADER_OPTS = [
    {},
    { shaderF16: true },
    { subgroups: true, subgroupSize: 16 },
    { subgroups: true, subgroupSize: 32 },
  ];
  for (const kind of KINDS) {
    for (const [name, build, tileMs] of VARIANTS) {
      for (const tileM of tileMs) {
        for (const opts of SHADER_OPTS) {
          assertAutoLayout(
            `${kind}/${name}/tileM=${tileM}/${JSON.stringify(opts)}`,
            build(kind, { ...opts, tileM }),
          );
        }
      }
    }
  }
});

test('6655: causal FullAttn prefill variants pass strict layout:auto + hygiene', () => {
  const VARIANTS = [
    ['batch', (o) => buildFullAttnBatchWgsl(true, o)],
    ['batchGqa', (o) => buildFullAttnBatchGqaWgsl(true, o)],
  ];
  for (const [name, build] of VARIANTS) {
    for (const opts of [
      { dh: 64 },
      { dh: 128 },
      { dh: 128, hasAttnGate: false },
      { dh: 128, group: 2 },
      { dh: 128, group: 4 },
      { dh: 128, subgroups: true, subgroupSize: 32 },
    ]) {
      assertAutoLayout(`${name}/${JSON.stringify(opts)}`, build(opts));
    }
  }
});

test('6655: GQA prefill tile reuses one KV row per query-head tile', () => {
  // group > 1 folds the heads of a kv head into one workgroup (KV tile reuse).
  for (const group of [2, 4, 6]) {
    const wg = 32;
    const gTile = gqaBatchTileFor(group, wg);
    assert.ok(gTile >= 2, `group=${group}: tile must fold >= 2 heads`);
    const src = buildFullAttnBatchGqaWgsl(true, { dh: 128, group });
    // Head 0 stages the KV row once; every head reads it back from shared mem.
    assert.match(src, /if \(g == 0u\) \{/, `group=${group}: head-0 staging guard`);
    assert.match(src, /kstage\[j\] = k4;/, `group=${group}: K staged once`);
    assert.match(src, /let kv4 = kstage\[j\];/, `group=${group}: K reused across heads`);
    assert.ok((src.match(/kv_k\[base >> 2u\]/g) || []).length === 1, `group=${group}: one global K load site`);
  }
});

// ---------------------------------------------------------------------------
// 6. Regression guards: inner-loop audit + frozen shipping defaults.
// ---------------------------------------------------------------------------
test('6655: auditQuantInnerLoop still green for the prefill tile', () => {
  const a = auditQuantInnerLoop();
  assert.equal(a.ok, true);
  assert.equal(a.allLintClean, true);
  const pref = a.perVariant.filter((v) => v.stage === 'prefill');
  assert.ok(pref.length >= 3, 'expected prefill variants in the audit');
  for (const v of pref) {
    assert.ok(v.tokenLoopDotOnly, `${v.variant}/${v.kind}: token loop not dot-only`);
    assert.ok(v.workgroupStaged, `${v.variant}/${v.kind}: not workgroup-staged`);
  }
});

test('6655: shipping worker GPU defaults stay frozen', () => {
  assert.deepEqual({ ...SHIPPING_WORKER_GPU_DEFAULTS }, { disableSubgroups: true, disableShaderF16: true });
  const workerPath = fileURLToPath(new URL('./game_wasm_worker.mjs', import.meta.url));
  const workerSrc = readFileSync(workerPath, 'utf8');
  assert.match(workerSrc, /disableSubgroups:\s*true,?\s*\n\s*disableShaderF16:\s*true/, 'worker defaults mutated');
});
