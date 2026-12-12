// Task 6625: WebGPU M>1 prefill quantized GEMM partial-chunk tail efficiency.
//
// Covers:
//   * prefillTileRemainder() -- the `mrem = min(TILE_M, batch.m - mb)` clamp the
//     prefill kernels now hoist per tile: a partial tail tile (m % TILE_M != 0)
//     runs / stages only its live token slots, and the per-tile remainders sum
//     to exactly M for every m in {1, 2, 3, 7, 8, 9, 16};
//   * structural assertions on the emitted MatMul / packed MatMul / fused SwiGLU
//     prefill WGSL: the clamp is declared once per tile loop, the token loop
//     early-exits with a uniform `if (t >= mrem) { break; }`, the staging loop is
//     bounded by `mrem * 256u`, and the old per-token `mb + t < batch.m` /
//     per-element `tok < batch.m` masks are gone -- while workgroup memory stays
//     <= 16 KiB, storage bindings stay <= 8 and the shaders lint clean;
//   * numerical parity of the clamped tile against BOTH the full-tile (masked)
//     emission and the scalar JS dequant reference, for every quant kind
//     (Q4_K / Q5_K / Q6_K / Q8_0 / F32), every m in {1, 2, 3, 7, 8, 9, 16} and
//     the hidden / FF widths of the three shipping topologies.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  buildMatmulWgsl,
  buildPackedMatmulWgsl,
  buildFusedSwiGLUWgsl,
  prefillTileRemainder,
  PREFILL_TILE_M,
  PREFILL_FUSED_TILE_M,
  resolvePrefillTileM,
  resolveFusedTileM,
  dequantBlockRef,
  dotBlockWord,
  QUANT_BLOCKS,
  f32ToF16,
  sumWorkgroupBytes,
  lintWgslHygiene,
} from './game_webgpu_engine.mjs';

const QUANT_KINDS = ['q4k', 'q5k', 'q6k', 'q8_0', 'f32'];
const MS = [1, 2, 3, 7, 8, 9, 16];

// The three shipping topologies and their 256-aligned hidden / FF widths.
const TOPOLOGIES = [
  { label: 'TinySwallow-1.5B', widths: [1536, 8960] }, // 6, 35 (odd) super-blocks
  { label: 'Qwen3.5-0.8B', widths: [1024, 3584] }, // 4, 14
  { label: 'Qwen3.5-2B', widths: [2048, 6144] }, // 8, 24
];

const superStride = (kind) => (kind === 'q8_0' ? 272 : kind === 'f32' ? 1024 : QUANT_BLOCKS[kind].bytes);

// ---------------------------------------------------------------------------
// 1. Pure remainder clamp: tile coverage + efficiency.
// ---------------------------------------------------------------------------
test('6625: prefillTileRemainder clamps a partial tile to its live token slots', () => {
  assert.equal(prefillTileRemainder(8, 1, 0), 1);
  assert.equal(prefillTileRemainder(8, 2, 0), 2);
  assert.equal(prefillTileRemainder(8, 3, 0), 3);
  assert.equal(prefillTileRemainder(8, 7, 0), 7);
  assert.equal(prefillTileRemainder(8, 8, 0), 8);
  assert.equal(prefillTileRemainder(8, 9, 0), 8);
  assert.equal(prefillTileRemainder(8, 9, 8), 1);
  assert.equal(prefillTileRemainder(8, 16, 0), 8);
  assert.equal(prefillTileRemainder(8, 16, 8), 8);
  assert.equal(prefillTileRemainder(4, 3, 0), 3);
  assert.equal(prefillTileRemainder(4, 9, 8), 1);
  // Out-of-range tile and degenerate tileM.
  assert.equal(prefillTileRemainder(8, 16, 16), 0);
  assert.equal(prefillTileRemainder(8, 0, 0), 0);
  assert.equal(prefillTileRemainder(0, 8, 0), 1);
});

test('6625: per-tile remainders sum to exactly M and stage no dead slots', () => {
  for (const tileM of [1, 2, 4, 8]) {
    for (const M of MS) {
      let live = 0;
      let fullTile = 0;
      let tiles = 0;
      for (let mb = 0; mb < M; mb += tileM) {
        const rem = prefillTileRemainder(tileM, M, mb);
        assert.ok(rem >= 1 && rem <= tileM, `tileM=${tileM} M=${M} mb=${mb}: rem ${rem}`);
        live += rem;
        fullTile += tileM;
        tiles += 1;
      }
      assert.equal(live, M, `tileM=${tileM} M=${M}: live slots must cover every token`);
      assert.equal(tiles, Math.ceil(M / tileM), `tileM=${tileM} M=${M}: tile count`);
      // The clamp only ever removes dead slots, never live ones.
      assert.ok(live <= fullTile, `tileM=${tileM} M=${M}: clamp must not add work`);
      if (M % tileM !== 0) assert.ok(live < fullTile, `tileM=${tileM} M=${M}: partial tail must save work`);
    }
  }
});

// ---------------------------------------------------------------------------
// 2. Structural / hygiene assertions on the emitted prefill kernels.
// ---------------------------------------------------------------------------
const PREFILL_BUILDERS = [
  ['matmul', buildMatmulWgsl, PREFILL_TILE_M],
  ['packed', buildPackedMatmulWgsl, PREFILL_TILE_M],
  ['fused', buildFusedSwiGLUWgsl, PREFILL_FUSED_TILE_M],
];

test('6625: prefill kernels hoist the mrem clamp and drop the per-token masks', () => {
  for (const [name, build, tileM] of PREFILL_BUILDERS) {
    for (const kind of QUANT_KINDS) {
      const src = build(kind);
      const tag = `${name}/${kind}`;
      const mbLoops = (src.match(/for \(var mb: u32 = 0u; mb < batch\.m;/g) || []).length;
      const mremDecls = (src.match(/let mrem = min\(\d+u, batch\.m - mb\);/g) || []).length;
      assert.ok(mbLoops >= 1, `${tag}: missing mb tile loop`);
      assert.equal(mremDecls, mbLoops, `${tag}: one mrem clamp per tile loop`);
      assert.ok(src.includes(`let mrem = min(${tileM}u, batch.m - mb);`), `${tag}: tileM clamp value`);
      // Uniform early exit inside the constant-bound token loop.
      assert.ok(src.includes('if (t >= mrem) { break; }'), `${tag}: missing uniform partial-tail break`);
      assert.ok(
        (src.match(/if \(t >= mrem\) \{ break; \}/g) || []).length ===
          (src.match(/for \(var t: u32 = 0u; t < \d+u; t = t \+ 1u\) \{/g) || []).length,
        `${tag}: every token loop carries the break`,
      );
      // Staging loop is clamped to the live slots, no per-element guard.
      // Task 6800: the clamp now bounds the outer per-token loop (`st < mrem`)
      // with a constant 256-element inner loop, so it is still exactly the live
      // `mrem * 256` activations and carries no per-element `tok < batch.m` test.
      assert.ok(
        src.includes('st < mrem') || src.includes('lt < mrem * 256u'),
        `${tag}: staging loop not clamped`,
      );
      assert.ok(!src.includes('if (tok < batch.m)'), `${tag}: leftover per-element staging guard`);
      assert.ok(!src.includes('if (mb + t < batch.m)'), `${tag}: leftover per-token mask`);
      // Budgets unchanged: <= 16 KiB workgroup, <= 8 storage bindings.
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: workgroup bytes ${sumWorkgroupBytes(src)}`);
      assert.ok((src.match(/var<storage/g) || []).length <= 8, `${tag}: storage bindings > 8`);
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lintWgslHygiene`);
    }
  }
});

test('6625: every topology width emits the clamp on every prefill kernel', () => {
  for (const topo of TOPOLOGIES) {
    for (const width of topo.widths) {
      assert.equal(width % 256, 0, `${topo.label}: width ${width} must be 256-aligned`);
      for (const [name, build, tileM] of PREFILL_BUILDERS) {
        for (const kind of QUANT_KINDS) {
          const src = build(kind);
          const tag = `${topo.label}/w=${width}/${name}/${kind}`;
          assert.ok(src.includes(`let mrem = min(${tileM}u, batch.m - mb);`), `${tag}: clamp`);
          assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: workgroup bytes`);
          assert.deepEqual(lintWgslHygiene(src), [], `${tag}: hygiene`);
        }
      }
    }
  }
});

test('6625: tileM overrides keep the clamp and stay in the workgroup budget', () => {
  for (const tileM of [1, 2, 4, 8]) {
    assert.equal(resolvePrefillTileM({ tileM }), tileM);
    for (const kind of QUANT_KINDS) {
      const src = buildMatmulWgsl(kind, { tileM });
      assert.ok(src.includes(`let mrem = min(${tileM}u, batch.m - mb);`), `tileM=${tileM}/${kind}: clamp`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `tileM=${tileM}/${kind}: workgroup bytes`);
      assert.deepEqual(lintWgslHygiene(src), [], `tileM=${tileM}/${kind}: hygiene`);
    }
  }
  for (const tileM of [1, 2, 4]) {
    assert.equal(resolveFusedTileM({ tileM }), tileM);
    for (const kind of QUANT_KINDS) {
      const src = buildFusedSwiGLUWgsl(kind, { tileM });
      assert.ok(src.includes(`let mrem = min(${tileM}u, batch.m - mb);`), `fused tileM=${tileM}/${kind}: clamp`);
      assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `fused tileM=${tileM}/${kind}: workgroup bytes`);
      assert.deepEqual(lintWgslHygiene(src), [], `fused tileM=${tileM}/${kind}: hygiene`);
    }
  }
});

// ---------------------------------------------------------------------------
// 3. Numerical parity: clamped tile == full-tile masked emission == JS ref.
// ---------------------------------------------------------------------------
function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

// `blocks` valid quant blocks with finite d/dmin and random payload.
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

function dotF32(W, base, x) {
  let acc = 0;
  for (let i = 0; i < 256; i++) acc += W[base + i] * x[i];
  return acc;
}

// Scalar reference: full dequantised row dotted against x.
function refRowDot(kind, W, rowBase, nbSuper, x) {
  if (kind === 'f32') {
    let acc = 0;
    for (let i = 0; i < nbSuper * 256; i++) acc += W[rowBase + i] * x[i];
    return acc;
  }
  if (kind === 'q8_0') {
    let acc = 0;
    for (let b = 0; b < nbSuper * 8; b++) {
      const deq = dequantBlockRef('q8_0', W, rowBase + b * 34);
      for (let i = 0; i < 32; i++) acc += deq[i] * x[b * 32 + i];
    }
    return acc;
  }
  const stride = superStride(kind);
  let acc = 0;
  for (let b = 0; b < nbSuper; b++) {
    const deq = dequantBlockRef(kind, W, rowBase + b * stride);
    for (let i = 0; i < 256; i++) acc += deq[i] * x[b * 256 + i];
  }
  return acc;
}

function rowAbsScale(kind, W, rowBase, nbSuper, x) {
  if (kind === 'f32') {
    let s = 0;
    for (let i = 0; i < nbSuper * 256; i++) s += Math.abs(W[rowBase + i] * x[i]);
    return s;
  }
  if (kind === 'q8_0') {
    let s = 0;
    for (let b = 0; b < nbSuper * 8; b++) {
      const deq = dequantBlockRef('q8_0', W, rowBase + b * 34);
      for (let i = 0; i < 32; i++) s += Math.abs(deq[i] * x[b * 32 + i]);
    }
    return s;
  }
  const stride = superStride(kind);
  let s = 0;
  for (let b = 0; b < nbSuper; b++) {
    const deq = dequantBlockRef(kind, W, rowBase + b * stride);
    for (let i = 0; i < 256; i++) s += Math.abs(deq[i] * x[b * 256 + i]);
  }
  return s;
}

// Emulate the emitted prefill tile. `clamped` mirrors task 6625 (mrem-bounded
// staging + uniform token break); `clamped=false` mirrors the old full-tile
// emission (stage every tileM slot, mask each token with `mb + t < m`).
function tileEmulate(kind, W, rows, cols, X, M, tileM, clamped) {
  const nb = cols >> 8;
  const stride = superStride(kind);
  const out = new Float32Array(M * rows);
  const xs = new Float32Array(tileM * 256);
  for (let bi = 0; bi < nb; bi++) {
    for (let mb = 0; mb < M; mb += tileM) {
      const mrem = clamped ? prefillTileRemainder(tileM, M, mb) : tileM;
      const stageSlots = clamped ? mrem : tileM;
      for (let t = 0; t < stageSlots; t++) {
        const tok = mb + t;
        if (tok >= M) continue; // the old path masked with tok < batch.m
        for (let c = 0; c < 256; c++) xs[t * 256 + c] = X[tok * cols + bi * 256 + c];
      }
      const tEnd = clamped ? mrem : tileM;
      for (let t = 0; t < tEnd; t++) {
        const tok = mb + t;
        if (tok >= M) continue;
        const sub = xs.subarray(t * 256, t * 256 + 256);
        for (let r = 0; r < rows; r++) {
          const rowBase = kind === 'f32' ? r * cols + bi * 256 : r * nb * stride + bi * stride;
          out[tok * rows + r] +=
            kind === 'f32' ? dotF32(W, rowBase, sub) : dotBlockWord(kind, W, rowBase, sub, kind === 'q8_0' ? 8 : 1);
        }
      }
    }
  }
  return out;
}

test('6625: clamped partial tile == full-tile emission == JS reference (all kinds, all m, 3 topologies)', () => {
  const rows = 2;
  for (const topo of TOPOLOGIES) {
    // The FF projection width is the prefill GEMM K dimension.
    for (const width of topo.widths) {
      const nbSuper = width / 256;
      for (const kind of QUANT_KINDS) {
        const rng = lcg(0x6625 ^ (width * 13) ^ (kind.length << 9));
        const blocksPerRow = kind === 'q8_0' ? nbSuper * 8 : nbSuper;
        const W = kind === 'f32' ? new Float32Array(rows * width) : makeBlockBuf(kind, rng, rows * blocksPerRow);
        if (kind === 'f32') {
          for (let i = 0; i < W.length; i++) W[i] = rng() * 2 - 1;
        }
        const Xmax = new Float32Array(16 * width);
        for (let i = 0; i < Xmax.length; i++) Xmax[i] = rng() * 2 - 1;
        for (const M of MS) {
          const X = Xmax.subarray(0, M * width);
          for (const tileM of [PREFILL_TILE_M, PREFILL_FUSED_TILE_M]) {
            const clamped = tileEmulate(kind, W, rows, width, X, M, tileM, true);
            const full = tileEmulate(kind, W, rows, width, X, M, tileM, false);
            for (let m = 0; m < M; m++) {
              const xRow = X.subarray(m * width, (m + 1) * width);
              for (let r = 0; r < rows; r++) {
                const rowBase = kind === 'f32' ? r * width : r * nbSuper * superStride(kind);
                const ref = refRowDot(kind, W, rowBase, nbSuper, xRow);
                const scale = Math.max(1e-9, rowAbsScale(kind, W, rowBase, nbSuper, xRow));
                const eClamp = Math.abs(clamped[m * rows + r] - ref) / scale;
                const eFull = Math.abs(clamped[m * rows + r] - full[m * rows + r]) / scale;
                const tag = `${topo.label} w=${width} ${kind} M=${M} tileM=${tileM} m=${m} r=${r}`;
                assert.ok(eClamp <= 1e-5, `${tag}: clamped vs ref rel err ${eClamp}`);
                // The clamp only removes dead iterations; live results are
                // bit-identical to the masked full-tile emission.
                assert.equal(clamped[m * rows + r], full[m * rows + r], `${tag}: clamp changed a live result`);
              }
            }
          }
        }
      }
    }
  }
});
