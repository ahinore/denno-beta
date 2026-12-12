// Task 6580: WebGPU GQA / full-attention decode & prefill vectorised f16
// KV-cache reads + hoisted KV row offset + tightened online-softmax accumulators.
//
// Covers:
//   * WGSL hygiene across the full flag matrix (packed f16 vs f32 KV, aligned /
//     odd head dims, attn gate on/off, subgroups on/off) for all four kernels in
//     scope: 1-pass GQA decode, split-K pass 1, per-head batched prefill and the
//     GQA-grouped batched prefill. One entry point, zero lint violations,
//     <= 16 KiB workgroup memory, <= 8 storage bindings;
//   * the rewrite itself: an aligned head dim declares the same vector KV view
//     the full_prep writer stores through (`array<vec2<u32>>` / `array<vec4<f32>>`)
//     and reads a lane's four columns with ONE `kv_k[base >> 2u]` vector load,
//     the lane-invariant `kvh * dh + c0` offset is hoisted out of the KV scan
//     (exactly one `kvOff` declaration, no per-position re-derivation), and an
//     odd head dim keeps the scalar array + clamped tail read;
//   * online-softmax accumulator liveness: the running max is retired into `nm`
//     immediately after `corr` is derived (so the old max is dead across the sum
//     / V-accumulator updates) and the unrolled paths no longer materialise an
//     `m4` / `m4_<slot>` temporary;
//   * the vector read addressing itself: `base >> 2u` is exact for every
//     (position, kv head, lane) of the three shipping topologies, and the
//     `vec2<u32>` word pair it addresses is byte-identical to the pair the
//     full_prep writer stores;
//   * numerical parity of the vectorised read mirror against the independent
//     multi-pass scalar reference, packed f16 and f32, short and long context,
//     at the split-K boundary lengths (255 / 256 / 257 / 384) and for the GQA
//     group ratios of TinySwallow-1.5B (12/2, dh 128, group 6), Qwen3.5-0.8B
//     (8/2, dh 128, group 4) and Qwen3.5-2B (8/2, dh 256, group 4).
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  buildFullAttnGqaWgsl,
  buildFullAttnGqaSplitKWgsl,
  buildFullAttnBatchWgsl,
  buildFullAttnBatchGqaWgsl,
  attnDhAligned,
  attnKvArrayType,
  attnVecKvLoadExpr,
  kvVecRead4,
  jsFullAttnKvVecRead,
  jsFullAttnBatchPrefillKvVecRead,
  jsFullAttnGqaSplitK,
  refFullAttnScalar,
  splitKPartitionsFor,
  SPLIT_K_THRESHOLD,
  SPLIT_K_DEFAULT,
  packF16Pair,
  unpackF16Pair,
  lintWgslHygiene,
  sumWorkgroupBytes,
} from './game_webgpu_engine.mjs';

const KERNELS = [
  ['gqa', buildFullAttnGqaWgsl],
  ['splitk', buildFullAttnGqaSplitKWgsl],
  ['batch', buildFullAttnBatchWgsl],
  ['batchgqa', buildFullAttnBatchGqaWgsl],
];
const DH_LIST = [0, 12, 64, 128, 130, 256];
const SG_MODES = [
  { label: 'barrier', opts: {} },
  { label: 'sg32', opts: { subgroups: true, subgroupSize: 32 } },
  { label: 'sg64', opts: { subgroups: true, subgroupSize: 64 } },
];

function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function maxAbsDiff(a, b) {
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
}

function countStorageBindings(src) {
  return (src.match(/var<storage/g) || []).length;
}

function randRows(rng, n, width) {
  const rows = [];
  for (let t = 0; t < n; t++) {
    const row = new Float32Array(width);
    for (let d = 0; d < width; d++) row[d] = rng() * 2 - 1;
    rows.push(row);
  }
  return rows;
}

// Pack a row array into the on-device f16 KV cache layout: one u32 word per two
// columns, exactly what full_prep writes (pack2x16float low half first).
function packRows(rows, kvDim) {
  const wpr = kvDim >> 1;
  const words = new Uint32Array(rows.length * wpr);
  for (let t = 0; t < rows.length; t++) {
    for (let w = 0; w < wpr; w++) {
      words[t * wpr + w] = packF16Pair(rows[t][2 * w], rows[t][2 * w + 1]);
    }
  }
  return words;
}

// The rows as the kernel sees them after `unpack2x16float` (f16 round-trip).
function roundTripRows(rows, kvDim) {
  const wpr = kvDim >> 1;
  const out = [];
  for (let t = 0; t < rows.length; t++) {
    const row = new Float32Array(kvDim);
    for (let w = 0; w < wpr; w++) {
      const pair = unpackF16Pair(packF16Pair(rows[t][2 * w], rows[t][2 * w + 1]));
      row[2 * w] = pair[0];
      row[2 * w + 1] = pair[1];
    }
    out.push(row);
  }
  return out;
}

// Flatten [position][column] rows into the one flat buffer the kernels bind.
function flattenRows(rows, kvDim) {
  const flat = new Float32Array(rows.length * kvDim);
  for (let t = 0; t < rows.length; t++) flat.set(rows[t], t * kvDim);
  return flat;
}

// The three shipping GQA topologies (n_head / n_kv_head / head_dim).
const TOPOLOGIES = [
  { label: 'TinySwallow-1.5B', nHead: 12, nKvHead: 2, dh: 128, group: 6, gate: false },
  { label: 'Qwen3.5-0.8B', nHead: 8, nKvHead: 2, dh: 128, group: 4, gate: true },
  { label: 'Qwen3.5-2B', nHead: 8, nKvHead: 2, dh: 256, group: 4, gate: true },
];

// ---------------------------------------------------------------------------
// 1. Lint + budget hygiene across the full flag matrix.
// ---------------------------------------------------------------------------
test('6580: all four attention kernels pass hygiene lint and stay inside budget', () => {
  let built = 0;
  for (const [name, build] of KERNELS) {
    for (const packKv of [false, true]) {
      for (const dh of DH_LIST) {
        for (const gate of [false, true]) {
          for (const sg of SG_MODES) {
            const src = build(packKv, { ...sg.opts, dh, group: 6, hasAttnGate: gate });
            built += 1;
            const tag = `${name}/pk${packKv}/dh${dh}/gate${gate}/${sg.label}`;
            assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
            assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lint`);
            assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: workgroup memory`);
            assert.ok(countStorageBindings(src) <= 8, `${tag}: storage bindings`);
            assert.match(src, /let kvOff = kvh \* dh/, `${tag}: hoisted kvOff`);
          }
        }
      }
    }
  }
  assert.equal(built, KERNELS.length * 2 * DH_LIST.length * 2 * SG_MODES.length, 'audited variant count drifted');
});

// ---------------------------------------------------------------------------
// 2. Aligned reads are one vector load; odd head dims keep the scalar tail.
// ---------------------------------------------------------------------------
test('6580: aligned head dims read the KV cache with one vector load per lane', () => {
  for (const [name, build] of KERNELS) {
    for (const packKv of [false, true]) {
      for (const dh of [64, 128, 256]) {
        const src = build(packKv, { dh, group: 6 });
        const tag = `${name}/pk${packKv}/dh${dh}`;
        // The declaration mirrors the full_prep writer's vector store type.
        const decl = packKv ? 'array<vec2<u32>>' : 'array<vec4<f32>>';
        assert.match(src, new RegExp(`kv_k: ${decl.replace(/[<>]/g, '\\$&')};`), `${tag}: kv_k ${decl}`);
        assert.match(src, new RegExp(`kv_v: ${decl.replace(/[<>]/g, '\\$&')};`), `${tag}: kv_v ${decl}`);
        // Every KV read is a single aligned vector index; no scalar word pair.
        assert.ok(!/kv_k\[[^\]]*>> 1u\]/.test(src), `${tag}: scalar kv_k word index leaked`);
        assert.ok(!/kv_v\[[^\]]*>> 1u\]/.test(src), `${tag}: scalar kv_v word index leaked`);
        assert.match(src, /kv_k\[[A-Za-z0-9_]* ?>> 2u\]/, `${tag}: vector kv_k read`);
        assert.match(src, /kv_v\[[A-Za-z0-9_]* ?>> 2u\]/, `${tag}: vector kv_v read`);
        if (packKv) {
          assert.match(src, /unpack2x16float\([A-Za-z0-9_]+\.x\)/, `${tag}: low half unpack`);
          assert.match(src, /unpack2x16float\([A-Za-z0-9_]+\.y\)/, `${tag}: high half unpack`);
        } else {
          assert.ok(!/unpack2x16float/.test(src), `${tag}: f32 KV must not unpack`);
        }
      }
    }
  }
});

test('6580: odd head dims keep the scalar KV array and the clamped tail read', () => {
  for (const [name, build] of KERNELS) {
    for (const packKv of [false, true]) {
      for (let dh of [13, 130]) {
        const src = build(packKv, { dh, group: 6 });
        const tag = `${name}/pk${packKv}/dh${dh}`;
        assert.match(src, packKv ? /kv_k: array<u32>;/ : /kv_k: array<f32>;/, `${tag}: scalar decl`);
        assert.ok(!/array<vec2<u32>>/.test(src) && !/array<vec4<f32>>/.test(src), `${tag}: no vector KV array`);
        assert.ok(!/kv_k\[[^\]]*>> 2u\]/.test(src), `${tag}: no vector kv_k read`);
        assert.match(src, /let kvOff = kvh \* dh;/, `${tag}: hoisted kvOff without c0`);
        // Task 6760: the packed tail read unpacks the word once into a
        // temporary and selects the half by column parity, so the assertion
        // tracks the word unpack rather than an inline `select(unpack(...))`.
        assert.match(
          src,
          packKv ? /select\(k[0-9]+\.y, k[0-9]+\.x, / : /vec4<f32>\(kv_k\[/,
          `${tag}: clamped tail read`,
        );
        if (packKv) assert.match(src, /unpack2x16float\(kv_k\[/, `${tag}: packed tail word unpack`);
      }
    }
  }
});

test('6580: the KV row offset is hoisted once and never re-derived per position', () => {
  for (const [name, build] of KERNELS) {
    for (const dh of [64, 128, 130, 256]) {
      const src = build(true, { dh, group: 6 });
      const tag = `${name}/dh${dh}`;
      assert.equal((src.match(/let kvOff =/g) || []).length, 1, `${tag}: exactly one kvOff`);
      // No scan step re-derives the lane/head offset from kvh * dh.
      assert.ok(!/t \* kv_dim \+ kvh \* dh/.test(src), `${tag}: per-position kvh * dh base`);
      assert.ok(!/\(t \+ \d+u\) \* kv_dim \+ kvh \* dh/.test(src), `${tag}: per-step kvh * dh base`);
      assert.match(src, /let (?:base|rb|base0) = (?:t|t \+ 0u) \* kv_dim \+ kvOff;/, `${tag}: scan base uses kvOff`);
    }
  }
});

// ---------------------------------------------------------------------------
// 3. Online-softmax accumulators: old max retired early, no m4 temporary.
// ---------------------------------------------------------------------------
test('6580: online-softmax updates retire the running max before the accumulators', () => {
  for (const [name, build] of KERNELS) {
    const src = build(true, { dh: 128, group: 6 });
    const tag = name;
    // Batch kernels use max_s[mi]; the per-slot GQA kernels use max<slot>.
    const batchRe = /max_s\[mi\] = (?:new_max|nm);\n\s*sum_p\[mi\] = sum_p\[mi\] \* corr/;
    const slotRe = /max\d+ = nm\d+;\n\s*sum\d+ = sum\d+ \* corr\d+/;
    assert.ok(batchRe.test(src) || slotRe.test(src), `${tag}: max must be retired before sum update`);
    // The old ordering (sum/acc before the max store) must be gone.
    assert.ok(!/sum_p\[mi\] = sum_p\[mi\] \* corr \+ w;\n\s*acc\[mi\] = acc\[mi\] \* corr \+ w \* v(v)?4;\n\s*max_s\[mi\] = new_max;/.test(src), `${tag}: stale max store`);
    assert.ok(!/sum\d+ = sum\d+ \* corr\d+ \+ w\d+;\n\s*acc\d+ = acc\d+ \* corr\d+ \+ w\d+ \* v4;\n\s*max\d+ = nm\d+;/.test(src), `${tag}: stale slot max store`);
    // No materialised per-slot step max temporary in the unrolled paths.
    assert.ok(!/let m4_\d+ = /.test(src), `${tag}: m4_<slot> temporary`);
    assert.ok(!/let m4 = max\(/.test(src), `${tag}: m4 temporary`);
  }
});

// ---------------------------------------------------------------------------
// 4. Vector read addressing matches the writer layout exactly.
// ---------------------------------------------------------------------------
test('6580: base >> 2u is exact and matches the full_prep vector store words', () => {
  for (const topo of TOPOLOGIES) {
    const kvDim = topo.nKvHead * topo.dh;
    assert.equal(topo.nHead % topo.nKvHead, 0, `${topo.label}: heads must divide`);
    assert.equal(topo.nHead / topo.nKvHead, topo.group, `${topo.label}: group ratio`);
    assert.ok(attnDhAligned(topo.dh), `${topo.label}: aligned head dim`);
    const lanes = topo.dh / 4;
    const rng = lcg(0x6580 ^ topo.dh);
    const rows = randRows(rng, 8, kvDim);
    const words = packRows(rows, kvDim);
    const flat = flattenRows(rows, kvDim);
    for (let h = 0; h < topo.nHead; h++) {
      const kvh = Math.floor(h / topo.group);
      for (let t = 0; t < 8; t++) {
        for (let j = 0; j < lanes; j++) {
          const c0 = j * 4;
          const base = t * kvDim + kvh * topo.dh + c0;
          assert.equal(base % 4, 0, `${topo.label} h${h} t${t} lane${j}: base ${base} not 4-aligned`);
          // The writer stores columns [c0, c0+4) of this row as ONE vec2<u32> at
          // word index base/2 (= vec index base/4), low half = columns c0, c0+1.
          const w0 = words[(t * kvDim + kvh * topo.dh + c0) >> 1];
          const w1 = words[((t * kvDim + kvh * topo.dh + c0) >> 1) + 1];
          const got = kvVecRead4(words, t, c0, { packed: true, dh: topo.dh, kvDim, kvh });
          assert.deepEqual(got, unpackF16Pair(w0).concat(unpackF16Pair(w1)), `${topo.label} h${h} t${t} lane${j}: packed read`);
          const f32row = kvVecRead4(flat, t, c0, { packed: false, dh: topo.dh, kvDim, kvh });
          const off = kvh * topo.dh + c0;
          assert.deepEqual(f32row, [rows[t][off], rows[t][off + 1], rows[t][off + 2], rows[t][off + 3]], `${topo.label} h${h} t${t} lane${j}: f32 read`);
        }
      }
    }
  }
  // The declared storage type tracks the layout and the head-dim alignment.
  assert.equal(attnKvArrayType(true, true), 'array<vec2<u32>>');
  assert.equal(attnKvArrayType(false, true), 'array<vec4<f32>>');
  assert.equal(attnKvArrayType(true, false), 'array<u32>');
  assert.equal(attnKvArrayType(false, false), 'array<f32>');
  assert.match(attnVecKvLoadExpr('kv_k', 'base', 'k4', true, 'k'), /kv_k\[base >> 2u\]/);
  assert.match(attnVecKvLoadExpr('kv_k', 'base', 'k4', false, 'k'), /^k4 = kv_k\[base >> 2u\];$/);
});

// ---------------------------------------------------------------------------
// 5. Decode parity: packed f16 / f32 vector reads vs the scalar reference.
// ---------------------------------------------------------------------------
test('6580: vectorised decode reads match the scalar reference on short and long context', () => {
  const rng = lcg(0x65801);
  for (const topo of TOPOLOGIES) {
    const kvDim = topo.nKvHead * topo.dh;
    const scale = 1 / Math.sqrt(topo.dh);
    for (const tLen of [1, 7, 63, 300, 512]) {
      const K = randRows(rng, tLen, kvDim);
      const V = randRows(rng, tLen, kvDim);
      const Krt = roundTripRows(K, kvDim);
      const Vrt = roundTripRows(V, kvDim);
      const Kv = packRows(K, kvDim);
      const Vv = packRows(V, kvDim);
      const Kflat = flattenRows(K, kvDim);
      const Vflat = flattenRows(V, kvDim);
      for (let h = 0; h < topo.nHead; h += Math.max(1, Math.floor(topo.nHead / 3))) {
        const kvh = Math.floor(h / topo.group);
        // The scalar reference sees only this kv head's dh-column slice.
        const Kref = Krt.map((r) => r.subarray(kvh * topo.dh, (kvh + 1) * topo.dh));
        const Vref = Vrt.map((r) => r.subarray(kvh * topo.dh, (kvh + 1) * topo.dh));
        const Kex = K.map((r) => r.subarray(kvh * topo.dh, (kvh + 1) * topo.dh));
        const Vex = V.map((r) => r.subarray(kvh * topo.dh, (kvh + 1) * topo.dh));
        const q = new Float32Array(topo.dh);
        for (let d = 0; d < topo.dh; d++) q[d] = rng() * 2 - 1;
        const tag = `${topo.label} h${h} tLen${tLen}`;
        // packed f16 vector read vs the reference on the same round-tripped rows
        const gotP = jsFullAttnKvVecRead(q, Kv, Vv, topo.dh, scale, tLen, { packed: true, kvDim, kvh });
        const refP = refFullAttnScalar(q, Kref, Vref, topo.dh, scale, tLen);
        assert.ok(maxAbsDiff(gotP, refP) <= 1e-5, `${tag} packed: diff ${maxAbsDiff(gotP, refP)}`);
        // f32 vector read vs the reference on the exact rows
        const gotF = jsFullAttnKvVecRead(q, Kflat, Vflat, topo.dh, scale, tLen, { packed: false, kvDim, kvh });
        const refF = refFullAttnScalar(q, Kex, Vex, topo.dh, scale, tLen);
        assert.ok(maxAbsDiff(gotF, refF) <= 1e-5, `${tag} f32: diff ${maxAbsDiff(gotF, refF)}`);
        // The f16 cache is a faithful approximation of the f32 path.
        assert.ok(maxAbsDiff(gotP, gotF) <= 5e-3, `${tag}: f16 vs f32 diff ${maxAbsDiff(gotP, gotF)}`);
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 6. Split-K boundary lengths.
// ---------------------------------------------------------------------------
test('6580: split-K partitions switch exactly at the threshold', () => {
  assert.equal(SPLIT_K_THRESHOLD, 256);
  assert.equal(SPLIT_K_DEFAULT, 4);
  assert.equal(splitKPartitionsFor(SPLIT_K_THRESHOLD - 1), 1);
  assert.equal(splitKPartitionsFor(SPLIT_K_THRESHOLD), SPLIT_K_DEFAULT);
  assert.equal(splitKPartitionsFor(SPLIT_K_THRESHOLD + 1), SPLIT_K_DEFAULT);
});

test('6580: split-K decode parity holds across the boundary lengths', () => {
  const rng = lcg(0x65802);
  for (const topo of TOPOLOGIES) {
    const kvDim = topo.nKvHead * topo.dh;
    const scale = 1 / Math.sqrt(topo.dh);
    for (const tLen of [1, 127, 255, 256, 257, 384]) {
      const K = randRows(rng, tLen, kvDim);
      const V = randRows(rng, tLen, kvDim);
      const Krt = roundTripRows(K, kvDim);
      const Vrt = roundTripRows(V, kvDim);
      const Kv = packRows(K, kvDim);
      const Vv = packRows(V, kvDim);
      const splits = splitKPartitionsFor(tLen);
      const q = new Float32Array(topo.dh);
      for (let d = 0; d < topo.dh; d++) q[d] = rng() * 2 - 1;
      const tag = `${topo.label} tLen${tLen} splits${splits}`;
      // Split-K merges the same vector-read partials; parity is exact to f32.
      const gotP = jsFullAttnGqaSplitK(q, Krt, Vrt, topo.dh, scale, tLen, { splits });
      const refP = refFullAttnScalar(q, Krt, Vrt, topo.dh, scale, tLen);
      assert.ok(maxAbsDiff(gotP, refP) <= 1e-5, `${tag} packed-rows: diff ${maxAbsDiff(gotP, refP)}`);
      // And the vectorised read mirror (single split chunk) matches the same ref.
      const gotVec = jsFullAttnKvVecRead(q, Kv, Vv, topo.dh, scale, tLen, { packed: true, kvDim, kvh: 0 });
      assert.ok(maxAbsDiff(gotVec, refP) <= 1e-5, `${tag} vec-read: diff ${maxAbsDiff(gotVec, refP)}`);
    }
  }
});

// ---------------------------------------------------------------------------
// 7. Batched M > 1 prefill parity (shared KV scan, causal mask).
// ---------------------------------------------------------------------------
test('6580: vectorised batched prefill reads match the scalar reference for M = 1..13', () => {
  const rng = lcg(0x65803);
  for (const topo of TOPOLOGIES) {
    const kvDim = topo.nKvHead * topo.dh;
    const scale = 1 / Math.sqrt(topo.dh);
    for (const M of [1, 4, 8, 13]) {
      for (const basePos of [0, 7, 300]) {
        const total = basePos + M;
        const K = randRows(rng, total, kvDim);
        const V = randRows(rng, total, kvDim);
        const Krt = roundTripRows(K, kvDim);
        const Vrt = roundTripRows(V, kvDim);
        const Kv = packRows(K, kvDim);
        const Vv = packRows(V, kvDim);
        const Kflat = flattenRows(K, kvDim);
        const Vflat = flattenRows(V, kvDim);
        const qRows = [];
        for (let mi = 0; mi < M; mi++) {
          const row = new Float32Array(topo.dh);
          for (let d = 0; d < topo.dh; d++) row[d] = rng() * 2 - 1;
          qRows.push(row);
        }
        const tag = `${topo.label} M${M} base${basePos}`;
        const gotP = jsFullAttnBatchPrefillKvVecRead(qRows, Kv, Vv, topo.dh, scale, basePos, { packed: true, kvDim, kvh: 0 });
        const gotF = jsFullAttnBatchPrefillKvVecRead(qRows, Kflat, Vflat, topo.dh, scale, basePos, { packed: false, kvDim, kvh: 0 });
        for (let mi = 0; mi < M; mi++) {
          // Independent scalar reference: query mi attends t <= basePos + mi.
          const ref = refFullAttnScalar(qRows[mi], Krt, Vrt, topo.dh, scale, basePos + mi + 1);
          const refF = refFullAttnScalar(qRows[mi], K, V, topo.dh, scale, basePos + mi + 1);
          assert.ok(maxAbsDiff(gotP[mi], ref) <= 1e-5, `${tag} mi${mi} packed: diff ${maxAbsDiff(gotP[mi], ref)}`);
          assert.ok(maxAbsDiff(gotF[mi], refF) <= 1e-5, `${tag} mi${mi} f32: diff ${maxAbsDiff(gotF[mi], refF)}`);
          assert.ok(maxAbsDiff(gotP[mi], gotF[mi]) <= 5e-3, `${tag} mi${mi}: f16 vs f32 diff`);
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 8. GQA group ratios: every head of a group reads the same KV head.
// ---------------------------------------------------------------------------
test('6580: GQA group heads share one KV head and read identical vectors', () => {
  for (const topo of TOPOLOGIES) {
    const kvDim = topo.nKvHead * topo.dh;
    const rng = lcg(0x65804 ^ topo.dh);
    const rows = randRows(rng, 4, kvDim);
    const words = packRows(rows, kvDim);
    for (let kvh = 0; kvh < topo.nKvHead; kvh++) {
      const headIds = [];
      for (let g = 0; g < topo.group; g++) headIds.push(kvh * topo.group + g);
      assert.equal(headIds.length, topo.group, `${topo.label}: group size`);
      // Every head of this group must resolve to kvh = floor(h / group) and read
      // the identical vector for a given (position, lane).
      const first = [];
      for (let j = 0; j < topo.dh / 4; j++) first.push(kvVecRead4(words, 2, j * 4, { packed: true, dh: topo.dh, kvDim, kvh }));
      for (const h of headIds) {
        assert.equal(Math.floor(h / topo.group), kvh, `${topo.label}: head ${h} kvh`);
        for (let j = 0; j < topo.dh / 4; j++) {
          const got = kvVecRead4(words, 2, j * 4, { packed: true, dh: topo.dh, kvDim, kvh: Math.floor(h / topo.group) });
          assert.deepEqual(got, first[j], `${topo.label}: h${h} lane${j} must reuse kvh${kvh}`);
        }
      }
    }
  }
});
