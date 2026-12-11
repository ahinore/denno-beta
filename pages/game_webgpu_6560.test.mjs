// Task 6560: full_prep KV-cache vector-write + hoisted row-base audit.
//
// Covers:
//   * WGSL hygiene across every flag (packed f16 KV vs f32 KV, interleaved vs
//     NeoX RoPE, QK-norm on/off, attention gate on/off, subgroups on/off,
//     aligned / unknown / odd head dims): one entry point, zero lint violations,
//     <= 16 KiB workgroup memory, unchanged 8-binding layout;
//   * the Task 6560 rewrite itself: every per-(token, head) row base is hoisted
//     once in main(), the KV write no longer re-derives `mi * kv_dim + h * dh` /
//     `pos * kv_dim + h * dh` per column, and an aligned head dim emits ONE
//     vec2<u32> (packed f16) / vec4<f32> store per lane while an odd head dim
//     keeps the scalar declaration + parity-paired tail;
//   * exact KV-write column coverage: simulating the lane partition (vec4 column
//     groups + scalar tail) proves every head column is written exactly once for
//     aligned and odd head dims, in both KV layouts;
//   * <= 1e-5 parity of the fused prep against an independent scalar reference
//     across M = 1, 4, 8, 13 prefill tokens (each token is one workgroup row of
//     the same kernel), for aligned and odd head dims and both RoPE layouts.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  buildFullPrepWgsl,
  jsFullPrep,
  lintWgslHygiene,
  sumWorkgroupBytes,
  OPTIMIZATION_CATALOG,
  OPTIMIZATION_COUNT,
} from './game_webgpu_engine.mjs';

const DH_LIST = [0, 12, 64, 128, 130, 256];
const SG_MODES = [
  { label: 'barrier', opts: {} },
  { label: 'sg16', opts: { subgroups: true, subgroupSize: 16 } },
  { label: 'sg32', opts: { subgroups: true, subgroupSize: 32 } },
  { label: 'sg64', opts: { subgroups: true, subgroupSize: 64 } },
];

function parseBindings(src) {
  const out = [];
  const re = /@group\(0\)\s*@binding\((\d+)\)/g;
  let m;
  while ((m = re.exec(src)) !== null) out.push(Number(m[1]));
  return out;
}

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

// Independent scalar reference: per-head RMSNorm (or packed bias add), the
// partial RoPE, then the V bias. Deliberately NOT the lane-partitioned mirror,
// so the parity test compares two different summation orders.
function refPrepRows(qg, kIn, vIn, aux, o) {
  const { nHead: H, nKvHead: KVH, dh, nRot, pos, theta, eps, hasAttnGate, hasQkNorm, ropeNeox } = o;
  const qStride = hasAttnGate ? 2 : 1;
  const qDim = H * dh;
  const kvDim = KVH * dh;
  const q = new Float32Array(qDim);
  const k = new Float32Array(kvDim);
  const v = new Float32Array(kvDim);
  const normRow = (src, off, w, out, ooff) => {
    let ss = 0;
    for (let d = 0; d < dh; d++) ss += src[off + d] * src[off + d];
    const inv = 1 / Math.sqrt(ss / dh + eps);
    for (let d = 0; d < dh; d++) out[ooff + d] = src[off + d] * inv * w[d];
  };
  for (let h = 0; h < H; h++) {
    if (hasQkNorm) normRow(qg, h * qStride * dh, aux, q, h * dh);
    else for (let d = 0; d < dh; d++) q[h * dh + d] = qg[h * qStride * dh + d] + aux[h * dh + d];
  }
  for (let h = 0; h < KVH; h++) {
    if (hasQkNorm) normRow(kIn, h * dh, aux.subarray(dh), k, h * dh);
    else for (let d = 0; d < dh; d++) k[h * dh + d] = kIn[h * dh + d] + aux[qDim + h * dh + d];
  }
  if (theta > 0 && nRot > 0) {
    for (const [vec, heads] of [[q, H], [k, KVH]]) {
      for (let h = 0; h < heads; h++) {
        const base = h * dh;
        const snap = vec.slice(base, base + dh);
        if (ropeNeox) {
          const half = nRot >> 1;
          for (let j = 0; j < half; j++) {
            const ang = pos * Math.pow(theta, (-2 * j) / nRot);
            const c = Math.cos(ang);
            const s = Math.sin(ang);
            vec[base + j] = snap[j] * c - snap[j + half] * s;
            vec[base + j + half] = snap[j] * s + snap[j + half] * c;
          }
        } else {
          for (let d = 0; d < nRot; d++) {
            const p = d >> 1;
            const ang = pos * Math.pow(theta, (-2 * p) / nRot);
            const c = Math.cos(ang);
            const s = Math.sin(ang);
            const a = snap[p * 2];
            const b = snap[p * 2 + 1];
            vec[base + d] = (d & 1) === 0 ? a * c - b * s : a * s + b * c;
          }
        }
      }
    }
  }
  const vBiasBase = qDim + kvDim;
  for (let h = 0; h < KVH; h++) {
    for (let d = 0; d < dh; d++) {
      v[h * dh + d] = hasQkNorm ? vIn[h * dh + d] : vIn[h * dh + d] + aux[vBiasBase + h * dh + d];
    }
  }
  return { q, k, v };
}

// ---------------------------------------------------------------------------
// 1. Lint + structural hygiene across the full flag matrix.
// ---------------------------------------------------------------------------
test('6560: full_prep passes hygiene lint and keeps its binding layout across every flag', () => {
  let built = 0;
  for (const packKv of [false, true]) {
    for (const hasQkNorm of [false, true]) {
      for (const hasAttnGate of [false, true]) {
        for (const ropeNeox of [false, true]) {
          for (const dh of DH_LIST) {
            for (const sg of SG_MODES) {
              const src = buildFullPrepWgsl(packKv, { ...sg.opts, hasQkNorm, hasAttnGate, ropeNeox, dh });
              built += 1;
              const tag = `pk${packKv}/qk${hasQkNorm}/gate${hasAttnGate}/neox${ropeNeox}/dh${dh}/${sg.label}`;
              assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
              assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lint`);
              assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: workgroup memory`);
              const idx = parseBindings(src).sort((a, b) => a - b);
              assert.deepEqual(idx, [0, 1, 2, 3, 4, 5, 6, 7], `${tag}: bindings`);
              assert.match(src, /kv_k\[/, `${tag}: no KV append`);
            }
          }
        }
      }
    }
  }
  assert.equal(built, 2 * 2 * 2 * 2 * DH_LIST.length * SG_MODES.length, 'audited variant count drifted');
});

// ---------------------------------------------------------------------------
// 2. The Task 6560 rewrite: hoisted row bases + one vector KV store per lane.
// ---------------------------------------------------------------------------
test('6560: row bases are hoisted once and the aligned KV write is a single vector store', () => {
  for (const packKv of [false, true]) {
    for (const dh of [64, 128, 256]) {
      const src = buildFullPrepWgsl(packKv, { dh });
      const tag = `pk${packKv}/dh${dh}`;
      // One declaration each, inside main(), off the shared hbase.
      for (const base of ['hbase', 'qg_off', 'k_off', 'kv_off', 'q_off', 'kb_off', 'vb_off']) {
        assert.equal((src.match(new RegExp(`let ${base} =`, 'g')) || []).length, 1, `${tag}: ${base} decl`);
      }
      assert.match(src, /let hbase = h \* dh;/, `${tag}: hbase`);
      assert.match(src, /let k_off = mi \* kv_dim \+ hbase;/, `${tag}: k_off`);
      assert.match(src, /let kv_off = pos \* kv_dim \+ hbase;/, `${tag}: kv_off`);
      assert.match(src, /let qg_off = mi \* qg_dim \+ h \* \du \* dh;/, `${tag}: qg_off stride`);
      // The store block must not re-derive a row base per column.
      const store = src.slice(src.indexOf('// 3. Write q_out / KV.'));
      assert.ok(!/mi \* kv_dim \+ h \* dh/.test(store), `${tag}: per-column K/V input base`);
      assert.ok(!/pos \* kv_dim \+ h \* dh/.test(store), `${tag}: per-column KV cache base`);
      // Aligned: exactly one kv_k and one kv_v store, both vector-typed.
      assert.equal((store.match(/kv_k\[/g) || []).length, 1, `${tag}: kv_k stores`);
      assert.equal((store.match(/kv_v\[/g) || []).length, 1, `${tag}: kv_v stores`);
      assert.match(store, /let kv4 = \(kv_off \+ d4\) >> 2u;/, `${tag}: vector index with lane offset + d4`);
      if (packKv) {
        assert.match(src, /kv_k: array<vec2<u32>>;/, `${tag}: packed vec2<u32> declaration`);
        assert.match(src, /kv_k\[kv4\] = vec2<u32>\(pack2x16float/, `${tag}: packed vec2 store`);
        assert.match(src, /kv_v\[kv4\] = vec2<u32>\(pack2x16float/, `${tag}: packed vec2 V store`);
        assert.ok(!/off_u/.test(store), `${tag}: scalar word offset leaked into aligned path`);
      } else {
        assert.match(src, /kv_k: array<vec4<f32>>;/, `${tag}: f32 vec4 declaration`);
        assert.match(src, /kv_k\[kv4\] = vec4<f32>\(v0, v1, v2, v3\);/, `${tag}: f32 vec4 K store`);
        assert.match(src, /kv_v\[kv4\] = vv4;/, `${tag}: f32 vec4 V store`);
      }
    }
  }
  // Odd / unknown head dims keep the scalar declaration and the parity tail.
  for (const packKv of [false, true]) {
    for (const dh of [0, 13, 130]) {
      const src = buildFullPrepWgsl(packKv, { dh });
      const tag = `pk${packKv}/dh${dh}`;
      assert.match(src, packKv ? /kv_k: array<u32>;/ : /kv_k: array<f32>;/, `${tag}: scalar declaration`);
      assert.ok(!/array<vec2<u32>>/.test(src) && !/array<vec4<f32>>/.test(src), `${tag}: no vector KV array`);
      assert.match(src, /let off = kv_off \+ d4;|let off_u = \(kv_off \+ d4\) >> 1u;/, `${tag}: scalar store`);
      // The tail lane is emitted and reuses the hoisted base.
      assert.match(src, packKv ? /let off_u = \(kv_off \+ d\) >> 1u;/ : /let off = kv_off \+ d;/, `${tag}: tail store`);
    }
  }
});

// ---------------------------------------------------------------------------
// 3. KV-write column coverage: every head column is written exactly once.
// ---------------------------------------------------------------------------
test('6560: simulated lane partition covers every KV column exactly once', () => {
  // Mirrors the emitted lane partition: lanes < nvec write their four-column
  // group; the tail lanes (only reachable for an odd head dim) write one column
  // (f32) or one even/odd pair (packed f16), exactly as the kernel does.
  const cover = (dh, packed) => {
    const nvec = dh >> 2;
    const tstart = nvec << 2;
    const wgSize = dh <= 128 ? 64 : dh <= 256 ? 128 : 256;
    const hits = new Int32Array(dh);
    const add = (d) => { if (d >= 0 && d < dh) hits[d] += 1; };
    for (let tid = 0; tid < wgSize; tid++) {
      if (tid < nvec) {
        for (let k = 0; k < 4; k++) add((tid << 2) + k);
      } else {
        const d = tstart + (tid - nvec);
        if (d >= dh) continue;
        if (packed) {
          if ((d & 1) === 0) { add(d); add(d + 1); }
        } else {
          add(d);
        }
      }
    }
    return hits;
  };
  for (const packed of [false, true]) {
    for (const dh of [12, 64, 128, 130, 256]) {
      const hits = cover(dh, packed);
      const bad = [...hits].filter((n) => n !== 1).length;
      assert.equal(bad, 0, `packed=${packed} dh=${dh}: ${bad} columns not written exactly once`);
    }
  }
});

// ---------------------------------------------------------------------------
// 4. <= 1e-5 parity against the independent scalar reference, M = 1, 4, 8, 13.
// ---------------------------------------------------------------------------
test('6560: fused prep matches the scalar reference <=1e-5 across M = 1, 4, 8, 13', () => {
  const cases = [
    { nHead: 4, nKvHead: 2, dh: 128, nRot: 128, hasQkNorm: true, hasAttnGate: true, ropeNeox: false },
    { nHead: 4, nKvHead: 2, dh: 64, nRot: 64, hasQkNorm: true, hasAttnGate: true, ropeNeox: true },
    { nHead: 2, nKvHead: 1, dh: 128, nRot: 128, hasQkNorm: false, hasAttnGate: false, ropeNeox: true },
    { nHead: 3, nKvHead: 1, dh: 12, nRot: 8, hasQkNorm: true, hasAttnGate: true, ropeNeox: false },
    { nHead: 2, nKvHead: 2, dh: 130, nRot: 128, hasQkNorm: false, hasAttnGate: true, ropeNeox: false },
  ];
  const rng = lcg(0x6560);
  for (const c of cases) {
    const qDim = c.nHead * c.dh;
    const kvDim = c.nKvHead * c.dh;
    const qStride = c.hasAttnGate ? 2 : 1;
    const auxLen = c.hasQkNorm ? 2 * c.dh : qDim + 2 * kvDim;
    const aux = new Float32Array(auxLen);
    for (let i = 0; i < aux.length; i++) aux[i] = c.hasQkNorm ? 0.5 + rng() : rng() * 0.5 - 0.25;
    for (const M of [1, 4, 8, 13]) {
      const base = M === 1 ? 0 : 7;
      // One independent random token per prefill slot (each slot is its own
      // workgroup row in the (n_head + n_kv_head, M) dispatch grid).
      const toks = [];
      for (let mi = 0; mi < M; mi++) {
        const qg = new Float32Array(c.nHead * qStride * c.dh);
        const kIn = new Float32Array(kvDim);
        const vIn = new Float32Array(kvDim);
        for (let i = 0; i < qg.length; i++) qg[i] = rng() * 2 - 1;
        for (let i = 0; i < kvDim; i++) {
          kIn[i] = rng() * 2 - 1;
          vIn[i] = rng() * 2 - 1;
        }
        toks.push({ qg, kIn, vIn });
      }
      for (let mi = 0; mi < M; mi++) {
        const o = { ...c, pos: base + mi, theta: 10000, eps: 1e-6 };
        const { qg, kIn, vIn } = toks[mi];
        const got = jsFullPrep(qg, kIn, vIn, aux, o);
        const ref = refPrepRows(qg, kIn, vIn, aux, o);
        const tag = `dh${c.dh}/rot${c.nRot}/qk${c.hasQkNorm}/gate${c.hasAttnGate}/neox${c.ropeNeox}/M${M}/mi${mi}`;
        assert.ok(maxAbsDiff(got.q, ref.q) <= 1e-5, `${tag}: q diff ${maxAbsDiff(got.q, ref.q)}`);
        assert.ok(maxAbsDiff(got.k, ref.k) <= 1e-5, `${tag}: k diff ${maxAbsDiff(got.k, ref.k)}`);
        assert.ok(maxAbsDiff(got.v, ref.v) <= 1e-5, `${tag}: v diff ${maxAbsDiff(got.v, ref.v)}`);
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 5. Catalog: the new fast path is registered and counted.
// ---------------------------------------------------------------------------
test('6560: fullprep-kv-vec-write is catalogued exactly once', () => {
  assert.ok(OPTIMIZATION_CATALOG.includes('fullprep-kv-vec-write'));
  assert.equal(OPTIMIZATION_CATALOG.filter((id) => id === 'fullprep-kv-vec-write').length, 1);
  assert.equal(OPTIMIZATION_COUNT, OPTIMIZATION_CATALOG.length);
  assert.equal(new Set(OPTIMIZATION_CATALOG).size, OPTIMIZATION_CATALOG.length);
});
