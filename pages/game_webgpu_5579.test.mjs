// Task 5579: adversarial CPU-only audit of the WebGPU fast paths landed in
// br6580 (vector KV reads), br6585 (register GDN conv), br6590 (zero-alloc decode
// table), br6595 (causal KV skip) and br6600 (packed lm_head), plus the
// denno-wasm / denno-view boundaries they touch.
//
// This file deliberately re-probes the SHARP EDGES of each fast path against
// independent references, not the happy path the feature tasks already cover:
//   * odd / non-multiple-of-4 head dims: attnDhAligned / attnKvArrayType /
//     attnVecKvLoadExpr, the four attention kernels' scalar-tail emission, and
//     the tailClamp JS mirrors (online-softmax, batched prefill, split-K) vs the
//     independent multi-pass scalar reference;
//   * multi-KV-head addressing: the vector read mirror must pick the kvh slice
//     out of a kvDim != dh cache for every kv head (existing tests only ever
//     exercised kvh == 0);
//   * d_conv != 4: the generic ring-buffer fallback of the vec4 conv kernel, the
//     standalone conv mirror and the fused conv+step mirror, incl. the recurrent
//     state after M tokens, for d_conv in {2,3,4,5,8};
//   * causal KV skip at m == 1, pos0 == 0 and pos0 + m == maxCtx (a full tile
//     that lands exactly on the context boundary): plan bookkeeping and exact
//     parity of the strict-causal mirror vs the full scan and the scalar ref;
//   * vocabSize not divisible by 64: per-block candidate coverage, tail-block
//     top rows, and the fused lm_head + top-2 pipeline vs a brute-force full
//     vocabulary scan (with repeat penalty);
//   * topK > 64 and topK == 1: jsTopkCandGroups / jsParallelTopkCand ranking and
//     tie-breaking vs brute force, and jsGreedyArgmax's lowest-id-wins rule;
//   * repeat-penalty bitmask word boundaries: a faithful JS model of the fused
//     kernel's 64-row / 2-word `pen_mask` (bit index `rel >> 5`, `rel & 31`) must
//     reproduce the full-vocabulary penalty exactly across the 31/32 word split
//     and the 63/64 block split.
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
  jsFullAttnOnlineSoftmax,
  jsFullAttnBatchPrefill,
  jsFullAttnBatchPrefillCausalSkip,
  jsFullAttnGqaSplitK,
  refFullAttnScalar,
  fullAttnCausalSkipPlan,
  splitKPartitionsFor,
  SPLIT_K_THRESHOLD,
  packF16Pair,
  unpackF16Pair,
  lintWgslHygiene,
  sumWorkgroupBytes,
  countStorageBindings,
  buildGdnConvVec4Wgsl,
  buildGdnConvStepWgsl,
  jsGdnConvAll,
  jsGdnConvStepFused,
  refGdnStepScalar,
  jsLmHeadCandidates,
  jsLmHeadTopkFused,
  jsTopkCandGroups,
  jsParallelTopkCand,
  jsGreedyArgmax,
  applySparseRepeatPenalty,
  applyFullVocabReferencePenalty,
  buildUniquePenaltyTokens,
  buildLmHeadFusedTopkWgsl,
  buildTopkCandWgsl,
  LMHEAD_ROWS_PER_WG,
} from './game_webgpu_engine.mjs';

// ---------------------------------------------------------------------------
// Deterministic helpers (self-contained, no shared harness).
// ---------------------------------------------------------------------------
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randRows(rng, n, width) {
  const rows = [];
  for (let i = 0; i < n; i++) {
    const row = new Float32Array(width);
    for (let d = 0; d < width; d++) row[d] = rng() * 2 - 1;
    rows.push(row);
  }
  return rows;
}

function maxAbsDiff(a, b) {
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
}

// Pack a row array into the on-device packed-f16 KV layout (one u32 per two
// columns, low half = first column), exactly what full_prep writes.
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

function flattenRows(rows, kvDim) {
  const flat = new Float32Array(rows.length * kvDim);
  for (let t = 0; t < rows.length; t++) flat.set(rows[t], t * kvDim);
  return flat;
}

// The rows as the kernel sees them after unpack2x16float (f16 round-trip).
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

const KERNELS = [
  ['gqa', buildFullAttnGqaWgsl],
  ['splitk', buildFullAttnGqaSplitKWgsl],
  ['batch', buildFullAttnBatchWgsl],
  ['batchgqa', buildFullAttnBatchGqaWgsl],
];

// ---------------------------------------------------------------------------
// 1. Odd / non-multiple-of-4 head dims: alignment predicate, storage type,
//    load expression, and the scalar-tail emission of every attention kernel.
// ---------------------------------------------------------------------------
test('5579: attnDhAligned / attnKvArrayType classify head dims by % 4 exactly', () => {
  for (const [dh, aligned] of [
    [0, true],
    [-4, true],
    [1, false],
    [2, false],
    [3, false],
    [4, true],
    [12, true],
    [13, false],
    [64, true],
    [128, true],
    [130, false],
    [255, false],
    [256, true],
    [257, false],
  ]) {
    assert.equal(attnDhAligned(dh), aligned, `attnDhAligned(${dh})`);
  }
  // Storage type follows both the layout and the alignment.
  assert.equal(attnKvArrayType(true, true), 'array<vec2<u32>>');
  assert.equal(attnKvArrayType(false, true), 'array<vec4<f32>>');
  assert.equal(attnKvArrayType(true, false), 'array<u32>');
  assert.equal(attnKvArrayType(false, false), 'array<f32>');
  // Vector load expression is one aligned index for both layouts.
  assert.match(attnVecKvLoadExpr('kv_k', 'base', 'k4', false, 'k'), /^k4 = kv_k\[base >> 2u\];$/);
  assert.match(attnVecKvLoadExpr('kv_k', 'base', 'k4', true, 'k'), /kv_k\[base >> 2u\]/);
});

test('5579: every attention kernel emits the scalar clamped tail for odd dh', () => {
  for (const [name, build] of KERNELS) {
    for (const packKv of [false, true]) {
      for (const dh of [1, 3, 13, 130, 255]) {
        const src = build(packKv, { dh, group: 6 });
        const tag = `${name}/pk${packKv}/dh${dh}`;
        assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lint`);
        assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: workgroup memory`);
        assert.ok(countStorageBindings(src) <= 8, `${tag}: storage bindings`);
        // Scalar KV array + clamped tail read, never the vector view.
        assert.match(src, packKv ? /kv_k: array<u32>;/ : /kv_k: array<f32>;/, `${tag}: scalar decl`);
        assert.ok(!/array<vec2<u32>>/.test(src) && !/array<vec4<f32>>/.test(src), `${tag}: no vector array`);
        assert.ok(!/kv_k\[[^\]]*>> 2u\]/.test(src), `${tag}: no vector kv_k read`);
        assert.match(src, /min\(c0 \+ 1u, dh - 1u\)/, `${tag}: c1 clamp`);
        assert.match(src, /min\(c0 \+ 2u, dh - 1u\)/, `${tag}: c2 clamp`);
        assert.match(src, /min\(c0 \+ 3u, dh - 1u\)/, `${tag}: c3 clamp`);
        assert.match(src, /select\(0\.0, 1\.0, c0 \+ 3u < dh\)/, `${tag}: qmask tail`);
      }
    }
  }
});

test('5579: odd-dh tailClamp mirrors match the scalar reference', () => {
  const rng = mulberry32(0x55790a);
  for (const dh of [1, 3, 7, 13, 66, 130, 255]) {
    const scale = 1 / Math.sqrt(dh);
    const lanes = Math.ceil(dh / 4);
    for (const tLen of [1, 5, 64, 300]) {
      const K = randRows(rng, tLen, dh);
      const V = randRows(rng, tLen, dh);
      const q = new Float32Array(dh);
      for (let d = 0; d < dh; d++) q[d] = rng() * 2 - 1;
      // Online-softmax decode mirror.
      const got = jsFullAttnOnlineSoftmax(q, K, V, dh, scale, tLen, { laneCount: lanes, tailClamp: true });
      const ref = refFullAttnScalar(q, K, V, dh, scale, tLen);
      assert.ok(maxAbsDiff(got, ref) <= 1e-4, `decode dh=${dh} tLen=${tLen}`);
      // Split-K mirror (partition switch at the threshold).
      const sk = jsFullAttnGqaSplitK(q, K, V, dh, scale, tLen, {
        splits: splitKPartitionsFor(tLen),
        laneCount: lanes,
        tailClamp: true,
      });
      assert.ok(maxAbsDiff(sk, ref) <= 1e-4, `splitk dh=${dh} tLen=${tLen}`);
      // Batched prefill mirror.
      for (const M of [1, 3, 8]) {
        const qRows = randRows(rng, M, dh);
        const KK = randRows(rng, tLen + M, dh);
        const VV = randRows(rng, tLen + M, dh);
        const batch = jsFullAttnBatchPrefill(qRows, KK, VV, dh, scale, tLen, {
          laneCount: lanes,
          tailClamp: true,
        });
        for (let mi = 0; mi < M; mi++) {
          const r = refFullAttnScalar(qRows[mi], KK, VV, dh, scale, tLen + mi + 1);
          assert.ok(maxAbsDiff(batch[mi], r) <= 1e-4, `batch dh=${dh} tLen=${tLen} M=${M} mi=${mi}`);
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 2. Multi-KV-head addressing: the vector read mirror must pick the kvh slice
//    out of a kvDim != dh cache for every kv head (existing parity only used 0).
// ---------------------------------------------------------------------------
test('5579: vector KV read mirror addresses every KV head of a GQA cache', () => {
  const topo = [
    { label: 'TinySwallow-1.5B', nHead: 12, nKvHead: 2, dh: 128, group: 6 },
    { label: 'Qwen3.5-0.8B', nHead: 8, nKvHead: 2, dh: 128, group: 4 },
    { label: 'Qwen3.5-2B', nHead: 8, nKvHead: 2, dh: 256, group: 4 },
  ];
  const rng = mulberry32(0x55790b);
  for (const t of topo) {
    const kvDim = t.nKvHead * t.dh;
    const scale = 1 / Math.sqrt(t.dh);
    for (const tLen of [1, 7, 63, 300]) {
      const K = randRows(rng, tLen, kvDim);
      const V = randRows(rng, tLen, kvDim);
      const Krt = roundTripRows(K, kvDim);
      const Vrt = roundTripRows(V, kvDim);
      const Kv = packRows(K, kvDim);
      const Vv = packRows(V, kvDim);
      const Kflat = flattenRows(K, kvDim);
      const Vflat = flattenRows(V, kvDim);
      for (let kvh = 0; kvh < t.nKvHead; kvh++) {
        const q = new Float32Array(t.dh);
        for (let d = 0; d < t.dh; d++) q[d] = rng() * 2 - 1;
        const Kref = Krt.map((r) => r.subarray(kvh * t.dh, (kvh + 1) * t.dh));
        const Vref = Vrt.map((r) => r.subarray(kvh * t.dh, (kvh + 1) * t.dh));
        const Kex = K.map((r) => r.subarray(kvh * t.dh, (kvh + 1) * t.dh));
        const Vex = V.map((r) => r.subarray(kvh * t.dh, (kvh + 1) * t.dh));
        const refP = refFullAttnScalar(q, Kref, Vref, t.dh, scale, tLen);
        const refF = refFullAttnScalar(q, Kex, Vex, t.dh, scale, tLen);
        const gotP = jsFullAttnKvVecRead(q, Kv, Vv, t.dh, scale, tLen, { packed: true, kvDim, kvh });
        const gotF = jsFullAttnKvVecRead(q, Kflat, Vflat, t.dh, scale, tLen, { packed: false, kvDim, kvh });
        const tag = `${t.label} kvh${kvh} tLen${tLen}`;
        assert.ok(maxAbsDiff(gotP, refP) <= 1e-5, `${tag}: packed ${maxAbsDiff(gotP, refP)}`);
        assert.ok(maxAbsDiff(gotF, refF) <= 1e-5, `${tag}: f32 ${maxAbsDiff(gotF, refF)}`);
        // The per-lane vector read is the raw column slice for this kv head.
        const probeRow = tLen > 1 ? 1 : 0;
        for (let j = 0; j < t.dh / 4; j++) {
          const c0 = j * 4;
          const got = kvVecRead4(Kflat, probeRow, c0, { packed: false, dh: t.dh, kvDim, kvh });
          const off = kvh * t.dh + c0;
          assert.deepEqual(got, [K[probeRow][off], K[probeRow][off + 1], K[probeRow][off + 2], K[probeRow][off + 3]], `${tag} lane${j}`);
        }
      }
      // Batched mirror also honours kvh (own cache sized for basePos + M).
      const M = 4;
      const basePos = 3;
      const qRows = randRows(rng, M, t.dh);
      const KK = randRows(rng, basePos + M, kvDim);
      const VV = randRows(rng, basePos + M, kvDim);
      const KKrt = roundTripRows(KK, kvDim);
      const VVrt = roundTripRows(VV, kvDim);
      const KKv = packRows(KK, kvDim);
      const VVv = packRows(VV, kvDim);
      for (let kvh = 0; kvh < t.nKvHead; kvh++) {
        const got = jsFullAttnBatchPrefillKvVecRead(qRows, KKv, VVv, t.dh, scale, basePos, {
          packed: true,
          kvDim,
          kvh,
        });
        for (let mi = 0; mi < M; mi++) {
          // refFullAttnScalar is per-kv-head: slice the kvh columns explicitly.
          const Kref = KKrt.map((r) => r.subarray(kvh * t.dh, (kvh + 1) * t.dh));
          const Vref = VVrt.map((r) => r.subarray(kvh * t.dh, (kvh + 1) * t.dh));
          const r2 = refFullAttnScalar(qRows[mi], Kref, Vref, t.dh, scale, basePos + mi + 1);
          assert.ok(maxAbsDiff(got[mi], r2) <= 1e-5, `${t.label} batch kvh${kvh} mi${mi} ${maxAbsDiff(got[mi], r2)}`);
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 3. d_conv != 4: the generic ring-buffer fallback of the vec4 conv kernel, the
//    standalone conv mirror, and the fused conv+step mirror, incl. state.
// ---------------------------------------------------------------------------
test('5579: vec4 GDN conv emits a d_conv==4 fast path and an exact generic fallback', () => {
  const src = buildGdnConvVec4Wgsl();
  assert.deepEqual(lintWgslHygiene(src), [], 'vec4 conv lint');
  assert.match(src, /if \(dc == 4u\) \{/, 'd_conv==4 fast path');
  assert.match(src, /for \(var t: u32 = 0u; t \+ 1u < cs; t = t \+ 1u\)/, 'generic shift loop');
  assert.match(src, /if \(cs > 0u\) \{/, 'generic state tail write');
  assert.match(src, /conv_state\[\(c0 \+ 3u\) \* cs \+ cs - 1u\] = cur\[3\];/, 'generic tail channel 3');
  // 4 storage buffers + 1 uniform binding, well within the workgroup budget.
  assert.equal(countStorageBindings(src), 5, 'vec4 conv bindings (4 storage + 1 uniform)');
  assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, 'vec4 conv workgroup memory');
});

function gdnCase(seed, dims, T) {
  const rng = mulberry32(seed);
  const cfg = { ...dims, rms_eps: 1e-6 };
  const kd = cfg.ssm_nk * cfg.ssm_dk;
  const vd = cfg.ssm_nv * cfg.ssm_dv;
  const qkvDim = 2 * kd + vd;
  const dc = cfg.ssm_d_conv;
  const cs = dc - 1;
  const stateLen = cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv;
  const rand = (n, s) => {
    const a = new Float32Array(n);
    for (let i = 0; i < n; i++) a[i] = (rng() * 2 - 1) * s;
    return a;
  };
  const ssmConst = rand(2 * cfg.ssm_nv + cfg.ssm_dv, 0.5);
  for (let h = 0; h < cfg.ssm_nv; h++) ssmConst[h] = -Math.abs(ssmConst[h]) - 0.1;
  return {
    cfg,
    kd,
    vd,
    qkvDim,
    dc,
    cs,
    qkv: rand(T * qkvDim, 1.2),
    convW: rand(qkvDim * dc, 0.9),
    convState0: rand(qkvDim * cs, 0.5),
    z: rand(T * vd, 1.0),
    alpha: rand(T * cfg.ssm_nv, 0.8),
    beta: rand(T * cfg.ssm_nv, 0.8),
    ssmConst,
    ssmState0: rand(stateLen, 0.4),
  };
}

test('5579: standalone conv mirror matches the scalar ring buffer for d_conv != 4', () => {
  for (const dc of [2, 3, 4, 5, 8]) {
    for (const dims of [
      { ssm_nk: 1, ssm_nv: 1, ssm_dk: 4, ssm_dv: 4 },
      { ssm_nk: 2, ssm_nv: 2, ssm_dk: 8, ssm_dv: 16 },
      { ssm_nk: 2, ssm_nv: 2, ssm_dk: 6, ssm_dv: 8 },
    ]) {
      const c = gdnCase(0x5579 ^ (dc * 131 + dims.ssm_dk), { ...dims, ssm_d_conv: dc }, 7);
      const { cfg, qkvDim, dc: dconv, cs, qkv, convW } = c;
      const stA = Float32Array.from(c.convState0);
      const stB = Float32Array.from(c.convState0);
      const out = jsGdnConvAll(cfg, qkv, convW, stA, 7);
      const ref = new Float32Array(7 * qkvDim);
      for (let t = 0; t < 7; t++) {
        for (let ch = 0; ch < qkvDim; ch++) {
          let acc = 0;
          for (let k = 0; k < cs; k++) acc += convW[ch * dconv + k] * stB[ch * cs + k];
          acc += convW[ch * dconv + cs] * qkv[t * qkvDim + ch];
          for (let k = 0; k + 1 < cs; k++) stB[ch * cs + k] = stB[ch * cs + k + 1];
          if (cs > 0) stB[ch * cs + cs - 1] = qkv[t * qkvDim + ch];
          ref[t * qkvDim + ch] = acc / (1 + Math.exp(-acc));
        }
      }
      assert.ok(maxAbsDiff(out, ref) <= 1e-4, `conv d_conv=${dc} ${JSON.stringify(dims)}`);
      assert.ok(maxAbsDiff(stA, stB) <= 1e-5, `conv state d_conv=${dc} ${JSON.stringify(dims)}`);
    }
  }
});

test('5579: fused conv+step mirror matches the scalar reference for d_conv != 4', () => {
  for (const dc of [2, 3, 5]) {
    for (const dims of [
      { ssm_nk: 2, ssm_nv: 2, ssm_dk: 8, ssm_dv: 8 },
      { ssm_nk: 2, ssm_nv: 2, ssm_dk: 6, ssm_dv: 8 },
    ]) {
      const T = 9; // > cs for every case -> the ring buffer wraps.
      const c = gdnCase(0x55791 ^ (dc * 977 + dims.ssm_dk), { ...dims, ssm_d_conv: dc }, T);
      const { cfg, vd, qkvDim, dc: dconv, cs } = c;
      // Reference: independent conv pass -> scalar recurrence.
      const stRef = Float64Array.from(c.convState0);
      const convRef = new Float64Array(T * qkvDim);
      for (let t = 0; t < T; t++) {
        for (let ch = 0; ch < qkvDim; ch++) {
          const cur = c.qkv[t * qkvDim + ch];
          let acc = 0;
          for (let k = 0; k < cs; k++) acc += c.convW[ch * dconv + k] * stRef[ch * cs + k];
          acc += c.convW[ch * dconv + cs] * cur;
          for (let k = 0; k + 1 < cs; k++) stRef[ch * cs + k] = stRef[ch * cs + k + 1];
          if (cs > 0) stRef[ch * cs + cs - 1] = cur;
          convRef[t * qkvDim + ch] = acc / (1 + Math.exp(-acc));
        }
      }
      const sRef = Float32Array.from(c.ssmState0);
      const yRef = refGdnStepScalar(cfg, Float32Array.from(convRef), c.z, c.alpha, c.beta, c.ssmConst, sRef, T);
      // Sequential single-token fused mirror.
      const convSeq = Float32Array.from(c.convState0);
      const sSeq = Float32Array.from(c.ssmState0);
      const ySeq = new Float32Array(T * vd);
      for (let t = 0; t < T; t++) {
        const yt = jsGdnConvStepFused(
          cfg,
          c.qkv.subarray(t * qkvDim, (t + 1) * qkvDim),
          c.convW,
          convSeq,
          c.z.subarray(t * vd, (t + 1) * vd),
          c.alpha.subarray(t * cfg.ssm_nv, (t + 1) * cfg.ssm_nv),
          c.beta.subarray(t * cfg.ssm_nv, (t + 1) * cfg.ssm_nv),
          c.ssmConst,
          sSeq,
          1,
        );
        ySeq.set(yt, t * vd);
      }
      const tag = `d_conv=${dc} ${JSON.stringify(dims)}`;
      assert.ok(maxAbsDiff(ySeq, yRef) <= 1e-4, `${tag}: y`);
      assert.ok(maxAbsDiff(sSeq, sRef) <= 1e-4, `${tag}: ssm state`);
      assert.ok(maxAbsDiff(convSeq, Float32Array.from(stRef)) <= 1e-4, `${tag}: conv state`);
    }
  }
  // The fused kernel itself keeps the generic fallback branch for d_conv != 4.
  const fused = buildGdnConvStepWgsl();
  assert.match(fused, /for \(var t: u32 = 0u; t \+ 1u < cs; t = t \+ 1u\)/, 'fused generic shift loop');
});

// ---------------------------------------------------------------------------
// 4. Causal KV skip at m == 1, pos0 == 0 and pos0 + m == maxCtx.
// ---------------------------------------------------------------------------
test('5579: fullAttnCausalSkipPlan is exact at m=1, pos0=0 and the maxCtx edge', () => {
  // m == 1 is plain decode: nothing skipped.
  for (const pos0 of [0, 1, 8, 511]) {
    const p = fullAttnCausalSkipPlan(pos0, 1);
    assert.equal(p.keptUpdates, pos0 + 1, `pos0=${pos0} kept`);
    assert.equal(p.naiveUpdates, pos0 + 1, `pos0=${pos0} naive`);
    assert.equal(p.skippedUpdates, 0, `pos0=${pos0} skipped`);
  }
  // pos0 == 0, a full tile: only the lower triangle is kept.
  const fresh = fullAttnCausalSkipPlan(0, 16);
  assert.equal(fresh.prefixUpdates, 0);
  assert.equal(fresh.diagUpdates, 136);
  assert.equal(fresh.skippedUpdates, 120);
  // pos0 + m == maxCtx == 512: a full tile landing exactly on the context bound.
  const maxCtx = 512;
  const pos0 = maxCtx - 16;
  const edge = fullAttnCausalSkipPlan(pos0, 16);
  assert.equal(edge.kvEnd, maxCtx, 'kvEnd is exactly maxCtx');
  assert.equal(edge.prefixUpdates, pos0 * 16);
  assert.equal(edge.diagUpdates, 136);
  assert.equal(edge.keptUpdates, pos0 * 16 + 136);
  assert.equal(edge.naiveUpdates, maxCtx * 16);
  assert.equal(edge.skippedUpdates, 120, 'the same upper triangle as a fresh tile');
  // m is clamped to the 16-row prefill tile.
  assert.equal(fullAttnCausalSkipPlan(0, 40).m, 16);
  assert.equal(fullAttnCausalSkipPlan(5, 0).keptUpdates, 0);
});

test('5579: strict-causal mirror is exact at m=1, pos0=0 and pos0+m==maxCtx', () => {
  const rng = mulberry32(0x55790c);
  const maxCtx = 512;
  const shapes = [
    { label: 'm1-pos0', basePos: 0, m: 1 },
    { label: 'm1-mid', basePos: 300, m: 1 },
    { label: 'm1-edge', basePos: maxCtx - 1, m: 1 },
    { label: 'full-edge', basePos: maxCtx - 16, m: 16 },
    { label: 'pos0-0', basePos: 0, m: 16 },
  ];
  for (const dh of [64, 128, 130, 256]) {
    const scale = 1 / Math.sqrt(dh);
    for (const shape of shapes) {
      const { basePos, m } = shape;
      const tLen = basePos + m;
      const qRows = randRows(rng, m, dh);
      const K = randRows(rng, tLen, dh);
      const V = randRows(rng, tLen, dh);
      const fast = jsFullAttnBatchPrefillCausalSkip(qRows, K, V, dh, scale, basePos, {});
      const full = jsFullAttnBatchPrefill(qRows, K, V, dh, scale, basePos, {});
      const plan = fullAttnCausalSkipPlan(basePos, m);
      assert.equal(fast.stats.dots, plan.keptUpdates, `${shape.label} dh${dh}: dots`);
      assert.equal(fast.stats.kvRowsLoaded, plan.kvEnd, `${shape.label} dh${dh}: kv rows`);
      for (let mi = 0; mi < m; mi++) {
        const dFull = maxAbsDiff(fast.out[mi], full[mi]);
        assert.ok(dFull <= 1e-6, `${shape.label} dh${dh} mi${mi}: full-scan ${dFull}`);
        const ref = refFullAttnScalar(qRows[mi], K, V, dh, scale, basePos + mi + 1);
        assert.ok(maxAbsDiff(fast.out[mi], ref) <= 1e-5, `${shape.label} dh${dh} mi${mi}: scalar-ref`);
      }
      if (m === 1) assert.equal(plan.skippedUpdates, 0, `${shape.label}: nothing skipped`);
    }
  }
});

// ---------------------------------------------------------------------------
// 5. vocabSize not divisible by 64: candidate coverage, tail blocks, fused top-2.
// ---------------------------------------------------------------------------
const SENT = -1.0000000150474662e30; // Float32Array(-1e30)

function bruteTopK(logits, K, penalty = 1.0, history = null) {
  const p = Float32Array.from(logits);
  if (history && penalty > 1.0) applyFullVocabReferencePenalty(p, history, penalty);
  const order = Array.from(p, (v, i) => ({ i, v })).sort((a, b) => b.v - a.v || a.i - b.i);
  return order.slice(0, K);
}

test('5579: non-multiple-of-64 vocab keeps every row and the true tail top rows', () => {
  for (const vocab of [1, 63, 64, 65, 127, 129, 191, 1000]) {
    const logits = Float32Array.from({ length: vocab }, (_, i) => ((i * 13) % 29) - 14 + i * 1e-5);
    const cand = jsLmHeadCandidates(logits, 0, vocab, { rowsPerWg: 64, candPerWg: 2 });
    // No duplicate candidate ids, all in range.
    assert.equal(new Set(cand.ids).size, cand.ids.length, `vocab=${vocab}: dup ids`);
    for (const id of cand.ids) assert.ok(id >= 0 && id < vocab, `vocab=${vocab}: id ${id}`);
    // Candidate count: 2 per full 64-block, min(2, tail) for the last block.
    const blocks = Math.ceil(vocab / 64);
    let want = 0;
    for (let b = 0; b < blocks; b++) want += Math.min(2, Math.min(vocab, (b + 1) * 64) - b * 64);
    assert.equal(cand.ids.length, want, `vocab=${vocab}: candidate count`);
    // Tail block's top rows are still its true top rows.
    const lastStart = (blocks - 1) * 64;
    const tail = bruteTopK(logits.subarray(lastStart, vocab), 2).map((r) => r.i + lastStart);
    const gotTail = cand.ids.slice(-Math.min(2, vocab - lastStart));
    assert.deepEqual(gotTail, tail, `vocab=${vocab}: tail block top rows`);
  }
});

test('5579: fused lm_head + top-2 equals a brute-force scan for non-64 vocab sizes', () => {
  for (const vocab of [1, 63, 64, 65, 100, 127, 129, 191, 200, 1000]) {
    const rng = mulberry32(vocab * 7 + 1);
    for (const penalty of [1.0, 1.3, 2.0]) {
      const logits = Float32Array.from({ length: vocab }, () => rng() * 4 - 2);
      const hn = Math.floor(rng() * 120);
      const history = [];
      for (let i = 0; i < hn; i++) history.push(Math.floor(rng() * (vocab + 10)));
      const out = jsLmHeadTopkFused(logits, history, penalty);
      // Fold the 256-group candidate buffer to the global top-2.
      const g2 = jsTopkCandGroups(out.ids, out.vals, 1, 2);
      const ref = bruteTopK(logits, 2, penalty, history);
      const tag = `vocab=${vocab} pen=${penalty}`;
      for (let k = 0; k < 2; k++) {
        if (k < ref.length) {
          assert.equal(g2.ids[k], ref[k].i, `${tag} k${k}: id`);
          assert.ok(Math.abs(g2.vals[k] - ref[k].v) <= 1e-5, `${tag} k${k}: val`);
        } else {
          assert.equal(g2.ids[k], 0, `${tag} k${k}: padded id`);
          assert.equal(g2.vals[k], SENT, `${tag} k${k}: sentinel`);
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 6. topK > 64 and topK == 1 tie-breaking.
// ---------------------------------------------------------------------------
test('5579: jsTopkCandGroups ranks/tie-breaks exactly for topK 1..70', () => {
  const rng = mulberry32(0x55790d);
  for (const n of [1, 2, 5, 64, 100, 300, 512]) {
    for (const topK of [1, 2, 3, 8, 64, 65, 70]) {
      for (const numGroups of [1, 256]) {
        const ids = [];
        const vals = [];
        for (let i = 0; i < n; i++) {
          ids.push(i);
          vals.push(Math.floor(rng() * 5) - 2); // small ints -> heavy ties
        }
        const got = jsTopkCandGroups(ids, vals, numGroups, topK);
        const chunk = Math.max(1, Math.ceil(n / numGroups));
        const expIds = [];
        const expVals = [];
        for (let g = 0; g < numGroups; g++) {
          const s = g * chunk;
          const e = Math.min(s + chunk, n);
          const arr = [];
          for (let i = s; i < e; i++) arr.push({ id: ids[i], v: vals[i] });
          arr.sort((a, b) => b.v - a.v || a.id - b.id);
          for (let k = 0; k < topK; k++) {
            if (k < arr.length) {
              expIds.push(arr[k].id);
              expVals.push(arr[k].v);
            } else {
              expIds.push(0);
              expVals.push(SENT);
            }
          }
        }
        for (let i = 0; i < expIds.length; i++) {
          assert.equal(got.ids[i], expIds[i], `n=${n} K=${topK} ng=${numGroups} slot${i}: id`);
          assert.equal(got.vals[i], expVals[i], `n=${n} K=${topK} ng=${numGroups} slot${i}: val`);
        }
      }
    }
  }
  // topK == 1 is exactly the global argmax with lowest-id tie-break.
  const ids = Uint32Array.from([9, 4, 7, 4, 1]);
  const vals = Float32Array.from([3, 3, 3, 3, 3]);
  const one = jsTopkCandGroups(ids, vals, 1, 1);
  assert.equal(one.ids[0], 1, 'topK=1 tie -> lowest id');
  assert.equal(one.vals[0], 3);
});

test('5579: jsParallelTopkCand and jsGreedyArgmax agree on tie-breaking', () => {
  // Explicit global tie: lowest id must win across workgroup blocks.
  const logits = new Float32Array(200).fill(-5);
  logits[3] = 9;
  logits[130] = 9;
  logits[199] = 9;
  const cand = jsLmHeadCandidates(logits, 0, 200, { rowsPerWg: 64, candPerWg: 2 });
  assert.equal(jsGreedyArgmax(cand.ids, cand.vals).id, 3, 'greedy tie -> lowest id');
  // jsParallelTopkCand over the candidate buffer keeps the same total order.
  const par = jsParallelTopkCand(cand.ids, cand.vals, 3);
  assert.equal(par.ids[0], 3);
  assert.equal(par.vals[0], 9);
  // NaN candidates never win; sentinel-only buffers never produce a real token.
  assert.equal(jsGreedyArgmax([0, 1, 2], [NaN, 4, NaN]).id, 1, 'NaN ignored');
  const empty = jsGreedyArgmax([0, 0], [-1e30, -1e30]);
  assert.equal(empty.id, 0);
  assert.equal(empty.val, -1e30);
  // The WGSL builders keep their documented topK range.
  assert.throws(() => buildTopkCandWgsl({ topK: 0 }), RangeError);
  assert.throws(() => buildTopkCandWgsl({ topK: 9 }), RangeError);
  assert.throws(() => buildLmHeadFusedTopkWgsl('q4k', { topK: 65 }), RangeError);
  // Every supported topK stays lint-clean.
  for (const K of [1, 2, 8]) {
    assert.deepEqual(lintWgslHygiene(buildTopkCandWgsl({ topK: K })), [], `topk K=${K} lint`);
  }
});

// ---------------------------------------------------------------------------
// 7. Repeat-penalty bitmask word boundaries: a faithful JS model of the fused
//    kernel's 64-row / 2-word pen_mask must reproduce the full-vocab penalty.
// ---------------------------------------------------------------------------
// The emitted WGSL builds one workgroup-local 64-bit mask per workgroup:
//   lrow = token - row_base;  if in [wid*64, wid*64+64):
//     rel = lrow - wid*64;  atomicOr(&pen_mask[rel >> 5], 1 << (rel & 31))
// then applies the penalty to a row iff its bit is set. This model mirrors that
// exactly so an off-by-one at the 31/32 word split or the 63/64 block split
// shows up as a numeric mismatch.
function blockPenMask(tokens, rowBase, wid) {
  const words = [0, 0];
  const blockBase = wid * 64;
  for (const tok of tokens) {
    const lrow = (tok - rowBase) >>> 0;
    if (lrow >= blockBase && lrow < blockBase + 64) {
      const rel = lrow - blockBase;
      words[rel >> 5] = (words[rel >> 5] | ((1 << (rel & 31)) >>> 0)) >>> 0;
    }
  }
  return words;
}

function applyBlockMaskPenalty(logits, tokens, rowBase, penalty) {
  const out = Float32Array.from(logits);
  const blocks = Math.ceil(logits.length / 64);
  for (let wid = 0; wid < blocks; wid++) {
    const mask = blockPenMask(tokens, rowBase, wid);
    for (let r = 0; r < 64; r++) {
      const row = wid * 64 + r;
      if (row >= logits.length) break;
      const bit = (mask[r >> 5] >>> (r & 31)) & 1;
      if (bit) {
        const v = out[row];
        out[row] = v > 0 ? v / penalty : v * penalty;
      }
    }
  }
  return out;
}

test('5579: repeat-penalty bitmask crosses the 31/32 and 63/64 boundaries exactly', () => {
  // Histories chosen so unique tokens land on both sides of the word split and
  // the block split.
  for (const vocab of [1, 31, 32, 33, 63, 64, 65, 96, 127, 128, 200]) {
    const hist = [];
    // Include ids 30, 31, 32, 33, 62, 63, 64, 65 and a spread of others.
    for (const id of [30, 31, 32, 33, 62, 63, 64, 65, 0, 1, 5, 99, 127, 199]) hist.push(id);
    const rng = mulberry32(vocab * 31 + 7);
    for (let i = 0; i < 40; i++) hist.push(Math.floor(rng() * (vocab + 10)));
    // buildUniquePenaltyTokens mirrors the WGSL dedup + vocab filter.
    const tokens = buildUniquePenaltyTokens(hist, vocab);
    assert.equal(new Set(tokens).size, tokens.length, `vocab=${vocab}: unique`);
    for (const t of tokens) assert.ok(t < vocab, `vocab=${vocab}: token ${t} in range`);
    const logits = Float32Array.from({ length: vocab }, (_, i) => Math.sin(i * 1.7) * 2);
    for (const penalty of [1.3, 2.0]) {
      const ref = applyFullVocabReferencePenalty(Float32Array.from(logits), tokens, penalty);
      const mask = applyBlockMaskPenalty(logits, tokens, 0, penalty);
      assert.ok(maxAbsDiff(mask, ref) <= 1e-6, `vocab=${vocab} pen=${penalty}: mask model`);
      // The sparse penalty mirror also matches the full scan.
      const sparse = applySparseRepeatPenalty(Float32Array.from(logits), hist, penalty, vocab);
      assert.ok(maxAbsDiff(sparse, ref) <= 1e-6, `vocab=${vocab} pen=${penalty}: sparse`);
    }
    // row_base == halfRows (the second fused lm_head chunk) still hits the same
    // absolute tokens at the right local rows.
    const half = Math.floor(vocab / 2);
    const chunkLogits = Float32Array.from({ length: vocab - half }, (_, i) => Math.cos(i) * 2);
    const localTokens = tokens.filter((t) => t >= half);
    const refChunk = applyFullVocabReferencePenalty(
      Float32Array.from(chunkLogits),
      localTokens.map((t) => t - half),
      1.5,
    );
    const maskChunk = applyBlockMaskPenalty(chunkLogits, localTokens, half, 1.5);
    assert.ok(maxAbsDiff(maskChunk, refChunk) <= 1e-6, `vocab=${vocab}: row_base chunk`);
  }
  // Penalty inactive (<= 1.0) is a clean no-op on both mirrors.
  const logits = Float32Array.from([1, -1, 2]);
  assert.deepEqual(Array.from(applySparseRepeatPenalty(Float32Array.from(logits), [0, 1], 1.0)), Array.from(logits));
  // Token ids >= vocab are filtered before the mask is built.
  assert.deepEqual(buildUniquePenaltyTokens([5, 5, 7, 5], 7), [5]);
});
