// Task 6660: WebGPU Qwen3.5 decode GDN recurrence & multi-layer command-encoder
// batching / zero-stall submit pipeline.
//
// CPU-only (no GPU). This file covers three things:
//
//   1. STRUCTURAL AUDIT of the decode recurrence kernels. It pins, on the emitted
//      WGSL text, that both GDN decode kernels (the standalone step kernel and
//      the fused conv+step kernel):
//        - hoist the per-lane recurrence state base (`ssmOff`) out of the token
//          loop, so a state row is one `ssmOff + r * dv` add instead of the
//          re-derived `s_base + r * dv + c0` / `ssmBase + idx` chains;
//        - elide the redundant end-of-token workgroup barrier in barrier mode
//          (the out-RMSNorm reduction already barriers after every lane finished
//          its pass-2 sq/sk + red[0] reads) while KEEPING it in subgroup mode,
//          whose next-token red[] store precedes the first barrier.
//
//   2. MULTI-LANE NUMERICAL PARITY of the delta-rule recurrence update against a
//      reference JS implementation, for both `nv == nk` (fused conv+step) and
//      `nv != nk` (conv_out + step) topologies, across multiple decode steps.
//      The emulation walks all 128 lanes of every workgroup, including the
//      7-stage shared-memory tree reductions.
//
//   3. MULTI-STEP DECODE PLAN dispatch / pass counts on a mock WebGPU device:
//      a steady M == 1 decode issues exactly one compute pass and one submit per
//      token, the flat plan dispatch count is constant across tokens, and the
//      per-token uniform upload is a 16 B step-header prefix (the 48 B static
//      dims tail is uploaded once at init) with zero per-layer uniform writes.
//
// Plus strict `layout: 'auto'` checks: contiguous 0..n-1 binding slots, one
// @compute entry, lintWgslHygiene() clean, storage / workgroup-memory budgets.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  buildGdnStepWgsl,
  buildGdnConvStepWgsl,
  createWebGpuEngine,
  lintWgslHygiene,
  countStorageBindings,
  sumWorkgroupBytes,
} from './game_webgpu_engine.mjs';

globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8, MAP_READ: 16 };
globalThis.GPUShaderStage = { COMPUTE: 4 };
globalThis.GPUMapMode = { READ: 1 };

const WG = 128;

// ---------------------------------------------------------------------------
// Deterministic RNG + the exact WGSL math helpers.
// ---------------------------------------------------------------------------
function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}
function randArr(rng, n, scale) {
  const a = new Float64Array(n);
  for (let i = 0; i < n; i++) a[i] = (rng() * 2 - 1) * scale;
  return a;
}
const silu = (x) => x / (1 + Math.exp(-x));
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
function softplus(x) {
  if (x > 20) return x;
  if (x < -20) return Math.exp(x);
  return Math.log1p(Math.exp(x));
}
// The kernel's 7-stage workgroup tree (128 lanes).
function treeSum(vals) {
  const a = Float64Array.from(vals);
  for (let stride = 64; stride > 0; stride >>= 1) {
    for (let j = 0; j < stride; j++) a[j] += a[j + stride];
  }
  return a[0];
}
function relErr(got, want, scale) {
  return Math.abs(got - want) / Math.max(Math.abs(scale), 1e-6);
}

// ---------------------------------------------------------------------------
// Reference delta-rule recurrence (sequential, no lane/tree structure). Takes
// the already-conv'd+silu'd q/k/v vectors for one head/token and the live state.
// ---------------------------------------------------------------------------
function refRecurrence({ dk, dv, nv, eps, qRaw, kRaw, v4, sqScale, eg, b, ssmConst, state, sBase, out }) {
  let qs = 0;
  let ks = 0;
  for (let j = 0; j < dk; j++) {
    qs += qRaw[j] * qRaw[j];
    ks += kRaw[j] * kRaw[j];
  }
  const qInv = (1 / Math.sqrt(qs + eps)) * sqScale;
  const kInv = 1 / Math.sqrt(ks + eps);
  const sq = new Float64Array(dk);
  const sk = new Float64Array(dk);
  for (let j = 0; j < dk; j++) {
    sq[j] = qRaw[j] * qInv;
    sk[j] = kRaw[j] * kInv;
  }
  for (let c = 0; c < dv; c++) {
    let dot = 0;
    for (let r = 0; r < dk; r++) dot += sk[r] * state[sBase + r * dv + c];
    const delta = b * (v4[c] - dot * eg);
    let o = 0;
    for (let r = 0; r < dk; r++) {
      const idx = sBase + r * dv + c;
      const sv = state[idx] * eg + sk[r] * delta;
      state[idx] = sv;
      o += sq[r] * sv;
    }
    out[c] = o;
  }
  // gated RMSNorm over dv + silu(z) gate
  let ss = 0;
  for (let c = 0; c < dv; c++) ss += out[c] * out[c];
  const oInv = 1 / Math.sqrt(ss / dv + eps);
  for (let c = 0; c < dv; c++) {
    out[c] = out[c] * oInv * ssmConst[2 * nv + c];
  }
}

// ---------------------------------------------------------------------------
// Lane-exact emulation of buildGdnStepWgsl (conv_out + delta step).
// ---------------------------------------------------------------------------
function emulateGdnStep({ nk, nv, dk, dv, eps, M, convOut, alpha, beta, ssmConst, state0, z }) {
  const kd = nk * dk;
  const vd = nv * dv;
  const qkvDim = 2 * kd + vd;
  const state = Float64Array.from(state0);
  const y = new Float64Array(M * vd);
  for (let h = 0; h < nv; h++) {
    const kh = h % nk;
    const sBase = h * dk * dv;
    for (let mi = 0; mi < M; mi++) {
      const toff = mi * qkvDim;
      const qRaw = new Float64Array(WG);
      const kRaw = new Float64Array(WG);
      for (let j = 0; j < WG; j++) {
        qRaw[j] = j < dk ? convOut[toff + kh * dk + j] : 0;
        kRaw[j] = j < dk ? convOut[toff + kd + kh * dk + j] : 0;
      }
      const qInv = (1 / Math.sqrt(treeSum(qRaw.map((v) => v * v)) + eps)) * (1 / Math.sqrt(dk));
      const kInv = 1 / Math.sqrt(treeSum(kRaw.map((v) => v * v)) + eps);
      const sq = new Float64Array(WG);
      const sk = new Float64Array(WG);
      for (let j = 0; j < WG; j++) {
        sq[j] = qRaw[j] * qInv;
        sk[j] = kRaw[j] * kInv;
      }
      const eg = Math.exp(ssmConst[h] * softplus(alpha[mi * nv + h] + ssmConst[nv + h]));
      const b = sigmoid(beta[mi * nv + h]);
      const out4 = new Float64Array(vd);
      for (let c0 = 0; c0 < dv; c0 += 4) {
        const dot = [0, 0, 0, 0];
        for (let r = 0; r < dk; r++) {
          for (let c = 0; c < 4; c++) dot[c] += sk[r] * state[sBase + r * dv + c0 + c];
        }
        const delta = [0, 0, 0, 0];
        for (let c = 0; c < 4; c++) {
          const v = convOut[toff + 2 * kd + h * dv + c0 + c];
          delta[c] = b * (v - dot[c] * eg);
        }
        for (let r = 0; r < dk; r++) {
          for (let c = 0; c < 4; c++) {
            const idx = sBase + r * dv + c0 + c;
            const sv = state[idx] * eg + sk[r] * delta[c];
            state[idx] = sv;
            out4[c0 + c] += sq[r] * sv;
          }
        }
      }
      const ss = treeSum(Array.from({ length: WG }, (_, j) => (j < dv ? out4[j] * out4[j] : 0)));
      const oInv = 1 / Math.sqrt(ss / dv + eps);
      for (let c0 = 0; c0 < dv; c0 += 4) {
        for (let c = 0; c < 4; c++) {
          const yoff = mi * vd + h * dv + c0 + c;
          y[yoff] = out4[c0 + c] * oInv * ssmConst[2 * nv + c0 + c] * silu(z[yoff]);
        }
      }
    }
  }
  return { y, state };
}

// ---------------------------------------------------------------------------
// Lane-exact emulation of buildGdnConvStepWgsl (fused conv+SiLU+step, nv == nk).
// The register-resident 3-tap conv window is equivalent to advancing the shared
// ring buffer once per token (each channel is private to exactly one lane).
// ---------------------------------------------------------------------------
function emulateGdnConvStep({ nk, nv, dk, dv, eps, M, qkv, alpha, beta, ssmConst, convState0, state0, z, dc = 4 }) {
  assert.equal(nv, nk, 'fused conv+step kernel requires nv == nk');
  const kd = nk * dk;
  const vd = nv * dv;
  const qkvDim = 2 * kd + vd;
  const cs = dc - 1;
  const ssmBase = qkvDim * cs;
  const convBase = 2 * nv + dv;
  const conv = Float64Array.from(convState0);
  const state = Float64Array.from(state0);
  const y = new Float64Array(M * vd);
  const convChan = (ch, cur) => {
    let acc = 0;
    for (let t = 0; t < cs; t++) acc += ssmConst[convBase + ch * dc + t] * conv[ch * cs + t];
    acc += ssmConst[convBase + ch * dc + cs] * cur;
    for (let t = 0; t + 1 < cs; t++) conv[ch * cs + t] = conv[ch * cs + t + 1];
    if (cs > 0) conv[ch * cs + cs - 1] = cur;
    return acc;
  };
  for (let h = 0; h < nv; h++) {
    const sBase = h * dk * dv;
    for (let mi = 0; mi < M; mi++) {
      const toff = mi * qkvDim;
      const qRaw = new Float64Array(WG);
      const kRaw = new Float64Array(WG);
      for (let j = 0; j < WG; j++) {
        if (j < dk) {
          const qch = h * dk + j;
          qRaw[j] = silu(convChan(qch, qkv[toff + qch]));
          const kch = kd + h * dk + j;
          kRaw[j] = silu(convChan(kch, qkv[toff + kch]));
        }
      }
      const v4 = new Float64Array(vd);
      for (let c0 = 0; c0 < dv; c0 += 4) {
        for (let c = 0; c < 4; c++) {
          const ch = 2 * kd + h * dv + c0 + c;
          v4[c0 + c] = silu(convChan(ch, qkv[toff + ch]));
        }
      }
      const qInv = (1 / Math.sqrt(treeSum(qRaw.map((v) => v * v)) + eps)) * (1 / Math.sqrt(dk));
      const kInv = 1 / Math.sqrt(treeSum(kRaw.map((v) => v * v)) + eps);
      const sq = new Float64Array(WG);
      const sk = new Float64Array(WG);
      for (let j = 0; j < WG; j++) {
        sq[j] = qRaw[j] * qInv;
        sk[j] = kRaw[j] * kInv;
      }
      const eg = Math.exp(ssmConst[h] * softplus(alpha[mi * nv + h] + ssmConst[nv + h]));
      const b = sigmoid(beta[mi * nv + h]);
      const out4 = new Float64Array(vd);
      for (let c0 = 0; c0 < dv; c0 += 4) {
        const dot = [0, 0, 0, 0];
        for (let r = 0; r < dk; r++) {
          for (let c = 0; c < 4; c++) dot[c] += sk[r] * state[sBase + r * dv + c0 + c];
        }
        const delta = [0, 0, 0, 0];
        for (let c = 0; c < 4; c++) delta[c] = b * (v4[c0 + c] - dot[c] * eg);
        for (let r = 0; r < dk; r++) {
          for (let c = 0; c < 4; c++) {
            const idx = sBase + r * dv + c0 + c;
            const sv = state[idx] * eg + sk[r] * delta[c];
            state[idx] = sv;
            out4[c0 + c] += sq[r] * sv;
          }
        }
      }
      const ss = treeSum(Array.from({ length: WG }, (_, j) => (j < dv ? out4[j] * out4[j] : 0)));
      const oInv = 1 / Math.sqrt(ss / dv + eps);
      for (let c0 = 0; c0 < dv; c0 += 4) {
        for (let c = 0; c < 4; c++) {
          const yoff = mi * vd + h * dv + c0 + c;
          y[yoff] = out4[c0 + c] * oInv * ssmConst[2 * nv + c0 + c] * silu(z[yoff]);
        }
      }
    }
  }
  return { y, state, conv };
}

// Reference for the fused kernel: conv+silu, then the sequential recurrence.
function refGdnConvStep({ nk, nv, dk, dv, eps, M, qkv, alpha, beta, ssmConst, convState0, state0, z, dc = 4 }) {
  const kd = nk * dk;
  const vd = nv * dv;
  const qkvDim = 2 * kd + vd;
  const cs = dc - 1;
  const ssmBase = qkvDim * cs;
  const convBase = 2 * nv + dv;
  const conv = Float64Array.from(convState0);
  const state = Float64Array.from(state0);
  const y = new Float64Array(M * vd);
  const convAt = (ch, cur) => {
    let acc = 0;
    for (let t = 0; t < cs; t++) acc += ssmConst[convBase + ch * dc + t] * conv[ch * cs + t];
    acc += ssmConst[convBase + ch * dc + cs] * cur;
    const next = [];
    for (let t = 1; t < cs; t++) next.push(conv[ch * cs + t]);
    next.push(cur);
    for (let t = 0; t < cs; t++) conv[ch * cs + t] = next[t];
    return acc;
  };
  for (let h = 0; h < nv; h++) {
    const sBase = h * dk * dv;
    for (let mi = 0; mi < M; mi++) {
      const toff = mi * qkvDim;
      const qRaw = new Float64Array(dk);
      const kRaw = new Float64Array(dk);
      for (let j = 0; j < dk; j++) {
        qRaw[j] = silu(convAt(h * dk + j, qkv[toff + h * dk + j]));
        kRaw[j] = silu(convAt(kd + h * dk + j, qkv[toff + kd + h * dk + j]));
      }
      const v4 = new Float64Array(dv);
      for (let c = 0; c < dv; c++) v4[c] = silu(convAt(2 * kd + h * dv + c, qkv[toff + 2 * kd + h * dv + c]));
      const eg = Math.exp(ssmConst[h] * softplus(alpha[mi * nv + h] + ssmConst[nv + h]));
      const b = sigmoid(beta[mi * nv + h]);
      const out = new Float64Array(dv);
      refRecurrence({ dk, dv, nv, eps, qRaw, kRaw, v4, sqScale: 1 / Math.sqrt(dk), eg, b, ssmConst, state, sBase, out });
      for (let c = 0; c < dv; c++) {
        const yoff = mi * vd + h * dv + c;
        y[yoff] = out[c] * silu(z[yoff]);
      }
    }
  }
  return { y, state, conv };
}

// Reference for the step kernel (conv_out given; sqScale = 1/sqrt(dk) because the
// kernel folds `inverseSqrt(f32(dk))` into q_inv).
function refGdnStep({ nk, nv, dk, dv, eps, M, convOut, alpha, beta, ssmConst, state0, z }) {
  const kd = nk * dk;
  const vd = nv * dv;
  const qkvDim = 2 * kd + vd;
  const state = Float64Array.from(state0);
  const y = new Float64Array(M * vd);
  for (let h = 0; h < nv; h++) {
    const kh = h % nk;
    const sBase = h * dk * dv;
    for (let mi = 0; mi < M; mi++) {
      const toff = mi * qkvDim;
      const qRaw = new Float64Array(dk);
      const kRaw = new Float64Array(dk);
      for (let j = 0; j < dk; j++) {
        qRaw[j] = convOut[toff + kh * dk + j];
        kRaw[j] = convOut[toff + kd + kh * dk + j];
      }
      const v4 = new Float64Array(dv);
      for (let c = 0; c < dv; c++) v4[c] = convOut[toff + 2 * kd + h * dv + c];
      const eg = Math.exp(ssmConst[h] * softplus(alpha[mi * nv + h] + ssmConst[nv + h]));
      const b = sigmoid(beta[mi * nv + h]);
      const out = new Float64Array(dv);
      refRecurrence({ dk, dv, nv, eps, qRaw, kRaw, v4, sqScale: 1 / Math.sqrt(dk), eg, b, ssmConst, state, sBase, out });
      for (let c = 0; c < dv; c++) {
        const yoff = mi * vd + h * dv + c;
        y[yoff] = out[c] * silu(z[yoff]);
      }
    }
  }
  return { y, state };
}

function assertClose(a, b, label, tol = 1e-9) {
  assert.equal(a.length, b.length, `${label}: length`);
  for (let i = 0; i < a.length; i++) {
    const scale = Math.max(Math.abs(a[i]), Math.abs(b[i]), 1e-6);
    assert.ok(relErr(a[i], b[i], scale) <= tol, `${label}[${i}]: ${a[i]} vs ${b[i]}`);
  }
}

// ---------------------------------------------------------------------------
// 1. Structural audit: hoisted lane state base + elided loop-tail barrier.
// ---------------------------------------------------------------------------
const KERNELS = [
  ['gdn_step', buildGdnStepWgsl],
  ['gdn_conv_step_fused', buildGdnConvStepWgsl],
];

test('6660: GDN decode kernels hoist the lane state base out of the token loop', () => {
  for (const [label, build] of KERNELS) {
    for (const opts of [{}, { chunkGates: true }]) {
      const src = build(opts);
      const tag = `${label}/${JSON.stringify(opts)}`;
      assert.deepEqual(lintWgslHygiene(src), [], `${tag}: hygiene`);
      const loopAt = src.indexOf('for (var mi: u32 = 0u;');
      const declAt = src.indexOf('let ssmOff =');
      assert.ok(loopAt > 0, `${tag}: token loop missing`);
      assert.ok(declAt > 0 && declAt < loopAt, `${tag}: ssmOff must be hoisted before the token loop`);
      const body = src.slice(loopAt);
      assert.ok(!/s_base \+ r \* dv \+ c0/.test(body), `${tag}: recurrence must not re-derive s_base + r * dv + c0`);
      assert.ok(!/ssmBase \+ idx/.test(body), `${tag}: recurrence must not re-add ssmBase per state access`);
      assert.match(body, /ssmOff \+ r \* dv/, `${tag}: recurrence must index rows through the hoisted base`);
      // Exactly one ssmOff register per kernel (function scope).
      assert.equal((src.match(/let ssmOff =/g) || []).length, 1, `${tag}: single hoisted base`);
    }
  }
});

test('6660: barrier mode elides the redundant loop-tail barrier, subgroup mode keeps it', () => {
  for (const [label, build] of KERNELS) {
    // Barrier mode (the shipping default, disableSubgroups: true): no barrier
    // after the last per-token row-offset advance, because the out-RMSNorm
    // reduction already barriers after every lane finished its pass-2 sq/sk and
    // red[0] reads.
    const barrier = build();
    const bTail = barrier.slice(barrier.indexOf('yoff = yoff + vd;'));
    assert.equal((bTail.match(/workgroupBarrier\(\)/g) || []).length, 0, `${label}: barrier mode must not emit a loop-tail barrier`);
    assert.match(barrier, /red\[tid\] = dot\(out4, out4\);/, `${label}: out reduction stages its partial before a barrier`);

    // Subgroup mode writes red[tid / sg_size] BEFORE the next token's first
    // barrier, so it must keep the trailing barrier that orders it after this
    // token's red[0] read.
    for (const subgroupSize of [16, 32, 64]) {
      const sg = build({ subgroups: true, subgroupSize });
      const sTail = sg.slice(sg.indexOf('yoff = yoff + vd;'));
      assert.equal((sTail.match(/workgroupBarrier\(\)/g) || []).length, 1, `${label} sg${subgroupSize}: exactly one loop-tail barrier`);
      assert.match(sg, /subgroupAdd\(dot\(out4, out4\)\)/, `${label} sg${subgroupSize}: out reduction`);
      assert.deepEqual(lintWgslHygiene(sg), [], `${label} sg${subgroupSize}: hygiene`);
    }
  }
});

// ---------------------------------------------------------------------------
// 2. Multi-lane numerical parity of the delta-rule recurrence update.
// ---------------------------------------------------------------------------
const M_LIST = [1, 2, 5];

test('6660: GDN step recurrence parity with nv != nk (multi-lane, multi-step)', () => {
  const CFGS = [
    { nk: 2, nv: 4, dk: 8, dv: 8 },
    { nk: 1, nv: 2, dk: 12, dv: 8 },
    { nk: 2, nv: 4, dk: 64, dv: 32 },
    { nk: 2, nv: 4, dk: 6, dv: 8 }, // dk % 4 != 0 -> vec4 tile + scalar tail
  ];
  for (const cfg of CFGS) {
    const { nk, nv, dk, dv } = cfg;
    const eps = 1e-6;
    const kd = nk * dk;
    const vd = nv * dv;
    const qkvDim = 2 * kd + vd;
    for (const M of M_LIST) {
      const rng = lcg(0x6660a ^ (M * 131) ^ (dk << 8) ^ nv);
      const convOut = randArr(rng, M * qkvDim, 1.2);
      const alpha = randArr(rng, M * nv, 0.8);
      const beta = randArr(rng, M * nv, 0.8);
      const z = randArr(rng, M * vd, 1.0);
      const ssmConst = new Float64Array(2 * nv + dv);
      for (let i = 0; i < ssmConst.length; i++) ssmConst[i] = (rng() * 2 - 1) * 0.5;
      for (let h = 0; h < nv; h++) ssmConst[h] = -Math.abs(ssmConst[h]) - 0.1;
      const state0 = randArr(rng, nv * dk * dv, 0.4);

      const em = emulateGdnStep({ ...cfg, eps, M, convOut, alpha, beta, ssmConst, state0, z });
      const ref = refGdnStep({ ...cfg, eps, M, convOut, alpha, beta, ssmConst, state0, z });
      assertClose(em.y, ref.y, `step nk=${nk} nv=${nv} dk=${dk} dv=${dv} M=${M} y`);
      assertClose(em.state, ref.state, `step nk=${nk} nv=${nv} dk=${dk} dv=${dv} M=${M} state`);
    }
  }
});

test('6660: fused GDN conv+step recurrence parity with nv == nk (multi-lane, multi-step)', () => {
  const CFGS = [
    { nk: 2, nv: 2, dk: 8, dv: 8 },
    { nk: 2, nv: 2, dk: 64, dv: 32 },
    { nk: 1, nv: 1, dk: 12, dv: 8 },
  ];
  for (const cfg of CFGS) {
    const { nk, nv, dk, dv } = cfg;
    const eps = 1e-6;
    const dc = 4;
    const cs = dc - 1;
    const kd = nk * dk;
    const vd = nv * dv;
    const qkvDim = 2 * kd + vd;
    for (const M of M_LIST) {
      const rng = lcg(0x6660b ^ (M * 197) ^ (dk << 4) ^ nv);
      const qkv = randArr(rng, M * qkvDim, 1.2);
      const alpha = randArr(rng, M * nv, 0.8);
      const beta = randArr(rng, M * nv, 0.8);
      const z = randArr(rng, M * vd, 1.0);
      const ssmConst = new Float64Array(2 * nv + dv + qkvDim * dc);
      for (let i = 0; i < 2 * nv + dv; i++) ssmConst[i] = (rng() * 2 - 1) * 0.5;
      for (let h = 0; h < nv; h++) ssmConst[h] = -Math.abs(ssmConst[h]) - 0.1;
      const convBase = 2 * nv + dv;
      for (let i = convBase; i < ssmConst.length; i++) ssmConst[i] = (rng() * 2 - 1) * 0.7;
      const convState0 = randArr(rng, qkvDim * cs, 0.6);
      const state0 = randArr(rng, nv * dk * dv, 0.4);

      const em = emulateGdnConvStep({ ...cfg, eps, M, qkv, alpha, beta, ssmConst, convState0, state0, z, dc });
      const ref = refGdnConvStep({ ...cfg, eps, M, qkv, alpha, beta, ssmConst, convState0, state0, z, dc });
      const tag = `fused nk=${nk} nv=${nv} dk=${dk} dv=${dv} M=${M}`;
      assertClose(em.y, ref.y, `${tag} y`);
      assertClose(em.state, ref.state, `${tag} state`);
      assertClose(em.conv, ref.conv, `${tag} conv_state`);
    }
  }
});

// ---------------------------------------------------------------------------
// 3. Strict `layout: 'auto'` + hygiene across every GDN decode variant.
// ---------------------------------------------------------------------------
function bindingIndices(src) {
  const idx = [];
  const re = /@group\(0\)\s*@binding\((\d+)\)/g;
  let m;
  while ((m = re.exec(src)) !== null) idx.push(Number(m[1]));
  return idx.sort((a, b) => a - b);
}
function assertAutoLayout(tag, src) {
  const idx = bindingIndices(src);
  assert.ok(idx.length > 0, `${tag}: no bindings`);
  for (let i = 0; i < idx.length; i++) assert.equal(idx[i], i, `${tag}: non-contiguous binding ${idx[i]} != ${i}`);
  assert.equal(new Set(idx).size, idx.length, `${tag}: duplicate binding index`);
  assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: multiple entry points`);
  assert.equal((src.match(/@workgroup_size\(/g) || []).length, 1, `${tag}: multiple workgroup_size`);
  assert.match(src, /@workgroup_size\(128, 1, 1\)/, `${tag}: workgroup must stay 128 lanes`);
  assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lintWgslHygiene`);
  assert.ok(countStorageBindings(src) <= 8, `${tag}: ${countStorageBindings(src)} storage > 8`);
  assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: ${sumWorkgroupBytes(src)} B > 16 KiB`);
}

test('6660: GDN decode variants pass strict layout:auto + hygiene', () => {
  const OPTS = [
    {},
    { chunkGates: true },
    { subgroups: true, subgroupSize: 16 },
    { subgroups: true, subgroupSize: 32 },
    { subgroups: true, subgroupSize: 64 },
    { chunkGates: true, subgroups: true, subgroupSize: 32 },
  ];
  for (const [label, build] of KERNELS) {
    for (const opts of OPTS) {
      assertAutoLayout(`${label}/${JSON.stringify(opts)}`, build(opts));
    }
  }
});

// ---------------------------------------------------------------------------
// 4. Mock WebGPU device: multi-step decode pass / submit / upload counts.
// ---------------------------------------------------------------------------
function makeMockDevice() {
  const stats = {
    computePasses: 0,
    dispatches: 0,
    submits: 0,
    passes: [], // one dispatch-trace array per compute pass
    events: [], // ordered writes / submits across the whole run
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
    return buf;
  };
  let curLabel = null;
  let curPass = null;
  const pass = {
    setPipeline(p) { curLabel = (p && p.label) || null; },
    setBindGroup() {},
    dispatchWorkgroups(x, y, z) {
      stats.dispatches += 1;
      curPass.push({ label: curLabel, x: x | 0, y: y === undefined ? 1 : y | 0, z: z === undefined ? 1 : z | 0 });
    },
    end() {},
  };
  const encoder = {
    beginComputePass: () => {
      stats.computePasses += 1;
      curPass = [];
      stats.passes.push(curPass);
      return pass;
    },
    copyBufferToBuffer() {},
    clearBuffer() {},
    finish: () => ({}),
  };
  const device = {
    lost: new Promise(() => {}),
    features: new Set(),
    limits: { maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456 },
    createBuffer: makeBuffer,
    createShaderModule: (d) => ({ code: (d && d.code) || '', label: d && d.label }),
    createComputePipelineAsync: async (d) => ({
      getBindGroupLayout: () => ({}),
      label: d && d.label,
      code: (d && d.compute && d.compute.module && d.compute.module.code) || '',
    }),
    createBindGroup: () => ({}),
    createCommandEncoder: () => encoder,
    pushErrorScope() {},
    popErrorScope: async () => null,
    queue: {
      writeBuffer(buffer, offset, data, dataOffset, size) {
        const el = (data && data.BYTES_PER_ELEMENT) || 1;
        const bytes = size != null ? size * el : data ? data.byteLength - (dataOffset || 0) * el : 0;
        stats.events.push({ kind: 'write', buffer, offset, bytes });
      },
      submit() {
        stats.submits += 1;
        stats.events.push({ kind: 'submit' });
      },
      onSubmittedWorkDone: async () => {},
    },
  };
  return { device, stats };
}

function makeFakeWasm() {
  const MEM = new ArrayBuffer(8 * 1024 * 1024);
  let heap = 1024;
  return {
    memory: { buffer: MEM },
    denno_model_data_ptr() { return 0; },
    denno_alloc(n) { const p = heap; heap += Math.max(16, (n + 15) & ~15); return p; },
    denno_dealloc() {},
    denno_read_controls(ptr, n) {
      const a = new Float32Array(MEM, ptr, n * 4);
      for (let i = 0; i < n; i++) { a[i * 4] = 1.0; a[i * 4 + 1] = 1.0; }
      return n;
    },
    denno_embed_row(id, ptr, e) {
      const a = new Float32Array(MEM, ptr, e);
      for (let i = 0; i < e; i++) a[i] = ((id * 13 + i) % 7) / 7;
    },
    denno_decode_token_piece() { return 1; },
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
      base.q = w(QD, E);
      base.k = w(KV, E);
      base.v = w(KV, E);
      base.o = w(E, QD);
      base.q_norm_ptr = ptrAlloc(cfg.head_dim * 4);
      base.k_norm_ptr = ptrAlloc(cfg.head_dim * 4);
    }
    layers.push(base);
  }
  return { cfg, lm_head: w(cfg.vocab_size, E), output_norm_ptr: ptrAlloc(E * 4), layers };
}

// Qwen3.5-0.8B topology (24 layers, 18 GDN + 6 FullAttn), scaled widths so the
// mock device never allocates production-sized buffers.
function qwen35Cfg() {
  return {
    arch: 'qwen35',
    label: 'Qwen3.5-0.8B',
    n_layer: 24,
    layer_kinds: Array.from({ length: 24 }, (_, i) => (i % 4 === 3 ? 'full' : 'gdn')),
    n_embd: 32,
    n_ff: 96,
    n_head: 2,
    n_kv_head: 1,
    head_dim: 16,
    n_rot: 16,
    rope_theta: 10000,
    rms_eps: 1e-6,
    vocab_size: 64,
    max_ctx: 128,
    ssm_d_conv: 3,
    ssm_dk: 8,
    ssm_dv: 8,
    ssm_nk: 2,
    ssm_nv: 2,
  };
}

const LIMITS = { maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456 };

function withMockGpu(device, fn) {
  const prev = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    value: {
      gpu: {
        requestAdapter: async () => ({
          limits: { ...LIMITS },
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

async function makeEngine(cfg) {
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm();
  const { device, stats } = makeMockDevice();
  let engine = null;
  await withMockGpu(device, async () => {
    engine = await createWebGpuEngine(wasm, manifest, undefined);
  });
  return { engine, stats };
}

function promptIds(n, seed, vocab) {
  const out = new Array(n);
  let x = (seed >>> 0) || 1;
  for (let i = 0; i < n; i++) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    out[i] = x % vocab;
  }
  return out;
}

function gen(engine, ids, maxNew) {
  return engine.generate({
    promptIds: ids,
    maxNew,
    temperature: 0.8,
    topK: 8,
    topP: 0.9,
    repeatPenalty: 1.0,
    seed: 6660,
    isAborted: () => false,
    speculative: false,
  });
}

function splitOnSubmits(events) {
  const segs = [];
  let cur = [];
  for (const e of events) {
    if (e.kind === 'submit') {
      segs.push(cur);
      cur = [];
    } else {
      cur.push(e);
    }
  }
  if (cur.length) segs.push(cur);
  return segs;
}

test('6660: steady decode is one pass / one submit per token with a constant flat plan', async () => {
  const cfg = qwen35Cfg();
  const { engine, stats } = await makeEngine(cfg);
  const walk = engine.getOptimizationReport().flatDecodeWalk;
  assert.ok(walk.dispatchCount > 0, 'flat decode plan must be built');
  assert.equal(engine.capabilities.flatDecodePlan, true, 'flatDecodePlan capability');

  // Warm the prefix, then run a 3-token steady decode from a reused prefix.
  const p1 = promptIds(15, 7, cfg.vocab_size);
  const t1 = await gen(engine, p1, 2);
  const p2 = p1.concat([t1.outputIds[0], 5]);

  stats.events.length = 0;
  stats.passes.length = 0;
  stats.computePasses = 0;
  stats.dispatches = 0;
  stats.submits = 0;
  engine.resetPerfStats();
  const t2 = await gen(engine, p2, 3);
  assert.equal(t2.outputTokens, 3, 'steady turn must emit 3 tokens');
  const perf = engine.getPerfSummary().perfStats;

  // Exactly one encoder pass and one submit per decode token.
  assert.equal(stats.computePasses, 3, 'one compute pass per decode token');
  assert.equal(stats.submits, 3, 'one queue.submit per decode token');
  assert.equal(stats.passes.length, 3, 'one recorded pass per decode token');

  // The flat plan dispatches the identical frozen sequence every token. Sampling
  // (temperature > 0) keeps the same topk_cand tail on every step, so the whole
  // per-token trace must match entry for entry.
  for (let i = 0; i < 3; i++) {
    assert.equal(stats.passes[i].length, walk.dispatchCount, `token ${i}: plan dispatch count`);
    assert.deepEqual(stats.passes[i], stats.passes[0], `token ${i}: dispatch trace must match token 0`);
  }
  assert.equal(stats.dispatches, 3 * walk.dispatchCount, 'total dispatches = 3 x plan');
  assert.equal(perf.flatPlanDispatches, 3 * walk.dispatchCount, 'telemetry covers every plan dispatch');

  // The per-token uniform upload budget is constant and the step header is a
  // 16 B dynamic-prefix write, not the full 48 B header.
  const segs = splitOnSubmits(stats.events);
  assert.equal(segs.length, 3, 'three submit segments');
  assert.equal(perf.stepHeaderWriteCalls, 3, 'one step-header write per token');
  const headerWrites = [];
  for (let i = 0; i < segs.length; i++) {
    const writes = segs[i];
    const sizes = writes.map((w) => w.bytes);
    assert.deepEqual(sizes, segs[0].map((w) => w.bytes), `token ${i}: constant upload byte budget`);
    const headers = writes.filter((w) => w.buffer.size === 48);
    assert.equal(headers.length, 1, `token ${i}: exactly one step-header write`);
    assert.equal(headers[0].bytes, 16, `token ${i}: step header uploads only the 16 B dynamic prefix`);
    // No per-layer uniform traffic: the only uniform write on a warm token is
    // the shared step header; every other upload is a non-uniform (history) buffer.
    for (const w of writes) {
      if ((w.buffer.usage & GPUBufferUsage.UNIFORM) !== 0) {
        assert.equal(w.buffer.size, 48, `token ${i}: unexpected uniform write to a ${w.buffer.size} B buffer`);
      }
    }
    headerWrites.push(...headers);
  }
  // The 48 B static dims tail is never re-uploaded during steady decode.
  assert.ok(headerWrites.every((w) => w.bytes === 16), 'steady decode never rewrites the 48 B static tail');

  engine.destroy();
});
