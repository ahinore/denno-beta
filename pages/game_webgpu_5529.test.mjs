// Task 5529: CPU-only adversarial audit of the pages/ WebGPU 73+ optimizations
// against the WASM worker / bridge boundary.
//
// Covers:
//   * split-K GQA decode boundary transitions: `splitKPartitionsFor` across
//     254 -> 255 -> 256 -> 257 (plus adversarial thresholds / splits / NaN
//     inputs), and an independent re-derivation of the WGSL chunk partition
//     (`chunk = ceil(t_len / splits)`) proving the splits cover [0, t_len) with
//     no gap and no overlap at every boundary length;
//   * the live engine crossing the 256-position gate mid-generation: kv_len
//     254/255 dispatch the 1-pass GQA kernel, kv_len 256/257/258 dispatch the
//     split-K pass + merge once per full-attention layer;
//   * exact prefix reuse across the gate and Hard Mode needle steering
//     invalidating that reuse (fail-closed full re-prefill) while the split-K
//     path stays active;
//   * destroy() while a speculative verify pass is blocked on its telemetry
//     readback (mapAsync) and while runMicroBench() is blocked on the queue
//     drain: both must reject with a clean Error (never hang / TypeError) and
//     release every GPUBuffer exactly once.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  createWebGpuEngine,
  splitKPartitionsFor,
  SPLIT_K_THRESHOLD,
  SPLIT_K_DEFAULT,
} from './game_webgpu_engine.mjs';

globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8, MAP_READ: 16 };
globalThis.GPUMapMode = { READ: 1 };

// ---------------------------------------------------------------------------
// Mock WebGPU device. Optional `gateMapAfter` / `gateDrain` let a test suspend
// the engine inside an awaited mapAsync / queue drain so destroy() lands while
// work is genuinely in flight.
// ---------------------------------------------------------------------------
function makeMockDevice(opts = {}) {
  const stats = {
    submits: 0,
    writes: 0,
    dispatches: 0,
    maps: 0,
    clears: 0,
    computePasses: 0,
    buffers: [],
    dispatchTrace: [],
    pipeDispatches: {},
    destroyedBuffers: 0,
    gatedMaps: 0,
    gatedDrains: 0,
    drainCalls: 0,
  };
  const pending = { maps: [], drains: [] };
  const makeBuffer = (desc) => {
    const size = Math.max(16, desc.size | 0);
    const ab = new ArrayBuffer(size);
    if ((desc.usage & GPUBufferUsage.MAP_READ) !== 0) new Float32Array(ab).fill(1.0);
    const buf = {
      size,
      usage: desc.usage,
      _ab: ab,
      destroyed: false,
      mapAsync: () => {
        stats.maps += 1;
        if (opts.gateMapAfter != null && stats.maps > opts.gateMapAfter) {
          stats.gatedMaps += 1;
          return new Promise((resolve) => pending.maps.push(resolve));
        }
        return Promise.resolve();
      },
      unmap() {},
      getMappedRange: () => ab,
      destroy() {
        if (buf.destroyed) return;
        buf.destroyed = true;
        stats.destroyedBuffers += 1;
      },
    };
    stats.buffers.push(buf);
    return buf;
  };
  let curLabel = null;
  const pass = {
    setPipeline(p) { curLabel = p && p.label ? p.label : null; },
    setBindGroup() {},
    dispatchWorkgroups(x, y, z) {
      stats.dispatches += 1;
      if (curLabel) stats.pipeDispatches[curLabel] = (stats.pipeDispatches[curLabel] || 0) + 1;
      stats.dispatchTrace.push({ label: curLabel, x: x | 0, y: y === undefined ? 1 : y | 0 });
    },
    end() {},
  };
  const encoder = {
    beginComputePass: () => { stats.computePasses += 1; return pass; },
    copyBufferToBuffer() {},
    clearBuffer(buffer) {
      stats.clears += 1;
      if (buffer && buffer._ab) new Uint8Array(buffer._ab).fill(0);
    },
    finish: () => ({}),
  };
  const queue = {
    writeBuffer(buffer, offset, data) {
      stats.writes += 1;
      if (buffer && buffer._ab && data && data.buffer) {
        const el = data.BYTES_PER_ELEMENT || 1;
        const src = new Uint8Array(data.buffer, data.byteOffset, data.length * el);
        if (offset + src.length <= buffer._ab.byteLength) new Uint8Array(buffer._ab).set(src, offset);
      }
    },
    submit() { stats.submits += 1; },
  };
  if (opts.gateDrain || opts.withDrain) {
    queue.onSubmittedWorkDone = () => {
      stats.drainCalls += 1;
      if (opts.gateDrain) {
        stats.gatedDrains += 1;
        return new Promise((resolve) => pending.drains.push(resolve));
      }
      return Promise.resolve();
    };
  }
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
    createBindGroup: (desc) => ({ entries: (desc && desc.entries) || [] }),
    createCommandEncoder: () => encoder,
    pushErrorScope() {},
    popErrorScope: async () => null,
    queue,
  };
  return { device, stats, pending };
}

function makeFakeWasm(opts = {}) {
  const MEM = new ArrayBuffer(32 * 1024 * 1024);
  let heap = 2 * 1024 * 1024;
  const controls = opts.controls || null;
  const embeds = [];
  return {
    memory: { buffer: MEM },
    embeds,
    denno_model_data_ptr() { return 0; },
    denno_alloc(n) { const p = heap; heap += Math.max(16, (n + 15) & ~15); return p; },
    denno_dealloc() {},
    denno_read_controls(ptr, n) {
      const a = new Float32Array(MEM, ptr, n * 4);
      if (controls && controls.length >= n * 4) {
        a.set(controls.subarray(0, n * 4));
        return n;
      }
      for (let i = 0; i < n; i++) { a[i * 4] = 1.0; a[i * 4 + 1] = 1.0; }
      return n;
    },
    denno_embed_row(id, ptr, e) {
      embeds.push(id >>> 0);
      const a = new Float32Array(MEM, ptr, e);
      for (let i = 0; i < e; i++) a[i] = ((id * 13 + i) % 7) / 7;
    },
    denno_decode_token_piece(id, first, ptr) {
      new Uint8Array(MEM, ptr, 1)[0] = 0x61; // 'a'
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
  let ptr = 2 * 1024 * 1024;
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
  return { cfg, lm_head: w(cfg.vocab_size, E), output_norm_ptr: ptrAlloc(E * 4), layers };
}

// Hybrid GDN + full-attention stack with GQA (group 2) so the split-K decode
// path exists and kv_len can cross 256 inside max_ctx.
function hybridCfg() {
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
    max_ctx: 384,
    ssm_d_conv: 3,
    ssm_dk: 8,
    ssm_dv: 8,
    ssm_nk: 2,
    ssm_nv: 2,
  };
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
  return Promise.resolve().then(fn).finally(() => {
    if (prev) Object.defineProperty(globalThis, 'navigator', prev);
    else delete globalThis.navigator;
  });
}

async function makeEngine(cfg, { wasmOpts = {}, deviceOpts = {} } = {}) {
  const manifest = buildManifest(cfg);
  const wasm = makeFakeWasm(wasmOpts);
  const { device, stats, pending } = makeMockDevice(deviceOpts);
  const engine = await withMockGpu(device, () => createWebGpuEngine(wasm, manifest, undefined));
  return { engine, stats, wasm, device, pending, manifest };
}

const GEN_BASE = {
  temperature: 0,
  topK: 1,
  topP: 1,
  repeatPenalty: 1.0,
  seed: 1,
  isAborted: () => false,
  speculative: false,
  speculativeNgram: false,
};

const countKind = (cfg, kind) => cfg.layer_kinds.filter((k) => k === kind).length;

// ---------------------------------------------------------------------------
// 1. splitKPartitionsFor: exact boundary table + adversarial inputs.
// ---------------------------------------------------------------------------
test('5529 splitKPartitionsFor boundary table and adversarial inputs', () => {
  assert.equal(SPLIT_K_THRESHOLD, 256);
  assert.equal(SPLIT_K_DEFAULT, 4);

  // The transition the task names: 254/255 keep the 1-pass kernel, 256/257 split.
  const table = [
    [0, 1],
    [1, 1],
    [254, 1],
    [255, 1],
    [256, 4],
    [257, 4],
    [511, 4],
    [512, 4],
  ];
  for (const [kvLen, want] of table) {
    assert.equal(splitKPartitionsFor(kvLen), want, `kv_len=${kvLen}`);
  }

  // Threshold / splits overrides are floor-coerced and clamped to >= 1.
  assert.equal(splitKPartitionsFor(10, { threshold: 10 }), 4);
  assert.equal(splitKPartitionsFor(9, { threshold: 10 }), 1);
  assert.equal(splitKPartitionsFor(10, { threshold: 0 }), 1, 'threshold 0 -> default 256');
  assert.equal(splitKPartitionsFor(300, { splits: 0 }), 4, 'splits 0 -> default');
  assert.equal(splitKPartitionsFor(300, { splits: -3 }), 4, 'negative splits -> default');
  assert.equal(splitKPartitionsFor(300, { splits: 2.9 }), 2, 'fractional splits floored');
  assert.equal(splitKPartitionsFor(300, { splits: 1 }), 1, 'splits 1 is the 1-pass path');
  assert.equal(splitKPartitionsFor(300, { splits: 999 }), 999);

  // Non-numeric / NaN inputs fail closed to the 1-pass kernel.
  assert.equal(splitKPartitionsFor(NaN), 1);
  assert.equal(splitKPartitionsFor(undefined), 1);
  assert.equal(splitKPartitionsFor(null), 1);
  assert.equal(splitKPartitionsFor('256'), 4, 'numeric string is coerced');
  assert.equal(splitKPartitionsFor('255'), 1);
  assert.equal(splitKPartitionsFor(256.9), 4, 'fractional kv_len still crosses the gate');
  assert.equal(splitKPartitionsFor(255.9), 1);
});

// ---------------------------------------------------------------------------
// 2. The WGSL chunk partition covers [0, t_len) exactly at every boundary.
//    Independent re-derivation of the emitted `chunk = (t_len + splits - 1) /
//    splits; t0 = sp * chunk; t1 = min(t0 + chunk, t_len)`.
// ---------------------------------------------------------------------------
test('5529 split-K chunk partition covers the KV range with no gap/overlap', () => {
  for (const tLen of [1, 63, 64, 65, 127, 254, 255, 256, 257, 258, 384]) {
    for (const splits of [1, 2, 3, 4, 5, 7, 8, 16]) {
      const chunk = Math.floor((tLen + splits - 1) / splits);
      const seen = new Uint8Array(tLen);
      let nonEmpty = 0;
      for (let sp = 0; sp < splits; sp++) {
        const t0 = sp * chunk;
        const t1 = Math.min(t0 + chunk, tLen);
        if (t1 > t0) nonEmpty += 1;
        for (let t = t0; t < t1; t++) {
          assert.equal(seen[t], 0, `t_len=${tLen} splits=${splits}: position ${t} covered twice`);
          seen[t] = 1;
        }
      }
      for (let t = 0; t < tLen; t++) {
        assert.equal(seen[t], 1, `t_len=${tLen} splits=${splits}: position ${t} uncovered`);
      }
      assert.ok(nonEmpty >= 1, `t_len=${tLen} splits=${splits}: at least one non-empty split`);
      // Every split that starts inside the range must make progress.
      assert.ok(chunk >= 1, `t_len=${tLen} splits=${splits}: chunk must be >= 1`);
    }
  }
});

// ---------------------------------------------------------------------------
// 3. Live engine crosses the gate mid-generation. With a 253-token prompt and
//    maxNew=6 the greedy decode encodes kv_len 254,255,256,257,258 (the last
//    emitted token needs no forward pass), so the 1-pass kernel must serve
//    254/255 and the split-K pair must serve 256/257/258.
// ---------------------------------------------------------------------------
test('5529 engine switches 1-pass -> split-K at kv_len 256 during decode', async () => {
  const cfg = hybridCfg();
  const nFull = countKind(cfg, 'full');
  const { engine, stats } = await makeEngine(cfg);

  const prompt = Array.from({ length: 253 }, (_, i) => (i * 7 + 1) % cfg.vocab_size);
  const r = await engine.generate({ ...GEN_BASE, promptIds: prompt, maxNew: 6 });
  assert.equal(r.promptTokens, 253);
  assert.equal(r.outputTokens, 6);

  const gqa = stats.pipeDispatches.full_attn_gqa || 0;
  const split = stats.pipeDispatches.full_attn_gqa_splitk || 0;
  const combine = stats.pipeDispatches.full_attn_gqa_splitk_combine || 0;

  assert.equal(gqa, nFull * 2, 'kv_len 254/255 must use the 1-pass GQA kernel');
  assert.equal(split, nFull * 3, 'kv_len 256/257/258 must use the split-K partial pass');
  assert.equal(combine, split, 'one merge per split partial pass');
  assert.equal(gqa + split, nFull * 5, 'exactly five decode encodes per full layer');

  // Every split-K launch carries the split axis in wid.x.
  for (const d of stats.dispatchTrace.filter((t) => t.label === 'full_attn_gqa_splitk')) {
    assert.equal(d.x % SPLIT_K_DEFAULT, 0, 'split grid includes the split axis');
  }
  engine.destroy();
});

// ---------------------------------------------------------------------------
// 4. Exact prefix reuse across the gate, then Hard Mode needle steering must
//    fail-close the prefix (full re-prefill) while split-K stays active.
// ---------------------------------------------------------------------------
test('5529 prefix reuse crosses the gate and Hard Mode steering invalidates it', async () => {
  const cfg = hybridCfg();
  const controls = new Float32Array(cfg.n_layer * 4);
  for (let i = 0; i < cfg.n_layer; i++) { controls[i * 4] = 1.0; controls[i * 4 + 1] = 1.0; }
  const { engine, stats, wasm } = await makeEngine(cfg, { wasmOpts: { controls } });

  const prompt = Array.from({ length: 253 }, (_, i) => (i * 7 + 1) % cfg.vocab_size);
  const r1 = await engine.generate({ ...GEN_BASE, promptIds: prompt, maxNew: 6 });
  assert.equal(r1.outputTokens, 6);
  const splitAfterTurn1 = stats.pipeDispatches.full_attn_gqa_splitk || 0;
  assert.ok(splitAfterTurn1 > 0, 'turn 1 must reach the split-K gate');

  // Turn 2 strictly extends turn 1; the delta is the last emitted token (never
  // encoded) plus two new tokens, so the warmed long prefix is reused exactly.
  const turn2Prompt = prompt.concat(r1.outputIds, [3, 4]);
  wasm.embeds.length = 0;
  const r2 = await engine.generate({ ...GEN_BASE, promptIds: turn2Prompt, maxNew: 2 });
  assert.equal(r2.reusedTokens, turn2Prompt.length - 3, 'exact long-prefix reuse');
  assert.deepEqual(
    wasm.embeds.slice(0, 3),
    turn2Prompt.slice(-3),
    'only the 3-token delta is prefilled',
  );
  assert.ok(
    (stats.pipeDispatches.full_attn_gqa_splitk || 0) > splitAfterTurn1,
    'turn 2 still dispatches split-K',
  );

  // Hard Mode steering: move one needle scale -> controls signature changes and
  // the long prefix must fail-closed to a full reset + re-prefill.
  controls[0] = 1.5;
  engine.syncControlsFromWasm();
  const turn3Prompt = turn2Prompt.concat(r2.outputIds, [7]);
  wasm.embeds.length = 0;
  const r3 = await engine.generate({ ...GEN_BASE, promptIds: turn3Prompt, maxNew: 2 });
  assert.equal(r3.reusedTokens, 0, 'needle steering must invalidate the prefix');
  assert.deepEqual(
    wasm.embeds.slice(0, turn3Prompt.length),
    turn3Prompt,
    'steering triggers a full re-prefill of the whole prompt',
  );
  engine.destroy();
});

// ---------------------------------------------------------------------------
// 5. destroy() while a speculative verify pass is blocked on its telemetry
//    readback. The repetitive prompt makes the n-gram drafter propose a token,
//    so the first decode step enters the verify path; we gate mapAsync after the
//    prefill + first top-k readback, then destroy during the verify map.
// ---------------------------------------------------------------------------
test('5529 destroy() during an in-flight speculative verify rejects cleanly', async () => {
  const cfg = hybridCfg();
  const prompt = [];
  for (let i = 0; i < 20; i++) prompt.push(i % 2 === 0 ? 0 : 7);

  // Probe (no gating): prove this exact prompt actually enters the speculative
  // verify path, so the gated run below is genuinely suspended inside it.
  {
    const probe = await makeEngine(cfg);
    const r = await probe.engine.generate({
      ...GEN_BASE,
      promptIds: prompt,
      maxNew: 8,
      speculative: true,
    });
    assert.ok(r.specStats.offered > 0, 'probe must propose speculative drafts');
    assert.ok(r.specStats.fusedVerify > 0, 'probe must run the fused verify pass');
    probe.engine.destroy();
  }

  const { engine, stats, pending } = await makeEngine(cfg, { deviceOpts: { gateMapAfter: 2 } });
  const genPromise = engine.generate({
    ...GEN_BASE,
    promptIds: prompt,
    maxNew: 8,
    speculative: true,
  });
  // Map 1 = prefill top-k readback, map 2 = first decode top-k readback, map 3 =
  // the speculative verify telemetry readback (the one we gate).
  await waitFor(() => stats.gatedMaps >= 1, 2000);
  assert.equal(stats.gatedMaps, 1, 'exactly one verify readback is suspended');
  assert.equal(stats.maps, 3, 'the suspended map is the verify telemetry readback');
  assert.ok(pending.maps.length >= 1, 'a mapAsync is pending when destroy lands');

  engine.destroy();
  await assert.rejects(genPromise, /aborted|destroyed/i);
  assert.equal(stats.buffers.every((b) => b.destroyed), true, 'every GPUBuffer released');
  assert.equal(stats.destroyedBuffers, stats.buffers.length);
  await assert.rejects(
    engine.generate({ ...GEN_BASE, promptIds: [1, 2, 3], maxNew: 1 }),
    /destroyed/i,
  );
});

// ---------------------------------------------------------------------------
// 6. destroy() while runMicroBench() is blocked on the queue drain.
// ---------------------------------------------------------------------------
test('5529 destroy() during an in-flight runMicroBench rejects cleanly', async () => {
  const cfg = hybridCfg();
  const { engine, stats } = await makeEngine(cfg, {
    deviceOpts: { gateDrain: true, withDrain: true },
  });

  const benchPromise = engine.runMicroBench();
  await waitFor(() => stats.gatedDrains >= 1, 2000);
  assert.ok(stats.gatedDrains >= 1, 'runMicroBench is suspended on the queue drain');

  engine.destroy();
  await assert.rejects(benchPromise, /aborted|destroyed/i);
  assert.equal(stats.buffers.every((b) => b.destroyed), true, 'every GPUBuffer released');
  await assert.rejects(engine.runMicroBench(), /destroyed/i);
});

function waitFor(predicate, timeoutMs) {
  const start = Date.now();
  return new Promise((resolve, reject) => {
    const tick = () => {
      if (predicate()) return resolve();
      if (Date.now() - start > timeoutMs) return reject(new Error('waitFor timed out'));
      setTimeout(tick, 1);
    };
    tick();
  });
}
