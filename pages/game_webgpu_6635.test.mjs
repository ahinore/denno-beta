// Task 6635: real-GGUF header-only streaming load fix + untied-model RAM
// reclamation.
//
// Covers the JS half of the fix:
//   * `denno_init_gpu_slim` no longer surfaces a bare "unknown wasm error" when
//     it asks for more bytes than the prefix cap allows;
//   * small f32 tensors (norms / biases / conv1d / SSM constants) that sit past
//     the staged header prefix are streamed from OPFS and filled through
//     `denno_stage_f32_tensor` (via `stagePendingF32Tensors`);
//   * untied-embedding models are accepted by the streaming path when their
//     `token_embd` rows can be streamed + dequantised in JS, and the pure
//     helpers that decide this + dequantise a row are exercised directly.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  embedRowStreamingSupported,
  dequantEmbedRow,
  f32ToF16,
} from './game_webgpu_engine.mjs?v=20261211a';
import { tryStreamingGpuLoad, stagePendingF32Tensors } from './game_wasm_worker.mjs?v=20261211a';

// ---------------------------------------------------------------------------
// Minimal valid GGUF v3 with no tensors, for the header-prefix scan.
// ---------------------------------------------------------------------------
function minimalGguf() {
  const b = [];
  const pushU32 = (v) => b.push(v & 0xff, (v >>> 8) & 0xff, (v >>> 16) & 0xff, (v >>> 24) & 0xff);
  const pushU64 = (v) => {
    for (let i = 0; i < 8; i++) b.push(Number((BigInt(v) >> BigInt(i * 8)) & 0xffn));
  };
  // magic "GGUF"
  b.push(0x47, 0x47, 0x55, 0x46);
  pushU32(3); // version
  pushU64(0); // n_tensors
  pushU64(0); // n_kv
  while (b.length % 32 !== 0) b.push(0);
  return new Uint8Array(b);
}

function fakeFile(bytes, size = bytes.byteLength) {
  return {
    size,
    slice(start, end) {
      return { arrayBuffer: async () => bytes.slice(start, end).buffer };
    },
    arrayBuffer: async () => bytes.slice().buffer,
  };
}

// A slim-WASM stand-in: `slimRc` is what denno_init_gpu_slim returns.
function makeSlimWasm({ slimRc = 0, manifest = null } = {}) {
  const heap = new Uint8Array(1 << 20);
  const enc = new TextEncoder();
  let bump = 16;
  const alloc = (n) => {
    const p = bump;
    bump += n;
    return p;
  };
  const manifestBytes = manifest ? enc.encode(JSON.stringify(manifest)) : null;
  return {
    memory: { buffer: heap.buffer },
    denno_alloc: alloc,
    denno_dealloc: () => {},
    denno_model_buf_alloc: (n) => alloc(n),
    denno_init_gpu_slim: () => slimRc,
    denno_gpu_manifest: (ptr, cap) => {
      if (!manifestBytes) return -1;
      if (!ptr) return manifestBytes.byteLength;
      if (cap < manifestBytes.byteLength) return manifestBytes.byteLength;
      heap.set(manifestBytes, ptr);
      return manifestBytes.byteLength;
    },
    denno_model_info: () => -1,
    denno_last_error: () => 0,
    _heap: heap,
  };
}

// ---------------------------------------------------------------------------
// 1. Clear error instead of "unknown wasm error" when the prefix cap is hit.
// ---------------------------------------------------------------------------
test('6635 worker: a need-more hint past the prefix cap reports the real requirement', async () => {
  const gguf = minimalGguf();
  const file = fakeFile(gguf, 1 << 30);
  const wasmApi = makeSlimWasm({ slimRc: 1 << 30 });
  const res = await tryStreamingGpuLoad(file, {
    wasm: wasmApi,
    createEngine: async () => {
      throw new Error('must not build an engine');
    },
    probeWebGpu: async () => ({ available: true }),
    headerLimits: { minBytes: 32, maxBytes: 4096 },
    cleanup: () => {},
  });
  assert.equal(res.applied, false);
  assert.equal(res.reason, 'gpu-init-failed');
  assert.doesNotMatch(res.error, /unknown wasm error/, res.error);
  assert.match(res.error, /needs \d+ bytes/);
  assert.match(res.error, /prefix cap is \d+/);
});

// ---------------------------------------------------------------------------
// 2. stagePendingF32Tensors streams each deferred tensor into WASM memory.
// ---------------------------------------------------------------------------
test('6635 worker: stagePendingF32Tensors streams every deferred tensor via readTensorBytes', async () => {
  const heap = new Uint8Array(4096);
  let bump = 512;
  const calls = [];
  const wasmApi = {
    memory: { buffer: heap.buffer },
    denno_alloc: (n) => {
      const p = bump;
      bump += n;
      return p;
    },
    denno_dealloc: () => {},
    denno_stage_f32_tensor: (namePtr, nameLen, srcPtr, srcLen) => {
      const name = new TextDecoder().decode(heap.subarray(namePtr, namePtr + nameLen));
      calls.push({ name, bytes: Array.from(heap.subarray(srcPtr, srcPtr + srcLen)) });
      return 0;
    },
  };
  const fileBytes = new Uint8Array(4096).map((_, i) => i & 0xff);
  const manifest = {
    pending_f32: [
      { name: 'output_norm.weight', off: 100, bytes: 8, elems: 2, ty: 0, ptr: 0 },
      { name: 'blk.0.attn_norm.weight', off: 200, bytes: 4, elems: 1, ty: 0, ptr: 0 },
    ],
  };
  const read = async (off, len) => fileBytes.subarray(off, off + len);
  const staged = await stagePendingF32Tensors(wasmApi, manifest, read);
  assert.equal(staged, 2);
  assert.deepEqual(calls.map((c) => c.name), ['output_norm.weight', 'blk.0.attn_norm.weight']);
  assert.deepEqual(calls[0].bytes, Array.from(fileBytes.subarray(100, 108)));
  assert.deepEqual(calls[1].bytes, Array.from(fileBytes.subarray(200, 204)));
});

test('6635 worker: stagePendingF32Tensors is a no-op without pending tensors', async () => {
  assert.equal(await stagePendingF32Tensors({}, { layers: [] }, async () => new Uint8Array(0)), 0);
  assert.equal(await stagePendingF32Tensors({}, { pending_f32: [] }, async () => new Uint8Array(0)), 0);
});

test('6635 worker: stagePendingF32Tensors fails with a clear message on a short read', async () => {
  const wasmApi = { denno_alloc: () => 1, denno_dealloc: () => {}, denno_stage_f32_tensor: () => 0, memory: { buffer: new ArrayBuffer(64) } };
  await assert.rejects(
    () =>
      stagePendingF32Tensors(
        wasmApi,
        { pending_f32: [{ name: 'x', off: 0, bytes: 16, elems: 4, ty: 0 }] },
        async () => new Uint8Array(4),
      ),
    /pending f32 tensor x: read 4 of 16 bytes/,
  );
});

test('6635 worker: stagePendingF32Tensors demands the WASM export when the manifest lists entries', async () => {
  await assert.rejects(
    () => stagePendingF32Tensors({}, { pending_f32: [{ name: 'x', off: 0, bytes: 4, ty: 0 }] }, async () => new Uint8Array(4)),
    /lacks denno_stage_f32_tensor/,
  );
});

// ---------------------------------------------------------------------------
// 3. embedRowStreamingSupported gates the untied streaming path.
// ---------------------------------------------------------------------------
test('6635 engine: embedRowStreamingSupported accepts the streamable dtypes', () => {
  const base = { rows: 64, cols: 256, bytes: 64 * 144, ty: 12 };
  assert.equal(embedRowStreamingSupported({ embed: base }), true, 'q4k 256-aligned');
  assert.equal(embedRowStreamingSupported({ embed: { ...base, ty: 13 } }), true, 'q5k');
  assert.equal(embedRowStreamingSupported({ embed: { ...base, ty: 14 } }), true, 'q6k');
  assert.equal(embedRowStreamingSupported({ embed: { ...base, cols: 32, ty: 8, bytes: 64 * 34 } }), true, 'q8_0 32-aligned');
  assert.equal(embedRowStreamingSupported({ embed: { ...base, cols: 32, ty: 0, bytes: 64 * 128 } }), true, 'f32');
  assert.equal(embedRowStreamingSupported({ embed: { ...base, cols: 32, ty: 1, bytes: 64 * 64 } }), true, 'f16');
});

test('6635 engine: embedRowStreamingSupported rejects unsupported or malformed embeddings', () => {
  const base = { rows: 64, cols: 256, bytes: 64 * 144, ty: 12 };
  assert.equal(embedRowStreamingSupported({ embed: { ...base, ty: 2 } }), false, 'q4_0 unsupported');
  assert.equal(embedRowStreamingSupported({ embed: { ...base, cols: 200, ty: 12 } }), false, 'non-256 q4k');
  assert.equal(embedRowStreamingSupported({ embed: { ...base, rows: 0 } }), false, 'no rows');
  assert.equal(embedRowStreamingSupported({ embed: { ...base, bytes: 1 } }), false, 'bytes < rows');
  assert.equal(embedRowStreamingSupported({ embed: base }, 128), false, 'cols must equal n_embd');
  assert.equal(embedRowStreamingSupported({}), false, 'no embed');
  assert.equal(embedRowStreamingSupported(null), false);
});

// ---------------------------------------------------------------------------
// 4. dequantEmbedRow matches the reference layouts.
// ---------------------------------------------------------------------------
test('6635 engine: dequantEmbedRow copies an f32 row verbatim', () => {
  const vals = [1.5, -2.25, 0.0, 3.75];
  const raw = new Uint8Array(new Float32Array(vals).buffer);
  const dst = new Float32Array(4);
  dequantEmbedRow(0, raw, 4, dst);
  assert.deepEqual(Array.from(dst), vals);
});

test('6635 engine: dequantEmbedRow expands an f16 row', () => {
  const vals = [1.0, -0.5, 2.0, 0.0];
  const raw = new Uint8Array(8);
  const dv = new DataView(raw.buffer);
  vals.forEach((v, i) => dv.setUint16(i * 2, f32ToF16(v), true));
  const dst = new Float32Array(4);
  dequantEmbedRow(1, raw, 4, dst);
  assert.deepEqual(Array.from(dst), vals);
});

test('6635 engine: dequantEmbedRow expands a q8_0 row', () => {
  const cols = 32;
  const raw = new Uint8Array(34);
  const dv = new DataView(raw.buffer);
  dv.setUint16(0, f32ToF16(1.0), true); // scale d = 1.0
  for (let i = 0; i < 32; i++) dv.setInt8(2 + i, i - 16); // -16..15
  const dst = new Float32Array(cols);
  dequantEmbedRow(8, raw, cols, dst);
  for (let i = 0; i < 32; i++) assert.equal(dst[i], i - 16);
});
