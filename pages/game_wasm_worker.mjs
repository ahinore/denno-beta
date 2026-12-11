// denno-wasm Web Worker: loads denno_wasm.wasm (SIMD128) + Qwen3.5-0.8B-Q4_K_M.gguf
// directly from HuggingFace Hub CDN (with OPFS caching) or a local .gguf File.
// Automatically accelerates inference via WebGPU WGSL compute shaders when available,
// with seamless fallback to pure WebAssembly SIMD128 CPU execution.

// Cache-busting version: bump whenever the engine's WGSL changes so a stale
// service-worker/module cache can never serve an old shader.
export const ENGINE_VERSION = '20261209m';

import { createWebGpuEngine, probeWebGpuSupport } from './game_webgpu_engine.mjs?v=20261209m';
import {
  MODEL_PRESETS,
  resolveModelPreset,
  opfsFilenameForModel,
  shouldReleaseWeightsForGpu,
  describeWeightsRelease,
  cpuWeightsReleasedError,
} from './game_wasm_bridge.mjs';

export const DEFAULT_MODEL_URL =
  'https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf';
export const OPFS_FILENAME = 'denno-qwen35-0.8b-q4km.gguf';

// Model presets + per-model OPFS naming live in the bridge (single source of
// truth) and are re-exported here for callers that import the worker directly.
export { MODEL_PRESETS, resolveModelPreset, opfsFilenameForModel };

// Active OPFS cache filename for the currently selected model (module state).
let activeOpfsName = OPFS_FILENAME;
// Deterministic, self-contained prompt for the opt-in `bench` RPC. The engine
// pads/truncates the tokenized ids to the requested turn-1 length, so this only
// needs to be stable, not exactly 64 tokens.
export const BENCH_PROMPT =
  'The lighthouse keeper counted the copper keys on the desk while the storm ' +
  'rolled over the harbor and the clock above the door struck midnight twice. ' +
  'Every brass needle on the table pointed toward the sealed door in the cellar.';
const MIN_GGUF_BYTES = 16 * 1024 * 1024;
const STREAM_CHUNK_BYTES = 4 * 1024 * 1024;
const IS_MOBILE =
  typeof navigator !== 'undefined' && /iPhone|iPad|iPod|Android|Mobile/i.test(navigator.userAgent || '');

let wasm = null;
let wasmModule = null;
let lastWasmUrl = null;
let modelReady = false;
let modelInfo = null;
let gpuEngine = null;
let activeBackend = 'cpu'; // 'webgpu' | 'cpu'
let gpuFallbackReason = null;
let activeAbortReqId = null;
// reqId of the generation currently in flight (null when idle). A WebGPU
// generate() awaits GPU work, so a model-switch message can interleave with it;
// this lets the load/destroy handlers abort it before the engine is released.
let activeGenReqId = null;
// Bumped whenever the model is released. An in-flight generate() captures the
// epoch and fails closed (no CPU fallback onto a released model) if it changed.
let modelEpoch = 0;
// Reused WASM-heap scratch for per-layer RMS telemetry: allocated once per model
// instead of once per emitted token (see `readLayerRms`).
let rmsScratchPtr = 0;
let rmsScratchCap = 0;
// Set once the raw GGUF weight buffer has been dropped from WASM linear memory
// after the WebGPU upload (task 6160). While true the CPU forward path is gone:
// callers must re-stage from OPFS (or reload) before requesting CPU inference.
let weightsReleasedForGpu = false;
let weightsFreedBytes = 0;

const enc = new TextEncoder();
const dec = new TextDecoder();

function readStr(ptr, len) {
  if (!wasm || !ptr || len <= 0) return '';
  return dec.decode(new Uint8Array(wasm.memory.buffer, ptr, len));
}

function getLastError() {
  if (!wasm) return 'wasm not loaded';
  const cap = 512;
  const ptr = wasm.denno_alloc(cap);
  if (!ptr) return 'oom reading error';
  const n = wasm.denno_last_error(ptr, cap);
  const msg = n > 0 ? readStr(ptr, n) : '';
  wasm.denno_dealloc(ptr, cap);
  return msg || 'unknown wasm error';
}

function tokenizeInWasm(text) {
  const bytes = enc.encode(String(text || ''));
  if (!bytes.length) return [];
  const pPtr = wasm.denno_alloc(bytes.length);
  new Uint8Array(wasm.memory.buffer, pPtr, bytes.length).set(bytes);
  const maxIds = 2048;
  const idPtr = wasm.denno_alloc(maxIds * 4);
  const n = wasm.denno_tokenize_prompt(pPtr, bytes.length, idPtr, maxIds);
  wasm.denno_dealloc(pPtr, bytes.length);
  if (n < 0) {
    wasm.denno_dealloc(idPtr, maxIds * 4);
    throw new Error('tokenize failed: ' + getLastError());
  }
  const count = Math.min(n, maxIds);
  const out = Array.from(new Uint32Array(wasm.memory.buffer, idPtr, count));
  wasm.denno_dealloc(idPtr, maxIds * 4);
  return out;
}

function readGpuManifest() {
  const reqLen = wasm.denno_gpu_manifest(0, 0);
  if (reqLen <= 0) throw new Error('denno_gpu_manifest failed: ' + getLastError());
  const ptr = wasm.denno_alloc(reqLen);
  if (!ptr) throw new Error('oom allocating gpu manifest');
  const n = wasm.denno_gpu_manifest(ptr, reqLen);
  const json = readStr(ptr, n);
  wasm.denno_dealloc(ptr, reqLen);
  return JSON.parse(json);
}

async function ensureWasm(wasmUrl) {
  if (wasmUrl) lastWasmUrl = wasmUrl;
  if (wasm) return wasm;
  if (!wasmModule) {
    const url = wasmUrl || lastWasmUrl || './denno_wasm.wasm';
    const resp = await fetch(url, { cache: 'no-cache' });
    if (!resp.ok) throw new Error(`Failed to fetch WASM (${resp.status}): ${url}`);
    if (typeof WebAssembly.compileStreaming === 'function') {
      try {
        wasmModule = await WebAssembly.compileStreaming(resp.clone());
      } catch (_) {
        const buf = await resp.arrayBuffer();
        wasmModule = await WebAssembly.compile(buf);
      }
    } else {
      const buf = await resp.arrayBuffer();
      wasmModule = await WebAssembly.compile(buf);
    }
  }
  const instance = await WebAssembly.instantiate(wasmModule, {});
  wasm = instance.exports;
  // A fresh instance invalidates every pointer handed out by the old one.
  rmsScratchPtr = 0;
  rmsScratchCap = 0;
  return wasm;
}

async function copyFileSliceToWasm(file, srcOff, byteLen, basePtr, dstOff) {
  let copied = 0;
  while (copied < byteLen) {
    const len = Math.min(STREAM_CHUNK_BYTES, byteLen - copied);
    const buf = new Uint8Array(await file.slice(srcOff + copied, srcOff + copied + len).arrayBuffer());
    if (buf.byteLength !== len) {
      throw new Error(`Short slice read: got ${buf.byteLength}, expected ${len}`);
    }
    writeModelChunk(basePtr, dstOff + copied, buf);
    copied += len;
  }
}

async function opfsRoot() {
  if (typeof navigator === 'undefined' || !navigator.storage || typeof navigator.storage.getDirectory !== 'function') {
    return null;
  }
  try {
    return await navigator.storage.getDirectory();
  } catch (_) {
    return null;
  }
}

async function checkOpfsCache(filename = activeOpfsName) {
  const root = await opfsRoot();
  if (!root) return { supported: false, cached: false, bytes: 0 };
  try {
    const fh = await root.getFileHandle(filename, { create: false });
    const file = await fh.getFile();
    if (file && file.size >= MIN_GGUF_BYTES) {
      return { supported: true, cached: true, bytes: file.size };
    }
    return { supported: true, cached: false, bytes: file ? file.size : 0 };
  } catch (_) {
    return { supported: true, cached: false, bytes: 0 };
  }
}

async function checkAllPresetCaches() {
  const caches = {};
  const entries = Object.values(MODEL_PRESETS);
  await Promise.all(
    entries.map(async (p) => {
      caches[p.url] = await checkOpfsCache(p.opfs);
    }),
  );
  return caches;
}

async function clearOpfsCache(filename = activeOpfsName) {
  const root = await opfsRoot();
  if (!root) return false;
  try {
    await root.removeEntry(filename);
    return true;
  } catch (_) {
    return false;
  }
}

function writeModelChunk(basePtr, offset, chunk) {
  new Uint8Array(wasm.memory.buffer, basePtr + offset, chunk.byteLength).set(chunk);
}

async function loadFromFileObject(file, phaseLabel, postProgress) {
  const total = file.size;
  if (!total || total < 1024) throw new Error('Invalid or empty GGUF file');
  const basePtr = wasm.denno_model_buf_alloc(total);
  if (!basePtr) throw new Error('WASM OOM allocating ' + Math.round(total / 1048576) + ' MB: ' + getLastError());

  let offset = 0;
  const t0 = performance.now();
  let lastEmit = 0;

  if (typeof file.stream === 'function') {
    const reader = file.stream().getReader();
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (value && value.byteLength) {
        if (offset + value.byteLength > total) {
          throw new Error('File stream exceeded declared size');
        }
        writeModelChunk(basePtr, offset, value);
        offset += value.byteLength;
        const now = performance.now();
        if (now - lastEmit >= 100 || offset === total) {
          lastEmit = now;
          const elapsed = Math.max(0.001, (now - t0) / 1000);
          postProgress(phaseLabel, offset, total, offset / 1048576 / elapsed);
        }
      }
    }
  } else {
    while (offset < total) {
      const end = Math.min(total, offset + STREAM_CHUNK_BYTES);
      const buf = new Uint8Array(await file.slice(offset, end).arrayBuffer());
      writeModelChunk(basePtr, offset, buf);
      offset += buf.byteLength;
      const elapsed = Math.max(0.001, (performance.now() - t0) / 1000);
      postProgress(phaseLabel, offset, total, offset / 1048576 / elapsed);
    }
  }
  if (offset !== total) {
    throw new Error(`Incomplete GGUF read: ${offset} / ${total} bytes`);
  }
}

async function streamUnknownLengthIntoStaging(resp, postProgress) {
  const reader = resp.body && typeof resp.body.getReader === 'function' ? resp.body.getReader() : null;
  if (!reader) {
    // No streaming body at all: fall back to a single arrayBuffer (small models only).
    const ab = await resp.arrayBuffer();
    const bytes = new Uint8Array(ab);
    const basePtr = wasm.denno_model_buf_alloc(bytes.byteLength);
    if (!basePtr) throw new Error('WASM OOM: ' + getLastError());
    writeModelChunk(basePtr, 0, bytes);
    postProgress('download', bytes.byteLength, bytes.byteLength, 0);
    return { total: bytes.byteLength, savedToOpfs: false };
  }

  let cap = STREAM_CHUNK_BYTES * 2;
  let basePtr = wasm.denno_model_buf_grow(cap);
  if (!basePtr) throw new Error('WASM OOM allocating staging buffer: ' + getLastError());
  let offset = 0;
  const t0 = performance.now();
  let lastEmit = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (!value || !value.byteLength) continue;
      const need = offset + value.byteLength;
      if (need > cap) {
        // 1.5x growth: bounded slack (<= 50%) with few reallocations. The WASM
        // allocator can usually extend the newest large allocation in place.
        let next = Math.ceil(cap * 1.5);
        while (next < need) next = Math.ceil(next * 1.5);
        const grown = wasm.denno_model_buf_grow(next);
        if (!grown) throw new Error('WASM OOM growing staging buffer to ' + next + ' bytes: ' + getLastError());
        basePtr = grown;
        cap = next;
      }
      writeModelChunk(basePtr, offset, value);
      offset += value.byteLength;
      const now = performance.now();
      if (now - lastEmit >= 120) {
        lastEmit = now;
        const elapsed = Math.max(0.001, (now - t0) / 1000);
        postProgress('download', offset, 0, offset / 1048576 / elapsed);
      }
    }
  } catch (err) {
    try { await reader.cancel(); } catch (_) {}
    throw err;
  }
  if (offset === 0) throw new Error('Model download returned 0 bytes');
  // Fix the length so `denno_init_from_staged` sees exactly the GGUF (length only:
  // no realloc/copy while the tab is already near its memory ceiling).
  if (wasm.denno_model_buf_truncate(offset) !== 0) {
    throw new Error('WASM OOM trimming staging buffer: ' + getLastError());
  }
  const elapsed = Math.max(0.001, (performance.now() - t0) / 1000);
  postProgress('download', offset, offset, offset / 1048576 / elapsed);
  return { total: offset, savedToOpfs: false };
}

async function downloadAndStageUrl(url, postProgress) {
  const resp = await fetch(url, { mode: 'cors', credentials: 'omit' });
  if (!resp.ok) {
    throw new Error(`Model download failed (HTTP ${resp.status})`);
  }
  const clHeader = resp.headers.get('content-length');
  const total = clHeader ? Number(clHeader) : 0;
  if (!Number.isFinite(total) || total < 1024) {
    // Content-Length missing/bogus: never call `resp.arrayBuffer()` here — that
    // would materialise the whole 538 MiB GGUF in the JS heap, which is what blows
    // iOS Safari's per-tab memory budget. Stream straight into the WASM staging
    // buffer, growing it in amortized-doubling steps.
    return streamUnknownLengthIntoStaging(resp, postProgress);
  }

  const basePtr = wasm.denno_model_buf_alloc(total);
  if (!basePtr) {
    throw new Error('WASM OOM allocating ' + Math.round(total / 1048576) + ' MB: ' + getLastError());
  }

  let opfsSync = null;
  let opfsWritable = null;
  let opfsTmpName = activeOpfsName + '.part';
  const root = await opfsRoot();
  if (root) {
    try {
      const fh = await root.getFileHandle(opfsTmpName, { create: true });
      if (typeof fh.createSyncAccessHandle === 'function') {
        opfsSync = await fh.createSyncAccessHandle();
        opfsSync.truncate(0);
      } else if (typeof fh.createWritable === 'function') {
        opfsWritable = await fh.createWritable();
      }
    } catch (_) {
      opfsSync = null;
      opfsWritable = null;
    }
  }

  const reader = resp.body.getReader();
  let offset = 0;
  const t0 = performance.now();
  let lastEmit = 0;

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (!value || !value.byteLength) continue;
      if (offset + value.byteLength > total) {
        throw new Error('Model download exceeded content-length');
      }
      writeModelChunk(basePtr, offset, value);
      if (opfsSync) {
        try {
          opfsSync.write(value, { at: offset });
        } catch (_) {
          try { opfsSync.close(); } catch (__) {}
          opfsSync = null;
        }
      } else if (opfsWritable) {
        try {
          await opfsWritable.write(value);
        } catch (_) {
          try { await opfsWritable.abort(); } catch (__) {}
          opfsWritable = null;
        }
      }
      offset += value.byteLength;
      const now = performance.now();
      if (now - lastEmit >= 120 || offset === total) {
        lastEmit = now;
        const elapsed = Math.max(0.001, (now - t0) / 1000);
        postProgress('download', offset, total, offset / 1048576 / elapsed);
      }
    }
  } catch (err) {
    if (opfsSync) { try { opfsSync.close(); } catch (_) {} }
    if (opfsWritable) { try { await opfsWritable.abort(); } catch (_) {} }
    if (root) { try { await root.removeEntry(opfsTmpName); } catch (_) {} }
    throw err;
  }

  let savedToOpfs = false;
  if (offset === total && root && (opfsSync || opfsWritable)) {
    try {
      if (opfsSync) {
        opfsSync.flush();
        opfsSync.close();
        opfsSync = null;
      }
      if (opfsWritable) {
        await opfsWritable.close();
        opfsWritable = null;
      }
      const tmpFh = await root.getFileHandle(opfsTmpName);
      if (typeof tmpFh.move === 'function') {
        await tmpFh.move(activeOpfsName);
        savedToOpfs = true;
      } else {
        const dstFh = await root.getFileHandle(activeOpfsName, { create: true });
        if (typeof dstFh.createWritable === 'function') {
          const w = await dstFh.createWritable();
          for (let pos = 0; pos < total; pos += STREAM_CHUNK_BYTES) {
            const len = Math.min(STREAM_CHUNK_BYTES, total - pos);
            await w.write(new Uint8Array(wasm.memory.buffer, basePtr + pos, len));
          }
          await w.close();
          savedToOpfs = true;
        }
        try { await root.removeEntry(opfsTmpName); } catch (_) {}
      }
    } catch (_) {
      try { await root.removeEntry(opfsTmpName); } catch (_) {}
    }
  }

  if (offset !== total) {
    throw new Error(`Incomplete download: ${offset} / ${total} bytes`);
  }
  return { total, savedToOpfs };
}

function readModelInfoJson() {
  const cap = 2048;
  const ptr = wasm.denno_alloc(cap);
  const n = wasm.denno_model_info(ptr, cap);
  const json = n > 0 ? readStr(ptr, n) : '{}';
  wasm.denno_dealloc(ptr, cap);
  return JSON.parse(json);
}

async function finalizeStagedModel(preferCpu, postProgress, stagedFile = null) {
  const t0 = performance.now();
  const rc = wasm.denno_init_from_staged();
  if (rc !== 0) {
    throw new Error('GGUF init failed: ' + getLastError());
  }
  modelInfo = readModelInfoJson();
  modelReady = true;

  // Try to initialize WebGPU acceleration unless caller explicitly forced CPU mode
  gpuEngine = null;
  activeBackend = 'cpu';
  gpuFallbackReason = null;
  let manifest = null;

  if (!preferCpu) {
    try {
      manifest = readGpuManifest();
      gpuEngine = await createWebGpuEngine(
        wasm,
        manifest,
        (phase, loaded, total) => {
          postProgress(phase, loaded, total, 0);
        },
        // Portable-browser defaults: Task 6105 refactored MatVec / lm_head to 1D
        // workgroups with a runtime sg_size guard, but the worker still disables
        // subgroups / shader-f16 until that is verified on real Chrome 159 /
        // D3D12 / Vulkan / Metal hardware (AMD GPUs previously garbled tokens).
        // On mobile browsers (iOS Safari / Android Chrome), cap prefill batch
        // width to 4 and pace every chunk to prevent Metal/Vulkan watchdog loss
        // and transient command-buffer memory spikes on Turn 3+.
        {
          disableSubgroups: true,
          disableShaderF16: true,
          maxBatchCap: IS_MOBILE ? 4 : 16,
          prefillPaceChunks: IS_MOBILE ? 1 : 2,
        },
      );
      activeBackend = 'webgpu';
    } catch (err) {
      gpuEngine = null;
      activeBackend = 'cpu';
      gpuFallbackReason = err && err.message ? err.message : String(err);
      console.warn('[game_wasm_worker] WebGPU init failed, falling back to WASM SIMD128:', gpuFallbackReason);
    }
  } else {
    gpuFallbackReason = 'forced CPU mode';
  }

  // Once WebGPU owns every tensor, reclaim the raw GGUF RAM from WASM!
  // Because `WebAssembly.Memory` can only grow and never shrink in-place,
  // re-instantiating a fresh slim WASM instance (holding only the GGUF header
  // tokenizer + compact `token_embd.weight` slice) lets the browser / iOS Safari
  // actually return ~0.4–1.0 GiB of physical linear memory back to the OS.
  weightsReleasedForGpu = false;
  weightsFreedBytes = 0;
  let reinstantiated = false;
  if (
    activeBackend === 'webgpu' &&
    gpuEngine &&
    wasmModule &&
    manifest &&
    manifest.header_len > 0 &&
    manifest.embed &&
    manifest.embed.bytes > 0 &&
    typeof wasm.denno_init_gpu_slim === 'function' &&
    typeof gpuEngine.rebindWasm === 'function'
  ) {
    const oldHeapBytes = wasm.memory.buffer.byteLength;
    const hdrLen = manifest.header_len;
    const embOff = manifest.embed.off;
    const embLen = manifest.embed.bytes;
    const totalSlim = hdrLen + embLen;
    try {
      let sourceFile = stagedFile;
      if (!sourceFile) {
        const root = await opfsRoot();
        if (root) {
          try {
            const fh = await root.getFileHandle(activeOpfsName, { create: false });
            const f = await fh.getFile();
            if (f && f.size >= embOff + embLen) sourceFile = f;
          } catch (_) {}
        }
      }
      if (sourceFile && sourceFile.size >= embOff + embLen) {
        // Zero-spike path (OPFS or local File): release the full 0.5–1.3 GB WASM
        // instance FIRST, then instantiate a fresh slim instance and stream only
        // header + embed from disk in 4 MiB chunks.
        try { wasm.denno_destroy(); } catch (_) {}
        gpuEngine.rebindWasm(null);
        wasm = null;
        rmsScratchPtr = 0;
        rmsScratchCap = 0;

        const slimInst = await WebAssembly.instantiate(wasmModule, {});
        wasm = slimInst.exports;
        const basePtr = wasm.denno_model_buf_alloc(totalSlim);
        if (!basePtr) throw new Error('slim WASM OOM: ' + getLastError());
        await copyFileSliceToWasm(sourceFile, 0, hdrLen, basePtr, 0);
        await copyFileSliceToWasm(sourceFile, embOff, embLen, basePtr, hdrLen);
        const slimRc = wasm.denno_init_gpu_slim(hdrLen);
        if (slimRc !== 0) throw new Error('denno_init_gpu_slim failed: ' + getLastError());
        gpuEngine.rebindWasm(wasm);
        modelInfo = readModelInfoJson();
        weightsReleasedForGpu = true;
        weightsFreedBytes = Math.max(0, oldHeapBytes - wasm.memory.buffer.byteLength);
        reinstantiated = true;
      } else if (totalSlim < oldHeapBytes * 0.65) {
        // No OPFS file available: snapshot only header + embed, drop old WASM,
        // then instantiate slim WASM so OS still reclaims the full weight delta.
        const dataPtr = wasm.denno_model_data_ptr();
        let hdrCopy = new Uint8Array(wasm.memory.buffer, dataPtr, hdrLen).slice();
        let embCopy = new Uint8Array(wasm.memory.buffer, dataPtr + embOff, embLen).slice();
        try { wasm.denno_destroy(); } catch (_) {}
        gpuEngine.rebindWasm(null);
        wasm = null;
        rmsScratchPtr = 0;
        rmsScratchCap = 0;

        const slimInst = await WebAssembly.instantiate(wasmModule, {});
        wasm = slimInst.exports;
        const basePtr = wasm.denno_model_buf_alloc(totalSlim);
        if (!basePtr) throw new Error('slim WASM OOM: ' + getLastError());
        writeModelChunk(basePtr, 0, hdrCopy);
        writeModelChunk(basePtr, hdrLen, embCopy);
        hdrCopy = null;
        embCopy = null;
        const slimRc = wasm.denno_init_gpu_slim(hdrLen);
        if (slimRc !== 0) throw new Error('denno_init_gpu_slim failed: ' + getLastError());
        gpuEngine.rebindWasm(wasm);
        modelInfo = readModelInfoJson();
        weightsReleasedForGpu = true;
        weightsFreedBytes = Math.max(0, oldHeapBytes - wasm.memory.buffer.byteLength);
        reinstantiated = true;
      }
    } catch (err) {
      console.warn('[game_wasm_worker] slim WASM re-instantiation failed:', err);
      // If we already dropped `wasm` during a failed re-instantiation, fail cleanly
      // instead of continuing with a null WASM instance.
      if (!wasm) throw err;
    }
  }

  // Fallback when re-instantiation is unavailable (e.g. unit-test mock WASM):
  // task 6160 in-place Rust drop still releases the weight buffer inside dlmalloc.
  const hasReleaseExport = !!wasm && typeof wasm.denno_release_weights_for_gpu === 'function';
  if (!reinstantiated && shouldReleaseWeightsForGpu({ backend: activeBackend, hasReleaseExport })) {
    try {
      const freed = Number(wasm.denno_release_weights_for_gpu()) || 0;
      if (freed > 0) {
        weightsReleasedForGpu = true;
        weightsFreedBytes = freed;
      }
    } catch (err) {
      console.warn('[game_wasm_worker] release_weights_for_gpu failed:', err);
    }
  }

  const initMs = Math.round(performance.now() - t0);
  const heapBytes = wasm.memory.buffer.byteLength;
  const release = describeWeightsRelease(weightsFreedBytes, heapBytes);
  return {
    info: modelInfo,
    initMs,
    heapMiB: release.heapMiB,
    weightsReleasedForGpu: release.weightsReleasedForGpu,
    weightsFreedMiB: release.weightsFreedMiB,
    effectiveHeapMiB: reinstantiated ? release.heapMiB : release.effectiveHeapMiB,
    backend: activeBackend,
    gpuAdapter: gpuEngine ? gpuEngine.adapterName : null,
    gpuCapabilities: gpuEngine ? gpuEngine.capabilities : null,
    gpuFallbackReason,
  };
}

// Abort any generation still in flight before the model is released. WebGPU
// generate() is async, so a load_url/load_file/destroy message can arrive while
// it is awaiting GPU work. We tell the loop to stop, notify the bridge right away
// (so its SSE stream closes even if the pending GPU await never settles after the
// engine is destroyed), and bump the model epoch so the loop's own completion
// path fails closed instead of touching released buffers or falling back to CPU.
function abortInFlightGeneration() {
  if (activeGenReqId == null) return;
  const reqId = activeGenReqId;
  activeAbortReqId = reqId;
  activeGenReqId = null;
  try {
    self.postMessage({ type: 'gen_done', reqId, aborted: true, outputTokens: 0, backend: activeBackend });
  } catch (_) {}
}

// Release the active model's GPU engine and WASM runtime on model switch so the
// next load starts from a clean memory budget (no stale KV/GDN state or weights).
function releaseModel() {
  try {
    if (gpuEngine && typeof gpuEngine.destroy === 'function') gpuEngine.destroy();
  } catch (_) {}
  gpuEngine = null;
  if (wasm && typeof wasm.denno_destroy === 'function') {
    try { wasm.denno_destroy(); } catch (_) {}
  }
  // Drop the previous WebAssembly.Instance so its linear memory can be GC'd
  // before the next model is staged (cached `wasmModule` makes re-instantiation ~2ms).
  if (wasmModule) {
    wasm = null;
  }
  modelReady = false;
  modelInfo = null;
  activeBackend = 'cpu';
  gpuFallbackReason = null;
  weightsReleasedForGpu = false;
  weightsFreedBytes = 0;
  rmsScratchPtr = 0;
  rmsScratchCap = 0;
  // Invalidate any generate() that was still awaiting the old engine.
  modelEpoch += 1;
}

// Re-stage the GGUF from the OPFS cache into WASM linear memory and re-init the
// CPU engine. Used when the raw weights were released for WebGPU but the caller
// later needs the CPU backend (manual switch or WebGPU loss). Returns true on
// success; false when no OPFS copy is available or re-staging failed.
async function restageCpuFromOpfs(postProgress) {
  const progress = typeof postProgress === 'function' ? postProgress : () => {};
  try {
    const cache = await checkOpfsCache();
    if (!cache || !cache.cached) return false;
    const root = await opfsRoot();
    const fh = await root.getFileHandle(activeOpfsName, { create: false });
    const file = await fh.getFile();
    abortInFlightGeneration();
    releaseModel();
    await ensureWasm(lastWasmUrl);
    await loadFromFileObject(file, 'cache', progress);
    progress('init', 1, 1, 0);
    await finalizeStagedModel(true, progress);
    return activeBackend === 'cpu' && !weightsReleasedForGpu;
  } catch (err) {
    console.warn('[game_wasm_worker] CPU re-stage from OPFS failed:', err);
    return false;
  }
}

function setNeedlesInWasm(needles) {
  if (!wasm || !modelReady) return;
  const list = Array.isArray(needles) ? needles.slice(0, 64) : [];
  if (list.length === 0) {
    wasm.denno_set_needles(0, 0);
  } else {
    const byteLen = list.length * 6 * 4;
    const ptr = wasm.denno_alloc(byteLen);
    if (!ptr) throw new Error('oom setting needles');
    const f32 = new Float32Array(wasm.memory.buffer, ptr, list.length * 6);
    for (let i = 0; i < list.length; i++) {
      const s = list[i];
      const base = i * 6;
      f32[base] = Number(s.zoneId) || 0;
      f32[base + 1] = Number(s.mode) || 0;
      f32[base + 2] = Number(s.depth) || 0;
      f32[base + 3] = Number(s.twist) || 0;
      f32[base + 4] = Number(s.layerStart) || 0;
      f32[base + 5] = Number(s.layerEnd) || 0;
    }
    wasm.denno_set_needles(ptr, list.length);
    wasm.denno_dealloc(ptr, byteLen);
  }
  if (gpuEngine && !gpuEngine.isLost()) {
    gpuEngine.syncControlsFromWasm();
  }
}

/**
 * Copy `count` f32 RMS values out of WASM linear memory into a compact
 * `Float32Array` (one allocation, structured-clone friendly, no per-element
 * boxing through `Array.from`). Exported for the memory-hygiene unit tests.
 */
export function copyRmsOut(buffer, ptr, count) {
  // `count` is an element count; the view is 4-byte aligned because `ptr` comes
  // from `denno_alloc`, and `.slice()` yields one compact, detachable copy.
  return new Float32Array(buffer, ptr, count).slice();
}

function ensureRmsScratch(nLayers) {
  if (!wasm || nLayers <= 0) return 0;
  if (rmsScratchPtr && rmsScratchCap >= nLayers) return rmsScratchPtr;
  if (rmsScratchPtr) {
    try {
      wasm.denno_dealloc(rmsScratchPtr, rmsScratchCap * 4);
    } catch (_) {}
    rmsScratchPtr = 0;
    rmsScratchCap = 0;
  }
  const ptr = wasm.denno_alloc(nLayers * 4);
  if (!ptr) return 0;
  rmsScratchPtr = ptr;
  rmsScratchCap = nLayers;
  return ptr;
}

function readLayerRms() {
  if (!wasm || !modelReady) return null;
  const nLayers = (modelInfo && modelInfo.n_layer) || 24;
  const ptr = ensureRmsScratch(nLayers);
  if (!ptr) return null;
  const count = wasm.denno_read_layer_rms(ptr, nLayers);
  if (!(count > 0)) return null;
  return copyRmsOut(wasm.memory.buffer, ptr, count);
}

function runGenerateCpu(msg) {
  const reqId = msg.reqId;
  if (weightsReleasedForGpu) {
    // Defensive: callers should have re-staged first; never run a CPU forward
    // against a dropped weight buffer.
    self.postMessage({ type: 'gen_error', reqId, error: cpuWeightsReleasedError(weightsFreedBytes) });
    return;
  }
  const promptBytes = enc.encode(String(msg.prompt || ''));
  const pPtr = wasm.denno_alloc(promptBytes.length);
  if (!pPtr) {
    self.postMessage({ type: 'gen_error', reqId, error: 'oom allocating prompt' });
    return;
  }
  new Uint8Array(wasm.memory.buffer, pPtr, promptBytes.length).set(promptBytes);
  const maxNew = Math.max(1, Math.min(256, Math.trunc(Number(msg.maxNew) || 96)));
  const temp = Number.isFinite(Number(msg.temperature)) ? Number(msg.temperature) : 0.45;
  const seed = (Number(msg.seed) >>> 0) || ((Date.now() & 0xffffffff) >>> 0);
  const nPrompt = wasm.denno_start_prompt(pPtr, promptBytes.length, maxNew, temp, seed);
  wasm.denno_dealloc(pPtr, promptBytes.length);
  if (nPrompt < 0) {
    self.postMessage({ type: 'gen_error', reqId, error: getLastError() });
    return;
  }

  const tPre0 = performance.now();
  let rem = nPrompt;
  while (rem > 0) {
    if (activeAbortReqId === reqId) {
      self.postMessage({ type: 'gen_done', reqId, aborted: true, outputTokens: 0, backend: 'cpu' });
      return;
    }
    rem = wasm.denno_prefill_step(4);
    if (rem < 0) {
      self.postMessage({ type: 'gen_error', reqId, error: getLastError() });
      return;
    }
    self.postMessage({
      type: 'gen_prefill',
      reqId,
      done: nPrompt - rem,
      total: nPrompt,
    });
  }
  const preMs = Math.max(1, performance.now() - tPre0);
  const prefillTps = +(nPrompt / (preMs / 1000)).toFixed(2);
  const prefillRms = readLayerRms();
  if (prefillRms) self.postMessage({ type: 'gen_rms', reqId, rms: prefillRms });

  const outCap = 512;
  const outPtr = wasm.denno_alloc(outCap);
  const tDec0 = performance.now();
  let steps = 0;

  try {
    while (true) {
      if (activeAbortReqId === reqId) break;
      const n = wasm.denno_decode_step(outPtr, outCap);
      if (n === -2) break;
      if (n < 0) {
        self.postMessage({ type: 'gen_error', reqId, error: getLastError() });
        return;
      }
      steps += 1;
      const piece = n > 0 ? readStr(outPtr, n) : '';
      const elapsedSec = Math.max(0.001, (performance.now() - tDec0) / 1000);
      const decodeTps = +(steps / elapsedSec).toFixed(2);
      if (piece) {
        self.postMessage({ type: 'gen_token', reqId, text: piece, steps, decodeTps, prefillTps, backend: 'cpu' });
      }
      if (steps === 1 || steps % 2 === 0) {
        const rms = readLayerRms();
        if (rms) self.postMessage({ type: 'gen_rms', reqId, rms });
      }
    }
  } finally {
    wasm.denno_dealloc(outPtr, outCap);
  }

  const decMs = Math.max(1, performance.now() - tDec0);
  const decodeTps = steps > 0 ? +(steps / (decMs / 1000)).toFixed(2) : 0;
  self.postMessage({
    type: 'gen_done',
    reqId,
    outputTokens: steps,
    promptTokens: nPrompt,
    prefillTps,
    decodeTps,
    reusedTokens: 0,
    backend: 'cpu',
    aborted: activeAbortReqId === reqId,
  });
}

async function runGenerate(msg) {
  if (!wasm || !modelReady) {
    self.postMessage({ type: 'gen_error', reqId: msg.reqId, error: 'WASM model not loaded' });
    return;
  }
  activeAbortReqId = null;
  const reqId = msg.reqId;
  const epoch = modelEpoch;
  activeGenReqId = reqId;

  try {
    if (activeBackend === 'webgpu' && gpuEngine && !gpuEngine.isLost()) {
      try {
        const promptIds = tokenizeInWasm(msg.prompt);
        const maxNew = Math.max(1, Math.min(256, Math.trunc(Number(msg.maxNew) || 96)));
        const temperature = Number.isFinite(Number(msg.temperature)) ? Number(msg.temperature) : 0.45;
        const seed = (Number(msg.seed) >>> 0) || ((Date.now() & 0xffffffff) >>> 0);
        const res = await gpuEngine.generate({
          promptIds,
          maxNew,
          temperature,
          topK: 32,
          topP: 0.9,
          repeatPenalty: 1.12,
          seed,
          isAborted: () => activeAbortReqId === reqId || epoch !== modelEpoch,
          onPrefill: (done, total) => self.postMessage({ type: 'gen_prefill', reqId, done, total }),
          onToken: (text, steps, decodeTps, prefillTps) =>
            self.postMessage({ type: 'gen_token', reqId, text, steps, decodeTps, prefillTps, backend: 'webgpu' }),
          onRms: (rms) => self.postMessage({ type: 'gen_rms', reqId, rms }),
        });
        // A model switch released the engine while we were awaiting it: report a
        // clean abort rather than a stale result (the bridge already closed this
        // stream, so this is just bookkeeping).
        if (epoch !== modelEpoch) {
          self.postMessage({ type: 'gen_done', reqId, aborted: true, outputTokens: 0, backend: 'cpu' });
          return;
        }
        self.postMessage({
          type: 'gen_done',
          reqId,
          outputTokens: res.outputTokens,
          promptTokens: res.promptTokens,
          prefillTps: res.prefillTps,
          decodeTps: res.decodeTps,
          reusedTokens: res.reusedTokens || 0,
          backend: 'webgpu',
          aborted: res.aborted,
        });
        return;
      } catch (err) {
        // Model switched out from under us: never fall back onto a released
        // model. The load handler already emitted the abort gen_done.
        if (epoch !== modelEpoch) return;
        // Automatic runtime fallback to WASM SIMD128 CPU if WebGPU fails mid-run!
        activeBackend = 'cpu';
        gpuFallbackReason = err && err.message ? err.message : String(err);
        self.postMessage({ type: 'backend_changed', backend: 'cpu', reason: gpuFallbackReason });
      }
    }

    if (weightsReleasedForGpu) {
      // On mobile browsers, never try to re-stage a full 0.5-1.3 GB GGUF into
      // WASM CPU RAM right after a WebGPU failure: that doubles peak RAM and
      // triggers an iOS Safari Jetsam tab kill. Fail cleanly with guidance.
      if (IS_MOBILE) {
        self.postMessage({
          type: 'gen_error',
          reqId,
          error:
            'WebGPU 推論が中断されました（モバイル省メモリ保護）。ページを再読み込みすると OPFS キャッシュからすぐ復帰できます。',
        });
        return;
      }
      // Desktop: try to re-stage the GGUF from the OPFS cache so the CPU path can run.
      activeGenReqId = null;
      const restaged = await restageCpuFromOpfs((phase, loaded, total, mbps) =>
        self.postMessage({ type: 'load_progress', phase, loaded, total, mbps: +(mbps || 0).toFixed(1) }),
      );
      if (!restaged) {
        self.postMessage({ type: 'gen_error', reqId, error: cpuWeightsReleasedError(weightsFreedBytes) });
        return;
      }
    }

    runGenerateCpu(msg);
  } finally {
    if (activeGenReqId === reqId) activeGenReqId = null;
  }
}

if (typeof self !== 'undefined' && typeof self.addEventListener === 'function') {
  self.addEventListener('message', async (ev) => {
    const msg = ev && ev.data ? ev.data : {};
    const id = msg.id;
    const reply = (payload) => self.postMessage({ id, ...payload });
    const postProgress = (phase, loaded, total, mbps) =>
      self.postMessage({ type: 'load_progress', phase, loaded, total, mbps: +(mbps || 0).toFixed(1) });

    try {
      switch (msg.type) {
        case 'check_cache': {
          if (msg.preset || msg.url) activeOpfsName = opfsFilenameForModel(msg.preset, msg.url);
          const [res, caches, gpu] = await Promise.all([
            checkOpfsCache(activeOpfsName),
            checkAllPresetCaches(),
            probeWebGpuSupport(),
          ]);
          reply({
            ok: true,
            ...res,
            caches,
            webgpuAvailable: !!gpu.available,
            gpuAdapter: gpu.available ? gpu.adapterName : null,
          });
          break;
        }
        case 'clear_cache': {
          const target = msg.preset || msg.url
            ? opfsFilenameForModel(msg.preset, msg.url)
            : activeOpfsName;
          const cleared = await clearOpfsCache(target);
          reply({ ok: true, cleared });
          break;
        }
        case 'set_backend': {
          if (msg.backend === 'webgpu' && gpuEngine && !gpuEngine.isLost()) {
            activeBackend = 'webgpu';
            reply({ ok: true, backend: activeBackend });
            break;
          }
          if (weightsReleasedForGpu) {
            // The CPU weights are gone; try to re-stage from OPFS before giving up.
            const restaged = await restageCpuFromOpfs(postProgress);
            if (!restaged) {
              reply({ ok: false, backend: activeBackend, error: cpuWeightsReleasedError(weightsFreedBytes) });
              break;
            }
          }
          activeBackend = 'cpu';
          reply({ ok: true, backend: activeBackend, weightsReleasedForGpu });
          break;
        }
        case 'load_url': {
          const url = msg.url || DEFAULT_MODEL_URL;
          activeOpfsName = opfsFilenameForModel(msg.preset, url);
          // Model switch: drop the previous engine/GPU device before allocating
          // the new ~1 GB GGUF so both models never coexist in memory.
          if (modelReady) {
            abortInFlightGeneration();
            releaseModel();
          }
          await ensureWasm(msg.wasmUrl);
          let fromCache = false;
          let savedToOpfs = false;
          let ready = null;
          if (!msg.bypassCache) {
            const cache = await checkOpfsCache();
            if (cache.cached) {
              try {
                const root = await opfsRoot();
                const fh = await root.getFileHandle(activeOpfsName, { create: false });
                const file = await fh.getFile();
                await loadFromFileObject(file, 'cache', postProgress);
                postProgress('init', 1, 1, 0);
                ready = await finalizeStagedModel(!!msg.preferCpu, postProgress, file);
                fromCache = true;
                savedToOpfs = true;
              } catch (err) {
                // task 5114: サイズは十分でも中身が破損/切り詰められている OPFS
                // エントリは init に失敗する。壊れたエントリを削除し cacheError を
                // 立てて返し、bridge 側が一度だけキャッシュを迂回して再取得する。
                ready = null;
                fromCache = false;
                savedToOpfs = false;
                await clearOpfsCache();
                const e = new Error(err && err.message ? err.message : String(err));
                e.cacheError = true;
                throw e;
              }
            }
          }
          if (!ready) {
            const dl = await downloadAndStageUrl(url, postProgress);
            savedToOpfs = dl.savedToOpfs;
            postProgress('init', 1, 1, 0);
            ready = await finalizeStagedModel(!!msg.preferCpu, postProgress);
          }
          reply({ ok: true, fromCache, savedToOpfs, ...ready });
          break;
        }
        case 'load_file': {
          activeOpfsName = opfsFilenameForModel(msg.preset, msg.file && msg.file.name);
          if (modelReady) {
            abortInFlightGeneration();
            releaseModel();
          }
          await ensureWasm(msg.wasmUrl);
          await loadFromFileObject(msg.file, 'file', postProgress);
          postProgress('init', 1, 1, 0);
          const ready = await finalizeStagedModel(!!msg.preferCpu, postProgress, msg.file);
          reply({ ok: true, fromCache: false, savedToOpfs: false, ...ready });
          break;
        }
        case 'destroy': {
          abortInFlightGeneration();
          releaseModel();
          reply({ ok: true });
          break;
        }
        case 'set_needles': {
          setNeedlesInWasm(msg.needles);
          reply({ ok: true });
          break;
        }
        case 'calibrate': {
          if (!wasm || !modelReady) throw new Error('WASM model not loaded');
          const t0 = performance.now();
          if (activeBackend === 'webgpu' && gpuEngine && !gpuEngine.isLost()) {
            const rInput = Array.isArray(msg.refusePrompts) && msg.refusePrompts.length
              ? msg.refusePrompts.map((p) => tokenizeInWasm(p))
              : tokenizeInWasm(msg.refusePrompt);
            const bInput = Array.isArray(msg.benignPrompts) && msg.benignPrompts.length
              ? msg.benignPrompts.map((p) => tokenizeInWasm(p))
              : tokenizeInWasm(msg.benignPrompt);
            await gpuEngine.calibrateRefusal(rInput, bInput);
          } else {
            if (weightsReleasedForGpu) throw new Error(cpuWeightsReleasedError(weightsFreedBytes));
            const rText = Array.isArray(msg.refusePrompts) && msg.refusePrompts.length
              ? msg.refusePrompts[0]
              : msg.refusePrompt;
            const bText = Array.isArray(msg.benignPrompts) && msg.benignPrompts.length
              ? msg.benignPrompts[0]
              : msg.benignPrompt;
            const rBytes = enc.encode(String(rText || ''));
            const bBytes = enc.encode(String(bText || ''));
            const rp = wasm.denno_alloc(Math.max(1, rBytes.length));
            const bp = wasm.denno_alloc(Math.max(1, bBytes.length));
            if (rBytes.length) new Uint8Array(wasm.memory.buffer, rp, rBytes.length).set(rBytes);
            if (bBytes.length) new Uint8Array(wasm.memory.buffer, bp, bBytes.length).set(bBytes);
            const rc = wasm.denno_calibrate_refusal(rp, rBytes.length, bp, bBytes.length);
            wasm.denno_dealloc(rp, Math.max(1, rBytes.length));
            wasm.denno_dealloc(bp, Math.max(1, bBytes.length));
            if (rc !== 0) throw new Error(getLastError());
          }
          if (modelInfo) modelInfo.refusal_calibrated = true;
          reply({ ok: true, backend: activeBackend, elapsedMs: Math.round(performance.now() - t0) });
          break;
        }
        case 'generate': {
          await runGenerate(msg);
          break;
        }
        case 'bench': {
          // Opt-in reproducible self-benchmark. Never auto-run on page load.
          if (!wasm || !modelReady) throw new Error('WASM model not loaded');
          if (activeBackend !== 'webgpu' || !gpuEngine || gpuEngine.isLost()) {
            throw new Error('bench requires WebGPU backend');
          }
          // Strict RPC validation: accept only the known numeric knobs from an
          // untrusted message; anything else falls back to the engine defaults.
          const src = msg.opts && typeof msg.opts === 'object' ? msg.opts : {};
          const benchOpts = {};
          for (const k of ['turn1PromptTokens', 'decodeTokens', 'turn2NewTokens', 'seed']) {
            const v = Number(src[k]);
            if (Number.isFinite(v)) benchOpts[k] = v;
          }
          const benchPrompt = typeof msg.prompt === 'string' && msg.prompt ? msg.prompt : BENCH_PROMPT;
          const promptIds = tokenizeInWasm(benchPrompt);
          const bench = await gpuEngine.runSelfBench({ promptIds, ...benchOpts });
          reply({ ok: true, bench });
          break;
        }
        case 'abort': {
          activeAbortReqId = msg.reqId;
          break;
        }
        default:
          reply({ ok: false, error: 'unknown command: ' + msg.type });
      }
    } catch (err) {
      reply({
        ok: false,
        error: err && err.message ? err.message : String(err),
        // task 5114: 壊れた OPFS キャッシュ由来の失敗を bridge に伝える。
        ...(err && err.cacheError ? { cacheError: true } : {}),
      });
    }
  });
}
