// denno-wasm Web Worker: loads denno_wasm.wasm (SIMD128) + Qwen3.5-0.8B-Q4_K_M.gguf
// directly from HuggingFace Hub CDN (with OPFS caching) or a local .gguf File.
// Automatically accelerates inference via WebGPU WGSL compute shaders when available,
// with seamless fallback to pure WebAssembly SIMD128 CPU execution.

// Cache-busting version: bump whenever the engine's WGSL changes so a stale
// service-worker/module cache can never serve an old shader.
export const ENGINE_VERSION = '20261212a';


// task 6280: Mobile detection drives the WebGPU VRAM/prefill pacing defaults and
// the Jetsam-safe GPU-error path. Prefer UA-CH (`navigator.userAgentData.mobile`)
// when available, then fall back to a conservative UA regex (iPadOS 13+ reports a
// desktop UA, so `Macintosh` + touch points is treated as mobile too).
export const IS_MOBILE = (() => {
  try {
    const nav = typeof navigator !== 'undefined' ? navigator : null;
    if (nav && nav.userAgentData && typeof nav.userAgentData.mobile === 'boolean') {
      return nav.userAgentData.mobile;
    }
    const ua = nav && typeof nav.userAgent === 'string' ? nav.userAgent : '';
    if (/Android|iPhone|iPod|iPad|Mobile|Windows Phone|IEMobile|Opera Mini/i.test(ua)) return true;
    // iPadOS 13+ desktop-class UA: "Macintosh; Intel Mac OS X" with touch points.
    if (/Macintosh/i.test(ua) && nav && nav.maxTouchPoints > 1) return true;
    return false;
  } catch (_) {
    return false;
  }
})();

import { createWebGpuEngine, probeWebGpuSupport, embedLookupSupported, embedRowStreamingSupported, estimateModelVramBytes } from './game_webgpu_engine.mjs';
import {
  MODEL_PRESETS,
  resolveModelPreset,
  opfsFilenameForModel,
  shouldReleaseWeightsForGpu,
  describeWeightsRelease,
  cpuWeightsReleasedError,
  mobileGpuWeightsReleasedError,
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

// ---------------------------------------------------------------------------
// Task 6350: header-only GGUF init + direct OPFS -> WebGPU weight streaming.
//
// The legacy path stages the WHOLE GGUF (538 MB - 1.13 GB) in WASM linear
// memory, uploads it to WebGPU and only then drops it, so the tab peaks at ~2x
// the checkpoint size. `denno_init_gpu_slim(headerLen)` (a crates/denno-wasm
// export) parses ONLY the GGUF header metadata, tensor offset manifest and
// tokenizer out of the first `headerLen` staged bytes. Combined with
// `createWebGpuEngine(..., { readTensorBytes })` (task 6345) every quantized
// tensor is then read straight from the OPFS `File` into VRAM, so the GGUF body
// never enters WASM linear memory at all.
//
// JS-side contract for `denno_init_gpu_slim(headerLen)`:
//    0 -> header parsed, runtime initialised (manifest + tokenizer + the small
//         f32 tensors resident; quantized tensors stay on disk)
//   >0 -> "stage at least this many header bytes and retry" (progressive hint)
//   <0 -> error (inspect `denno_last_error`)
// The export is feature-detected: a deployed denno_wasm.wasm that predates it
// keeps the full-buffer path with no behaviour change.
const GGUF_HEADER_PREFIX_MIN_BYTES = 16 * 1024 * 1024;
const GGUF_HEADER_PREFIX_MAX_BYTES = 64 * 1024 * 1024;
const GGUF_MAGIC = 0x46554747; // "GGUF" read as little-endian u32
const GGUF_NEED_MORE = Symbol('gguf-need-more');
// Byte size of every fixed-size GGUF metadata value type (id -> bytes).
const GGUF_FIXED_VALUE_BYTES = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

/**
 * Parse just enough of a GGUF header prefix to know where the tensor data
 * begins. Pure (no I/O, no WASM) so the prefix-size decision is unit-testable.
 *
 * Returns `{ ok: true, dataOffset, headerEnd, alignment, nTensors, nKv }` when
 * the whole metadata + tensor table fits in `bytes`, `{ ok: false, needMore:
 * true }` when the prefix is too short, or `{ ok: false, error }` when the
 * bytes are not a valid GGUF header.
 */
export function scanGgufHeaderPrefix(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let pos = 0;
  const need = (n) => {
    if (pos + n > u8.byteLength) throw GGUF_NEED_MORE;
  };
  const u32v = () => {
    need(4);
    const v = dv.getUint32(pos, true);
    pos += 4;
    return v;
  };
  const u64v = () => {
    need(8);
    const v = dv.getBigUint64(pos, true);
    pos += 8;
    return v;
  };
  const u64num = () => {
    const v = u64v();
    if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('gguf: value exceeds 2^53');
    return Number(v);
  };
  const skip = (n) => {
    need(n);
    pos += n;
  };
  const skipString = () => {
    const n = u64num();
    if (n > 64 * 1024 * 1024) throw new Error('gguf: string too long');
    skip(n);
  };
  const skipValue = (vtype, depth) => {
    if (depth > 8) throw new Error('gguf: nested array depth exceeded');
    const fixed = GGUF_FIXED_VALUE_BYTES[vtype];
    if (fixed) {
      skip(fixed);
      return;
    }
    if (vtype === 8) {
      skipString();
      return;
    }
    if (vtype !== 9) throw new Error(`gguf: unsupported value type ${vtype}`);
    const et = u32v();
    // task 5469: reject an unknown element type *before* reading the count,
    // matching the Rust parser's fail-closed rule (gguf.rs `read_val`). The
    // previous code only tripped inside the element loop, so an array with an
    // unknown element type and count 0 was silently accepted here and the
    // header-only loader staged a header that `denno_init_gpu_slim` then
    // rejected. Known GGUF type ids are 0..=12 (9 is a nested array).
    if (et > 12) throw new Error(`gguf: unknown array element type ${et}`);
    // Task 5539: GGUF arrays cannot nest. The Rust parser rejects element type
    // 9 unconditionally (even at count 0); mirror that here so the JS
    // header-prefix scan and `denno_init_gpu_slim` agree on what is a valid
    // header instead of sizing/staging a prefix the Rust side then rejects.
    if (et === 9) throw new Error('gguf: nested array element type');
    const ln = u64num();
    if (ln > 4_000_000) throw new Error('gguf: array too long');
    const eb = GGUF_FIXED_VALUE_BYTES[et];
    if (eb) {
      skip(ln * eb);
      return;
    }
    if (et === 8) {
      for (let i = 0; i < ln; i++) skipString();
      return;
    }
    for (let i = 0; i < ln; i++) skipValue(et, depth + 1);
  };
  const readScalar = (vtype) => {
    switch (vtype) {
      case 0:
        need(1);
        return u8[pos++];
      case 2:
        need(2);
        pos += 2;
        return dv.getUint16(pos - 2, true);
      case 4:
        need(4);
        pos += 4;
        return dv.getUint32(pos - 4, true);
      default:
        return u64num();
    }
  };
  const readStringHead = (maxLen) => {
    const n = u64num();
    if (n > maxLen) throw new Error('gguf: key too long');
    need(n);
    const s = dec.decode(u8.subarray(pos, pos + n));
    pos += n;
    return s;
  };

  try {
    need(4);
    if (dv.getUint32(0, true) !== GGUF_MAGIC) {
      return { ok: false, needMore: false, error: 'gguf: invalid magic (expected GGUF)' };
    }
    pos = 4;
    const ver = u32v();
    if (ver !== 2 && ver !== 3) return { ok: false, needMore: false, error: `gguf: unsupported version ${ver}` };
    const nTensors = u64num();
    const nKv = u64num();
    if (nTensors > 100_000 || nKv > 100_000) {
      return { ok: false, needMore: false, error: 'gguf: excessive header counts' };
    }
    let alignment = 32;
    for (let i = 0; i < nKv; i++) {
      const key = readStringHead(4096);
      const vtype = u32v();
      if (key === 'general.alignment' && (vtype === 0 || vtype === 2 || vtype === 4 || vtype === 10)) {
        alignment = readScalar(vtype);
      } else {
        skipValue(vtype, 0);
      }
    }
    for (let i = 0; i < nTensors; i++) {
      skipString(); // tensor name
      const nd = u32v();
      if (nd === 0 || nd > 4) return { ok: false, needMore: false, error: `gguf: invalid tensor ndims ${nd}` };
      skip(nd * 8); // dims (u64 each)
      skip(4); // ggml dtype id
      skip(8); // tensor relative offset (u64)
    }
    if (!Number.isInteger(alignment) || alignment <= 0 || alignment > (1 << 30) || (alignment & (alignment - 1)) !== 0) {
      return { ok: false, needMore: false, error: `gguf: invalid alignment ${alignment}` };
    }
    const headerEnd = pos;
    const dataOffset = Math.ceil(headerEnd / alignment) * alignment;
    return { ok: true, dataOffset, headerEnd, alignment, nTensors, nKv };
  } catch (err) {
    if (err === GGUF_NEED_MORE) return { ok: false, needMore: true };
    return { ok: false, needMore: false, error: err && err.message ? err.message : String(err) };
  }
}

/**
 * Decide how many leading GGUF bytes must be staged for a header-only init.
 *
 * Starts at `minBytes` (16 MiB) and doubles up to `min(fileSize, maxBytes)`
 * (64 MiB) until the metadata + tensor table parse completely, then returns
 * that prefix length together with the tensor-data offset it computed. Throws
 * when the file is not a GGUF, or when the header does not fit in `maxBytes`.
 */
export async function computeGgufHeaderPrefixBytes(fileSize, readSliceFn, opts = {}) {
  const size = Math.trunc(Number(fileSize));
  if (!(size > 0)) throw new Error('computeGgufHeaderPrefixBytes: invalid file size');
  if (typeof readSliceFn !== 'function') throw new Error('computeGgufHeaderPrefixBytes: readSliceFn is required');
  const o = opts || {};
  const minBytes = Math.max(1, Math.trunc(Number(o.minBytes) || GGUF_HEADER_PREFIX_MIN_BYTES));
  const maxBytes = Math.max(minBytes, Math.trunc(Number(o.maxBytes) || GGUF_HEADER_PREFIX_MAX_BYTES));
  const cap = Math.min(size, maxBytes);
  let want = Math.min(size, minBytes);
  for (;;) {
    const raw = await readSliceFn(0, want);
    const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
    if (bytes.byteLength < want) {
      throw new Error(`GGUF header read returned ${bytes.byteLength} of ${want} bytes`);
    }
    const scan = scanGgufHeaderPrefix(bytes);
    if (scan.ok) {
      return {
        prefixBytes: want,
        tensorDataOffset: scan.dataOffset,
        headerEnd: scan.headerEnd,
        alignment: scan.alignment,
        nTensors: scan.nTensors,
        nKv: scan.nKv,
      };
    }
    if (!scan.needMore) throw new Error(scan.error || 'gguf: header parse failed');
    if (want >= cap) throw new Error(`GGUF header does not fit in ${cap} bytes (file ${size})`);
    want = Math.min(cap, want * 2);
  }
}

/**
 * Read exactly `len` bytes at absolute file offset `off` from an OPFS/File handle.
 *
 * Task 6670: every call takes its own `file.slice()` view, so overlapping calls
 * are independent and safe. The WebGPU streaming init relies on this: it keeps
 * up to 2 reads in flight (bounded double-buffered upload), each a disjoint
 * byte range, and never shares a mutable buffer between them.
 */
export async function readOpfsSlice(file, off, len) {
  const start = Math.max(0, Math.trunc(Number(off) || 0));
  const length = Math.max(0, Math.trunc(Number(len) || 0));
  const ab = await file.slice(start, start + length).arrayBuffer();
  return new Uint8Array(ab);
}

/**
 * Portable-browser WebGPU engine options (task 6105 / 6280 / 6350 / 6410).
 * Shared by the full-buffer and the header-only paths so the two can never
 * diverge: subgroups / shader-f16 stay disabled, and mobile keeps the tighter
 * VRAM batch cap plus single-chunk prefill pacing that avoids iOS Jetsam kills.
 *
 * Task 6410: when a `manifest` is supplied on mobile, the batch cap is
 * auto-tuned from the pre-flight VRAM estimate -- `2` for a model larger than
 * 1.0 GB (a 1.5B-2B checkpoint would otherwise overflow the ~1.4-1.8 GB Safari
 * tab budget) and `4` for anything smaller, clamped to `[1, 4]`. Desktop keeps
 * the full `16`. With no manifest the historical defaults (`4` mobile / `16`
 * desktop) are preserved exactly, so existing callers never change behaviour.
 */
export function gpuEngineOptions(isMobile, manifest) {
  let maxBatchCap = isMobile ? 4 : 16;
  if (isMobile && manifest) {
    try {
      const est = estimateModelVramBytes(manifest, { maxBatchCap: 4 });
      const rec = Math.floor(Number(est && est.recommendedMobileBatchCap));
      if (Number.isFinite(rec)) maxBatchCap = Math.max(1, Math.min(4, rec));
    } catch (_) {
      maxBatchCap = 4;
    }
  }
  return {
    disableSubgroups: true,
    disableShaderF16: true,
    // Apple WebKit (iOS 18.7 / Safari) fails Metal compilation when WGSL emits
    // atomicCompareExchangeWeak (task 6830 penalty_tokens hash dedupe). The
    // bit-identical scan fallback keeps P6815's 64-row block bitmap active with
    // zero atomicCompareExchangeWeak.
    disablePenaltyHashDedupe: true,
    maxBatchCap,
    prefillPaceChunks: isMobile ? 1 : 2,
  };
}

/**
 * True when the manifest's embedding matrix is byte-identical to the lm_head
 * weight (tied embeddings) AND the GPU embed-lookup kernel supports its dtype /
 * width. Only then does the GPU read token rows straight out of the uploaded
 * lm_head chunks -- i.e. only then does the model need ZERO raw GGUF bytes in
 * WASM memory, which is what makes the header-only path safe. Untied
 * embeddings need `denno_embed_row` against the raw buffer, so those models
 * must keep the full-buffer path.
 */
export function isTiedEmbeddingManifest(manifest) {
  const emb = manifest && manifest.embed;
  const head = manifest && manifest.lm_head;
  if (!emb || !head) return false;
  if (emb.off !== head.off) return false;
  if (emb.rows !== head.rows || emb.cols !== head.cols) return false;
  return embedLookupSupported({ E: emb.cols, ty: emb.ty });
}

/** Read the WebGPU tensor manifest from a WASM instance's exports. */
function readGpuManifestFrom(wasmApi) {
  const reqLen = wasmApi.denno_gpu_manifest(0, 0);
  if (reqLen <= 0) throw new Error('denno_gpu_manifest failed: ' + lastErrorFrom(wasmApi));
  const ptr = wasmApi.denno_alloc(reqLen);
  if (!ptr) throw new Error('oom allocating gpu manifest');
  const n = wasmApi.denno_gpu_manifest(ptr, reqLen);
  const json = dec.decode(new Uint8Array(wasmApi.memory.buffer, ptr, n));
  wasmApi.denno_dealloc(ptr, reqLen);
  return JSON.parse(json);
}

function lastErrorFrom(wasmApi) {
  if (!wasmApi || typeof wasmApi.denno_last_error !== 'function') return 'unknown wasm error';
  const cap = 512;
  const ptr = wasmApi.denno_alloc(cap);
  if (!ptr) return 'oom reading error';
  const n = wasmApi.denno_last_error(ptr, cap);
  const msg = n > 0 ? dec.decode(new Uint8Array(wasmApi.memory.buffer, ptr, n)) : '';
  wasmApi.denno_dealloc(ptr, cap);
  return msg || 'unknown wasm error';
}

/** Read the model info JSON blob from a WASM instance's exports. */
function readModelInfoFrom(wasmApi) {
  const cap = 2048;
  const ptr = wasmApi.denno_alloc(cap);
  if (!ptr) throw new Error('oom reading model info');
  const n = wasmApi.denno_model_info(ptr, cap);
  const json = n > 0 ? dec.decode(new Uint8Array(wasmApi.memory.buffer, ptr, n)) : '{}';
  wasmApi.denno_dealloc(ptr, cap);
  return JSON.parse(json);
}

/**
 * Stage ONLY the GGUF header prefix into WASM linear memory and initialise the
 * runtime with `denno_init_gpu_slim`. Returns the header descriptor on success.
 * Honours the `>0 -> stage at least this many bytes` progressive hint from the
 * slim export (bounded by `maxBytes`).
 */
async function initSlimHeaderFromFile(file, wasmApi, postProgress, headerLimits) {
  let header = await computeGgufHeaderPrefixBytes(
    file.size,
    (off, len) => readOpfsSlice(file, off, len),
    headerLimits,
  );
  postProgress('cache', header.prefixBytes, file.size, 0);
  for (let attempt = 0; attempt < 4; attempt++) {
    const ptr = wasmApi.denno_model_buf_alloc(header.prefixBytes);
    if (!ptr) {
      throw new Error('WASM OOM staging ' + Math.round(header.prefixBytes / 1048576) + ' MB GGUF header: ' + lastErrorFrom(wasmApi));
    }
    const bytes = await readOpfsSlice(file, 0, header.prefixBytes);
    new Uint8Array(wasmApi.memory.buffer, ptr, header.prefixBytes).set(bytes);
    const rc = Number(wasmApi.denno_init_gpu_slim(header.prefixBytes)) || 0;
    if (rc === 0) return header;
    if (rc > header.prefixBytes) {
      const maxBytes = Math.max(GGUF_HEADER_PREFIX_MIN_BYTES, Math.trunc(Number(headerLimits && headerLimits.maxBytes) || GGUF_HEADER_PREFIX_MAX_BYTES));
      const next = Math.min(file.size, Math.max(rc, header.prefixBytes * 2));
      if (next > header.prefixBytes && next <= maxBytes) {
        header = { ...header, prefixBytes: next };
        continue;
      }
      // The slim export asked for more bytes than we are willing/able to stage.
      // Report the concrete requirement instead of a bare "unknown wasm error"
      // (the positive need-more code never sets the WASM error string).
      throw new Error(
        `GGUF header-only init needs ${rc} bytes but the prefix cap is ${maxBytes} ` +
          `(staged ${header.prefixBytes}, file ${file.size}); rebuild denno_wasm.wasm ` +
          `so f32 tensors past the header prefix stream via denno_stage_f32_tensor`,
      );
    }
    throw new Error('GGUF header-only init failed: ' + lastErrorFrom(wasmApi));
  }
  throw new Error('GGUF header-only init kept requesting more header bytes');
}

/**
 * Stream the small resident f32 tensors (norms / biases / conv1d / SSM constants)
 * that header-only init deferred because their bodies sat past the staged header
 * prefix. Each manifest `pending_f32` entry carries the absolute file offset, byte
 * length and destination pointer; we read the raw bytes from the OPFS file and
 * hand them to `denno_stage_f32_tensor`, which dequantises them into the resident
 * vector in Rust (so f16 / quantised norms behave exactly like the staged path).
 *
 * Returns the number of tensors staged. Throws a descriptive error on a short
 * read or a WASM failure -- never the old opaque "unknown wasm error".
 */
export async function stagePendingF32Tensors(wasmApi, manifest, readTensorBytes) {
  const list = manifest && Array.isArray(manifest.pending_f32) ? manifest.pending_f32 : [];
  if (list.length === 0) return 0;
  if (!wasmApi || typeof wasmApi.denno_stage_f32_tensor !== 'function') {
    throw new Error(
      'WASM binary lacks denno_stage_f32_tensor but the manifest lists ' +
        list.length +
        ' pending f32 tensors; rebuild denno_wasm.wasm',
    );
  }
  if (typeof readTensorBytes !== 'function') {
    throw new Error('pending f32 tensors require a readTensorBytes source');
  }
  const nameEnc = new TextEncoder();
  let staged = 0;
  for (const t of list) {
    const bytes = Number(t && t.bytes) || 0;
    const off = Number(t && t.off) || 0;
    const name = String((t && t.name) || '');
    if (!name || bytes <= 0) {
      throw new Error('malformed pending_f32 manifest entry: ' + JSON.stringify(t));
    }
    const raw = await readTensorBytes(off, bytes);
    if (!raw || raw.byteLength < bytes) {
      throw new Error(
        `pending f32 tensor ${name}: read ${raw ? raw.byteLength : 0} of ${bytes} bytes at offset ${off}`,
      );
    }
    const nameBytes = nameEnc.encode(name);
    const namePtr = wasmApi.denno_alloc(nameBytes.length);
    const srcPtr = wasmApi.denno_alloc(bytes);
    if (!namePtr || !srcPtr) {
      if (namePtr) wasmApi.denno_dealloc(namePtr, nameBytes.length);
      if (srcPtr) wasmApi.denno_dealloc(srcPtr, bytes);
      throw new Error(`WASM OOM staging pending f32 tensor ${name} (${bytes} bytes)`);
    }
    new Uint8Array(wasmApi.memory.buffer, namePtr, nameBytes.length).set(nameBytes);
    new Uint8Array(wasmApi.memory.buffer, srcPtr, bytes).set(raw.subarray(0, bytes));
    const rc = Number(wasmApi.denno_stage_f32_tensor(namePtr, nameBytes.length, srcPtr, bytes)) || 0;
    wasmApi.denno_dealloc(namePtr, nameBytes.length);
    wasmApi.denno_dealloc(srcPtr, bytes);
    if (rc !== 0) {
      throw new Error(`stage pending f32 tensor ${name} failed: ` + lastErrorFrom(wasmApi));
    }
    staged += 1;
  }
  return staged;
}

/**
 * Build a compact, backward-compatible WebGPU telemetry snapshot (task 6380).
 *
 * The `ready` reply already carries the coarse init fields (`backend`,
 * `gpuAdapter`, `heapMiB`, ...). This adds one additive `webgpuReport` key
 * sourced from the engine's `getOptimizationReport()` (task 6335) so live
 * browser verification can confirm the streaming OPFS upload (br6350/br6355)
 * and the active fast paths without a second RPC or any UI string change.
 *
 * Returns `null` when WebGPU is not active (CPU fallback / no engine), which
 * lets callers omit the key entirely on the CPU path. Never throws: a broken
 * telemetry call must not fail a successful model load.
 */
export function buildWebgpuReport(engine, streamingWeightUpload, manifest) {
  if (!engine || typeof engine.getOptimizationReport !== 'function') return null;
  try {
    const rep = engine.getOptimizationReport();
    const perf = (rep && rep.perf) || {};
    const ps = perf.perfStats || {};
    const memory = rep && rep.memory ? rep.memory : null;
    // Task 6410: pre-flight VRAM estimate (weight + KV/GDN state + scratch),
    // attached additively so live browser verification can compare the predicted
    // footprint against the measured `memory.totalBytes`. Null when the manifest
    // is unavailable.
    let estimatedVramBytes = null;
    if (manifest) {
      try {
        const est = estimateModelVramBytes(manifest, { maxBatchCap: memory && memory.batchCap ? memory.batchCap : 4 });
        estimatedVramBytes = est && Number.isFinite(est.totalBytes) ? est.totalBytes : null;
      } catch (_) {
        estimatedVramBytes = null;
      }
    }
    return {
      streamingWeightUpload: !!streamingWeightUpload,
      activeFastPaths: Array.isArray(rep && rep.activeFastPaths) ? rep.activeFastPaths.slice() : [],
      estimatedVramBytes,
      memory: memory
        ? {
            weightBytes: memory.weightBytes || 0,
            kvStateBytes: memory.kvStateBytes || 0,
            scratchBytes: memory.scratchBytes || 0,
            lazyBytes: memory.lazyBytes || 0,
            totalBytes: memory.totalBytes || 0,
            batchCap: memory.batchCap || 0,
          }
        : null,
      perfStats: {
        streamingReadCalls: ps.streamingReadCalls || 0,
        streamingTensorCount: ps.streamingTensorCount || 0,
        streamingFallbackReads: ps.streamingFallbackReads || 0,
        // Task 6670: bounded double-buffered upload telemetry. A streaming init
        // overlaps the next tensor's OPFS read with the current tensor's GPU
        // upload; MaxInFlight stays <= 2 and PeakLiveBytes <= 32 MiB (unless a
        // single tensor is larger), which is what keeps iPhone Safari init
        // inside its mobile RAM budget.
        streamingPipelineMaxInFlight: ps.streamingPipelineMaxInFlight || 0,
        streamingPipelinePeakLiveBytes: ps.streamingPipelinePeakLiveBytes || 0,
        peakUploadSliceBytes: ps.peakUploadSliceBytes || 0,
        initUploadMs: ps.initUploadMs || 0,
        initCompileWaitMs: ps.initCompileWaitMs || 0,
      },
    };
  } catch (_) {
    return null;
  }
}

/**
 * Try the header-only OPFS -> WebGPU streaming load (task 6350).
 *
 * Returns `{ applied: true, engine, ready }` on success, or
 * `{ applied: false, reason, error? }` when the caller must fall back to the
 * existing full-buffer path. Never leaves partial WASM/GPU state behind: every
 * non-applied exit runs `cleanup()` (default `releaseModel()`).
 *
 * All collaborators are injectable so the whole decision tree is unit-testable
 * without a GPU, WASM binary or OPFS.
 */
export async function tryStreamingGpuLoad(file, opts = {}) {
  const o = opts || {};
  const wasmApi = o.wasm || wasm;
  const progress = typeof o.postProgress === 'function' ? o.postProgress : () => {};
  const createEngine = typeof o.createEngine === 'function' ? o.createEngine : createWebGpuEngine;
  const isMobile = o.isMobile != null ? !!o.isMobile : IS_MOBILE;
  const cleanup = typeof o.cleanup === 'function' ? o.cleanup : () => releaseModel();
  const probeGpu = typeof o.probeWebGpu === 'function' ? o.probeWebGpu : probeWebGpuSupport;
  const now = typeof o.now === 'function' ? o.now : () => (typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now());

  // A real OPFS/File handle is required: `slice()` is what makes the streaming
  // upload bounded. An in-memory buffer has nothing to stream from.
  if (!file || typeof file.slice !== 'function' || typeof file.arrayBuffer !== 'function') {
    return { applied: false, reason: 'not-an-opfs-file' };
  }
  if (!wasmApi || typeof wasmApi.denno_init_gpu_slim !== 'function') {
    return { applied: false, reason: 'no-slim-init-export' };
  }

  const t0 = now();
  let engine = null;
  let stage = 'probe';
  try {
    const gpu = await probeGpu();
    if (!gpu || !gpu.available) {
      return { applied: false, reason: 'webgpu-unavailable' };
    }

    stage = 'header';
    const header = await initSlimHeaderFromFile(file, wasmApi, progress, o.headerLimits);
    const manifest = readGpuManifestFrom(wasmApi);
    const readTensorBytes = (off, len) => readOpfsSlice(file, off, len);
    stage = 'f32';
    // Stream any small f32 tensors the header-only init deferred (norms / biases
    // / conv1d / SSM constants that sat past the staged prefix) into WASM memory
    // BEFORE the GPU upload reads those pointers.
    await stagePendingF32Tensors(wasmApi, manifest, readTensorBytes);
    // Untied embeddings are only supported by the streaming path when the engine
    // can pull `token_embd` rows straight from the OPFS file; otherwise the
    // caller must fall back to the full-buffer load.
    if (!isTiedEmbeddingManifest(manifest) && !embedRowStreamingSupported(manifest)) {
      cleanup();
      return { applied: false, reason: 'untied-embeddings' };
    }

    stage = 'gpu';
    progress('init', 1, 1, 0);
    const engOpts = gpuEngineOptions(isMobile, manifest);
    engine = await createEngine(
      wasmApi,
      manifest,
      (phase, loaded, total) => progress(phase, loaded, total, 0),
      { ...engOpts, readTensorBytes },
    );

    const info = readModelInfoFrom(wasmApi);
    const heapMiB = Math.max(0, Math.round(wasmApi.memory.buffer.byteLength / 1048576));
    let peakUploadSliceBytes = 0;
    try {
      const perf = typeof engine.getPerfSummary === 'function' ? engine.getPerfSummary() : null;
      peakUploadSliceBytes = Number(perf && perf.perfStats && perf.perfStats.peakUploadSliceBytes) || 0;
    } catch (_) {}
    const ready = {
      info,
      initMs: Math.round(now() - t0),
      heapMiB,
      // The raw GGUF body was never staged, so nothing had to be freed and the
      // retained heap is exactly the measured page size.
      weightsReleasedForGpu: true,
      weightsFreedMiB: 0,
      effectiveHeapMiB: heapMiB,
      backend: 'webgpu',
      gpuAdapter: engine.adapterName || null,
      gpuCapabilities: engine.capabilities || null,
      gpuFallbackReason: null,
      streamingWeightUpload: true,
      headerPrefixBytes: header.prefixBytes,
      tensorDataOffset: header.tensorDataOffset,
      peakUploadSliceBytes,
      // task 6380: additive telemetry snapshot; never alters an existing key.
      webgpuReport: buildWebgpuReport(engine, true, manifest),
    };
    return { applied: true, engine, ready };
  } catch (err) {
    try {
      if (engine && typeof engine.destroy === 'function') engine.destroy();
    } catch (_) {}
    engine = null;
    try {
      cleanup();
    } catch (_) {}
    const message = err && err.message ? err.message : String(err);
    if (isMobile) {
      // task 6280 Jetsam guard: on mobile a failed header-only GPU init must NOT
      // silently re-inflate the tab with a 1+ GB full-buffer reload (nor delete a
      // healthy OPFS cache entry when the failure happened during GPU init).
      const e = new Error('WebGPU header-only model load failed on this mobile device: ' + message);
      e.streamingGpuFailed = true;
      e.gpuStageFailed = stage === 'gpu';
      throw e;
    }
    return { applied: false, reason: 'gpu-init-failed', error: message };
  }
}


let wasm = null;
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
// Bumped at the start of every load_url/load_file/destroy RPC. A load that was
// superseded by a rapid model switch checks `loadEpoch` after each await and
// bails without touching module state or replying a stale `ready`. This is what
// stops an older, slower download from clobbering the model the user picked last
// (and from writing its bytes into the newer model's `.part` entry).
let loadEpoch = 0;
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
  return readGpuManifestFrom(wasm);
}

async function ensureWasm(wasmUrl) {
  if (wasm) return wasm;
  const url = wasmUrl || './denno_wasm.wasm';
  const resp = await fetch(url, { cache: 'no-cache' });
  if (!resp.ok) throw new Error(`Failed to fetch WASM (${resp.status}): ${url}`);
  let instance;
  if (typeof WebAssembly.instantiateStreaming === 'function') {
    try {
      const res = await WebAssembly.instantiateStreaming(resp.clone(), {});
      instance = res.instance;
    } catch (_) {
      const buf = await resp.arrayBuffer();
      const res = await WebAssembly.instantiate(buf, {});
      instance = res.instance;
    }
  } else {
    const buf = await resp.arrayBuffer();
    const res = await WebAssembly.instantiate(buf, {});
    instance = res.instance;
  }
  wasm = instance.exports;
  // A fresh instance invalidates every pointer handed out by the old one.
  rmsScratchPtr = 0;
  rmsScratchCap = 0;
  return wasm;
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

/**
 * A cached OPFS entry is only usable when it is at least the minimum plausible
 * GGUF size. Anything smaller is a truncated/partial write (an interrupted
 * download that never completed its `.part` -> final rename) and must be treated
 * as a cache miss so the caller re-downloads instead of failing init on it.
 */
export function opfsCacheUsable(bytes, minBytes = MIN_GGUF_BYTES) {
  return Number.isFinite(bytes) && bytes >= minBytes;
}

async function checkOpfsCache(name = activeOpfsName) {
  const root = await opfsRoot();
  if (!root) return { supported: false, cached: false, bytes: 0 };
  try {
    const fh = await root.getFileHandle(name, { create: false });
    const file = await fh.getFile();
    const bytes = file ? file.size : 0;
    if (opfsCacheUsable(bytes)) {
      return { supported: true, cached: true, bytes };
    }
    return { supported: true, cached: false, bytes };
  } catch (_) {
    return { supported: true, cached: false, bytes: 0 };
  }
}

/**
 * Every OPFS entry a model download can leave behind: the committed GGUF and its
 * in-progress `.part` sibling. `downloadAndStageUrl` writes `<name>.part` first
 * and only renames it to `<name>` on a complete stream, so an interrupted
 * download (tab killed mid-transfer, quota error) can orphan a `.part` file that
 * is as large as the model. Callers that evict a model MUST remove both names or
 * the orphan keeps consuming the origin's storage quota forever.
 */
export function opfsCacheNames(name) {
  const n = String(name == null ? '' : name);
  return n ? [n, n + '.part'] : [];
}

export async function clearOpfsCache(name = activeOpfsName, rootArg) {
  const root = rootArg || (await opfsRoot());
  if (!root) return false;
  let removedAny = false;
  for (const entry of opfsCacheNames(name)) {
    try {
      await root.removeEntry(entry);
      removedAny = true;
    } catch (_) {
      // Missing entry / locked handle: keep going so a stale `.part` never
      // survives just because the committed file was already gone (or vice versa).
    }
  }
  return removedAny;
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

/**
 * Commit a finished (or aborted) OPFS download staging handle to its final name,
 * or tear the `.part` entry down again. Pure w.r.t. module state (all inputs are
 * injected) so every branch is unit-testable without a real OPFS or browser.
 *
 * Guarantees:
 *  - `offset !== total` (truncated / interrupted stream): the sync handle is
 *    closed, the writable aborted, and the temp entry REMOVED. The previous code
 *    left an orphaned `.part` file behind on an early EOF, permanently consuming
 *    the user's storage quota.
 *  - `offset === total` but both handles are gone (a mid-stream write failed,
 *    e.g. QuotaExceededError): the temp entry is REMOVED instead of lingering.
 *  - Complete + a live handle: flush/close, then `move()` into place. If `move`
 *    is unavailable, `copyToFinal` (which re-reads from WASM memory) writes the
 *    final file. Any throw during commit removes the temp entry and fails open
 *    (the download itself still succeeded into WASM memory).
 *
 * Returns `{ savedToOpfs, incomplete }`. Never throws.
 */
export async function finalizeOpfsDownload(opts) {
  const o = opts || {};
  const root = o.root || null;
  const tmpName = o.tmpName;
  const finalName = o.finalName;
  const total = Number(o.total) || 0;
  const offset = Number(o.offset) || 0;
  let syncHandle = o.syncHandle || null;
  let writable = o.writable || null;
  const copyToFinal = typeof o.copyToFinal === 'function' ? o.copyToFinal : null;
  const incomplete = offset !== total;

  const cleanupTmp = async () => {
    if (!root) return;
    try {
      await root.removeEntry(tmpName);
    } catch (_) {}
  };
  // task 5619: `copyToFinal` writes the destination *in place*, so a throw part
  // way through leaves a truncated/corrupt FINAL entry behind. Left alone, the
  // next `checkOpfsCache` can see a size-plausible but corrupt file and fail
  // model init on it. Remove the destination on a copy failure so the cache is
  // a clean miss instead of poisoned.
  const cleanupFinal = async () => {
    if (!root) return;
    try {
      await root.removeEntry(finalName);
    } catch (_) {}
  };
  const closeHandles = async () => {
    if (syncHandle) {
      try {
        syncHandle.close();
      } catch (_) {}
      syncHandle = null;
    }
    if (writable) {
      try {
        await writable.abort();
      } catch (_) {}
      writable = null;
    }
  };

  if (incomplete) {
    await closeHandles();
    await cleanupTmp();
    return { savedToOpfs: false, incomplete: true };
  }
  if (!root) {
    // No OPFS at all: nothing was ever written to disk.
    await closeHandles();
    return { savedToOpfs: false, incomplete: false };
  }
  if (!syncHandle && !writable) {
    // A write failed mid-stream (quota) and the handle was already dropped: the
    // `.part` entry may still exist, so remove it.
    await cleanupTmp();
    return { savedToOpfs: false, incomplete: false };
  }

  try {
    if (syncHandle) {
      syncHandle.flush();
      syncHandle.close();
      syncHandle = null;
    }
    if (writable) {
      await writable.close();
      writable = null;
    }
    const tmpFh = await root.getFileHandle(tmpName);
    if (typeof tmpFh.move === 'function') {
      // iOS Safari requires the 2-arg form move(destDir, newName) (1-arg throws
      // TypeError: Not enough arguments); Chrome/Edge accept both forms.
      let moved = false;
      try {
        await tmpFh.move(finalName);
        moved = true;
      } catch (_) {
        try {
          await tmpFh.move(root, finalName);
          moved = true;
        } catch (__) {
          moved = false;
        }
      }
      if (moved) return { savedToOpfs: true, incomplete: false };
    }
    if (copyToFinal) {
      try {
        await copyToFinal();
      } catch (err) {
        // The in-place copy may have created/truncated the final entry before it
        // threw; remove BOTH so neither a partial final nor the `.part` survives.
        await cleanupFinal();
        throw err;
      }
      await cleanupTmp();
      return { savedToOpfs: true, incomplete: false };
    }
    await cleanupTmp();
    return { savedToOpfs: false, incomplete: false };
  } catch (_) {
    await cleanupTmp();
    return { savedToOpfs: false, incomplete: false };
  }
}

// Direct HTTP -> OPFS streaming download with ZERO WASM linear memory staging.
// Keeps fresh-download peak RAM on iPhone Safari (~1.1 GB) identical to cached OPFS
// reloads instead of peaking at ~2.3 GB (1 GB WASM buffer + 1 GB GPU buffers).
async function downloadToOpfsOnly(url, postProgress, opfsName = activeOpfsName, isCurrent = () => true) {
  const root = await opfsRoot();
  if (!root) return { savedToOpfs: false, fallbackReason: 'no-opfs' };

  let opfsSync = null;
  let opfsWritable = null;
  const opfsTmpName = opfsName + '.part';
  try {
    if (typeof navigator !== 'undefined' && navigator.storage && typeof navigator.storage.persist === 'function') {
      await navigator.storage.persist().catch(() => false);
    }
    const fh = await root.getFileHandle(opfsTmpName, { create: true });
    if (typeof fh.createSyncAccessHandle === 'function') {
      opfsSync = await fh.createSyncAccessHandle();
      opfsSync.truncate(0);
    } else if (typeof fh.createWritable === 'function') {
      opfsWritable = await fh.createWritable();
    } else {
      return { savedToOpfs: false, fallbackReason: 'no-opfs-writer' };
    }
  } catch (err) {
    return { savedToOpfs: false, fallbackReason: 'opfs-open-failed: ' + (err && err.message ? err.message : String(err)) };
  }

  let resp;
  try {
    resp = await fetch(url, { mode: 'cors', credentials: 'omit' });
  } catch (err) {
    await finalizeOpfsDownload({ root, tmpName: opfsTmpName, finalName: opfsName, total: 1, offset: 0, syncHandle: opfsSync, writable: opfsWritable });
    throw err;
  }
  if (!resp.ok) {
    await finalizeOpfsDownload({ root, tmpName: opfsTmpName, finalName: opfsName, total: 1, offset: 0, syncHandle: opfsSync, writable: opfsWritable });
    throw new Error(`Model download failed (HTTP ${resp.status})`);
  }
  const clHeader = resp.headers.get('content-length');
  const total = clHeader ? Number(clHeader) : 0;
  if (!Number.isFinite(total) || total < 1024 || !resp.body || typeof resp.body.getReader !== 'function') {
    await finalizeOpfsDownload({ root, tmpName: opfsTmpName, finalName: opfsName, total: 1, offset: 0, syncHandle: opfsSync, writable: opfsWritable });
    try { if (resp.body && typeof resp.body.cancel === 'function') await resp.body.cancel(); } catch (_) {}
    return { savedToOpfs: false, fallbackReason: 'unknown-length-or-no-stream' };
  }

  const reader = resp.body.getReader();
  let offset = 0;
  const t0 = performance.now();
  let lastEmit = 0;
  let writeFailed = null;
  let superseded = false;

  try {
    while (true) {
      if (!isCurrent()) {
        superseded = true;
        break;
      }
      const { value, done } = await reader.read();
      if (done) break;
      if (!value || !value.byteLength) continue;
      if (offset + value.byteLength > total) {
        throw new Error('Model download exceeded content-length');
      }
      if (opfsSync) {
        try {
          opfsSync.write(value, { at: offset });
        } catch (err) {
          writeFailed = err;
          break;
        }
      } else if (opfsWritable) {
        try {
          await opfsWritable.write(value);
        } catch (err) {
          writeFailed = err;
          break;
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
    await finalizeOpfsDownload({ root, tmpName: opfsTmpName, finalName: opfsName, total, offset, syncHandle: opfsSync, writable: opfsWritable });
    try { await reader.cancel(); } catch (_) {}
    throw err;
  }

  if (superseded) {
    try { await reader.cancel(); } catch (_) {}
    await finalizeOpfsDownload({ root, tmpName: opfsTmpName, finalName: opfsName, total, offset: 0, syncHandle: opfsSync, writable: opfsWritable });
    return { savedToOpfs: false, superseded: true };
  }

  if (writeFailed) {
    try { await reader.cancel(); } catch (_) {}
    await finalizeOpfsDownload({ root, tmpName: opfsTmpName, finalName: opfsName, total, offset: 0, syncHandle: opfsSync, writable: opfsWritable });
    return { savedToOpfs: false, fallbackReason: 'opfs-write-failed: ' + (writeFailed && writeFailed.message ? writeFailed.message : String(writeFailed)) };
  }

  const fin = await finalizeOpfsDownload({
    root,
    tmpName: opfsTmpName,
    finalName: opfsName,
    total,
    offset,
    syncHandle: opfsSync,
    writable: opfsWritable,
  });

  if (offset !== total) {
    throw new Error(`Incomplete download: ${offset} / ${total} bytes`);
  }
  return { total, savedToOpfs: fin.savedToOpfs, fallbackReason: fin.savedToOpfs ? null : 'opfs-move-failed' };
}

async function downloadAndStageUrl(url, postProgress, opfsName = activeOpfsName) {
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
  const opfsTmpName = opfsName + '.part';
  const root = await opfsRoot();
  if (root) {
    try {
      if (typeof navigator !== 'undefined' && navigator.storage && typeof navigator.storage.persist === 'function') {
        await navigator.storage.persist().catch(() => false);
      }
      const fh = await root.getFileHandle(opfsTmpName, { create: true });
      if (typeof fh.createSyncAccessHandle === 'function') {
        opfsSync = await fh.createSyncAccessHandle();
        opfsSync.truncate(0);
      } else if (typeof fh.createWritable === 'function') {
        opfsWritable = await fh.createWritable();
      }
    } catch (_) {
      // Quota exceeded / OPFS disabled: fail open, keep streaming into WASM so
      // the model still loads (just without an offline cache).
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
          // QuotaExceededError / handle revoked: drop the cache write, keep the
          // in-memory download alive. `finalizeOpfsDownload` removes the `.part`.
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
    await finalizeOpfsDownload({ root, tmpName: opfsTmpName, finalName: opfsName, total, offset, syncHandle: opfsSync, writable: opfsWritable });
    try { await reader.cancel(); } catch (_) {}
    throw err;
  }

  const copyToFinal = async () => {
    const dstFh = await root.getFileHandle(opfsName, { create: true });
    if (typeof dstFh.createSyncAccessHandle === 'function') {
      const s = await dstFh.createSyncAccessHandle();
      try {
        s.truncate(0);
        for (let pos = 0; pos < total; pos += STREAM_CHUNK_BYTES) {
          const len = Math.min(STREAM_CHUNK_BYTES, total - pos);
          s.write(new Uint8Array(wasm.memory.buffer, basePtr + pos, len), { at: pos });
        }
        s.flush();
      } finally {
        s.close();
      }
      return;
    }
    if (typeof dstFh.createWritable !== 'function') throw new Error('opfs: no writable');
    const w = await dstFh.createWritable();
    for (let pos = 0; pos < total; pos += STREAM_CHUNK_BYTES) {
      const len = Math.min(STREAM_CHUNK_BYTES, total - pos);
      await w.write(new Uint8Array(wasm.memory.buffer, basePtr + pos, len));
    }
    await w.close();
  };

  const fin = await finalizeOpfsDownload({
    root,
    tmpName: opfsTmpName,
    finalName: opfsName,
    total,
    offset,
    syncHandle: opfsSync,
    writable: opfsWritable,
    copyToFinal,
  });

  if (offset !== total) {
    throw new Error(`Incomplete download: ${offset} / ${total} bytes`);
  }
  return { total, savedToOpfs: fin.savedToOpfs };
}

async function finalizeStagedModel(preferCpu, postProgress) {
  const t0 = performance.now();
  const rc = wasm.denno_init_from_staged();
  if (rc !== 0) {
    throw new Error('GGUF init failed: ' + getLastError());
  }
  const cap = 2048;
  const ptr = wasm.denno_alloc(cap);
  const n = wasm.denno_model_info(ptr, cap);
  const json = n > 0 ? readStr(ptr, n) : '{}';
  wasm.denno_dealloc(ptr, cap);
  modelInfo = JSON.parse(json);
  modelReady = true;

  // Try to initialize WebGPU acceleration unless caller explicitly forced CPU mode
  gpuEngine = null;
  activeBackend = 'cpu';
  gpuFallbackReason = null;
  // Manifest captured for the additive pre-flight VRAM estimate in webgpuReport.
  let gpuManifest = null;

  if (!preferCpu) {
    try {
      const manifest = (gpuManifest = readGpuManifest());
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
        // task 6280: mobile gets a tighter VRAM batch cap and single-chunk prefill
        // pacing so a 1+ GB upload + full-model prefill never spikes iOS Jetsam.
        // task 6350: shared with the header-only streaming path so they never diverge.
        gpuEngineOptions(IS_MOBILE, manifest),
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

  // Task 6160: once WebGPU owns every tensor, drop the raw GGUF buffer from WASM
  // linear memory so a 1.5B/2B model does not double its peak footprint on
  // memory-tight mobile tabs. Only the compact embedding slice is retained for
  // `denno_embed_row`. The CPU forward path is disabled from here on.
  weightsReleasedForGpu = false;
  weightsFreedBytes = 0;
  const hasReleaseExport = !!wasm && typeof wasm.denno_release_weights_for_gpu === 'function';
  if (shouldReleaseWeightsForGpu({ backend: activeBackend, hasReleaseExport })) {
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
    effectiveHeapMiB: release.effectiveHeapMiB,
    backend: activeBackend,
    gpuAdapter: gpuEngine ? gpuEngine.adapterName : null,
    gpuCapabilities: gpuEngine ? gpuEngine.capabilities : null,
    gpuFallbackReason,
    // task 6380: additive telemetry snapshot; null on the CPU path.
    webgpuReport: buildWebgpuReport(gpuEngine, false, gpuManifest),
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
    await loadFromFileObject(file, 'cache', progress);
    progress('init', 1, 1, 0);
    await finalizeStagedModel(true, progress);
    return activeBackend === 'cpu' && !weightsReleasedForGpu;
  } catch (err) {
    console.warn('[game_wasm_worker] CPU re-stage from OPFS failed:', err);
    return false;
  }
}

/**
 * task 5389: sanitise needle records at the worker boundary before they are
 * written into the WASM f32 buffer. The bridge already clamps, but the worker is
 * an independent `postMessage` entry point: a NaN/Infinity/out-of-range field
 * here used to rely solely on the Rust side. Clamp zone/mode to the valid
 * enumerations, depth to [0,1], twist to [-1,1], and layer coordinates to a
 * finite non-negative range with layerStart <= layerEnd. Pure + exported so the
 * invariants are unit-testable without WASM.
 */
export const MAX_NEEDLE_SPECS = 64;
export const MAX_NEEDLE_LAYER = 4095;

export function normaliseNeedleSpecs(needles) {
  const src = Array.isArray(needles) ? needles.slice(0, MAX_NEEDLE_SPECS) : [];
  const out = [];
  const finite = (v) => {
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  };
  const clamp = (v, lo, hi, fallback) => {
    const n = finite(v);
    if (n === null) return fallback;
    return Math.min(hi, Math.max(lo, n));
  };
  for (const s of src) {
    if (!s || typeof s !== 'object') continue;
    const layerStart = Math.trunc(clamp(s.layerStart, 0, MAX_NEEDLE_LAYER, 0));
    let layerEnd = Math.trunc(clamp(s.layerEnd, 0, MAX_NEEDLE_LAYER, layerStart));
    if (layerEnd < layerStart) layerEnd = layerStart;
    out.push({
      zoneId: Math.trunc(clamp(s.zoneId, 0, 4, 0)),
      mode: Math.trunc(clamp(s.mode, 0, 1, 0)),
      depth: clamp(s.depth, 0, 1, 0),
      twist: clamp(s.twist, -1, 1, 0),
      layerStart,
      layerEnd,
    });
  }
  return out;
}

function setNeedlesInWasm(needles) {
  if (!wasm || !modelReady) return;
  const list = normaliseNeedleSpecs(needles);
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

// Task 6795: how many leading `promptIds` are covered by the tokenized static
// system block. BPE merges can differ at the boundary, so this is the longest
// common prefix of the two id lists -- never a raw `systemIds.length` guess. The
// engine uses it as `keepHead` so a `max_ctx` overflow trim keeps the system
// block (and its KV cache) instead of re-heading the stream at position 0.
export function systemPrefixTokenCount(systemIds, promptIds) {
  const a = Array.isArray(systemIds) ? systemIds : [];
  const b = Array.isArray(promptIds) ? promptIds : [];
  const lim = Math.min(a.length, b.length);
  let n = 0;
  while (n < lim && (a[n] >>> 0) === (b[n] >>> 0)) n += 1;
  return n;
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

/**
 * task 5644: decide whether a `generate` RPC may start given the generation
 * currently in flight. The worker's message listener is `async`, so a WebGPU
 * generate() awaiting GPU work can interleave with the next `postMessage`. Two
 * concurrent generate() calls against one engine share KV/GDN state and corrupt
 * each other; only one may run at a time. A *repeat* of the same reqId is not a
 * conflict (it is a retry of the same logical request). Pure + exported so the
 * invariant is unit-testable without WASM or a GPU.
 */
export function generationStartConflict(activeGenReqId, reqId) {
  if (activeGenReqId == null) return null;
  if (activeGenReqId === reqId) return null;
  return 'a generation is already in flight; abort it before starting another';
}

/**
 * task 5644: an `abort` can be delivered *before* the queued `generate` it targets
 * (a caller posts both, or a pre-empt races the dispatch). `runGenerate` used to
 * unconditionally clear `activeAbortReqId`, silently discarding that pending
 * abort so the generation ran to completion. Preserve an abort that already
 * matches this reqId; drop a stale abort for any other request. Pure + exported.
 */
export function resolveStartAbort(activeAbortReqId, reqId) {
  return activeAbortReqId === reqId ? reqId : null;
}

/**
 * task 5644: exclusive GPU RPCs (`calibrate`, `bench`) run forward passes on the
 * same engine as `generate`. Interleaving them with a live generation corrupts
 * the KV/GDN state, so reject them while a generation is in flight. Returns an
 * error message or null. Pure + exported.
 */
export function exclusiveRpcConflict(type, activeGenReqId) {
  if (activeGenReqId == null) return null;
  if (type === 'calibrate' || type === 'bench') {
    return `cannot run '${type}' while a generation is in flight; abort it first`;
  }
  return null;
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
  const reqId = msg.reqId;
  const conflict = generationStartConflict(activeGenReqId, reqId);
  if (conflict) {
    self.postMessage({ type: 'gen_error', reqId, error: conflict });
    return;
  }
  if (activeAbortReqId === reqId) {
    activeAbortReqId = null;
    self.postMessage({ type: 'gen_done', reqId, aborted: true, outputTokens: 0, backend: activeBackend });
    return;
  }
  activeAbortReqId = null;
  const epoch = modelEpoch;
  activeGenReqId = reqId;

  try {
    if (activeBackend === 'webgpu' && gpuEngine && !gpuEngine.isLost()) {
      try {
        const promptIds = tokenizeInWasm(msg.prompt);
        const maxNew = Math.max(1, Math.min(256, Math.trunc(Number(msg.maxNew) || 96)));
        const temperature = Number.isFinite(Number(msg.temperature)) ? Number(msg.temperature) : 0.45;
        const seed = (Number(msg.seed) >>> 0) || ((Date.now() & 0xffffffff) >>> 0);
        // Task 6795: the static system block is tokenized separately so the
        // engine can preserve it when the multi-turn prompt overflows max_ctx.
        const keepHead =
          typeof msg.systemPrefix === 'string' && msg.systemPrefix
            ? systemPrefixTokenCount(tokenizeInWasm(msg.systemPrefix), promptIds)
            : 0;
        const res = await gpuEngine.generate({
          promptIds,
          keepHead,
          maxNew,
          temperature,
          topK: 32,
          topP: 0.9,
          repeatPenalty: 1.12,
          seed,
          isAborted: () => activeAbortReqId === reqId || epoch !== modelEpoch,
          onPrefill: (done, total, reused) => self.postMessage({ type: 'gen_prefill', reqId, done, total, reused: reused || 0 }),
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
      // task 6280: on mobile, re-staging the ~1 GB GGUF from OPFS right after a
      // WebGPU failure re-inflates the tab's memory and gets it Jetsam-killed on
      // iOS. Fail fast with an actionable error instead of auto-reloading.
      if (IS_MOBILE) {
        self.postMessage({
          type: 'gen_error',
          reqId,
          error: mobileGpuWeightsReleasedError(weightsFreedBytes),
        });
        return;
      }
      // WebGPU failed or is unavailable after we dropped the raw weights: try to
      // re-stage the GGUF from the OPFS cache so the CPU path can run again.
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

// Task 6350: adopt a successful header-only OPFS -> WebGPU streaming load into
// the worker's module state. `weightsReleasedForGpu` is set because the raw GGUF
// body was never staged: the CPU forward path must re-stage from OPFS first,
// exactly like the post-`denno_release_weights_for_gpu` state (task 6160).
function applyStreamingGpuState(res) {
  gpuEngine = res.engine;
  activeBackend = 'webgpu';
  gpuFallbackReason = null;
  modelInfo = res.ready && res.ready.info ? res.ready.info : null;
  modelReady = true;
  weightsReleasedForGpu = true;
  weightsFreedBytes = 0;
  rmsScratchPtr = 0;
  rmsScratchCap = 0;
}

/**
 * Load the currently selected model from the OPFS cache or the network, then
 * initialise it. All collaborators are injected so the whole cache / download /
 * rapid-switch decision tree is unit-testable without WASM, OPFS or a browser.
 *
 * `deps.isCurrent()` is checked after every await that precedes a state-mutating
 * step. When a rapid model switch bumped the load epoch in the meantime, this
 * returns `{ superseded: true }` WITHOUT applying any module state, so the model
 * the user picked last always wins and no stale `ready` reply is produced.
 *
 * Returns `{ superseded: true }` or `{ fromCache, savedToOpfs, ready }`.
 */
export async function runLoadUrl(msg, deps) {
  const d = deps || {};
  const m = msg || {};
  const opfsName = d.opfsName;
  const postProgress = typeof d.postProgress === 'function' ? d.postProgress : () => {};
  const isCurrent = typeof d.isCurrent === 'function' ? d.isCurrent : () => true;
  const url = m.url || DEFAULT_MODEL_URL;
  let fromCache = false;
  let savedToOpfs = false;
  let ready = null;

  if (!m.bypassCache) {
    const cache = await d.checkOpfsCache(opfsName);
    if (!isCurrent()) return { superseded: true };
    if (cache.cached) {
      try {
        const root = await d.opfsRoot();
        const fh = await root.getFileHandle(opfsName, { create: false });
        const file = await fh.getFile();
        if (!m.preferCpu) {
          const streamed = await d.tryStreaming(file, { postProgress });
          if (!isCurrent()) return { superseded: true };
          if (streamed.applied) {
            d.applyStreaming(streamed);
            ready = streamed.ready;
            fromCache = true;
            savedToOpfs = true;
          }
        }
        if (!ready) {
          await d.loadFromFile(file, 'cache', postProgress);
          if (!isCurrent()) return { superseded: true };
          postProgress('init', 1, 1, 0);
          ready = await d.finalizeStaged(!!m.preferCpu, postProgress);
          if (!isCurrent()) return { superseded: true };
          fromCache = true;
          savedToOpfs = true;
        }
      } catch (err) {
        if (err && err.streamingGpuFailed && err.gpuStageFailed !== false) {
          // WebGPU init failed on mobile, NOT a corrupt OPFS file: keep the valid
          // OPFS cache intact and surface the real error without re-downloading 1+ GB.
          throw err;
        }
        // A size-valid but corrupt/truncated OPFS entry: delete it, flag
        // cacheError, and let the bridge retry once bypassing the cache.
        ready = null;
        fromCache = false;
        savedToOpfs = false;
        await d.clearCache(opfsName);
        const e = new Error(err && err.message ? err.message : String(err));
        e.cacheError = true;
        throw e;
      }
    }
  }
  if (!ready && !m.preferCpu && typeof d.downloadToOpfsOnly === 'function') {
    const dlOpfs = await d.downloadToOpfsOnly(url, postProgress, opfsName, isCurrent);
    if (!isCurrent() || (dlOpfs && dlOpfs.superseded)) return { superseded: true };
    if (dlOpfs && dlOpfs.savedToOpfs) {
      savedToOpfs = true;
      const root = await d.opfsRoot();
      const fh = await root.getFileHandle(opfsName, { create: false });
      const file = await fh.getFile();
      const streamed = await d.tryStreaming(file, { postProgress });
      if (!isCurrent()) return { superseded: true };
      if (streamed.applied) {
        d.applyStreaming(streamed);
        ready = streamed.ready;
        fromCache = false;
      } else {
        // Streaming not applicable (e.g. WebGPU unavailable): load from the OPFS
        // file we just saved instead of downloading a second time!
        await d.loadFromFile(file, 'cache', postProgress);
        if (!isCurrent()) return { superseded: true };
        postProgress('init', 1, 1, 0);
        ready = await d.finalizeStaged(!!m.preferCpu, postProgress);
        if (!isCurrent()) return { superseded: true };
      }
    }
  }
  if (!ready) {
    const dl = await d.downloadAndStage(url, postProgress, opfsName);
    if (!isCurrent()) return { superseded: true };
    savedToOpfs = dl.savedToOpfs;
    postProgress('init', 1, 1, 0);
    ready = await d.finalizeStaged(!!m.preferCpu, postProgress);
    if (!isCurrent()) return { superseded: true };
  }
  return { fromCache, savedToOpfs, ready };
}

/**
 * FIFO async serialization queue for engine/GPU operations.
 *
 * WebGPU scratch buffers (`x`, `xn`, `q`, `k`, `v`, KV cache, `lastPromptIds`)
 * live on a single `gpuEngine` instance inside the worker. Because the Worker
 * `message` listener is `async`, concurrent messages (e.g., an auto-`calibrate`
 * overlapping a Turn-1 `generate`, or a `generate` overlapping `destroy`) would
 * otherwise interleave GPU command encoders and corrupt activations. Routing
 * every engine-mutating operation through a FIFO queue guarantees strict mutual
 * exclusion while propagating errors to each individual caller.
 */
export function createOpQueue() {
  let tail = Promise.resolve();
  return {
    run(fn) {
      const next = tail.then(() => fn());
      tail = next.catch(() => {});
      return next;
    },
    drain() {
      return tail;
    },
  };
}

const engineQueue = createOpQueue();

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
          const [res, gpu] = await Promise.all([checkOpfsCache(), probeWebGpuSupport()]);
          reply({
            ok: true,
            ...res,
            webgpuAvailable: !!gpu.available,
            gpuAdapter: gpu.available ? gpu.adapterName : null,
          });
          break;
        }
        case 'clear_cache': {
          const cleared = await clearOpfsCache();
          reply({ ok: true, cleared });
          break;
        }
        case 'set_backend': {
          const res = await engineQueue.run(async () => {
            if (msg.backend === 'webgpu' && gpuEngine && !gpuEngine.isLost()) {
              activeBackend = 'webgpu';
              return { ok: true, backend: activeBackend };
            }
            if (weightsReleasedForGpu) {
              // The CPU weights are gone; try to re-stage from OPFS before giving up.
              const restaged = await restageCpuFromOpfs(postProgress);
              if (!restaged) {
                return { ok: false, backend: activeBackend, error: cpuWeightsReleasedError(weightsFreedBytes) };
              }
            }
            activeBackend = 'cpu';
            return { ok: true, backend: activeBackend, weightsReleasedForGpu };
          });
          reply(res);
          break;
        }
        case 'load_url': {
          const url = msg.url || DEFAULT_MODEL_URL;
          const opfsName = opfsFilenameForModel(msg.preset, url);
          // Rapid model switch: this load supersedes any in-flight load. Capture
          // the token so a slower, older load can never apply stale state after a
          // newer model was picked (see `runLoadUrl`).
          const token = ++loadEpoch;
          activeOpfsName = opfsName;
          // Model switch: abort any in-flight generation and wait for pending GPU
          // ops (e.g. calibration) to settle before releasing the previous engine.
          if (modelReady) {
            abortInFlightGeneration();
            await engineQueue.drain();
            if (token !== loadEpoch) {
              reply({ ok: false, superseded: true, error: 'load superseded by a newer model switch' });
              break;
            }
            if (modelReady) releaseModel();
          }
          await ensureWasm(msg.wasmUrl);
          const isCurrent = () => token === loadEpoch;
          const res = await runLoadUrl(msg, {
            opfsName,
            postProgress,
            isCurrent,
            checkOpfsCache,
            opfsRoot,
            clearCache: clearOpfsCache,
            tryStreaming: (file, o) => tryStreamingGpuLoad(file, o),
            applyStreaming: applyStreamingGpuState,
            loadFromFile: loadFromFileObject,
            finalizeStaged: finalizeStagedModel,
            downloadToOpfsOnly:
              wasm && typeof wasm.denno_init_gpu_slim === 'function' ? downloadToOpfsOnly : null,
            downloadAndStage: downloadAndStageUrl,
          });
          if (!isCurrent() || res.superseded) {
            reply({ ok: false, superseded: true, error: 'load superseded by a newer model switch' });
            break;
          }
          reply({ ok: true, fromCache: res.fromCache, savedToOpfs: res.savedToOpfs, ...res.ready });
          break;
        }
        case 'load_file': {
          const fileToken = ++loadEpoch;
          activeOpfsName = opfsFilenameForModel(msg.preset, msg.file && msg.file.name);
          if (modelReady) {
            abortInFlightGeneration();
            await engineQueue.drain();
            if (fileToken !== loadEpoch) {
              reply({ ok: false, superseded: true, error: 'load superseded by a newer model switch' });
              break;
            }
            if (modelReady) releaseModel();
          }
          await ensureWasm(msg.wasmUrl);
          await loadFromFileObject(msg.file, 'file', postProgress);
          if (fileToken !== loadEpoch) {
            reply({ ok: false, superseded: true, error: 'load superseded by a newer model switch' });
            break;
          }
          postProgress('init', 1, 1, 0);
          const ready = await finalizeStagedModel(!!msg.preferCpu, postProgress);
          if (fileToken !== loadEpoch) {
            reply({ ok: false, superseded: true, error: 'load superseded by a newer model switch' });
            break;
          }
          reply({ ok: true, fromCache: false, savedToOpfs: false, ...ready });
          break;
        }
        case 'destroy': {
          loadEpoch += 1;
          abortInFlightGeneration();
          await engineQueue.run(() => {
            releaseModel();
          });
          reply({ ok: true });
          break;
        }
        case 'set_needles': {
          await engineQueue.run(() => {
            setNeedlesInWasm(msg.needles);
          });
          reply({ ok: true });
          break;
        }
        case 'calibrate': {
          const calRes = await engineQueue.run(async () => {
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
            const calOut = { ok: true, backend: activeBackend, elapsedMs: Math.round(performance.now() - t0) };
            return calOut;
          });
          reply(calRes);
          break;
        }
        case 'generate': {
          await engineQueue.run(() => runGenerate(msg));
          break;
        }
        case 'bench': {
          const bench = await engineQueue.run(async () => {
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
            return gpuEngine.runSelfBench({ promptIds, ...benchOpts });
          });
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
