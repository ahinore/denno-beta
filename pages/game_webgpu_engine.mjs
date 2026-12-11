// Pure zero-dependency WebGPU WGSL Compute Engine for Qwen3.5-0.8B (Q4_K/Q5_K/Q6_K/Q8_0/F32)
// with live 24-layer neural needle inhibition, contrastive refusal-direction abliteration,
// and per-layer RMS telemetry.
//
// Reuses denno_wasm.wasm for GGUF parsing, tokenization, UTF-8 streaming, and automatic CPU fallback.
// Weight buffers are chunked to the adapter's storage-binding limit (<= 256 MiB, task 6300), so
// 143-208 MiB lm_head tensors coalesce into ONE chunk on desktop while mobile stays at 128 MiB.
//
// Batched prefill: all linear projections are dispatched as a single M-token matmul so the
// quantized weights are streamed ONCE per chunk of up to MAX_PREFILL_B prompt tokens instead of
// once per token. GDN recurrence (conv1d + delta step) runs sequentially over the M tokens inside
// one dispatch (its state is inherently causal); full attention is parallelised across the token
// axis with a 2D workgroup grid (workgroup_id.y == token index). A whole chunk is encoded into a
// single command buffer and submitted with ONE queue.submit.

const GGML_F32 = 0;
const GGML_Q8_0 = 8;
const GGML_Q4_K = 12;
const GGML_Q5_K = 13;
const GGML_Q6_K = 14;

// Manifest quant type -> WGSL builder key.
const TY_KIND = {
  [GGML_F32]: 'f32',
  [GGML_Q8_0]: 'q8_0',
  [GGML_Q4_K]: 'q4k',
  [GGML_Q5_K]: 'q5k',
  [GGML_Q6_K]: 'q6k',
};

// Maximum number of prompt tokens batched into one prefill chunk. Must be <= MATMUL_MAX_B.
// 16 keeps the whole 16-token activation row live in registers across the quant
// inner loop (one weight stream serves 16 tokens) and still fits the fixed
// `acc: array<f32, 16>` per-lane accumulator array.
export const MAX_PREFILL_B = 16;
const MATMUL_MAX_B = 16;

// ---- Task 6550: multi-token draft-verify top-K telemetry layout --------------
// The opt-in speculative path verifies M = K + 1 tokens in ONE batched pass and
// reads back a ranked top-K candidate list for every verified position. The
// per-position block is `ids[512] | vals[512]` (4096 B), so a position's `vals`
// half must NOT be placed at `row + one block`: that aliases the next row's
// `ids` half (rows clobber each other) and, on the last row, writes past the
// buffer end (a WebGPU bind-group validation error that silently disabled the
// whole path). These helpers are the single source of truth for the layout and
// are unit-tested for non-overlap / in-bounds.
export const VERIFY_TOPK_CANDIDATES = 512;
export const VERIFY_TOPK_BLOCK_BYTES = VERIFY_TOPK_CANDIDATES * 4; // ids OR vals
export const VERIFY_TOPK_ROW_BYTES = VERIFY_TOPK_BLOCK_BYTES * 2; // ids + vals

// Byte offsets of row `m`'s ids / vals halves inside the packed telemetry buffer.
export function verifyTelemetryOffsets(m) {
  const base = (m | 0) * VERIFY_TOPK_ROW_BYTES;
  return { ids: base, vals: base + VERIFY_TOPK_BLOCK_BYTES };
}

// Total bytes of the packed M-row telemetry buffer (ids + vals per position).
export function verifyTelemetryBytes(M) {
  return Math.max(0, M | 0) * VERIFY_TOPK_ROW_BYTES;
}

// Prefill weight-reuse tile: cached K-quant prefill stages up to TILE_M token
// activation rows in workgroup memory so each lane dequantises its 8 weights
// once per block and reuses them across all TILE_M tokens, instead of
// re-streaming + re-dequantising the whole weight matrix per token. Shared by
// the batched MatMul, packed MatMul and fused SwiGLU prefill kernels and
// reported through `capabilities.prefillWeightReuse`.
//
// Task 6205 raised this from 4 to 8: a desktop M = 16 prefill chunk is now two
// 8-token tiles, so the weights are read/dequantised twice per chunk instead of
// four times (8x fewer than the original per-token stream), while an M = 4
// mobile chunk still fits in a single tile pass. Workgroup memory stays under
// 16 KiB in every variant: f32 `xs_tile` = 8 * 256 * 4 B = 8192 B, plus
// smem 1024 B (+ smem2 1024 B in the fused kernel) + optional `part` 128 B
// => 10368 B worst case (fused + subgroup).
export const PREFILL_TILE_M = 8;

// Upper bound for an explicit `tileM` override. 8 is the largest tile that keeps
// the f32 activation staging tile (tileM * 256 * 4 B) plus the fixed reduction
// scratch under 16 KiB; 16 would need 16 KiB for the tile alone.
export const PREFILL_TILE_MAX_M = 8;

// Resolve the prefill tile size for a builder call. Defaults to
// PREFILL_TILE_M; an explicit `tileM` override must be in [1, MAX] (a larger
// tile is rejected so a caller can never emit a shader that busts the 16 KiB
// workgroup budget).
export function resolvePrefillTileM(opts = {}) {
  const want = Number(opts && opts.tileM);
  if (!Number.isFinite(want) || want < 1) return PREFILL_TILE_M;
  const t = Math.floor(want);
  if (t > PREFILL_TILE_MAX_M) {
    throw new RangeError(`tileM ${t} exceeds PREFILL_TILE_MAX_M ${PREFILL_TILE_MAX_M}`);
  }
  return t;
}

// Task 6625: number of live token slots in the tile that starts at prompt token
// `mb` for a chunk of `m` tokens. The prefill kernels hoist this as
// `mrem = min(tileM, batch.m - mb)` so a partial tail tile (m % TILE_M != 0)
// iterates and stages only the live slots instead of masking the full TILE_M
// tile with a per-token branch. Returns 0 for an out-of-range tile and clamps
// a non-positive `tileM` to 1.
export function prefillTileRemainder(tileM, m, mb) {
  const t = Math.max(1, Math.floor(Number(tileM) || 0));
  const total = Math.max(0, Math.floor(Number(m) || 0));
  const base = Math.max(0, Math.floor(Number(mb) || 0));
  return Math.max(0, Math.min(t, total - base));
}

// Task 6295: ping-pong double-buffered prefill activation staging. The prefill
// kernels each carry a fixed reduction scratch of 512 f32 (2048 B) -- `smem[512]`
// for MatMul / packed MatMul, `smem[256] + smem2[256]` for the fused SwiGLU --
// plus a 32-float `part` (128 B) on the subgroup path. Doubling the activation
// tile (2 * tileM * 256 * elemBytes) is only legal while the whole workgroup
// footprint stays <= 16 KiB: tileM=4 f32 (8192 B) and tileM=8 f16 (8192 B) both
// fit, but tileM=8 f32 (16384 B) does not, so that variant keeps the exact
// 2-barrier path. Kept in sync with `capabilities.pingPongPrefillXs`.
export const PREFILL_XS_WORKGROUP_LIMIT = 16 * 1024;
export function prefillXsPingPongFits({ tileM, f16 = false, useSg = false } = {}) {
  const t = Number(tileM);
  if (!Number.isFinite(t) || t < 1) return false;
  const xsBytes = 2 * t * 256 * (f16 ? 2 : 4);
  const fixedBytes = 2048 + (useSg ? 128 : 0);
  return xsBytes + fixedBytes <= PREFILL_XS_WORKGROUP_LIMIT;
}

// Task 6265: the fused SwiGLU prefill kernel now owns FOUR output rows per lane
// (8 weight streams: gate+up x row0..row3) instead of two, so it keeps eight
// `acc[16]` arrays live at once. To stay register-lean it stages a smaller
// activation tile (TILE_M = 4 tokens => 4 KiB f32) than the MatMul / packed
// MatMul (TILE_M = 8): the shared token loop only unrolls four accumulations per
// block, and the 16 KiB workgroup budget is untouched (4 KiB tile + 2 KiB
// smem/smem2 + 128 B part = 6.2 KiB f32). An explicit `tileM` override may
// shrink it further but never exceed 4.
export const PREFILL_FUSED_TILE_M = 4;
export const PREFILL_FUSED_TILE_MAX_M = 4;

export function resolveFusedTileM(opts = {}) {
  const want = Number(opts && opts.tileM);
  if (!Number.isFinite(want) || want < 1) return PREFILL_FUSED_TILE_M;
  const t = Math.floor(want);
  if (t > PREFILL_FUSED_TILE_MAX_M) {
    throw new RangeError(
      `fused tileM ${t} exceeds PREFILL_FUSED_TILE_MAX_M ${PREFILL_FUSED_TILE_MAX_M}`,
    );
  }
  return t;
}

// Every `buildMatmulWgsl` projection (batched prefill MatMul for M > 1, the
// generic lm_head fallback and the uncached f32 path) computes FOUR output rows
// per lane: the 128-lane 1D workgroup covers 16 rows, so wgX = ceil(rows/16) --
// half the launches and half the `xs_tile` reads of the old 2-row/8-row-WG
// layout (task 6250). `buildPackedMatmulWgsl` uses the same 16-rows/WG geometry.
export const MATVEC_ROWS_PER_LANE = 4;
export const MATVEC_ROWS_PER_WG = 4 * MATVEC_ROWS_PER_LANE;

// Prefill MatMul / packed-MatMul geometry (aliases of the constants above; the
// packed kernel shares the exact same 128-lane / 16-row layout).
export const PREFILL_ROWS_PER_LANE = MATVEC_ROWS_PER_LANE;
export const PREFILL_ROWS_PER_WG = MATVEC_ROWS_PER_WG;
export function prefillWgCount(rows) {
  return Math.ceil(rows / PREFILL_ROWS_PER_WG);
}

// Largest finite IEEE-754 binary16 magnitude. Every shader-f16 activation
// staging write funnels through `emitF16Stage`, which clamps the f32 activation
// into [-F16_FINITE_MAX, F16_FINITE_MAX] *before* the `f16(...)` cast. Without
// this, any activation with |x| > 65504 (or an f32 Inf) would round to f16 Inf
// and poison the shared staging tile; a NaN activation likewise has to be
// folded to a finite value by the clamp. Keeping the bound in one exported
// constant lets the CPU reference / tests clamp identically.
export const F16_FINITE_MAX = 65504;

// WGSL expression that stages an f32 activation `expr` into an f16 shared tile
// with the mandatory finite-range clamp. Single source of truth for every
// shaderF16 codegen branch (decode MatVec, packed matmul, fused SwiGLU,
// lm_head).
export function emitF16Stage(expr) {
  return `f16(clamp(${expr}, -${F16_FINITE_MAX}.0, ${F16_FINITE_MAX}.0))`;
}

const WGSL_MATH = /* wgsl */ `
fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-x));
}
fn sigmoid(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-x));
}
fn softplus(x: f32) -> f32 {
  if (x > 20.0) { return x; }
  if (x < -20.0) { return exp(x); }
  return log(1.0 + exp(x));
}
`;

// ---- 1. Quantized & F32 Batched MatMul Shaders (@workgroup_size(128, 1, 1)) ---
//
// One workgroup computes up to 8 output rows. Each lane owns 4 consecutive quant
// bytes (8 weight columns) so the hot weight loop is a single coalesced u32 word
// load instead of four rd_u8() calls, block scales are decoded once per block
// (not once per sub-block per lane), and d*scale / dmin*min are hoisted out of
// the inner loop. For the K-quant types the 256 input activations of a block are
// staged once in workgroup memory so the rows share them (4x less global x
// traffic) instead of each row re-reading x_buf.
//
// Reduction is a shared-memory tree, or a runtime-guarded subgroupAdd fast path
// when the adapter exposes `subgroups`. The workgroup is deliberately 1D:
// `ry = lid.x >> 5u`, `tid = lid.x & 31u`, so every output row occupies a
// contiguous 32-lane segment of the linearized `local_invocation_index`. A
// 32-lane subgroup therefore covers exactly one row; a 16-lane subgroup covers
// one half-row. A 64-lane subgroup (or any other size) straddles two rows, so
// the runtime `sg_size` guard drops it to the barrier tree. This fixes the real
// Chrome 159 / D3D12 / Vulkan / Metal bug where 2D workgroups
// (`@workgroup_size(32, 4, 1)`) scrambled rows across subgroup lanes.

const QUANT_LAYOUT = {
  q4k: { blockBytes: 144, blockCols: 256, cachedX: true },
  q5k: { blockBytes: 176, blockCols: 256, cachedX: true },
  q6k: { blockBytes: 210, blockCols: 256, cachedX: true },
  // Task 6220: q8_0 is now cached-X too. Eight 34-byte blocks cover exactly 256
  // columns (8 * 34 = 272 bytes, a multiple of 4), so one 256-element `xs` /
  // `xs_tile` super-block serves q8_0 with the same architecture as the
  // K-quants: 32 lanes, each lane owning 8 consecutive elements (4 lanes per
  // 32-element block, so 8 blocks across a warp). `cachedBlockBytes` is the
  // per-256-column stride used by the cached loops; the raw 34-byte block
  // layout stays available for the uncached fallback (`cols % 256 != 0`).
  q8_0: { blockBytes: 34, blockCols: 32, cachedX: true, cachedBlockBytes: 272 },
  // Task 6390: f32 now runs the same cached-X 256-column super-block as the
  // quantized types. One 256-column tile is exactly 256 f32 = 1024 bytes (256
  // u32 words in the weight buffer), so `blockBytes` doubles as the cached
  // super-block stride and `cachedBlockBytes` needs no q8-style special case.
  // `cols % 256 != 0` falls back to the uncached per-row bitcast stream.
  f32: { blockBytes: 1024, blockCols: 256, cachedX: true },
};

// Byte stride of one 256-column cached super-block for a quant type. q8_0 packs
// eight 34-byte blocks (272 B) per 256 columns; the K-quants are one block.
function cachedBlockBytes(kind, layout) {
  return kind === 'q8_0' ? 272 : layout.blockBytes;
}

// Per-block byte stride of the cached super-block, as a numeric literal, for the
// block bodies emitted by `emitCachedBlock` / `cachedTilePieces`. Kept in one
// place so the hoisted `boff = bi * <stride>u` and the inline base agree.
function cachedBlockStride(kind) {
  if (kind === 'q4k') return 144;
  if (kind === 'q5k') return 176;
  if (kind === 'q6k') return 210;
  if (kind === 'q8_0') return 272;
  if (kind === 'f32') return 1024;
  throw new Error(`cachedBlockStride: unsupported quant kind ${kind}`);
}

// Map an adapter probe onto a reduction mode. Only a single fixed subgroup size
// that evenly divides the 32 lanes of an output row is safe for subgroupAdd.
export function chooseSubgroupMode({ hasSubgroups, subgroupMinSize, subgroupMaxSize } = {}) {
  if (!hasSubgroups) return 'barrier';
  if (subgroupMinSize !== subgroupMaxSize) return 'barrier';
  if (subgroupMinSize === 16) return 'subgroup16';
  if (subgroupMinSize === 32) return 'subgroup32';
  return 'barrier';
}

// Runtime subgroup-size dispatch for the 1D-workgroup MatVec / lm_head
// reductions. Each output row owns a contiguous 32-lane segment of the
// linearized local_invocation_index, so:
//   sg_size == 32 -> one subgroupAdd covers a whole row;
//   sg_size == 16 -> two half-row subgroupAdds combine at disjoint slots;
//   anything else (notably 64) -> a subgroup would span two rows, so the
//   barrier tree must be used. This is checked at runtime from the
//   `subgroup_size` builtin, so a dynamic sg_size can never mix two rows.
export function selectSubgroupCombineMode(sgSize) {
  if (sgSize === 32) return 'subgroup32';
  if (sgSize === 16) return 'subgroup16';
  return 'barrier';
}

// Reduction mode for shaders whose workgroup reduces a single row across all 256
// lanes (RMSNorm / post-layer / full-prep). Unlike the 2-row MatVec, no subgroup
// straddles two output rows here, so a fixed 64-lane subgroup is also safe and
// enabled: subgroupAdd covers 64 lanes, then only 256/64 = 4 leaders combine.
export function chooseReductionSubgroupMode({ hasSubgroups, subgroupMinSize, subgroupMaxSize } = {}) {
  if (!hasSubgroups) return 'barrier';
  if (subgroupMinSize !== subgroupMaxSize) return 'barrier';
  if (subgroupMinSize === 16 || subgroupMinSize === 32 || subgroupMinSize === 64) {
    return `subgroup${subgroupMinSize}`;
  }
  return 'barrier';
}

// Emit a full-workgroup reduction of `expr` (a per-lane f32 partial sum) into
// `arr[0]` for a workgroup of `wgSize` lanes (default 256). `useSg` selects
// subgroupAdd + leader combine; otherwise a log2(wgSize)-stage shared-memory
// tree. Every barrier stays in uniform control flow.
function emitFullReduce(expr, useSg, arr = 'red', wgSize = 256) {
  // Every reduction is emitted inside its own `{ ... }` block so the temporaries
  // (`nsub` / `part` / `stride`) never leak into the caller's scope. Shaders that
  // call emitFullReduce twice in one scope (gdnStep, postLayer) would otherwise
  // fail WGSL compilation with "redeclaration of 'stride'".
  if (useSg) {
    return /* wgsl */ `{
  let nsub = ${wgSize}u / sg_size;
  let part = subgroupAdd(${expr});
  if (sg_id == 0u) { ${arr}[tid / sg_size] = part; }
  workgroupBarrier();
  if (tid == 0u) {
    var total: f32 = 0.0;
    for (var q: u32 = 0u; q < nsub; q = q + 1u) { total = total + ${arr}[q]; }
    ${arr}[0] = total;
  }
  workgroupBarrier();
}`;
  }
  return /* wgsl */ `{
  ${arr}[tid] = ${expr};
  workgroupBarrier();
  var stride: u32 = ${wgSize >> 1}u;
  while (stride > 0u) {
    if (tid < stride) { ${arr}[tid] = ${arr}[tid] + ${arr}[tid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
}`;
}

// Emit the optional WGSL `enable` directives strictly at module top, before any
// declaration (struct, binding, function). `enable subgroups;` must precede
// `enable f16;` when both are active; order among directives is otherwise free.
function emitEnableDirectives(useSubgroups, useF16) {
  const dirs = [];
  if (useSubgroups) dirs.push('enable subgroups;');
  if (useF16) dirs.push('enable f16;');
  return dirs.length ? `${dirs.join('\n')}\n` : '';
}

// Unaligned-safe loaders: rd_u32() reads 4 bytes from any byte offset by
// combining two 32-bit words, so 2-byte-aligned blocks (Q6_K 210 B, Q8_0 34 B)
// never issue a misaligned storage access.
function emitLoaders(sfx, wName) {
  return /* wgsl */ `
fn rd_u8${sfx}(off: u32) -> u32 {
  return (${wName}[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu;
}
fn rd_i8${sfx}(off: u32) -> f32 {
  let u = rd_u8${sfx}(off);
  return f32(select(i32(u), i32(u) - 256, u >= 128u));
}
fn rd_u16${sfx}(off: u32) -> u32 {
  let w = ${wName}[off >> 2u];
  let sh = (off & 3u) * 8u;
  if (sh == 0u) {
    return w & 0xffffu;
  }
  return ((w >> sh) | (${wName}[(off >> 2u) + 1u] << (32u - sh))) & 0xffffu;
}
fn rd_f16${sfx}(off: u32) -> f32 {
  return unpack2x16float(rd_u16${sfx}(off)).x;
}
fn rd_u32${sfx}(off: u32) -> u32 {
  let w = off >> 2u;
  let sh = (off & 3u) * 8u;
  if (sh == 0u) {
    return ${wName}[w];
  }
  return (${wName}[w] >> sh) | (${wName}[w + 1u] << (32u - sh));
}
fn get_scale_min_k4${sfx}(j: u32, sc_off: u32) -> vec2<f32> {
  if (j < 4u) {
    let d = rd_u8${sfx}(sc_off + j) & 63u;
    let m = rd_u8${sfx}(sc_off + j + 4u) & 63u;
    return vec2<f32>(f32(d), f32(m));
  }
  let qj4 = rd_u8${sfx}(sc_off + j + 4u);
  let qjm4 = rd_u8${sfx}(sc_off + j - 4u);
  let qj = rd_u8${sfx}(sc_off + j);
  let d = (qj4 & 0x0fu) | ((qjm4 >> 6u) << 4u);
  let m = (qj4 >> 4u) | ((qj >> 6u) << 4u);
  return vec2<f32>(f32(d), f32(m));
}
// Packed-word variant: the 12 scale bytes are already resident in three u32
// words (sc0/sc1/sc2 = bytes 0..3 / 4..7 / 8..11), so the same K-quant scale
// math costs ZERO extra storage loads instead of re-reading each scale byte
// through the byte-granular loaders. Byte extraction selects the word and a
// shift that is always in {0,8,16,24}, so the u32 underflow of j - 4u on the
// j<4 path only yields a garbage (unused) byte -- never a misaligned or
// out-of-range shift.
fn get_scale_min_k4w${sfx}(sc0: u32, sc1: u32, sc2: u32, j: u32) -> vec2<f32> {
  let j4 = j + 4u;
  let jm4 = j - 4u;
  let bj = (select(select(sc2, sc1, j < 8u), sc0, j < 4u) >> ((j & 3u) * 8u)) & 0xffu;
  let bj4 = (select(select(sc2, sc1, j4 < 8u), sc0, j4 < 4u) >> ((j4 & 3u) * 8u)) & 0xffu;
  let bjm4 = (select(select(sc2, sc1, jm4 < 8u), sc0, jm4 < 4u) >> ((jm4 & 3u) * 8u)) & 0xffu;
  if (j < 4u) {
    return vec2<f32>(f32(bj & 63u), f32(bj4 & 63u));
  }
  return vec2<f32>(
    f32((bj4 & 0x0fu) | ((bjm4 >> 6u) << 4u)),
    f32((bj4 >> 4u) | ((bj >> 6u) << 4u)));
}
`;
}

// Lane-invariant constants of the cached K-quant inner loop. They depend only on
// `tid` -- never on `bi` or on the output row -- so each shader emits them ONCE
// ahead of the block loop (`emitCachedLaneHoist`) and every row / block step
// reuses the same registers instead of re-deriving them 4x in lm_head (and 2x in
// MatVec / fused SwiGLU). The per-block body (`emitCachedBlock`) then keeps only
// the values that genuinely depend on `base` (dq / dmin / qw / hw / scales).
export function emitCachedLaneHoist(kind, sfx = '') {
  const cq = `cq${sfx}`;
  const ioq = `ioq${sfx}`;
  const xo = `xo${sfx}`;
  if (kind === 'q4k') {
    return /* wgsl */ `
  let ${cq} = tid >> 3u;
  let ${ioq} = (tid & 7u) * 4u;
  let ${xo} = ${cq} * 64u + ${ioq};
  // Task 6315: the packed-weight byte offset inside a 144-byte Q4_K block is
  // lane-invariant, so the 32-column stride + nibble offset is folded once here
  // instead of re-derived (mul + add) for every block of every row.
  // Task 6385: 144 B = 36 x u32, so the offset is now a WORD offset into the
  // u32 weight buffer: qs starts at word 4 of the block and the lane's 4 qs
  // bytes are word (cq * 8 + ioq / 4) inside it. One aligned word load yields
  // all 8 nibbles; no byte-granular or shift-or read is needed.
  let qoff${sfx} = ${cq} * 8u + (${ioq} >> 2u);`;
  }
  if (kind === 'q5k') {
    return /* wgsl */ `
  let ${cq} = tid >> 3u;
  let ${ioq} = (tid & 7u) * 4u;
  let xo${sfx} = ${cq} * 64u + ${ioq};
  // Task 6640: the 5th-bit position of this lane's 32-value group is
  // lane-invariant (bit cq*2 for the low nibble, cq*2+1 for the high). Keep a
  // single shift constant and extract each 5th bit with a right shift + mask
  // shifted back into the 16s place, replacing the two 8-way select(0u,16u,..)
  // masks (u1/u2) with one shift/mask/add per weight.
  let q5sh${sfx} = ${cq} * 2u;
  // Task 6315: same lane-invariant Q5_K packed-weight offset as q4k.
  // Task 6385: 176 B = 44 x u32. qs starts at word 12 and qh at word 4 of the
  // block, so both are single aligned u32 word indices (word offset, not byte).
  let qoff${sfx} = ${cq} * 8u + (${ioq} >> 2u);
  let qhw${sfx} = ${ioq} >> 2u;`;
  }
  if (kind === 'q6k') {
    return /* wgsl */ `
  let hf${sfx} = tid >> 4u;
  let kk${sfx} = tid & 15u;
  let qlo${sfx} = kk${sfx} * 4u;
  let hiReg${sfx} = qlo${sfx} >= 32u;
  let lq${sfx} = select(qlo${sfx}, qlo${sfx} - 32u, hiReg${sfx});
  let isIdx${sfx} = lq${sfx} >> 4u;
  let sh0${sfx} = select(0u, 2u, hiReg${sfx});
  let sh1${sfx} = select(4u, 6u, hiReg${sfx});
  let offA${sfx} = hf${sfx} * 128u + select(lq${sfx}, lq${sfx} + 32u, hiReg${sfx});
  let offB${sfx} = hf${sfx} * 128u + select(lq${sfx} + 64u, lq${sfx} + 96u, hiReg${sfx});
  // Task 6315: the two scale-byte offsets of a Q6_K block depend only on the
  // lane's 64-column region (hf) and its scale index (isIdx), so the byte
  // offset and the hiReg region select are folded into the prelude per lane.
  // Task 6370: every per-block byte offset (ql word, qh word, scale group) is
  // now folded here too, so the block body is a bare base + lane offset with
  // no per-block multiply/add. scSh is the byte shift inside the two packed
  // scale words: hiReg selects the +2 byte pair (scOff) and isIdx the byte in it.
  let qlOff${sfx} = hf${sfx} * 64u + qlo${sfx};
  let qhOff${sfx} = 128u + hf${sfx} * 32u + lq${sfx};
  let sOff${sfx} = 192u + hf${sfx} * 8u;
  let scSh${sfx} = select((3u - isIdx${sfx}) * 8u, (1u - isIdx${sfx}) * 8u, hiReg${sfx});`;
  }
  if (kind === 'q8_0') {
    // q8_0 super-block: 4 lanes per 32-element block, 8 blocks per 32-lane warp.
    // `q8s` = block index within the 256-element tile (0..7), `q8e` = the lane's
    // 8-element offset inside that block, `q8x` = tile element offset, `q8w` =
    // byte offset of the lane's first int8 inside the 272-byte super-block.
    // 34-byte blocks are only 2-byte aligned, so odd `q8s` puts `q8w` at
    // 2 mod 4; every read goes through the unaligned-safe rd_u32 loader.
    return /* wgsl */ `
  let q8s${sfx} = tid >> 2u;
  let q8e${sfx} = (tid & 3u) * 8u;
  let q8x${sfx} = q8s${sfx} * 32u + q8e${sfx};
  let q8w${sfx} = q8s${sfx} * 34u + q8e${sfx};`;
  }
  if (kind === 'f32') {
    // f32 super-block: 32 lanes x 8 floats = 256 columns. Each lane owns eight
    // consecutive f32 weights (two vec4<f32>), and the tile element offset is
    // identical to the u32 word offset into the weight buffer because one f32 is
    // exactly one word. `f32x` is the lane's 8-float base; the two vec4 halves
    // read words `f32x .. f32x+3` and `f32x+4 .. f32x+7`.
    return /* wgsl */ `
  let f32x${sfx} = tid * 8u;`;
  }
  return '';
}

// Per-block, per-token accumulation body for the K-quant types whose 256-wide
// blocks are staged in workgroup memory (`xs`). Assumes `row_off`, `bi`, `tid`,
// `mi`, `row`, `rows`, `cols`, `batch` are in scope.
//
// The 8 weights a lane owns are dequantised into two vec4<f32> (low- and
// high-nibble halves) and reduced against two vec4<f32> activation loads with
// the hardware `dot()` FMA builtin, instead of eight scalar multiply-adds. This
// keeps the weight loop at two vector loads + two dot products per 4-byte word.
//
// With `opts.hoisted` the lane-invariant declarations are omitted: the caller
// emitted `emitCachedLaneHoist(kind)` once and every row body references the
// shared names, so the constants are derived once per lane instead of once per
// row per block.
// With `opts.tile = { tokens, mbVar }` the body instead dequantises the lane's
// 8 weights ONCE per block into `w4a`/`w4b` registers and then accumulates the
// same weights against `tokens` staged activation rows (`xs_tile`) in
// workgroup memory, indexed by `acc[mbVar + t]`. This is the prefill
// weight-reuse path: a TILE_M-token tile cuts weight reads + dequant ALU by
// TILE_M x versus re-streaming the weights for every token.
function emitCachedBlock(kind, sfx, acc, xOf, opts = {}) {
  const rowOff = opts.rowOff || 'row_off';
  const miVar = opts.mi || 'mi';
  const xn = opts.xNames || null;
  const hoisted = !!opts.hoisted;
  const tile = opts.tile || null;
  // `opts.tileBody` stops the body after the per-row weight dequant: the caller
  // (emitCachedTile4) then emits ONE shared-activation token loop that dots the
  // same `xs_tile` vec4 pair against all four rows. Without it the body emits its
  // own token loop (2-row / fused paths) or a single accumulate.
  const tileBody = !!opts.tileBody;
  // Single-token decode (M == 1): `acc` is a plain `var accN: f32` scalar, not an
  // `array<f32, 16>`. The expression builder therefore drops the `[mi]` index so
  // the same dequant math targets a scalar register accumulator.
  const scalarAcc = !!opts.scalarAcc;
  // Task 6615: single-token decode inner-loop ILP. When set, the block body
  // (a) unpacks the packed d|dmin word ONCE into a register pair instead of
  // calling `unpack2x16float` twice, and (b) tiles the two independent partial
  // products (low-nibble `w4a`/`x4a` and high-nibble `w4b`/`x4b`) into two
  // register accumulators `dpa`/`dpb` that are combined ONCE before the
  // per-row accumulator is updated. That halves the loop-carried accumulator
  // dependency chain (2 adds -> 1 add per block) and exposes two independent
  // `dot()` chains to the scheduler. Only the decode MatVec / fused-SwiGLU
  // kernels opt in; every other caller stays byte-identical.
  const decodeILP = !!opts.decodeILP;
  // Task 6650: decode scale-factoring for the plain single-token decode MatVec.
  // For Q5_K / Q6_K the per-block weight is either purely multiplicative
  // (Q6_K: w = code * ds) or affine (Q5_K: w = code * ds - dm). Instead of
  // materialising the four scaled weights per vec4 and then dotting, keep the
  // raw integer-valued code vector and pull the scale (and min) OUT of the dot:
  //   Q6_K:  sum(w*x) = dsA * dot(codeA, xa) + dsB * dot(codeB, xb)
  //   Q5_K:  sum(w*x) = ds1 * dot(codeA, xa) - dm1 * sum(xa)
  //                   + ds2 * dot(codeB, xb) - dm2 * sum(xb)
  // This removes four per-element `* ds` (and four `- dm`) multiplies from the
  // hot loop, cutting the ALU/bit-shift density that dominates Q5_K/Q6_K decode.
  // It is only enabled for the plain decode MatVec (the residual-epilogue and
  // fused-SwiGLU variants keep the task-6615 `(dpa + dpb)` dual-accumulator
  // contract), so every other caller stays byte-identical.
  const doFactor = !!opts.factorScale && (kind === 'q5k' || kind === 'q6k');
  // Task 6400: the block index expression is normally `bi`, but the 2-block
  // unrolled decode loop binds the second (bank 1) block body to a local
  // `bi1 = bi + 1u` so its weight byte base uses the odd block while the
  // activation read stays on the constant bank-1 offset. Defaulting to `bi`
  // keeps every existing caller byte-identical.
  const biVar = opts.biVar || 'bi';
  const L = (name) => (hoisted ? name : `${name}${sfx}`);
  // Loader helpers are emitted with a *weight-buffer* suffix, not the per-row
  // variable suffix: multi-row bodies pass sfx '2'|'3'|'4'|'G2'|'U2' to keep
  // their locals distinct, but they all read through the loaders of the base
  // buffer ('', 'G', 'U'). Calling `rd_f16G2` / `rd_f162` (which are never
  // declared) fails WGSL compilation with "unresolved call target".
  const ls = opts.loaderSfx !== undefined ? opts.loaderSfx : sfx.replace(/\d+$/, '');
  // Task 6385: q4k/q5k index the weight buffer as whole u32 words, so the
  // emitted body needs the buffer name behind the loader suffix ('' -> w_buf,
  // 'G' -> w_gate, 'U' -> w_up).
  const wbuf = ls === 'G' ? 'w_gate' : ls === 'U' ? 'w_up' : 'w_buf';
  // Task 6475: the per-block weight byte base `bi * <stride>` is the same for
  // every weight stream of a block (4 rows in MatMul / packed, 8 in the fused
  // gate+up kernel). The prefill tile callers pass `opts.blockBase` with a
  // hoisted `let boff = bi * <stride>u;` so each row body is `row_offK + boff`
  // -- one multiply per block instead of one per stream. Every other caller
  // keeps the inline form byte-identically.
  const blockBase = opts.blockBase || `${biVar} * ${cachedBlockStride(kind)}u`;
  if (kind === 'q4k' || kind === 'q5k') {
    // 144 B / 176 B are exact multiples of 4, so every super-block starts on a
    // u32 word boundary. Guard the static invariant here; the per-row `base`
    // is row_off + bi * stride and every caller derives row_off from
    // row * n_blocks * stride, so it stays 4-byte aligned as well.
    const bb = QUANT_LAYOUT[kind].blockBytes;
    if (bb % 4 !== 0) {
      throw new Error(`${kind}: block stride ${bb} B is not a 4-byte multiple`);
    }
  }
  const laneDecl = hoisted ? '' : emitCachedLaneHoist(kind, sfx);
  const xa = xn ? xn.a : `x4a${sfx}`;
  const xb = xn ? xn.b : `x4b${sfx}`;
  const accExpr = scalarAcc ? acc : `${acc}[${miVar}]`;
  const xDecl = (aExpr, bExpr) =>
    xn
      ? ''
      : /* wgsl */ `
  let x4a${sfx} = vec4<f32>(${xOf(aExpr)}, ${xOf(`${aExpr} + 1u`)}, ${xOf(`${aExpr} + 2u`)}, ${xOf(`${aExpr} + 3u`)});
  let x4b${sfx} = vec4<f32>(${xOf(bExpr)}, ${xOf(`${bExpr} + 1u`)}, ${xOf(`${bExpr} + 2u`)}, ${xOf(`${bExpr} + 3u`)});`;
  // Tile prefill: dequantise the 8 weights once (w4a/w4b) and reuse them across
  // `tile.tokens` activation rows staged in xs_tile, accumulating into the
  // per-token accumulator slots. The guard keeps partial tails exact.
  const xTile = (aExpr, bExpr) => {
    const tv = 't';
    const accT = `${acc}[${tile.mbVar} + ${tv}]`;
    const xe = (e) => xOf(e, tv);
    return /* wgsl */ `  for (var ${tv}: u32 = 0u; ${tv} < ${tile.tokens}u; ${tv} = ${tv} + 1u) {
    if (${tile.mbVar} + ${tv} < batch.m) {
      let x4a${sfx} = vec4<f32>(${xe(aExpr)}, ${xe(`${aExpr} + 1u`)}, ${xe(`${aExpr} + 2u`)}, ${xe(`${aExpr} + 3u`)});
      let x4b${sfx} = vec4<f32>(${xe(bExpr)}, ${xe(`${bExpr} + 1u`)}, ${xe(`${bExpr} + 2u`)}, ${xe(`${bExpr} + 3u`)});
      ${accT} = ${accT} + dot(w4a${sfx}, x4a${sfx}) + dot(w4b${sfx}, x4b${sfx});
    }
  }`;
  };
  // Dequant-only (`tileBody`) for the 4-row shared-activation tile, the
  // per-row token loop for the 2-row tile paths, or a single accumulate.
  const tail = (aExpr, bExpr) =>
    tileBody
      ? ''
      : tile
        ? xTile(aExpr, bExpr)
        : decodeILP
          ? /* wgsl */ `  let dpa${sfx} = dot(w4a${sfx}, ${xa});
  let dpb${sfx} = dot(w4b${sfx}, ${xb});
  ${accExpr} = ${accExpr} + (dpa${sfx} + dpb${sfx});`
          : `  ${accExpr} = ${accExpr} + dot(w4a${sfx}, ${xa}) + dot(w4b${sfx}, ${xb});`;
  // Task 6650: scale-factored decode accumulate. `w4a`/`w4b` hold the RAW
  // integer-valued code vector (no `* ds` / `- dm`), so the dot product runs on
  // small exact integers and the per-block scale (and min) fold is applied to
  // the single scalar result. Q6_K is purely multiplicative; Q5_K subtracts
  // `dm * sum(x)` using a four-term activation sum.
  const factorAcc = (xaName, xbName) => {
    if (kind === 'q6k') {
      return `  let dpa${sfx} = dot(w4a${sfx}, ${xaName}) * dsA${sfx};
  let dpb${sfx} = dot(w4b${sfx}, ${xbName}) * dsB${sfx};
  ${accExpr} = ${accExpr} + (dpa${sfx} + dpb${sfx});`;
    }
    return `  let sxA${sfx} = ${xaName}.x + ${xaName}.y + ${xaName}.z + ${xaName}.w;
  let sxB${sfx} = ${xbName}.x + ${xbName}.y + ${xbName}.z + ${xbName}.w;
  let dpa${sfx} = dot(w4a${sfx}, ${xaName}) * ds1${sfx} - dm1${sfx} * sxA${sfx};
  let dpb${sfx} = dot(w4b${sfx}, ${xbName}) * ds2${sfx} - dm2${sfx} * sxB${sfx};
  ${accExpr} = ${accExpr} + (dpa${sfx} + dpb${sfx});`;
  };
  if (kind === 'q4k') {
    const cq = L('cq');
    const ioq = L('ioq');
    const xo = L('xo');
    return /* wgsl */ `${laneDecl}
  let base${sfx} = ${rowOff} + ${blockBase};
  // Task 6385: 144 B == 36 u32 words. woff is the block's word base, so every
  // field is ONE aligned word read -- d|dmin at +0, the three scale words at
  // +1..+3, and the lane's 4 qs bytes at +4+qoff (8 nibbles per word).
  let woff${sfx} = base${sfx} >> 2u;
  let dqdm${sfx} = ${wbuf}[woff${sfx}];
${decodeILP ? `  let dqp${sfx} = unpack2x16float(dqdm${sfx});
  let dq${sfx} = dqp${sfx}.x;
  let dmin${sfx} = dqp${sfx}.y;` : `  let dq${sfx} = unpack2x16float(dqdm${sfx}).x;
  let dmin${sfx} = unpack2x16float(dqdm${sfx}).y;`}
  let sc0${sfx} = ${wbuf}[woff${sfx} + 1u];
  let sc1${sfx} = ${wbuf}[woff${sfx} + 2u];
  let sc2${sfx} = ${wbuf}[woff${sfx} + 3u];
  let sm1${sfx} = get_scale_min_k4w${ls}(sc0${sfx}, sc1${sfx}, sc2${sfx}, ${cq} * 2u);
  let sm2${sfx} = get_scale_min_k4w${ls}(sc0${sfx}, sc1${sfx}, sc2${sfx}, ${cq} * 2u + 1u);
  let ds1${sfx} = dq${sfx} * sm1${sfx}.x;
  let dm1${sfx} = dmin${sfx} * sm1${sfx}.y;
  let ds2${sfx} = dq${sfx} * sm2${sfx}.x;
  let dm2${sfx} = dmin${sfx} * sm2${sfx}.y;
  let qw${sfx} = ${wbuf}[woff${sfx} + 4u + ${L('qoff')}];
${tile ? '' : xDecl(xo, `${xo} + 32u`)}
  // Task 6315: one vector scale + one vector min-fold per 4 weights, instead of
  // four scalar multiply/subtract triples. The scale/min products are computed
  // ONCE per block here, outside any TILE_M token loop.
  let w4a${sfx} = vec4<f32>(
    f32(qw${sfx} & 0x0fu),
    f32((qw${sfx} >> 8u) & 0x0fu),
    f32((qw${sfx} >> 16u) & 0x0fu),
    f32((qw${sfx} >> 24u) & 0x0fu)) * ds1${sfx} - vec4<f32>(dm1${sfx});
  let w4b${sfx} = vec4<f32>(
    f32((qw${sfx} >> 4u) & 0x0fu),
    f32((qw${sfx} >> 12u) & 0x0fu),
    f32((qw${sfx} >> 20u) & 0x0fu),
    f32((qw${sfx} >> 28u) & 0x0fu)) * ds2${sfx} - vec4<f32>(dm2${sfx});
${tail(xo, `${xo} + 32u`)}
`;
  }
  if (kind === 'q5k') {
    // v1/v2 add the 5th high bit from the qh word to each 4-bit low/high nibble.
    const cq = L('cq');
    const ioq = L('ioq');
    const xo = L('xo');
    const q5sh = L('q5sh');
    // Task 6640: bit-shift 5th-bit extraction. The qh bit for the t-th low
    // nibble sits at (t*8 + cq*2), for the t-th high nibble at
    // (t*8 + cq*2 + 1); `& 1u << 4u` yields exactly the old select(0u,16u,…)
    // 0/16 term with a shift + mask + add instead of a compare + select.
    const v1 = (t) =>
      `f32(((qw${sfx} >> ${t * 8}u) & 0x0fu) + (((hw${sfx} >> (${t * 8}u + ${q5sh})) & 1u) << 4u))`;
    const v2 = (t) =>
      `f32(((qw${sfx} >> ${t * 8 + 4}u) & 0x0fu) + (((hw${sfx} >> (${t * 8}u + ${q5sh} + 1u)) & 1u) << 4u))`;
    return /* wgsl */ `${laneDecl}
  let base${sfx} = ${rowOff} + ${blockBase};
  // Task 6385: 176 B == 44 u32 words. d|dmin at word +0, scales at +1..+3,
  // qh at +4+qhw and the lane's 4 qs bytes at +12+qoff -- all single aligned
  // word reads (qh/qw each cover 8 weights: 5-bit value via qw nibble + qh bit).
  let woff${sfx} = base${sfx} >> 2u;
  let dqdm${sfx} = ${wbuf}[woff${sfx}];
${decodeILP ? `  let dqp${sfx} = unpack2x16float(dqdm${sfx});
  let dq${sfx} = dqp${sfx}.x;
  let dmin${sfx} = dqp${sfx}.y;` : `  let dq${sfx} = unpack2x16float(dqdm${sfx}).x;
  let dmin${sfx} = unpack2x16float(dqdm${sfx}).y;`}
  let sc0${sfx} = ${wbuf}[woff${sfx} + 1u];
  let sc1${sfx} = ${wbuf}[woff${sfx} + 2u];
  let sc2${sfx} = ${wbuf}[woff${sfx} + 3u];
  let sm1${sfx} = get_scale_min_k4w${ls}(sc0${sfx}, sc1${sfx}, sc2${sfx}, ${cq} * 2u);
  let sm2${sfx} = get_scale_min_k4w${ls}(sc0${sfx}, sc1${sfx}, sc2${sfx}, ${cq} * 2u + 1u);
  let ds1${sfx} = dq${sfx} * sm1${sfx}.x;
  let dm1${sfx} = dmin${sfx} * sm1${sfx}.y;
  let ds2${sfx} = dq${sfx} * sm2${sfx}.x;
  let dm2${sfx} = dmin${sfx} * sm2${sfx}.y;
  let qw${sfx} = ${wbuf}[woff${sfx} + 12u + ${L('qoff')}];
  let hw${sfx} = ${wbuf}[woff${sfx} + 4u + ${L('qhw')}];
${tile ? '' : xDecl(xo, `${xo} + 32u`)}
  let w4a${sfx} = vec4<f32>(
    ${v1(0)},
    ${v1(1)},
    ${v1(2)},
    ${v1(3)})${doFactor ? '' : ` * ds1${sfx} - vec4<f32>(dm1${sfx})`};
  let w4b${sfx} = vec4<f32>(
    ${v2(0)},
    ${v2(1)},
    ${v2(2)},
    ${v2(3)})${doFactor ? '' : ` * ds2${sfx} - vec4<f32>(dm2${sfx})`};
${doFactor ? factorAcc(xa, xb) : tail(xo, `${xo} + 32u`)}
`;
  }
  if (kind === 'q8_0') {
    // 8 int8 weights per lane as TWO packed u32 words + ONE f16 scale. The
    // signed byte is recovered with the portable WGSL-core bit-shift
    // `i32(word << shift) >> 24` (arithmetic shift sign-extends the top byte),
    // which every Chrome / Safari / Firefox WGSL implementation supports --
    // unlike unpack4xI8, which is not guaranteed by the WGSL core profile.
    const sq = L('q8s');
    const xo = L('q8x');
    const wo = L('q8w');
    const s8 = (t, q) => `f32(i32(${q} << ${(3 - t) * 8}u) >> 24)`;
    const w4 = (q) => /* wgsl */ `vec4<f32>(
    ${s8(0, q)},
    ${s8(1, q)},
    ${s8(2, q)},
    ${s8(3, q)}) * dq${sfx}`;
    return /* wgsl */ `${laneDecl}
  let base${sfx} = ${rowOff} + ${blockBase};
  let dq${sfx} = rd_f16${ls}(base${sfx} + ${sq} * 34u);
  let qw0${sfx} = rd_u32${ls}(base${sfx} + ${wo} + 2u);
  let qw1${sfx} = rd_u32${ls}(base${sfx} + ${wo} + 6u);
${tile ? '' : xDecl(xo, `${xo} + 4u`)}
  let w4a${sfx} = ${w4(`qw0${sfx}`)};
  let w4b${sfx} = ${w4(`qw1${sfx}`)};
${tail(xo, `${xo} + 4u`)}
`;
  }
  if (kind === 'f32') {
    // Task 6390: cached-X f32 super-block. The lane's eight consecutive f32
    // weights are two vec4<f32> reinterpreted from four aligned u32 words each
    // (`bitcast<f32>(w_buf[...])`), so the hot loop is two vector loads + two
    // dot() per tile, exactly like the quantized dequant paths but with no
    // scale/min fold. 1024 B per 256-column tile is a multiple of 4, so every
    // super-block starts on a word boundary.
    const xf = L('f32x');
    const w = (o) => `bitcast<f32>(${wbuf}[woff${sfx} + ${xf} + ${o}u])`;
    return /* wgsl */ `${laneDecl}
  let base${sfx} = ${rowOff} + ${blockBase};
  let woff${sfx} = base${sfx} >> 2u;
${tile ? '' : xDecl(xf, `${xf} + 4u`)}
  let w4a${sfx} = vec4<f32>(${w('0')}, ${w('1')}, ${w('2')}, ${w('3')});
  let w4b${sfx} = vec4<f32>(${w('4')}, ${w('5')}, ${w('6')}, ${w('7')});
${tail(xf, `${xf} + 4u`)}
`;
  }
  // q6k: one lane owns a 4-byte ql word (either the low or the high 32-column
  // region of a 64-byte half) plus the matching 4-byte qh word, i.e. 8 columns.
  // Both 4-column runs are 4-byte aligned in column space, so each becomes one
  // vec4 weight load + dot(). The signed 6-bit range shift (-32) stays exact.
  const vA = (t) =>
    `f32(i32(((qw${sfx} >> ${t * 8}u) & 0x0fu) | (((hw${sfx} >> (${t * 8}u + ${L('sh0')})) & 3u) << 4u)) - 32)`;
  const vB = (t) =>
    `f32(i32(((qw${sfx} >> ${t * 8 + 4}u) & 0x0fu) | (((hw${sfx} >> (${t * 8}u + ${L('sh1')})) & 3u) << 4u)) - 32)`;
  return /* wgsl */ `${laneDecl}
  let base${sfx} = ${rowOff} + ${blockBase};
  let dq${sfx} = rd_f16${ls}(base${sfx} + 208u);
  let qw${sfx} = rd_u32${ls}(base${sfx} + ${L('qlOff')});
  let hw${sfx} = rd_u32${ls}(base${sfx} + ${L('qhOff')});
  // Task 6370: the two selected int8 scales are the bytes at (isIdx + scOff) and
  // (isIdx + scOff + 4) of the 8-byte scale group. Read that group as TWO packed
  // u32 words (each may sit at off % 4 == 2 on odd 210-byte blocks, handled by
  // the unaligned-safe rd_u32) and sign-extend the selected byte with the
  // portable i32(w << k) >> 24 -- zero byte-granular loads.
  let sw0${sfx} = rd_u32${ls}(base${sfx} + ${L('sOff')});
  let sw1${sfx} = rd_u32${ls}(base${sfx} + ${L('sOff')} + 4u);
  let dsA${sfx} = dq${sfx} * f32(i32(sw0${sfx} << ${L('scSh')}) >> 24);
  let dsB${sfx} = dq${sfx} * f32(i32(sw1${sfx} << ${L('scSh')}) >> 24);
${tile ? '' : xDecl(L('offA'), L('offB'))}
  let w4a${sfx} = vec4<f32>(${vA(0)}, ${vA(1)}, ${vA(2)}, ${vA(3)})${doFactor ? '' : ` * dsA${sfx}`};
  let w4b${sfx} = vec4<f32>(${vB(0)}, ${vB(1)}, ${vB(2)}, ${vB(3)})${doFactor ? '' : ` * dsB${sfx}`};
${doFactor ? factorAcc(xa, xb) : tail(L('offA'), L('offB'))}
`;
}

// Test/probe surface: the exact hoisted prelude plus the per-row bodies the
// cached K-quant shaders embed, with the same `row_off0..7` / `accA..H` naming as
// the 8-row lm_head body. CPU tests evaluate this text directly so a renamed or
// mis-scoped lane constant cannot pass unnoticed. `opts.rows` (4 default, up to
// 8) and `opts.scalarAcc` (the lm_head / decode-4 scalar accumulator form) let
// the tests exercise the exact lm_head emission, not a hand-written mirror.
export function buildCachedBlockProbe(kind, opts = {}) {
  const sfxList = ['', '2', '3', '4', '5', '6', '7', '8'];
  const accs = ['accA', 'accB', 'accC', 'accD', 'accE', 'accF', 'accG', 'accH'];
  const rowOffs = ['row_off0', 'row_off1', 'row_off2', 'row_off3', 'row_off4', 'row_off5', 'row_off6', 'row_off7'];
  const n = Math.max(1, Math.min(8, opts.rows == null ? 4 : opts.rows));
  const scalarAcc = !!opts.scalarAcc;
  const f16 = !!opts.f16;
  const xOf = (e) => (f16 ? `f32(x_smem[bi * 256u + (${e})])` : `x_smem[bi * 256u + (${e})]`);
  return {
    hoist: emitCachedLaneHoist(kind),
    // Same body emitted without hoisting: `hoist + bodies[0].body` must equal
    // this text, i.e. hoisting only moves declarations, never changes the math.
    inline: emitCachedBlock(kind, '', accs[0], xOf, { rowOff: rowOffs[0] }),
    bodies: accs.slice(0, n).map((acc, k) => ({
      acc,
      rowOff: rowOffs[k],
      body: emitCachedBlock(kind, sfxList[k], acc, xOf, {
        rowOff: rowOffs[k],
        hoisted: true,
        scalarAcc,
      }),
    })),
  };
}

// ---- 4-row shared-activation tile (16 rows/WG prefill MatMul) --------------
//
// The four output rows one lane owns in the 16-rows/WG MatMul and packed MatMul
// kernels, in emission order: per-row local-name suffix, accumulator array,
// `row` variable and the lane offset inside the 128-lane workgroup.
const MATMUL4_ROWS = [
  { sfx: '', acc: 'acc', row: 'row0', off: 0, rowOff: 'row_off' },
  { sfx: '2', acc: 'acc2', row: 'row1', off: 4, rowOff: 'row_off2' },
  { sfx: '3', acc: 'acc3', row: 'row2', off: 8, rowOff: 'row_off3' },
  { sfx: '4', acc: 'acc4', row: 'row3', off: 12, rowOff: 'row_off4' },
];

// Activation offsets of one cached 256-column super-block, exactly as the
// hoisted lane constants (`emitCachedLaneHoist`) name them. One vec4 pair is
// loaded from `xs_tile` per token and reused by all four output rows.
function cachedXOffsets(kind) {
  if (kind === 'q4k' || kind === 'q5k') return { a: 'xo', b: 'xo + 32u' };
  if (kind === 'q8_0') return { a: 'q8x', b: 'q8x + 4u' };
  if (kind === 'q6k') return { a: 'offA', b: 'offB' };
  if (kind === 'f32') return { a: 'f32x', b: 'f32x + 4u' };
  return null;
}

// Emit the four per-row weight dequantisations followed by ONE token loop that
// loads the staged activation vec4 pair once per token and dots it against all
// four rows. This is the prefill bandwidth win: the old 2-row path ran the token
// loop twice (once per row), reading `xs_tile` twice per block; the 4-row path
// reads it once for four rows. Row1..3 accumulate only when their row index is
// in range, and the dequant reads are clamped to a live row (`row_offK` is
// min(rowK, rows-1) * stride) so a partial tail workgroup never reads past the
// weight buffer while still keeping every `let` in one lexical scope.
function emitCachedTile4(kind, xStage, tileM, biVar = 'bi') {
  return emitCachedTileRows(kind, xStage, tileM, MATMUL4_ROWS, biVar);
}

// Eight weight streams of the four-row fused SwiGLU: gate and up for row0..row3.
// The gate rows reuse the MatMul row suffixes ('' / '2' / '3' / '4'); the up
// rows use 'U' / 'U2' / 'U3' / 'U4' so every per-row local stays distinct while
// the loader suffix (`sfx.replace(/\d+$/,'')`) still resolves to the shared
// `G` / `U` weight-buffer loaders.
const FUSED_ROWS = [
  { sfx: '', acc: 'accG', row: 'row0', rowOff: 'row_off', loader: 'G' },
  { sfx: '2', acc: 'accG2', row: 'row1', rowOff: 'row_off2', loader: 'G' },
  { sfx: '3', acc: 'accG3', row: 'row2', rowOff: 'row_off3', loader: 'G' },
  { sfx: '4', acc: 'accG4', row: 'row3', rowOff: 'row_off4', loader: 'G' },
  { sfx: 'U', acc: 'accU', row: 'row0', rowOff: 'row_off', loader: 'U' },
  { sfx: 'U2', acc: 'accU2', row: 'row1', rowOff: 'row_off2', loader: 'U' },
  { sfx: 'U3', acc: 'accU3', row: 'row2', rowOff: 'row_off3', loader: 'U' },
  { sfx: 'U4', acc: 'accU4', row: 'row3', rowOff: 'row_off4', loader: 'U' },
];

// Shared dequant + single token loop for `rows` weight streams (four for the
// MatMul, eight for the fused SwiGLU). One activation vec4 pair is staged per
// token and dotted against every row's dequantised weights.
//
// Task 6315: the weight dequantisation (including the block scale `ds` and min
// `dm` fold) is emitted ONCE per block, strictly before the token loop, so each
// token slot costs exactly `dot(w4a, x4a) + dot(w4b, x4b)` -- no per-token
// scale multiply, no per-token min subtract. `cachedTilePieces` returns the
// pieces separately so the CPU tests can evaluate the emitted text row by row.
function cachedTilePieces(kind, xStage, tileM, rows, biVar = 'bi') {
  const xp = cachedXOffsets(kind);
  // Task 6475: hoist the per-block weight byte base out of the eight (fused) /
  // four (MatMul) row bodies. `boff = bi * <stride>u` is emitted ONCE per block
  // and every stream becomes `row_offK + boff`; the bank-1 pair step and the
  // odd tail bind their own `boff1 = bi1 * ...` / `bofft = bt * ...` because
  // each sits in its own lexical scope. Name is unique per block binding so a
  // future same-scope emission can never collide.
  const boff = `boff${{ bi: '', bi1: '1', bt: 't' }[biVar] ?? biVar}`;
  const blockPrelude = `  let ${boff} = ${biVar} * ${cachedBlockStride(kind)}u;`;
  const dequant = rows.map((r) =>
    emitCachedBlock(kind, r.sfx, r.acc, xStage, {
      rowOff: r.rowOff,
      hoisted: true,
      loaderSfx: r.loader,
      tile: { tokens: tileM, mbVar: 'mb' },
      tileBody: true,
      blockBase: boff,
      // Task 6415: the 2-block unrolled constant-bank prefill loop binds the
      // odd (bank 1) block body to a local `bi1 = bi + 1u` / the odd tail to
      // `bt`, so the weight byte base follows the block while the activation
      // read stays on the compile-time constant bank offset.
      biVar,
    }),
  );
  const accum = rows.map(
    (r) => `${r.acc}[mb + t] = ${r.acc}[mb + t] + dot(w4a${r.sfx}, x4a) + dot(w4b${r.sfx}, x4b);`,
  );
  const x4 = (expr) =>
    `vec4<f32>(${xStage(expr, 'toff')}, ${xStage(`${expr} + 1u`, 'toff')}, ${xStage(`${expr} + 2u`, 'toff')}, ${xStage(`${expr} + 3u`, 'toff')})`;
  const guarded = rows
    .map((r, k) => `    if (${r.row} < rows) {\n      ${accum[k]}\n    }`)
    .join('\n');
  // Task 6545: `toff = t * 256u` is hoisted once per token, so the eight
  // activation reads of the four (MatMul) / eight (fused) weight streams share
  // ONE token-index multiply instead of re-deriving it per element.
  // Task 6625: partial-chunk tail efficiency. `mrem = min(tileM, batch.m - mb)`
  // is hoisted once per tile (uniform across the workgroup) so the last tile of
  // a chunk shorter than TILE_M (m = 1/2/3/7/9/...) runs exactly the live token
  // slots instead of spinning the full TILE_M iterations and masking each one
  // with a per-token `mb + t < batch.m` branch. The loop header stays the
  // constant `${tileM}u` bound (so the token loop shape is unchanged) and the
  // uniform `break` exits before the dead slots; no barrier sits inside the
  // loop, so the early exit is barrier-safe.
  const loop = `
${blockPrelude}
${dequant.join('\n')}
  for (var t: u32 = 0u; t < ${tileM}u; t = t + 1u) {
    if (t >= mrem) { break; }
    let toff = t * 256u;
    let x4a = ${x4(xp.a)};
    let x4b = ${x4(xp.b)};
${guarded}
  }`;
  return {
    blockPrelude,
    dequant,
    accum,
    tokenPrelude: 'let toff = t * 256u;',
    x4aExpr: x4(xp.a),
    x4bExpr: x4(xp.b),
    loop,
  };
}

function emitCachedTileRows(kind, xStage, tileM, rows, biVar = 'bi') {
  return cachedTilePieces(kind, xStage, tileM, rows, biVar).loop;
}

// Test/probe surface for the prefill weight-reuse tile (task 6315): the hoisted
// lane prelude, the per-row per-block dequant bodies (unguarded, so they can be
// evaluated independently), the per-row per-token accumulation statements and
// the exact staged-activation expressions, all as emitted into the real shader.
export function buildCachedTileProbe(kind, opts = {}) {
  const tileM = opts.tileM || 4;
  const f16 = !!opts.f16;
  const rows = opts.rows === 'fused' ? FUSED_ROWS : MATMUL4_ROWS;
  const xStage = (e, t) =>
    f16 ? `f32(xs_tile[${t} + (${e})])` : `xs_tile[${t} + (${e})]`;
  const pieces = cachedTilePieces(kind, xStage, tileM, rows);
  return { hoist: emitCachedLaneHoist(kind), tileM, rows, ...pieces };
}

// Shared cached prefill tile loop for buildMatmulWgsl, buildPackedMatmulWgsl and
// buildFusedSwiGLUWgsl (task 6295, unrolled by 2 in task 6415).
//
// The token tile (`tileM` rows of one 256-column block) is staged into one of
// two `tileM*256` workgroup banks so the next tile step writes the OTHER bank
// and only ONE workgroupBarrier() is needed per step (a full workgroup barrier,
// so all lanes have finished reading the previous tile's bank before it is
// overwritten two steps later).
//
// Task 6415: when `pingPong` is enabled the loop is loop-interchanged
// (`mb` outer, `bi` inner) and the `bi` block loop is unrolled by 2 so even
// blocks stage/read the compile-time constant bank 0 (`xs_tile[lt]`) and odd
// blocks the constant bank 1 (`xs_tile[<tileM*256>u + lt]`). The dynamic
// `bank = (step & 1u) * (tileM*256)` base and its per-weight index add are gone:
// each activation read is a constant offset the compiler folds. Still exactly
// ONE workgroupBarrier() per block. An odd `n_blocks` (e.g. FF=8960 -> 35) takes
// a clean `if ((n_blocks & 1u) != 0u)` 1-block tail that reuses bank 0 (safe:
// the preceding pair step read bank 1); because that tail leaves bank 0 hot, a
// single uniform barrier at the tile boundary (only when `n_blocks` is odd)
// protects the next tile's bank-0 stage -- that is one barrier per tile, not per
// block. Every bank-0 / bank-1 / tail body sits in its own `{ ... }` scope
// (`bi1`, `bt`) so no same-block identifier shadowing occurs.
//
// `buildBody(bankPrefix, biVar)` returns the four-row dequant + token loop
// reading through `bankPrefix` (`''` for bank 0, `<tileM*256>u + ` for bank 1)
// and the weight byte base `biVar`; `stageExpr(biVar)` stages one f32 activation
// (already f16-clamped when needed) for block `biVar`.
function emitPrefillCachedLoop({ quantKind, layout, tileM, buildBody, pingPong, stageExpr }) {
  const bytes = cachedBlockBytes(quantKind, layout);
  const bankBytes = `${tileM * 256}u`;
  const prelude = /* wgsl */ `  let n_blocks = cols >> 8u;
${emitCachedLaneHoist(quantKind)}
  // Clamp the tail rows' weight offsets to the last live row: the dequant for
  // row1..3 then always reads a valid block (the accumulate is still guarded),
  // which keeps every per-row local in ONE lexical scope so the shared token
  // loop can reference all four dequantised weight pairs.
  let rlast = max(rows, 1u) - 1u;
  let row_off = row0 * n_blocks * ${bytes}u;
  let row_off2 = min(row1, rlast) * n_blocks * ${bytes}u;
  let row_off3 = min(row2, rlast) * n_blocks * ${bytes}u;
  let row_off4 = min(row3, rlast) * n_blocks * ${bytes}u;
  let lin = ry * 32u + tid;
`;
  // Task 6625: clamp the staging loop to the live token slots of this tile.
  // `mrem` is declared once per tile in the enclosing mb loop (uniform across
  // the workgroup), so a partial tail stages only `mrem * 256` activations
  // instead of the full `tileM * 256` and the per-element `tok < batch.m`
  // guard is no longer needed: `lt < mrem * 256` implies `mb + (lt>>8) < m`.
  const stageInto = (bankPrefix, biVar, indent = '      ') => /* wgsl */ `${indent}for (var lt: u32 = lin; lt < mrem * 256u; lt = lt + 128u) {
${indent}  let tok = mb + (lt >> 8u);
${indent}  xs_tile[${bankPrefix}lt] = ${stageExpr(biVar)};
${indent}}`;
  if (!pingPong) {
    // Single-bank path: `bi` outer, `mb` inner, the exact two-barrier sequence.
    return `${prelude}  for (var bi: u32 = 0u; bi < n_blocks; bi = bi + 1u) {
    for (var mb: u32 = 0u; mb < batch.m; mb = mb + ${tileM}u) {
      let mrem = min(${tileM}u, batch.m - mb);
${stageInto('', 'bi')}
      workgroupBarrier();
      if (row0 < rows) {
${buildBody('', 'bi')}
      }
      workgroupBarrier();
    }
  }`;
  }
  return `${prelude}  // Task 6415: mb outer / bi inner so the 2-block unroll below gives every
  // block a compile-time constant LDS bank base.
  for (var mb: u32 = 0u; mb < batch.m; mb = mb + ${tileM}u) {
    let mrem = min(${tileM}u, batch.m - mb);
    for (var bi: u32 = 0u; bi + 1u < n_blocks; bi = bi + 2u) {
      {
        // Bank 0 (constant LDS base 0u): block bi.
${stageInto('', 'bi', '        ')}
        workgroupBarrier();
        if (row0 < rows) {
${buildBody('', 'bi')}
        }
      }
      {
        // Bank 1 (constant LDS base ${tileM * 256}u): block bi + 1u.
        let bi1 = bi + 1u;
${stageInto(`${bankBytes} + `, 'bi1', '        ')}
        workgroupBarrier();
        if (row0 < rows) {
${buildBody(`${bankBytes} + `, 'bi1')}
        }
      }
    }
    if ((n_blocks & 1u) != 0u) {
      {
        // Odd tail: the final block reuses bank 0 (the preceding pair step read
        // bank 1, so overwriting bank 0 here is safe).
        let bt = n_blocks - 1u;
${stageInto('', 'bt', '        ')}
        workgroupBarrier();
        if (row0 < rows) {
${buildBody('', 'bt')}
        }
      }
      // The odd tail left bank 0 hot; cross one uniform barrier before the next
      // tile stages bank 0 again. n_blocks is workgroup-uniform, so this is in
      // uniform control flow and costs one barrier per tile, not per block.
      workgroupBarrier();
    }
  }`;
}

function emitFusedTile8(kind, xStage, tileM, biVar = 'bi') {
  return emitCachedTileRows(kind, xStage, tileM, FUSED_ROWS, biVar);
}

// Full body (own block/token loops) for Q8_0 (32-wide blocks, no x staging) and
// the F32 fallback. Assumes `tid`, `row`, `rows`, `cols`, `batch` in scope.
// Both dequantise four consecutive weights into a vec4<f32> and reduce with a
// single dot() against the four matching activation columns.
function emitUncachedBody(kind, sfx, acc, xOf, wName, opts = {}) {
  const rowVar = opts.rowVar || 'row';
  // Single-token decode (M == 1): `acc` is a scalar `var accN: f32`, so the
  // per-token accumulator index is dropped (the token loop then collapses to the
  // single decode row).
  const scalarAcc = !!opts.scalarAcc;
  const accAt = (i) => (scalarAcc ? acc : `${acc}[${i}]`);
  // See emitCachedBlock: helper calls must use the weight-buffer loader suffix,
  // not the per-row variable suffix ('2' -> '', 'G2' -> 'G', ...).
  const ls = opts.loaderSfx !== undefined ? opts.loaderSfx : sfx.replace(/\d+$/, '');
  if (kind === 'q8_0') {
    const s8 = (t) =>
      `f32(select(i32((qw${sfx} >> ${t * 8}u) & 0xffu), i32((qw${sfx} >> ${t * 8}u) & 0xffu) - 256, ((qw${sfx} >> ${t * 8}u) & 0xffu) >= 128u))`;
    return /* wgsl */ `
  let nb${sfx} = cols >> 5u;
  let roff${sfx} = ${rowVar} * nb${sfx} * 34u;
  let subq${sfx} = tid >> 3u;
  let ioq${sfx} = (tid & 7u) * 4u;
  for (var b0${sfx}: u32 = 0u; b0${sfx} < nb${sfx}; b0${sfx} = b0${sfx} + 4u) {
    let bi${sfx} = b0${sfx} + subq${sfx};
    if (bi${sfx} < nb${sfx}) {
      let base${sfx} = roff${sfx} + bi${sfx} * 34u;
      let dq${sfx} = rd_f16${ls}(base${sfx});
      let qw${sfx} = rd_u32${ls}(base${sfx} + 2u + ioq${sfx});
      let xo${sfx} = bi${sfx} * 32u + ioq${sfx};
      let w4${sfx} = vec4<f32>(
        ${s8(0)},
        ${s8(1)},
        ${s8(2)},
        ${s8(3)}) * dq${sfx};
      for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
        let x4${sfx} = vec4<f32>(${xOf(`xo${sfx}`, 'mi')}, ${xOf(`xo${sfx} + 1u`, 'mi')}, ${xOf(`xo${sfx} + 2u`, 'mi')}, ${xOf(`xo${sfx} + 3u`, 'mi')});
        ${accAt('mi')} = ${accAt('mi')} + dot(w4${sfx}, x4${sfx});
      }
    }
  }
`;
  }
  return /* wgsl */ `
  let rowb${sfx} = ${rowVar} * cols;
  let nvec${sfx} = cols >> 2u;
  for (var vv${sfx}: u32 = tid; vv${sfx} < nvec${sfx}; vv${sfx} = vv${sfx} + 32u) {
    let k${sfx} = vv${sfx} * 4u;
    let w4${sfx} = vec4<f32>(
      bitcast<f32>(${wName}[rowb${sfx} + k${sfx}]),
      bitcast<f32>(${wName}[rowb${sfx} + k${sfx} + 1u]),
      bitcast<f32>(${wName}[rowb${sfx} + k${sfx} + 2u]),
      bitcast<f32>(${wName}[rowb${sfx} + k${sfx} + 3u]));
    for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
      let x4${sfx} = vec4<f32>(${xOf(`k${sfx}`, 'mi')}, ${xOf(`k${sfx} + 1u`, 'mi')}, ${xOf(`k${sfx} + 2u`, 'mi')}, ${xOf(`k${sfx} + 3u`, 'mi')});
      ${accAt('mi')} = ${accAt('mi')} + dot(w4${sfx}, x4${sfx});
    }
  }
  // Scalar tail for column counts not divisible by 4 (real models are always
  // multiples of 4, but this keeps arbitrary widths exact).
  for (var kt${sfx}: u32 = (nvec${sfx} << 2u) + tid; kt${sfx} < cols; kt${sfx} = kt${sfx} + 32u) {
    let wv${sfx} = bitcast<f32>(${wName}[rowb${sfx} + kt${sfx}]);
    for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
      ${accAt('mi')} = ${accAt('mi')} + wv${sfx} * ${xOf(`kt${sfx}`, 'mi')};
    }
  }
`;
}

// Shared-memory tree reduction of one or two per-token accumulators.
function emitBarrierReduce(acc, acc2) {
  const two = !!acc2;
  const add = (name) =>
    `if (tid < 16u) { ${name}[idx] = ${name}[idx] + ${name}[idx + 16u]; }`;
  let out = `
  let idx = ry * 32u + tid;
  for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
    smem[idx] = ${acc}[mi];
`;
  if (two) out += `    smem2[idx] = ${acc2}[mi];\n`;
  out += '    workgroupBarrier();\n';
  for (const off of [16, 8, 4, 2]) {
    out += `    if (tid < ${off}u) { smem[idx] = smem[idx] + smem[idx + ${off}u];`;
    if (two) out += ` smem2[idx] = smem2[idx] + smem2[idx + ${off}u];`;
    out += ' }\n    workgroupBarrier();\n';
  }
  if (two) {
    out += `    if (tid == 0u && row < rows) {
      y_buf[params.out_offset + mi * rows + row] =
        silu(smem[idx] + smem[idx + 1u]) * (smem2[idx] + smem2[idx + 1u]);
    }
`;
  } else {
    out += `    if (tid == 0u && row < rows) {
      y_buf[params.out_offset + mi * rows + row] = smem[idx] + smem[idx + 1u];
    }
`;
  }
  out += '    workgroupBarrier();\n  }';
  return out;
}

// subgroupAdd fast path: one partial per subgroup is written to shared memory and
// the subgroup leaders' partials are summed. Works for a 16- or 32-lane subgroup
// (32/sg_size partials per output row) via the runtime subgroup_size builtin.
function emitSubgroupReduce(acc) {
  return /* wgsl */ `
  let idx = ry * 32u + tid;
  let nsub = 32u / sg_size;
  for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
    let part = subgroupAdd(${acc}[mi]);
    if (sg_id == 0u) {
      smem[ry * nsub + (tid / sg_size)] = part;
    }
    workgroupBarrier();
    if (tid == 0u && row < rows) {
      var s: f32 = 0.0;
      for (var q: u32 = 0u; q < nsub; q = q + 1u) {
        s = s + smem[ry * nsub + q];
      }
      y_buf[params.out_offset + mi * rows + row] = s;
    }
    workgroupBarrier();
  }`;
}

// Four-row reduction for the 16-rows/WG MatMul (buildMatmulWgsl) and packed
// MatMul (buildPackedMatmulWgsl). The 128-lane 1D workgroup is four contiguous
// 32-lane row segments and each lane holds FOUR accumulators for rows
// ry + 0/4/8/12, so a 16- or 32-lane subgroup never spans two output rows.
// `write(rowEntry, sumExpr, k)` emits the final store (the packed kernel routes
// each row through its own region table there).
//   sg_size 32 -> leader (sg_id 0) writes slot +0, combine reads 1 slot;
//   sg_size 16 -> two leaders write slots +0/+1, combine adds both;
//   else       -> the barrier tree below is authoritative.
// The tree and its barriers always run in uniform control flow, so a dynamic
// sg_size can never mix two rows in one subgroupAdd.
function emitReduce4(useSg, write) {
  const R = MATMUL4_ROWS;
  const idx = (r) => `idx${r.off}`;
  const decl = R.map((r) => `  let ${idx(r)} = (ry + ${r.off}u) * 32u + tid;`).join('\n');
  const store = R.map((r) => `    smem[${idx(r)}] = ${r.acc}[mi];`).join('\n');
  const tree = (cond) =>
    `    for (var st: u32 = 16u; st ${cond}; st = st >> 1u) {\n      if (tid < st) {\n` +
    R.map((r) => `        smem[${idx(r)}] = smem[${idx(r)}] + smem[${idx(r)} + st];`).join('\n') +
    `\n      }\n      workgroupBarrier();\n    }\n`;
  if (!useSg) {
    return `
${decl}
  for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
${store}
    workgroupBarrier();
${tree('> 1u')}    if (tid == 0u) {
${R.map((r) => write(r, `smem[${idx(r)}] + smem[${idx(r)} + 1u]`, r.off / 4)).join('\n')}
    }
    workgroupBarrier();
  }`;
  }
  const pbase = (r) => `pbase${r.off / 4}`;
  return `
${decl}
  ${R.map((r) => `let ${pbase(r)} = ry * 4u + ${r.off / 4}u;`).join('\n  ')}
  for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
${R.map((r) => `    let p${r.off} = subgroupAdd(${r.acc}[mi]);`).join('\n')}
    if (sg_id == 0u) {
${R.map((r) => `      part[${pbase(r)} * 2u + (tid >> 4u)] = p${r.off};`).join('\n')}
    }
${store}
    workgroupBarrier();
${tree('> 0u')}    if (tid == 0u) {
${R.map((r) => `      var s${r.off}: f32;`).join('\n')}
      if (sg_size == 32u) {
${R.map((r) => `        s${r.off} = part[${pbase(r)} * 2u];`).join('\n')}
      } else if (sg_size == 16u) {
${R.map((r) => `        s${r.off} = part[${pbase(r)} * 2u] + part[${pbase(r)} * 2u + 1u];`).join('\n')}
      } else {
${R.map((r) => `        s${r.off} = smem[${idx(r)}];`).join('\n')}
      }
${R.map((r) => write(r, `s${r.off}`, r.off / 4)).join('\n')}
    }
    workgroupBarrier();
  }`;
}

// Two-row reduction pass for the four-row fused SwiGLU (task 6265): one lane
// holds eight accumulators (gate/up x rowA..rowB). The 128-lane 1D workgroup
// covers 16 output rows; this helper reduces ONE row pair at a time using the
// shared `smem`/`smem2` (256 f32 each): rows ry (`idx`) and ry+4 (`idx2`) reduce
// together, then the leaders write silu(gate)*up. The kernel calls it twice
// (row0/row1 then row2/row3) so workgroup memory stays at 2 x 256 f32 instead of
// four buffers. `sfx` keeps the function-scope locals distinct between passes.
function emitFusedBarrierReducePair(accG, accU, accG2, accU2, rowA, rowB, sfx) {
  const idx = `idx${sfx}`;
  const idx2 = `idx2${sfx}`;
  let out = `
  let ${idx} = ry * 32u + tid;
  let ${idx2} = (ry + 4u) * 32u + tid;
  for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
    smem[${idx}] = ${accG}[mi];
    smem2[${idx}] = ${accU}[mi];
    smem[${idx2}] = ${accG2}[mi];
    smem2[${idx2}] = ${accU2}[mi];
    workgroupBarrier();
`;
  for (const off of [16, 8, 4, 2]) {
    out += `    if (tid < ${off}u) {
      smem[${idx}] = smem[${idx}] + smem[${idx} + ${off}u];
      smem2[${idx}] = smem2[${idx}] + smem2[${idx} + ${off}u];
      smem[${idx2}] = smem[${idx2}] + smem[${idx2} + ${off}u];
      smem2[${idx2}] = smem2[${idx2}] + smem2[${idx2} + ${off}u];
    }
    workgroupBarrier();
`;
  }
  out += `    if (tid == 0u) {
      if (${rowA} < rows) { y_buf[params.out_offset + mi * rows + ${rowA}] = silu(smem[${idx}] + smem[${idx} + 1u]) * (smem2[${idx}] + smem2[${idx} + 1u]); }
      if (${rowB} < rows) { y_buf[params.out_offset + mi * rows + ${rowB}] = silu(smem[${idx2}] + smem[${idx2} + 1u]) * (smem2[${idx2}] + smem2[${idx2} + 1u]); }
    }
    workgroupBarrier();
  }`;
  return out;
}

// Runtime-guarded subgroup reduction for one row pair of the four-row fused
// SwiGLU. Rows ry (rowA) and ry+4 (rowB) each own a contiguous 32-lane segment,
// so a subgroup never straddles two rows. Gate partials land in `part[0..15]`,
// up partials in `part[16..31]`, each at `row*2 + (tid>>4)`:
//   sg_size 32 -> leader writes slot +0, combine reads 1 slot;
//   sg_size 16 -> two leaders write slots +0/+1, combine adds both;
//   else       -> the barrier tree is authoritative.
// The barrier tree and its barriers always run (uniform control flow) so a
// dynamic sg_size can never mix two rows in one subgroupAdd. Only the leader
// reads `part`; the tree result is ignored on the 32/16 paths. The kernel calls
// this twice (row0/row1 then row2/row3), reusing `part`/`smem`/`smem2`; `sfx`
// keeps the function-scope locals distinct between passes.
function emitFusedSubgroupReducePair(accG, accU, accG2, accU2, rowA, rowB, sfx) {
  const idx = `idx${sfx}`;
  const idx2 = `idx2${sfx}`;
  const gb0 = `gb0${sfx}`;
  const gb1 = `gb1${sfx}`;
  return /* wgsl */ `
  let ${idx} = ry * 32u + tid;
  let ${idx2} = (ry + 4u) * 32u + tid;
  let ${gb0} = ry * 2u;
  let ${gb1} = (ry + 4u) * 2u;
  for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
    let g0 = subgroupAdd(${accG}[mi]);
    let u0 = subgroupAdd(${accU}[mi]);
    let g1 = subgroupAdd(${accG2}[mi]);
    let u1 = subgroupAdd(${accU2}[mi]);
    if (sg_id == 0u) {
      part[${gb0} + (tid >> 4u)] = g0;
      part[${gb1} + (tid >> 4u)] = g1;
      part[16u + ${gb0} + (tid >> 4u)] = u0;
      part[16u + ${gb1} + (tid >> 4u)] = u1;
    }
    smem[${idx}] = ${accG}[mi];
    smem2[${idx}] = ${accU}[mi];
    smem[${idx2}] = ${accG2}[mi];
    smem2[${idx2}] = ${accU2}[mi];
    workgroupBarrier();
    for (var st: u32 = 16u; st > 0u; st = st >> 1u) {
      if (tid < st) {
        smem[${idx}] = smem[${idx}] + smem[${idx} + st];
        smem2[${idx}] = smem2[${idx}] + smem2[${idx} + st];
        smem[${idx2}] = smem[${idx2}] + smem[${idx2} + st];
        smem2[${idx2}] = smem2[${idx2}] + smem2[${idx2} + st];
      }
      workgroupBarrier();
    }
    if (tid == 0u) {
      var gs0: f32;
      var us0: f32;
      var gs1: f32;
      var us1: f32;
      if (sg_size == 32u) {
        gs0 = part[${gb0}]; us0 = part[16u + ${gb0}];
        gs1 = part[${gb1}]; us1 = part[16u + ${gb1}];
      } else if (sg_size == 16u) {
        gs0 = part[${gb0}] + part[${gb0} + 1u]; us0 = part[16u + ${gb0}] + part[16u + ${gb0} + 1u];
        gs1 = part[${gb1}] + part[${gb1} + 1u]; us1 = part[16u + ${gb1}] + part[16u + ${gb1} + 1u];
      } else {
        gs0 = smem[${idx}]; us0 = smem2[${idx}];
        gs1 = smem[${idx2}]; us1 = smem2[${idx2}];
      }
      if (${rowA} < rows) { y_buf[params.out_offset + mi * rows + ${rowA}] = silu(gs0) * us0; }
      if (${rowB} < rows) { y_buf[params.out_offset + mi * rows + ${rowB}] = silu(gs1) * us1; }
    }
    workgroupBarrier();
  }`;
}

function matmulStructs() {
  return /* wgsl */ `
struct MatmulParams {
  rows: u32,
  cols: u32,
  out_offset: u32,
  _pad: u32,
}
struct BatchParams {
  m: u32,
  _a: u32,
  _b: u32,
  _c: u32,
}
`;
}

export function buildMatmulWgsl(quantKind, opts = {}) {
  const layout = QUANT_LAYOUT[quantKind] || QUANT_LAYOUT.f32;
  const sgMode = opts.subgroups
    ? chooseSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode === 'subgroup16' || sgMode === 'subgroup32';
  const cached = !!layout.cachedX;
  const f16 = !!opts.shaderF16;
  // Prefill weight-reuse tile: TILE_M tokens staged together in workgroup
  // memory so each lane dequantises its 8 weights once per block and reuses
  // them across all TILE_M tokens. Kept in sync with `capabilities.prefillWeightReuse`.
  // When shader-f16 is active the cached activation tile `xs_tile` is declared
  // as `array<f16, tileM*256>` (2 KiB instead of 4 KiB at tileM = 8) and reads
  // are widened back to f32 before the dot product so accumulation stays exact.
  // Ping-pong double-buffered prefill staging (task 6295, constant-bank unroll
  // in task 6415): resolved once `tileM` is known. `xStageFor(prefix)` reads the
  // staged tile through a compile-time constant LDS base (`''` = bank 0,
  // `<tileM*256>u + ` = bank 1) so the 2-block unrolled loop folds every
  // activation index; there is no runtime `bank` offset any more.
  let pingPong = false;
  const xStageFor = (prefix) => (e, t) => {
    // Task 6545: `t` is the hoisted per-token tile byte offset (`toff`), not a
    // raw token index, so the 8 activation reads of a block share ONE `t * 256u`
    // multiply instead of recomputing it per element.
    const idx = t === undefined ? e : `${t} + (${e})`;
    const ref = prefix ? `${prefix}${idx}` : idx;
    return f16 ? `f32(xs_tile[${ref}])` : `xs_tile[${ref}]`;
  };

  // FOUR rows per lane (task 6250): the 128-lane 1D workgroup covers 16 output
  // rows (row0..row3 at ry + 0/4/8/12), so wgX = ceil(rows/16) -- half the
  // launches of the old 2-row/8-row-WG layout -- and one `xs_tile` vec4 pair per
  // token is reused by all four rows (see emitCachedTile4). Register pressure is
  // dominated by the four `acc[16]` accumulator arrays (64 f32/thread), which is
  // independent of `tileM`; `tileM` only scales the staged tile. The 16-row
  // layout keeps workgroup memory at 512*4 (smem) + 32*4 (part) + tileM*256*4 =
  // 10368 B for f32 tileM=8 (6272 B for f16) -- inside the 16 KiB budget.
  const tileM = resolvePrefillTileM(opts);
  pingPong = cached && prefillXsPingPongFits({ tileM, f16, useSg });
  const stageExpr = (biVar) => f16
    ? emitF16Stage(`x_buf[tok * cols + ${biVar} * 256u + (lt & 255u)]`)
    : `x_buf[tok * cols + ${biVar} * 256u + (lt & 255u)]`;
  // Task 6415: the cached tile body is built per bank prefix so the activation
  // read folds to a compile-time constant LDS base inside the unrolled loop.
  const buildBody = cached
    ? (prefix, biVar) => emitCachedTile4(quantKind, xStageFor(prefix), tileM, biVar)
    : () => '';
  // q8_0 keeps a live uncached fallback for hidden sizes that are not a
  // multiple of the 256-column super-block (small test shapes, unusual dims).
  // Task 6390: f32 (like q8_0) keeps a live uncached fallback for hidden sizes
  // that are not a multiple of the 256-column super-block.
  const needsFallback = quantKind === 'q8_0' || quantKind === 'f32';
  const uncachedBodies = !cached || needsFallback
    ? MATMUL4_ROWS.map((r) =>
        emitUncachedBody(quantKind, r.sfx, r.acc, (e, mi) => `x_buf[${mi} * cols + ${e}]`, 'w_buf', {
          rowVar: r.row,
        }),
      )
    : [];

  const cachedLoop = emitPrefillCachedLoop({
    quantKind,
    layout,
    tileM,
    buildBody,
    pingPong,
    stageExpr,
  });
  const uncachedLoop = MATMUL4_ROWS.map(
    (r, k) => /* wgsl */ `  if (${r.row} < rows) {
${uncachedBodies[k]}
  }`,
  ).join('\n');
  const loop = !cached
    ? uncachedLoop
    : needsFallback
      ? /* wgsl */ `  if ((cols & 255u) == 0u) {
${cachedLoop}
  } else {
${uncachedLoop}
  }`
      : cachedLoop;

  const reduce = emitReduce4(
    useSg,
    (r, sumExpr) =>
      `      if (${r.row} < rows) { y_buf[params.out_offset + mi * rows + ${r.row}] = ${sumExpr}; }`,
  );
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, f16);

  return /* wgsl */ `${enable}${matmulStructs()}
@group(0) @binding(0) var<storage, read> w_buf: array<u32>;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(3) var<uniform> params: MatmulParams;
@group(0) @binding(4) var<uniform> batch: BatchParams;
${emitLoaders('', 'w_buf')}${emitLoaders('2', 'w_buf')}
var<workgroup> smem: array<f32, 512>;${useSg ? `\nvar<workgroup> part: array<f32, 32>;` : ''}${cached ? `\nvar<workgroup> xs_tile: array<${f16 ? 'f16' : 'f32'}, ${tileM * 256 * (pingPong ? 2 : 1)}>;` : ''}

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  // 1D workgroup: 4 contiguous 32-lane row segments; four rows per lane span
  // ry + 0/4/8/12, so a subgroup never straddles two output rows (see
  // emitReduce4 / selectSubgroupCombineMode).
  let tid = lid.x & 31u;
  let ry = lid.x >> 5u;
  let row0 = wid.x * 16u + ry;
  let row1 = row0 + 4u;
  let row2 = row0 + 8u;
  let row3 = row0 + 12u;
  let rows = params.rows;
  let cols = params.cols;
  var acc: array<f32, 16>;
  var acc2: array<f32, 16>;
  var acc3: array<f32, 16>;
  var acc4: array<f32, 16>;
  for (var zi: u32 = 0u; zi < 16u; zi = zi + 1u) {
    acc[zi] = 0.0;
    acc2[zi] = 0.0;
    acc3[zi] = 0.0;
    acc4[zi] = 0.0;
  }
${loop}
${reduce}
}
`;
}

// ---- 1a. Single-token decode MatVec: 4 rows per lane (16 rows/WG) ----------
//
// Task 6400: 2-block unrolled ping-pong decode staging with COMPILE-TIME
// CONSTANT LDS bank offsets. Tasks 6285 / 6295 cut the per-block
// workgroupBarrier() count in half by double-buffering the staged activation
// block into `xs[512]`, but did so with a *dynamic* base `bank = (bi & 1u) *
// 256u`. On RDNA / Metal / Adreno / Mali the compiler cannot fold a dynamic
// workgroup-memory base into a constant LDS offset, so every single weight
// element read paid an extra index ALU op (`bank + idx`).
//
// This helper unrolls the block loop by 2 so block `bi` always reads bank 0
// (`xs[idx]`, LDS offset 0u) and block `bi + 1u` always reads bank 1
// (`xs[256u + idx]`, LDS offset 256u). Every `xs[...]` read is now a
// compile-time constant bank offset while still using exactly ONE
// workgroupBarrier() per block. `n_blocks` is uniform across the whole
// workgroup, so both the `bi + 1u < n_blocks` loop bound and the
// `(n_blocks & 1u) != 0u` odd-tail guard are 100% uniform (barrier-safe).
// Odd block counts (e.g. FF = 8960 -> 35) take a clean 1-block tail that
// reuses bank 0. Every bank-0 / bank-1 / tail body is wrapped in its own
// `{ ... }` scope so the per-bank `bi1` / `bt` bindings never shadow each
// other (WGSL same-block redeclaration is illegal).
//
// `stage(biVar)` returns the RHS staged into `xs[<bank> + lt]` for block
// `biVar`; `compute(bankPrefix, biVar)` emits the guarded per-row weight body
// reading the same bank. Both receive the block-index expression so the weight
// byte base advances to the odd block on bank 1 / the last block on the tail.
function emitDecodeUnroll2Loop({ stage, compute }) {
  const stageBlock = (bankPrefix, biVar) => /* wgsl */ `      for (var lt: u32 = lin; lt < 256u; lt = lt + 128u) {
        xs[${bankPrefix}lt] = ${stage(biVar)};
      }`;
  // Task 6545: the per-block weight byte base `bi * <stride>u` is hoisted once
  // per bank body (never per row), so the decode inner K-block loop pays one
  // index multiply for the four (MatMul) / eight (fused SwiGLU) weight streams
  // instead of one per stream. `compute` receives the name of the hoisted
  // `let` it must declare at the top of its scope; the three names are unique
  // per bank binding so no same-block redeclaration is possible.
  return /* wgsl */ `  for (var bi: u32 = 0u; bi + 1u < n_blocks; bi = bi + 2u) {
    {
      // Bank 0 (constant LDS base 0u): block bi.
${stageBlock('', 'bi')}
      workgroupBarrier();
${compute('', 'bi', 'boff')}
    }
    {
      // Bank 1 (constant LDS base 256u): block bi + 1u.
      let bi1 = bi + 1u;
${stageBlock('256u + ', 'bi1')}
      workgroupBarrier();
${compute('256u + ', 'bi1', 'boff1')}
    }
  }
  if ((n_blocks & 1u) != 0u) {
    {
      // Odd tail: the final block reuses bank 0.
      let bt = n_blocks - 1u;
${stageBlock('', 'bt')}
      workgroupBarrier();
${compute('', 'bt', 'bofft')}
    }
  }`;
}

//
// The batched MatMul above now uses the same 4-row-per-lane / 16-rows-per-WG
// layout (task 6250), but it has to carry four `acc[16]` arrays for the M > 1
// tile. Single-token decode (M == 1) is different: there is exactly one
// activation row to amortise, so the weight stream dominates and a plain scalar
// accumulator per row is enough. This kernel therefore tiles four output rows
// per lane inside one 1D `@workgroup_size(128)` workgroup, covering 16 rows/WG:
//   row0 = wid.x * 16u + ry, row1 = row0 + 4u, row2 = row0 + 8u, row3 = row0 + 12u
// Each staged activation vec4 (`xs` for the cached K-quants, `x_buf` otherwise) is
// loaded ONCE into registers and reused across all four weight rows, so the
// activation traffic and the number of workgroups (ceil(rows/16)) both halve vs
// the 2-row path. The lane-invariant K-quant constants are hoisted once (task
// 6145) exactly like lm_head. It is only ever dispatched when `batch.m == 1`;
// the caller keeps the batched pipeline for M > 1.
//
// The shader reads `batch.m` to select the (only) activation row so the batch
// binding stays live (no unused bindings). For M == 1 this is row 0.
export const MATVEC_DEC_ROWS_PER_LANE = 4;
export const MATVEC_DEC_ROWS_PER_WG = 4 * MATVEC_DEC_ROWS_PER_LANE;
export function matvecDecWgCount(rows) {
  return Math.ceil(rows / MATVEC_DEC_ROWS_PER_WG);
}

// ---- Task 6555: small-N high-occupancy decode MatVec routing ----------------
//
// The 16-rows/WG decode kernel (4 rows per lane, task 6250) is bandwidth-optimal
// for wide projections because every lane reuses the staged activation across
// four weight rows. For a NARROW projection it starves the GPU instead: a
// 16-row ssm_beta / ssm_alpha launches ONE workgroup and a 256-row k/v launches
// 16, which leaves a 4-8 CU mobile GPU or a 30+ CU desktop GPU almost entirely
// idle (no work to hide the weight-stream latency behind). Below the
// `MATVEC_DEC_SMALL_N_MAX_WGS` workgroup floor the same kernel geometry is
// re-emitted with ONE row per lane (`buildMatvecDecodeSmallNWgsl`): a 128-lane
// workgroup then covers 4 rows, so wgX = ceil(rows/4) and the small projection
// fills 4x more workgroups. The activation staging (`xs[256]`), weight stream and
// 32-lane reduction tree are identical, so the result is bit-identical and the
// 5-binding bind group is reused unchanged -- zero extra buffers, zero extra
// dispatches. Wide-N layers (rows >= 512) keep the 16-rows/WG kernel.
export const MATVEC_DEC_SMALL_N_ROWS_PER_LANE = 1;
export const MATVEC_DEC_SMALL_N_ROWS_PER_WG = 4 * MATVEC_DEC_SMALL_N_ROWS_PER_LANE;
// Workgroup-count floor: a decode projection that would launch fewer than this
// many 16-row workgroups is routed to the 4-row small-N variant. 32 is below the
// per-token projection count of every wide layer (E = 1024/1536/2048 all map to
// 64-128 WGs) and above the 1-16 WGs a 16-256 row projection would launch.
export const MATVEC_DEC_SMALL_N_MAX_WGS = 32;

export function matvecDecSmallNWgCount(rows) {
  return Math.ceil(rows / MATVEC_DEC_SMALL_N_ROWS_PER_WG);
}

// Pure routing decision for one decode MatVec projection. Returns the variant,
// its geometry and BOTH workgroup counts so the dispatch-budget audit can show
// exactly how many workgroups the routing adds.
export function matvecDecodePlan(rows) {
  const r = Math.max(0, Math.floor(Number(rows) || 0));
  const wideWg = Math.ceil(r / MATVEC_DEC_ROWS_PER_WG);
  const smallNWg = Math.ceil(r / MATVEC_DEC_SMALL_N_ROWS_PER_WG);
  const smallN = r > 0 && wideWg < MATVEC_DEC_SMALL_N_MAX_WGS;
  return {
    rows: r,
    smallN,
    variant: smallN ? 'smallN' : 'wide',
    rowsPerLane: smallN ? MATVEC_DEC_SMALL_N_ROWS_PER_LANE : MATVEC_DEC_ROWS_PER_LANE,
    rowsPerWg: smallN ? MATVEC_DEC_SMALL_N_ROWS_PER_WG : MATVEC_DEC_ROWS_PER_WG,
    wgCount: smallN ? smallNWg : wideWg,
    wideWgCount: wideWg,
    smallNWgCount: smallNWg,
  };
}

// Every decode projection in a manifest that the small-N routing would move.
// Pure (no GPU objects) so the compile-time pipeline gating and the JS tests can
// use the same source of truth as the runtime dispatch.
export function manifestSmallNProjections(manifest) {
  const out = [];
  const layers = manifest && Array.isArray(manifest.layers) ? manifest.layers : [];
  for (const ml of layers) {
    if (!ml || typeof ml !== 'object') continue;
    for (const name of Object.keys(ml)) {
      const w = ml[name];
      if (!w || typeof w !== 'object' || w.ty == null) continue;
      const plan = matvecDecodePlan(w.rows);
      if (plan.smallN) out.push({ name, rows: plan.rows, ty: w.ty, wgCount: plan.wgCount, wideWgCount: plan.wideWgCount });
    }
  }
  return out;
}

// ---- Task 6555: lane-occupancy audit ----------------------------------------
// Workgroup counts a decode projection would launch at each candidate rows/WG
// geometry. 16 = the live 4-rows/lane kernel, 8 = the pre-6250 2-rows/lane
// layout, 4 = the small-N 1-row/lane kernel.
export const DECODE_OCCUPANCY_ROWS_PER_WG = Object.freeze([16, 8, 4]);

// Pure dispatch-grid audit over a list of `{ name, rows }` projections: the
// workgroup count under every rows/WG candidate, the routed variant and the
// aggregate workgroup totals before/after the small-N routing.
export function auditDecodeLaneOccupancy(projections, opts = {}) {
  const raw = opts && opts.thresholdWgs != null ? Math.floor(Number(opts.thresholdWgs)) : MATVEC_DEC_SMALL_N_MAX_WGS;
  const thresholdWgs = Number.isFinite(raw) && raw > 0 ? raw : MATVEC_DEC_SMALL_N_MAX_WGS;
  const list = Array.isArray(projections) ? projections : [];
  const perProjection = [];
  const totals = { projections: 0, rowsTotal: 0, wideWgs: 0, routedWgs: 0, smallNRouted: 0, wideN: 0 };
  for (const p of list) {
    if (!p) continue;
    const rows = Math.max(0, Math.floor(Number(p.rows) || 0));
    const wg = {};
    for (const rpw of DECODE_OCCUPANCY_ROWS_PER_WG) wg[rpw] = rows > 0 ? Math.ceil(rows / rpw) : 0;
    const smallN = rows > 0 && wg[16] < thresholdWgs;
    const entry = {
      name: p.name != null ? String(p.name) : 'proj',
      rows,
      wg16: wg[16],
      wg8: wg[8],
      wg4: wg[4],
      variant: smallN ? 'smallN' : 'wide',
      rowsPerWg: smallN ? MATVEC_DEC_SMALL_N_ROWS_PER_WG : MATVEC_DEC_ROWS_PER_WG,
      wgCount: smallN ? wg[4] : wg[16],
    };
    perProjection.push(entry);
    totals.projections += 1;
    totals.rowsTotal += rows;
    totals.wideWgs += entry.wg16;
    totals.routedWgs += entry.wgCount;
    if (smallN) totals.smallNRouted += 1;
    else totals.wideN += 1;
  }
  return { thresholdWgs, rowsPerWgOptions: [...DECODE_OCCUPANCY_ROWS_PER_WG], perProjection, totals };
}

// ---- Task 6575: quantized inner-loop staging / unroll audit ----------------
//
// Pure static audit of the emitted decode MatVec and prefill GEMM WGSL. For
// every (quant kind x inner-loop variant) it reports:
//   * `workgroupStaged` -- the activation super-block(s) are staged in
//     workgroup memory (`var<workgroup> xs` / `xs_tile`) instead of re-reading
//     global storage once per weight row;
//   * `vec4ActivationLoads` -- how many `vec4<f32>(...)` loads the body builds
//     (each covers four activation columns with one load);
//   * `unrollFactor` -- 2 when the 2-block super-block loop
//     (`bi + 1u < n_blocks`, compile-time constant LDS bank per block) is
//     emitted, 1 for the single-bank two-barrier prefill path used when the
//     doubled f32 tile would exceed the 16 KiB workgroup budget;
//   * `workgroupBytes` / `storageBindings` -- the 16 KiB / 8-binding budget;
//   * `tokenLoopDotOnly` -- the prefill token loop holds only
//     `dot(w4a, x4a) + dot(w4b, x4b)`; the block scale/min fold happens once per
//     block, never per token.
//
// The audit is kind x variant (not shape) because the inner loop only depends
// on the quant kind; the topology tests in game_webgpu_6575.test.mjs drive it
// against TinySwallow-1.5B / Qwen3.5-0.8B / Qwen3.5-2B block counts.
export const QUANT_INNER_LOOP_KINDS = Object.freeze(['q4k', 'q5k', 'q6k', 'q8_0']);
export const QUANT_INNER_LOOP_VARIANTS = Object.freeze([
  { name: 'decode', stage: 'decode', build: (k, o) => buildMatvecDecode4Wgsl(k, o) },
  { name: 'decodeResidual', stage: 'decode', build: (k, o) => buildMatvecDecodeResidualWgsl(k, o) },
  { name: 'decodePacked', stage: 'decode', build: (k, o) => buildDecodePackedMatmulWgsl(k, o) },
  { name: 'decodeFusedSwiGLU', stage: 'decode', build: (k, o) => buildDecodeFusedSwiGLUWgsl(k, o) },
  { name: 'prefill', stage: 'prefill', build: (k, o) => buildMatmulWgsl(k, o) },
  { name: 'prefillPacked', stage: 'prefill', build: (k, o) => buildPackedMatmulWgsl(k, o) },
  { name: 'prefillFusedSwiGLU', stage: 'prefill', build: (k, o) => buildFusedSwiGLUWgsl(k, o) },
]);

// Slice the `{ ... }` body of the first brace block that follows `marker`.
function sliceBraceBlock(src, marker) {
  const start = src.indexOf(marker);
  if (start < 0) return null;
  let depth = 0;
  let i = start + marker.length - 1;
  for (; i < src.length; i++) {
    const c = src[i];
    if (c === '{') depth += 1;
    else if (c === '}') {
      depth -= 1;
      if (depth === 0) break;
    }
  }
  return src.slice(start, i + 1);
}

export function auditQuantInnerLoop(opts = {}) {
  // Tolerate adversarial callers (`null`, a primitive, an array): the audit is
  // a pure public helper and must never throw on a non-object argument.
  const o = opts && typeof opts === 'object' ? opts : {};
  const lint = o.lint !== false;
  const shaderOpts = o.shaderOpts || {};
  const perVariant = [];
  for (const kind of QUANT_INNER_LOOP_KINDS) {
    for (const variant of QUANT_INNER_LOOP_VARIANTS) {
      const src = variant.build(kind, shaderOpts);
      const workgroupStaged = /var<workgroup>\s+xs(?:_tile)?\s*:\s*array/.test(src);
      const vec4ActivationLoads = (src.match(/vec4<f32>\(/g) || []).length;
      const unrollFactor = /bi \+ 1u < n_blocks/.test(src) ? 2 : 1;
      const workgroupBytes = sumWorkgroupBytes(src);
      const storageBindings = (src.match(/var<storage/g) || []).length;
      const bindingCount = (src.match(/@group\(0\) @binding\(\d+\)/g) || []).length;
      let tokenLoopDotOnly = true;
      if (variant.stage === 'prefill') {
        const m = /for \(var t: u32 = 0u; t < \d+u; t = t \+ 1u\)/.exec(src);
        const body = m ? sliceBraceBlock(src, m[0]) : null;
        tokenLoopDotOnly =
          !!body && body.includes('dot(w4a') && !/\*\s*d[qs]/.test(body) && !body.includes('woff');
      }
      const violations = lint ? lintWgslHygiene(src) : [];
      perVariant.push({
        kind,
        variant: variant.name,
        stage: variant.stage,
        workgroupStaged,
        vec4ActivationLoads,
        unrollFactor,
        workgroupBytes,
        storageBindings,
        bindingCount,
        tokenLoopDotOnly,
        lintClean: violations.length === 0,
      });
    }
  }
  const maxWorkgroupBytes = Math.max(...perVariant.map((v) => v.workgroupBytes));
  const maxStorageBindings = Math.max(...perVariant.map((v) => v.storageBindings));
  const allWithinBudget = perVariant.every((v) => v.workgroupBytes <= 16 * 1024 && v.storageBindings <= 8);
  const allLintClean = perVariant.every((v) => v.lintClean);
  const allStaged = perVariant.every(
    (v) => v.workgroupStaged && v.vec4ActivationLoads > 0 && v.tokenLoopDotOnly,
  );
  return {
    kinds: [...QUANT_INNER_LOOP_KINDS],
    variants: QUANT_INNER_LOOP_VARIANTS.map((v) => v.name),
    perVariant,
    maxWorkgroupBytes,
    maxStorageBindings,
    decodeUnroll2: perVariant.filter((v) => v.stage === 'decode').every((v) => v.unrollFactor === 2),
    lintSkipped: !lint,
    allWithinBudget,
    allLintClean,
    allStaged,
    ok: allWithinBudget && allLintClean && allStaged,
  };
}

// Four-row reduction for the decode kernel: rows ry+0/4/8/12 each own a
// contiguous 32-lane segment of the 128-lane 1D workgroup, so a 32-lane subgroup
// covers exactly one row and a 16-lane subgroup covers half a row. The barrier
// tree always runs in uniform control flow; the runtime `sg_size` guard picks the
// subgroup partials only for 16/32 and otherwise trusts the tree, so a dynamic
// subgroup size can never mix two rows.
function emitDecodeReduce4(useSg, store) {
  return emitDecodeReduceN(useSg, store, MATVEC_DEC_ROWS_PER_LANE);
}

// Task 6555: row-count-parameterised form of the decode reduction above. The
// live wide-N kernel uses ROWS_PER_LANE = 4 (16 rows/WG); the small-N
// high-occupancy variant uses 1 (4 rows/WG). Both share the exact same 32-lane
// row-segment reduction (partial per row -> `red[(ry + k*RPL) * 32 + tid]` ->
// s = 16,8,4,2 tree -> two-lane tail), so a small-N dispatch sums the same
// columns in the same order as the 16-row kernel and stays bit-identical. For
// ROWS_PER_LANE = 4 the emitted WGSL is unchanged from the task 6455 kernel.
function emitDecodeReduceN(useSg, store, rowsPerLane) {
  const RPL = Math.max(1, Math.min(4, rowsPerLane | 0));
  const rowOff = [0, RPL, 2 * RPL, 3 * RPL].slice(0, RPL);
  const accs = ['accA', 'accB', 'accC', 'accD'].slice(0, RPL);
  const rows = ['row0', 'row1', 'row2', 'row3'].slice(0, RPL);
  // Task 6455: the final write is pluggable so the residual-epilogue variant can
  // fold `x[row] += scale * acc` into the reduction's single-writer store. The
  // default is the plain `y_buf[...] = acc` store of the unfused kernel.
  const storeRow = store || ((row, val) => `y_buf[params.out_offset + ${row}] = ${val};`);
  const redIdx = (off) => `(ry + ${off}u) * 32u`;
  const pbName = (k) => `pb${k}`;
  const pbDecl = (k) => (k === 0 ? `ry * ${RPL}u` : `ry * ${RPL}u + ${k}u`);
  let out = '';
  if (useSg) {
    for (let k = 0; k < RPL; k++) out += `  let ${pbName(k)} = ${pbDecl(k)};\n`;
    for (let k = 0; k < RPL; k++) {
      out += `  let p${accs[k].slice(-1)} = subgroupAdd(${accs[k]}[0]);\n`;
    }
    out += `  if (sg_id == 0u) {\n`;
    for (let k = 0; k < RPL; k++) {
      out += `    part[${pbName(k)} * 2u + (tid >> 4u)] = p${accs[k].slice(-1)};\n`;
    }
    out += `  }\n`;
  }
  for (let k = 0; k < RPL; k++) out += `  red[${redIdx(rowOff[k])} + tid] = ${accs[k]}[0];\n`;
  out += `  workgroupBarrier();\n`;
  // Task 6555: the barrier tree stops at `s > 1u` and the single writer adds the
  // two surviving lanes (`red[idx] + red[idx + 1u]`), exactly like the packed /
  // fused decode kernels (emitDecodePackedReduce4) and the task 6185 doctrine.
  // The pre-6555 `s > 0u` bound folded lane 1 into lane 0 and THEN added
  // `red[idx + 1u]` again, double-counting lanes 1 and 3 (~2x on one 32-lane
  // partial); the subgroup fallback branch already read the fully folded
  // `red[idx]`, so only the pure-barrier path was wrong. Both the wide-N and the
  // small-N kernel now share this one correct tree.
  out += `  for (var s: u32 = 16u; s > 1u; s = s >> 1u) {\n    if (tid < s) {\n`;
  for (let k = 0; k < RPL; k++) {
    out += `      red[${redIdx(rowOff[k])} + tid] = red[${redIdx(rowOff[k])} + tid] + red[${redIdx(rowOff[k])} + tid + s];\n`;
  }
  out += `    }\n    workgroupBarrier();\n  }\n`;
  out += `  if (tid == 0u) {\n`;
  if (useSg) {
    for (let k = 0; k < RPL; k++) out += `    var s${accs[k].slice(-1)}: f32;\n`;
    out += `    if (sg_size == 32u) {\n`;
    for (let k = 0; k < RPL; k++) {
      out += `      s${accs[k].slice(-1)} = part[${pbName(k)} * 2u];\n`;
    }
    out += `    } else if (sg_size == 16u) {\n`;
    for (let k = 0; k < RPL; k++) {
      out += `      s${accs[k].slice(-1)} = part[${pbName(k)} * 2u] + part[${pbName(k)} * 2u + 1u];\n`;
    }
    out += `    } else {\n`;
    for (let k = 0; k < RPL; k++) {
      out += `      s${accs[k].slice(-1)} = red[${redIdx(rowOff[k])}];\n`;
    }
    out += `    }\n`;
    for (let k = 0; k < RPL; k++) {
      const v = `s${accs[k].slice(-1)}`;
      out += `    if (${rows[k]} < rows) { ${storeRow(rows[k], v)} }\n`;
    }
    out += `  }\n  workgroupBarrier();\n`;
  } else {
    for (let k = 0; k < RPL; k++) {
      const idx = redIdx(rowOff[k]);
      out += `    if (${rows[k]} < rows) { ${storeRow(rows[k], `red[${idx}] + red[${idx} + 1u]`)} }\n`;
    }
    out += `  }\n`;
  }
  return out;
}

export function buildMatvecDecode4Wgsl(quantKind, opts = {}) {
  return buildMatvecDecodeWgsl(quantKind, opts, MATVEC_DEC_ROWS_PER_LANE);
}

// Task 6555: small-N high-occupancy decode MatVec. Identical body and the exact
// same 5-binding layout as the 4-row kernel, but each 32-lane segment owns ONE
// output row, so a 128-lane workgroup covers 4 rows (wgX = ceil(rows/4) -- 4x
// the workgroups of the 16-row kernel). A narrow projection (e.g. GDN
// ssm_beta / ssm_alpha with 16-32 rows, or a 256-row k/v) otherwise launches
// only 1-2 workgroups, which cannot fill a mobile (4-8 CU) or desktop (30+ CU)
// GPU; the same activation staging, weight stream and 32-lane reduction tree
// keep the result bit-identical to the wide kernel.
export function buildMatvecDecodeSmallNWgsl(quantKind, opts = {}) {
  return buildMatvecDecodeWgsl(quantKind, opts, MATVEC_DEC_SMALL_N_ROWS_PER_LANE);
}

function buildMatvecDecodeWgsl(quantKind, opts = {}, rowsPerLane = MATVEC_DEC_ROWS_PER_LANE) {
  // Task 6555: ROWS_PER_LANE rows per lane inside each 32-lane row segment, so a
  // 128-lane workgroup spans RPW = 4 * RPL rows. RPL = 4 keeps the task 6250
  // wide-N kernel byte-identical; RPL = 1 is the small-N occupancy variant.
  const RPL = Math.max(1, Math.min(4, rowsPerLane | 0));
  const RPW = 4 * RPL;
  const layout = QUANT_LAYOUT[quantKind] || QUANT_LAYOUT.f32;
  const cached = !!layout.cachedX;
  const f16 = !!opts.shaderF16;
  // Task 6455: residual-epilogue variant. The four-row reduction's single
  // writer stores `x[row] += scale * acc` into the live residual buffer instead
  // of writing a standalone scratch vector, so a following residual-add pass
  // (and its two global memory round-trips) disappears for this projection.
  const residual = !!opts.residualEpilogue;
  const sgMode = opts.subgroups
    ? chooseSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode === 'subgroup16' || sgMode === 'subgroup32';
  // Task 6400: 2-block unrolled constant-bank ping-pong staging. Each block
  // reads a compile-time constant LDS bank offset (0u for even blocks, 256u for
  // odd) instead of the task-6285 dynamic `bank = (bi & 1u) * 256u`, while still
  // using exactly ONE workgroupBarrier() per block. See emitDecodeUnroll2Loop.
  const xStageFor = (bankPrefix) => (e) => (f16 ? `f32(xs[${bankPrefix}${e}])` : `xs[${bankPrefix}${e}]`);
  // `mi` is the (single) activation row: M == 1 decode, so it is the last row.
  const xAt = (e) => `x_buf[mi * cols + ${e}]`;
  const accs = ['accA', 'accB', 'accC', 'accD'].slice(0, RPL);
  const rowVars = ['row0', 'row1', 'row2', 'row3'].slice(0, RPL);
  const sfxList = ['', '2', '3', '4'].slice(0, RPL);
  const roffVars = ['roff0', 'roff1', 'roff2', 'roff3'].slice(0, RPL);
  const rowbVars = ['rowb0', 'rowb1', 'rowb2', 'rowb3'].slice(0, RPL);
  const accName = (k) => accs[k].slice(-1);

  let cachedLoop = '';
  let q8Loop = '';
  if (cached) {
    const makeGuards = (bankPrefix, biVar, boff) => {
      const xStage = xStageFor(bankPrefix);
      const blocks = accs.map((acc, k) =>
        emitCachedBlock(quantKind, sfxList[k], acc, xStage, {
          rowOff: `row_off${k}`,
          ...(k === 0 ? {} : { xNames: { a: 'x4a', b: 'x4b' } }),
          hoisted: true,
          mi: '0u',
          biVar,
          blockBase: boff,
          decodeILP: true,
          // Task 6650: scale-factoring for the plain decode MatVec only. The
          // residual-epilogue variant keeps the task-6615 dual-accumulator form.
          factorScale: !residual && (quantKind === 'q5k' || quantKind === 'q6k'),
        }),
      );
      const guards = blocks
        .map((b, k) => (k === 0 ? b : `        if (${rowVars[k]} < rows) {\n${b}\n        }`))
        .join('\n');
      // Task 6545: one `bi * <stride>u` per block, shared by all four streams.
      return `    let ${boff} = ${biVar} * ${cachedBlockBytes(quantKind, layout)}u;\n    if (row0 < rows) {\n${guards}\n    }`;
    };
    cachedLoop = /* wgsl */ `
  let mi = batch.m - 1u;
  let n_blocks = cols >> 8u;
${emitCachedLaneHoist(quantKind)}
${rowVars.map((r, k) => `  let row_off${k} = ${r} * n_blocks * ${cachedBlockBytes(quantKind, layout)}u;`).join('\n')}
  let lin = ry * 32u + tid;
${emitDecodeUnroll2Loop({
  stage: (biVar) =>
    f16
      ? emitF16Stage(`x_buf[mi * cols + ${biVar} * 256u + lt]`)
      : `x_buf[mi * cols + ${biVar} * 256u + lt]`,
  compute: (bankPrefix, biVar, boff) => makeGuards(bankPrefix, biVar, boff),
})}`;
  }
  if (quantKind === 'q8_0') {
    const s8 = (t, q) =>
      `f32(select(i32((${q} >> ${t * 8}u) & 0xffu), i32((${q} >> ${t * 8}u) & 0xffu) - 256, ((${q} >> ${t * 8}u) & 0xffu) >= 128u))`;
    const rowBlocks = accs
      .map((acc, k) => {
        const suf = sfxList[k];
        const roff = roffVars[k];
        const guard = k === 0 ? '' : `        if (${rowVars[k]} < rows) {`;
        const close = k === 0 ? '' : '        }';
        return `        ${guard}
        let base${suf} = ${roff} + boff;
        let dq${suf} = rd_f16(base${suf});
        let qw${suf} = rd_u32(base${suf} + 2u + ioq);
        let w4${suf} = vec4<f32>(${s8(0, `qw${suf}`)}, ${s8(1, `qw${suf}`)}, ${s8(2, `qw${suf}`)}, ${s8(3, `qw${suf}`)}) * dq${suf};
        ${acc}[0] = ${acc}[0] + dot(w4${suf}, x4);
        ${close}`;
      })
      .join('\n');
    q8Loop = /* wgsl */ `
  let mi = batch.m - 1u;
  let nb = cols >> 5u;
${rowVars.map((r, k) => `  let roff${k} = ${r} * nb * 34u;`).join('\n')}
  let subq = tid >> 3u;
  let ioq = (tid & 7u) * 4u;
  for (var b0: u32 = 0u; b0 < nb; b0 = b0 + 4u) {
    let bi = b0 + subq;
    if (bi < nb) {
      let xo = bi * 32u + ioq;
      // Task 6545: one per-block weight byte base shared by the four rows.
      let boff = bi * 34u;
      let x4 = vec4<f32>(${xAt('xo')}, ${xAt('xo + 1u')}, ${xAt('xo + 2u')}, ${xAt('xo + 3u')});
      if (row0 < rows) {
${rowBlocks}
      }
    }
  }`;
  }
  let genericLoop = '';
  // Task 6390: f32 now has a cached super-block, but still needs the uncached
  // per-row bitcast stream for `cols % 256 != 0`.
  if (!cached || quantKind === 'f32') {
    const rowBlocks = accs
      .map((acc, k) => {
        const roff = rowbVars[k];
        const guard = k === 0 ? '' : `      if (${rowVars[k]} < rows) {`;
        const close = k === 0 ? '' : '      }';
        return `      ${guard}
      let w4${k} = vec4<f32>(
        bitcast<f32>(w_buf[${roff} + kk]),
        bitcast<f32>(w_buf[${roff} + kk + 1u]),
        bitcast<f32>(w_buf[${roff} + kk + 2u]),
        bitcast<f32>(w_buf[${roff} + kk + 3u]));
      ${acc}[0] = ${acc}[0] + dot(w4${k}, x4);
      ${close}`;
      })
      .join('\n');
    const tailBlocks = accs
      .map((acc, k) => {
        const roff = rowbVars[k];
        const guard = k === 0 ? '' : `      if (${rowVars[k]} < rows) {`;
        const close = k === 0 ? '' : '      }';
        return `      ${guard}
      ${acc}[0] = ${acc}[0] + bitcast<f32>(w_buf[${roff} + kt]) * xv;
      ${close}`;
      })
      .join('\n');
    genericLoop = /* wgsl */ `
  let mi = batch.m - 1u;
${rowVars.map((r, k) => `  let rowb${k} = ${r} * cols;`).join('\n')}
  let nvec = cols >> 2u;
  for (var vv: u32 = tid; vv < nvec; vv = vv + 32u) {
    let kk = vv * 4u;
    let x4 = vec4<f32>(${xAt('kk')}, ${xAt('kk + 1u')}, ${xAt('kk + 2u')}, ${xAt('kk + 3u')});
    if (row0 < rows) {
${rowBlocks}
    }
  }
  for (var kt: u32 = (nvec << 2u) + tid; kt < cols; kt = kt + 32u) {
    let xv = ${xAt('kt')};
    if (row0 < rows) {
${tailBlocks}
    }
  }`;
  }

  // q8_0 super-block fast path with a clean uncached fallback whenever `cols`
  // is not a multiple of 256 (the 272-byte super-block only covers 256 cols).
  const loop = !cached
    ? genericLoop
    : quantKind === 'q8_0'
      ? /* wgsl */ `  if ((cols & 255u) == 0u) {
${cachedLoop}
  } else {
${q8Loop}
  }`
      : quantKind === 'f32'
        ? /* wgsl */ `  if ((cols & 255u) == 0u) {
${cachedLoop}
  } else {
${genericLoop}
  }`
        : cachedLoop;

  const reduce = emitDecodeReduceN(
    useSg,
    residual
      ? (row, val) =>
          `let ri = params.out_offset + ${row};\n      res_buf[ri] = res_buf[ri] + scale * (${val});`
      : undefined,
    RPL,
  );
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, f16);

  return /* wgsl */ `${enable}${matmulStructs()}
@group(0) @binding(0) var<storage, read> w_buf: array<u32>;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> ${residual ? 'res_buf' : 'y_buf'}: array<f32>;
@group(0) @binding(3) var<uniform> params: MatmulParams;
@group(0) @binding(4) var<uniform> batch: BatchParams;${residual ? '\n@group(0) @binding(5) var<storage, read> controls: array<vec4<f32>>;' : ''}
${emitLoaders('', 'w_buf')}${emitLoaders('2', 'w_buf')}${emitLoaders('3', 'w_buf')}${emitLoaders('4', 'w_buf')}
var<workgroup> red: array<f32, 512>;${useSg ? `\nvar<workgroup> part: array<f32, 32>;` : ''}${cached ? `\nvar<workgroup> xs: array<${f16 ? 'f16' : 'f32'}, 512>;` : ''}

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  // 1D workgroup: 4 contiguous 32-lane row segments; ${RPL === 1 ? 'one row' : RPL === 4 ? 'four rows' : `${RPL} rows`} per lane span
  // ry + ${rowVars.map((_, k) => k * RPL).join('/')}, so a subgroup never straddles two output rows.
  let tid = lid.x & 31u;
  let ry = lid.x >> 5u;
  let row0 = wid.x * ${RPW}u + ry;
${rowVars.slice(1).map((r, i) => `  let ${r} = row0 + ${(i + 1) * RPL}u;`).join('\n')}${rowVars.length > 1 ? '\n' : ''}  let rows = params.rows;
  let cols = params.cols;
${residual ? '  // Task 6455: residual epilogue. `params._pad` carries the layer index and\n  // the needle FFN scale is read straight off the per-layer control vec4, so\n  // the down-projection accumulates into the live residual buffer x in place\n  // (one fewer scratch write + read per layer, one fewer dispatch).\n  let ctrl = controls[params._pad];\n  let scale = ctrl.y;\n' : ''}${accs.map((a) => `  var ${a}: array<f32, 1>;`).join('\n')}
${accs.map((a) => `  ${a}[0] = 0.0;`).join('\n')}
${loop}
${reduce}
}
`;
}

// Task 6455: residual-epilogue decode MatVec. Identical body to the 4-row
// single-token decode kernel, but the reduction's single-writer store is
// `x[row] += ffn_scale * acc` on the live residual buffer instead of a
// standalone scratch vector. The needle FFN scale comes from the per-layer
// control vec4 (`controls[params._pad].y`, is_ffn = true) exactly like the
// fused residual+post pass, so the two stay numerically interchangeable.
export function buildMatvecDecodeResidualWgsl(quantKind, opts = {}) {
  return buildMatvecDecode4Wgsl(quantKind, { ...opts, residualEpilogue: true });
}

// ---- 1a2. Single-token decode Packed / Fused-SwiGLU kernels (M == 1) --------
//
// The batched packed / fused-SwiGLU shaders (buildPackedMatmulWgsl,
// buildFusedSwiGLUWgsl) carry `var acc: array<f32, 16>` x2 or x4 (32-64 floats
// per thread) and process 2 rows per lane (8 rows/WG). When the accumulators are
// dynamically indexed (`acc[mi]`) GPU drivers on AMD RDNA / Apple Metal /
// Adreno / Mali spill them to slow private memory even for a single decode
// token, and the 8-row grid issues twice as many workgroups as needed.
//
// These decode kernels are the packed / fused counterparts of the 4-row decode
// MatVec (task 6165): a 128-lane 1D workgroup covers 4 row segments of 32 lanes,
// each lane owns FOUR output rows (16 rows/WG), and every accumulator is a plain
// `var accN: f32` scalar -- ZERO `array<f32, 16>`. For the cached K-quants the
// activation block is staged into `xs[256]` ONCE per block (`bi`) and reused
// across all four rows, halving activation reads and the workgroup count vs the
// 2-row batched kernels. Only ever dispatched when `batch.m == 1`.
export const DECODE_PACKED_ROWS_PER_LANE = 4;
export const DECODE_PACKED_ROWS_PER_WG = 4 * DECODE_PACKED_ROWS_PER_LANE;
export function decodePackedWgCount(rows) {
  return Math.ceil(rows / DECODE_PACKED_ROWS_PER_WG);
}
export const DECODE_FUSED_ROWS_PER_LANE = 4;
export const DECODE_FUSED_ROWS_PER_WG = 4 * DECODE_FUSED_ROWS_PER_LANE;
export function decodeFusedWgCount(rows) {
  return Math.ceil(rows / DECODE_FUSED_ROWS_PER_WG);
}

// Four-row scalar reduction for the decode Packed kernel. Rows ry+0/4/8/12 each
// own a contiguous 32-lane segment, so a 16/32-lane subgroup never straddles two
// rows; a dynamic sg_size (notably 64) falls back to the barrier tree. The tree
// stops at `s > 1u` and the final write adds the two surviving lanes
// (`red[idx] + red[idx + 1u]`), exactly like the batched packed reduceBarrier, so
// all 32 lanes are summed once. `writeTarget(rowVar, sumExpr, sfx)` resolves the
// packed output region for a global row and stores the reduced sum.
function emitDecodePackedReduce4(useSg, writeTarget) {
  const rowOff = [0, 4, 8, 12];
  const accs = ['acc0', 'acc1', 'acc2', 'acc3'];
  const rows = ['row0', 'row1', 'row2', 'row3'];
  const redIdx = (off) => `(ry + ${off}u) * 32u`;
  let out = '';
  if (useSg) {
    out += `  let pb0 = ry * 4u;\n  let pb1 = ry * 4u + 1u;\n  let pb2 = ry * 4u + 2u;\n  let pb3 = ry * 4u + 3u;\n`;
    out += `  let p0 = subgroupAdd(acc0);\n  let p1 = subgroupAdd(acc1);\n  let p2 = subgroupAdd(acc2);\n  let p3 = subgroupAdd(acc3);\n`;
    out += `  if (sg_id == 0u) {\n`;
    out += `    part[pb0 * 2u + (tid >> 4u)] = p0;\n`;
    out += `    part[pb1 * 2u + (tid >> 4u)] = p1;\n`;
    out += `    part[pb2 * 2u + (tid >> 4u)] = p2;\n`;
    out += `    part[pb3 * 2u + (tid >> 4u)] = p3;\n  }\n`;
  }
  for (let k = 0; k < 4; k++) out += `  red[${redIdx(rowOff[k])} + tid] = ${accs[k]};\n`;
  out += `  workgroupBarrier();\n`;
  out += `  for (var s: u32 = 16u; s > 1u; s = s >> 1u) {\n    if (tid < s) {\n`;
  for (let k = 0; k < 4; k++) {
    out += `      red[${redIdx(rowOff[k])} + tid] = red[${redIdx(rowOff[k])} + tid] + red[${redIdx(rowOff[k])} + tid + s];\n`;
  }
  out += `    }\n    workgroupBarrier();\n  }\n`;
  out += `  if (tid == 0u) {\n`;
  if (useSg) {
    out += `    var s0: f32;\n    var s1: f32;\n    var s2: f32;\n    var s3: f32;\n`;
    out += `    if (sg_size == 32u) {\n`;
    out += `      s0 = part[pb0 * 2u];\n      s1 = part[pb1 * 2u];\n      s2 = part[pb2 * 2u];\n      s3 = part[pb3 * 2u];\n    } else if (sg_size == 16u) {\n`;
    out += `      s0 = part[pb0 * 2u] + part[pb0 * 2u + 1u];\n      s1 = part[pb1 * 2u] + part[pb1 * 2u + 1u];\n      s2 = part[pb2 * 2u] + part[pb2 * 2u + 1u];\n      s3 = part[pb3 * 2u] + part[pb3 * 2u + 1u];\n    } else {\n`;
    for (let k = 0; k < 4; k++) {
      const idx = redIdx(rowOff[k]);
      out += `      s${k} = red[${idx}] + red[${idx} + 1u];\n`;
    }
    out += `    }\n`;
    for (let k = 0; k < 4; k++) out += `    if (${rows[k]} < rows) {\n${writeTarget(rows[k], `s${k}`, String(k))}\n    }\n`;
    out += `  }\n  workgroupBarrier();\n`;
  } else {
    for (let k = 0; k < 4; k++) {
      const idx = redIdx(rowOff[k]);
      out += `    if (${rows[k]} < rows) {\n${writeTarget(rows[k], `red[${idx}] + red[${idx} + 1u]`, String(k))}\n    }\n`;
    }
    out += `  }\n`;
  }
  return out;
}

export function buildDecodePackedMatmulWgsl(quantKind, opts = {}) {
  const layout = QUANT_LAYOUT[quantKind] || QUANT_LAYOUT.f32;
  const cached = !!layout.cachedX;
  const f16 = !!opts.shaderF16;
  const sgMode = opts.subgroups
    ? chooseSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode === 'subgroup16' || sgMode === 'subgroup32';
  // Cached K-quant activations are staged once per block; reads widen f16 back to
  // f32 so accumulation stays exact.
  // Task 6400: 2-block unrolled constant-bank ping-pong staging (see
  // emitDecodeUnroll2Loop) -- even blocks read LDS bank 0 (`xs[idx]`), odd blocks
  // read the compile-time constant bank 1 (`xs[256u + idx]`), ONE barrier/block.
  const xStageFor = (bankPrefix) => (e) => (f16 ? `f32(xs[${bankPrefix}${e}])` : `xs[${bankPrefix}${e}]`);
  const accs = ['acc0', 'acc1', 'acc2', 'acc3'];
  const rowVars = ['row0', 'row1', 'row2', 'row3'];
  const sfxList = ['', '2', '3', '4'];
  const rowOffs = ['row_off0', 'row_off1', 'row_off2', 'row_off3'];

  let cachedLoop = '';
  let q8Loop = '';
  if (cached) {
    const makeGuards = (bankPrefix, biVar, boff) => {
      const xStage = xStageFor(bankPrefix);
      const blocks = accs.map((acc, k) =>
        emitCachedBlock(quantKind, sfxList[k], acc, xStage, {
          rowOff: rowOffs[k],
          hoisted: true,
          scalarAcc: true,
          mi: '0u',
          biVar,
          blockBase: boff,
        }),
      );
      const guards = blocks
        .map((b, k) => (k === 0 ? b : `        if (${rowVars[k]} < rows) {\n${b}\n        }`))
        .join('\n');
      // Task 6545: one `bi * <stride>u` per block, shared by all four streams.
      return `    let ${boff} = ${biVar} * ${cachedBlockBytes(quantKind, layout)}u;\n    if (row0 < rows) {\n${guards}\n    }`;
    };
    cachedLoop = /* wgsl */ `
  let mi = batch.m - 1u;
  let n_blocks = cols >> 8u;
${emitCachedLaneHoist(quantKind)}
  let row_off0 = row0 * n_blocks * ${cachedBlockBytes(quantKind, layout)}u;
  let row_off1 = row1 * n_blocks * ${cachedBlockBytes(quantKind, layout)}u;
  let row_off2 = row2 * n_blocks * ${cachedBlockBytes(quantKind, layout)}u;
  let row_off3 = row3 * n_blocks * ${cachedBlockBytes(quantKind, layout)}u;
  let lin = ry * 32u + tid;
${emitDecodeUnroll2Loop({
  stage: (biVar) =>
    f16
      ? emitF16Stage(`x_buf[mi * cols + ${biVar} * 256u + lt]`)
      : `x_buf[mi * cols + ${biVar} * 256u + lt]`,
  compute: (bankPrefix, biVar, boff) => makeGuards(bankPrefix, biVar, boff),
})}`;
  }
  if (quantKind === 'q8_0') {
    // Q8_0 decode: 32-wide blocks, no workgroup staging, but the lane's x4 is
    // loaded once and reused across the four weight rows in registers. Mirrors
    // the matvecDecode4 q8_0 lane layout (8 lanes per 4-block group).
    const s8 = (t, q) =>
      `f32(select(i32((${q} >> ${t * 8}u) & 0xffu), i32((${q} >> ${t * 8}u) & 0xffu) - 256, ((${q} >> ${t * 8}u) & 0xffu) >= 128u))`;
    const rowBlocks = accs
      .map((acc, k) => {
        const roff = ['roff0', 'roff1', 'roff2', 'roff3'][k];
        const guard = k === 0 ? '' : `      if (${rowVars[k]} < rows) {`;
        const close = k === 0 ? '' : '      }';
        return `      ${guard}
      let base${k} = ${roff} + boff;
      let dq${k} = rd_f16(base${k});
      let qw${k} = rd_u32(base${k} + 2u + ioq);
      let w4${k} = vec4<f32>(${s8(0, `qw${k}`)}, ${s8(1, `qw${k}`)}, ${s8(2, `qw${k}`)}, ${s8(3, `qw${k}`)}) * dq${k};
      ${acc} = ${acc} + dot(w4${k}, x4);
      ${close}`;
      })
      .join('\n');
    q8Loop = /* wgsl */ `
  let mi = batch.m - 1u;
  let nb = cols >> 5u;
  let roff0 = row0 * nb * 34u;
  let roff1 = row1 * nb * 34u;
  let roff2 = row2 * nb * 34u;
  let roff3 = row3 * nb * 34u;
  let subq = tid >> 3u;
  let ioq = (tid & 7u) * 4u;
  for (var b0: u32 = 0u; b0 < nb; b0 = b0 + 4u) {
    let bi = b0 + subq;
    if (bi < nb) {
      let xo = bi * 32u + ioq;
      // Task 6545: one per-block weight byte base shared by the four rows.
      let boff = bi * 34u;
      let x4 = vec4<f32>(x_buf[mi * cols + xo], x_buf[mi * cols + xo + 1u], x_buf[mi * cols + xo + 2u], x_buf[mi * cols + xo + 3u]);
      if (row0 < rows) {
${rowBlocks}
      }
    }
  }`;
  }
  let genericLoop = '';
  // Task 6390: f32 has a cached super-block but keeps this uncached bitcast
  // stream for `cols % 256 != 0`.
  if (!cached || quantKind === 'f32') {
    // F32: no block staging. Each lane's x4 is loaded once and reused across the
    // four weight rows in registers.
    const rowBlocks = accs
      .map((acc, k) => {
        const roff = ['rowb0', 'rowb1', 'rowb2', 'rowb3'][k];
        const guard = k === 0 ? '' : `      if (${rowVars[k]} < rows) {`;
        const close = k === 0 ? '' : '      }';
        return `      ${guard}
      let w4${k} = vec4<f32>(
        bitcast<f32>(w_buf[${roff} + kk]),
        bitcast<f32>(w_buf[${roff} + kk + 1u]),
        bitcast<f32>(w_buf[${roff} + kk + 2u]),
        bitcast<f32>(w_buf[${roff} + kk + 3u]));
      ${acc} = ${acc} + dot(w4${k}, x4);
      ${close}`;
      })
      .join('\n');
    const tailBlocks = accs
      .map((acc, k) => {
        const roff = ['rowb0', 'rowb1', 'rowb2', 'rowb3'][k];
        const guard = k === 0 ? '' : `      if (${rowVars[k]} < rows) {`;
        const close = k === 0 ? '' : '      }';
        return `      ${guard}
      ${acc} = ${acc} + bitcast<f32>(w_buf[${roff} + kt]) * xv;
      ${close}`;
      })
      .join('\n');
    genericLoop = /* wgsl */ `
  let mi = batch.m - 1u;
  let rowb0 = row0 * cols;
  let rowb1 = row1 * cols;
  let rowb2 = row2 * cols;
  let rowb3 = row3 * cols;
  let nvec = cols >> 2u;
  for (var vv: u32 = tid; vv < nvec; vv = vv + 32u) {
    let kk = vv * 4u;
    let x4 = vec4<f32>(x_buf[mi * cols + kk], x_buf[mi * cols + kk + 1u], x_buf[mi * cols + kk + 2u], x_buf[mi * cols + kk + 3u]);
    if (row0 < rows) {
${rowBlocks}
    }
  }
  for (var kt: u32 = (nvec << 2u) + tid; kt < cols; kt = kt + 32u) {
    let xv = x_buf[mi * cols + kt];
    if (row0 < rows) {
${tailBlocks}
    }
  }`;
  }

  // q8_0 super-block fast path with a clean uncached fallback for cols % 256.
  const loop = !cached
    ? genericLoop
    : quantKind === 'q8_0'
      ? /* wgsl */ `  if ((cols & 255u) == 0u) {
${cachedLoop}
  } else {
${q8Loop}
  }`
      : quantKind === 'f32'
        ? /* wgsl */ `  if ((cols & 255u) == 0u) {
${cachedLoop}
  } else {
${genericLoop}
  }`
        : cachedLoop;

  // Packed region-mapping epilogue: resolve which packed projection a global row
  // belongs to, then write into that region's aligned sub-range (M == 1 -> only
  // the first token row).
  const writeTarget = (rowVar, sumExpr, sfx) => /* wgsl */ `      var wbase${sfx}: u32 = 0u;
      var wrow${sfx}: u32 = 0u;
      if (${rowVar} >= params.rs0 && ${rowVar} < params.rs0 + params.rn0) {
        wbase${sfx} = params.ob0; wrow${sfx} = ${rowVar} - params.rs0;
      } else if (${rowVar} >= params.rs1 && ${rowVar} < params.rs1 + params.rn1) {
        wbase${sfx} = params.ob1; wrow${sfx} = ${rowVar} - params.rs1;
      } else if (${rowVar} >= params.rs2 && ${rowVar} < params.rs2 + params.rn2) {
        wbase${sfx} = params.ob2; wrow${sfx} = ${rowVar} - params.rs2;
      } else if (${rowVar} >= params.rs3 && ${rowVar} < params.rs3 + params.rn3) {
        wbase${sfx} = params.ob3; wrow${sfx} = ${rowVar} - params.rs3;
      }
      y_buf[wbase${sfx} + wrow${sfx}] = ${sumExpr};`;

  const reduce = emitDecodePackedReduce4(useSg, writeTarget);
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, f16 && cached);

  return /* wgsl */ `${enable}${matmulStructs()}
struct PackedMatmulParams {
  rows: u32,
  cols: u32,
  rs0: u32,
  rn0: u32,
  ob0: u32,
  rs1: u32,
  rn1: u32,
  ob1: u32,
  rs2: u32,
  rn2: u32,
  ob2: u32,
  rs3: u32,
  rn3: u32,
  ob3: u32,
  _p0: u32,
  _p1: u32,
}
@group(0) @binding(0) var<storage, read> w_buf: array<u32>;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(3) var<uniform> params: PackedMatmulParams;
@group(0) @binding(4) var<uniform> batch: BatchParams;
${emitLoaders('', 'w_buf')}
var<workgroup> red: array<f32, 512>;${useSg ? `\nvar<workgroup> part: array<f32, 32>;` : ''}${cached ? `\nvar<workgroup> xs: array<${f16 ? 'f16' : 'f32'}, 512>;` : ''}

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  // 1D workgroup: 4 contiguous 32-lane row segments; four rows per lane span
  // ry + 0/4/8/12, so a subgroup never straddles two output rows.
  let tid = lid.x & 31u;
  let ry = lid.x >> 5u;
  let row0 = wid.x * 16u + ry;
  let row1 = row0 + 4u;
  let row2 = row0 + 8u;
  let row3 = row0 + 12u;
  let rows = params.rows;
  let cols = params.cols;
  var acc0: f32 = 0.0;
  var acc1: f32 = 0.0;
  var acc2: f32 = 0.0;
  var acc3: f32 = 0.0;
${loop}
${reduce}
}
`;
}

// Fused single-token decode SwiGLU: 4 rows per lane (16 rows/WG), eight scalar
// f32 accumulators (gate/up for each of the four rows) -- ZERO `array<f32, 16>`.
// The cached K-quant activation block is staged once per `bi` and reused across
// all four rows of BOTH projections, so the activation traffic and the workgroup
// count both halve vs the 2-row batched kernel. Workgroup memory stays well under
// 16 KiB: the ping-pong xs[512] (2 KiB f32 / 1 KiB f16) + redG[512] + redU[512]
// (4 KiB) + two 32-float subgroup partial tables (0.25 KiB). The reduction
// epilogue composes `silu(gate) * up` directly into the ffn output.
function emitDecodeFusedReduce4(useSg) {
  const rowOff = [0, 4, 8, 12];
  const accG = ['accG0', 'accG1', 'accG2', 'accG3'];
  const accU = ['accU0', 'accU1', 'accU2', 'accU3'];
  const rows = ['row0', 'row1', 'row2', 'row3'];
  const redIdx = (off) => `(ry + ${off}u) * 32u`;
  let out = '';
  if (useSg) {
    out += `  let pb0 = ry * 4u;\n  let pb1 = ry * 4u + 1u;\n  let pb2 = ry * 4u + 2u;\n  let pb3 = ry * 4u + 3u;\n`;
    for (let k = 0; k < 4; k++) {
      out += `  let pg${k} = subgroupAdd(${accG[k]});\n  let pu${k} = subgroupAdd(${accU[k]});\n`;
    }
    out += `  if (sg_id == 0u) {\n`;
    for (let k = 0; k < 4; k++) {
      out += `    partG[pb${k} * 2u + (tid >> 4u)] = pg${k};\n    partU[pb${k} * 2u + (tid >> 4u)] = pu${k};\n`;
    }
    out += `  }\n`;
  }
  for (let k = 0; k < 4; k++) {
    out += `  redG[${redIdx(rowOff[k])} + tid] = ${accG[k]};\n  redU[${redIdx(rowOff[k])} + tid] = ${accU[k]};\n`;
  }
  out += `  workgroupBarrier();\n`;
  out += `  for (var s: u32 = 16u; s > 1u; s = s >> 1u) {\n    if (tid < s) {\n`;
  for (let k = 0; k < 4; k++) {
    const i = redIdx(rowOff[k]);
    out += `      redG[${i} + tid] = redG[${i} + tid] + redG[${i} + tid + s];\n`;
    out += `      redU[${i} + tid] = redU[${i} + tid] + redU[${i} + tid + s];\n`;
  }
  out += `    }\n    workgroupBarrier();\n  }\n`;
  out += `  if (tid == 0u) {\n`;
  if (useSg) {
    for (let k = 0; k < 4; k++) out += `    var g${k}: f32;\n    var u${k}: f32;\n`;
    out += `    if (sg_size == 32u) {\n`;
    for (let k = 0; k < 4; k++) out += `      g${k} = partG[pb${k} * 2u];\n      u${k} = partU[pb${k} * 2u];\n`;
    out += `    } else if (sg_size == 16u) {\n`;
    for (let k = 0; k < 4; k++) {
      out += `      g${k} = partG[pb${k} * 2u] + partG[pb${k} * 2u + 1u];\n`;
      out += `      u${k} = partU[pb${k} * 2u] + partU[pb${k} * 2u + 1u];\n`;
    }
    out += `    } else {\n`;
    for (let k = 0; k < 4; k++) {
      const i = redIdx(rowOff[k]);
      out += `      g${k} = redG[${i}] + redG[${i} + 1u];\n      u${k} = redU[${i}] + redU[${i} + 1u];\n`;
    }
    out += `    }\n`;
    for (let k = 0; k < 4; k++) {
      out += `    if (${rows[k]} < rows) { y_buf[params.out_offset + ${rows[k]}] = silu(g${k}) * u${k}; }\n`;
    }
    out += `  }\n  workgroupBarrier();\n`;
  } else {
    for (let k = 0; k < 4; k++) {
      const i = redIdx(rowOff[k]);
      out += `    if (${rows[k]} < rows) { y_buf[params.out_offset + ${rows[k]}] = silu(redG[${i}] + redG[${i} + 1u]) * (redU[${i}] + redU[${i} + 1u]); }\n`;
    }
    out += `  }\n`;
  }
  return out;
}

export function buildDecodeFusedSwiGLUWgsl(quantKind, opts = {}) {
  const layout = QUANT_LAYOUT[quantKind] || QUANT_LAYOUT.f32;
  const cached = !!layout.cachedX;
  const f16 = !!opts.shaderF16;
  const sgMode = opts.subgroups
    ? chooseSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode === 'subgroup16' || sgMode === 'subgroup32';
  // Task 6400: 2-block unrolled constant-bank ping-pong staging (see
  // emitDecodeUnroll2Loop) -- even blocks read LDS bank 0 (`xs[idx]`), odd blocks
  // read the compile-time constant bank 1 (`xs[256u + idx]`), ONE barrier/block.
  const xStageFor = (bankPrefix) => (e) => (f16 ? `f32(xs[${bankPrefix}${e}])` : `xs[${bankPrefix}${e}]`);
  const rowVars = ['row0', 'row1', 'row2', 'row3'];
  const rowOffs = ['row_off0', 'row_off1', 'row_off2', 'row_off3'];
  const accG = ['accG0', 'accG1', 'accG2', 'accG3'];
  const accU = ['accU0', 'accU1', 'accU2', 'accU3'];
  // Per (row, projection) bodies: sfx keeps every local distinct; the loader
  // suffix collapses to 'G' / 'U' (the weight-buffer helpers).
  const sfxG = ['G0', 'G1', 'G2', 'G3'];
  const sfxU = ['U0', 'U1', 'U2', 'U3'];

  let cachedLoop = '';
  if (cached) {
    const makeGuards = (bankPrefix, biVar, boff) => {
      const xStage = xStageFor(bankPrefix);
      // Task 6545: the eight weight streams of a block all dot the SAME staged
      // activation pair, so row0's gate / up bodies declare `x4a<sfx>`/`x4b<sfx>`
      // once and rows 1..3 reuse them (`xNames`) instead of re-loading the
      // identical 8 activations per stream.
      const xnFor = (sfx) => ({ a: `x4a${sfx}`, b: `x4b${sfx}` });
      const xnG = xnFor(sfxG[0]);
      const xnU = xnFor(sfxU[0]);
      const bodyFor = (sfx, acc, rowOff, xNames) =>
        emitCachedBlock(quantKind, sfx, acc, xStage, {
          rowOff,
          hoisted: true,
          scalarAcc: true,
          mi: '0u',
          biVar,
          blockBase: boff,
          decodeILP: true,
          ...(xNames ? { xNames } : {}),
        });
      const lines = [];
      for (let k = 0; k < 4; k++) {
        const g = bodyFor(sfxG[k], accG[k], rowOffs[k], k === 0 ? null : xnG);
        const u = bodyFor(sfxU[k], accU[k], rowOffs[k], k === 0 ? null : xnU);
        const inner = `${g}\n${u}`;
        lines.push(k === 0 ? inner : `        if (${rowVars[k]} < rows) {\n${inner}\n        }`);
      }
      const guards = lines.join('\n');
      // Task 6545: one `bi * <stride>u` per block, shared by all EIGHT streams.
      return `    let ${boff} = ${biVar} * ${cachedBlockBytes(quantKind, layout)}u;\n    if (row0 < rows) {\n${guards}\n    }`;
    };
    cachedLoop = /* wgsl */ `
  let mi = batch.m - 1u;
  let n_blocks = cols >> 8u;
${emitCachedLaneHoist(quantKind)}
  let row_off0 = row0 * n_blocks * ${cachedBlockBytes(quantKind, layout)}u;
  let row_off1 = row1 * n_blocks * ${cachedBlockBytes(quantKind, layout)}u;
  let row_off2 = row2 * n_blocks * ${cachedBlockBytes(quantKind, layout)}u;
  let row_off3 = row3 * n_blocks * ${cachedBlockBytes(quantKind, layout)}u;
  let lin = ry * 32u + tid;
${emitDecodeUnroll2Loop({
  stage: (biVar) =>
    f16
      ? emitF16Stage(`x_buf[mi * cols + ${biVar} * 256u + lt]`)
      : `x_buf[mi * cols + ${biVar} * 256u + lt]`,
  compute: (bankPrefix, biVar, boff) => makeGuards(bankPrefix, biVar, boff),
})}`;
  }
  // Uncached fallback (q8_0 only, for cols % 256 != 0; also the sole path for
  // the non-cached f32 type).
  let uncachedLoop = '';
  // Task 6390: f32 has a cached super-block but keeps the uncached per-row
  // bitcast stream for `cols % 256 != 0` (like q8_0's 34-byte fallback).
  if (!cached || quantKind === 'q8_0' || quantKind === 'f32') {
    const xOf = (e, mi) => `x_buf[${mi} * cols + ${e}]`;
    const blockFor = (sfx, acc, rowVar, wName) =>
      emitUncachedBody(quantKind, sfx, acc, xOf, wName, { rowVar, scalarAcc: true });
    const lines = [];
    for (let k = 0; k < 4; k++) {
      const g = blockFor(sfxG[k], accG[k], rowVars[k], 'w_gate');
      const u = blockFor(sfxU[k], accU[k], rowVars[k], 'w_up');
      const inner = `${g}\n${u}`;
      lines.push(k === 0 ? inner : `  if (${rowVars[k]} < rows) {\n${inner}\n  }`);
    }
    const guards = lines.join('\n');
    uncachedLoop = /* wgsl */ `
  if (row0 < rows) {
${guards}
  }`;
  }
  const loop = !cached
    ? uncachedLoop
    : quantKind === 'q8_0'
      ? /* wgsl */ `  if ((cols & 255u) == 0u) {
${cachedLoop}
  } else {
${uncachedLoop}
  }`
      : quantKind === 'f32'
        ? /* wgsl */ `  if ((cols & 255u) == 0u) {
${cachedLoop}
  } else {
${uncachedLoop}
  }`
        : cachedLoop;

  const reduce = emitDecodeFusedReduce4(useSg);
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, f16 && cached);

  return /* wgsl */ `${enable}${matmulStructs()}
${WGSL_MATH}
@group(0) @binding(0) var<storage, read> w_gate: array<u32>;
@group(0) @binding(1) var<storage, read> w_up: array<u32>;
@group(0) @binding(2) var<storage, read> x_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(4) var<uniform> params: MatmulParams;
@group(0) @binding(5) var<uniform> batch: BatchParams;
${emitLoaders('G', 'w_gate')}
${emitLoaders('U', 'w_up')}
var<workgroup> redG: array<f32, 512>;
var<workgroup> redU: array<f32, 512>;${useSg ? `\nvar<workgroup> partG: array<f32, 32>;\nvar<workgroup> partU: array<f32, 32>;` : ''}${cached ? `\nvar<workgroup> xs: array<${f16 ? 'f16' : 'f32'}, 512>;` : ''}

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  // 1D workgroup: 4 contiguous 32-lane row segments; four rows per lane span
  // ry + 0/4/8/12, so a subgroup never straddles two output rows.
  let tid = lid.x & 31u;
  let ry = lid.x >> 5u;
  let row0 = wid.x * 16u + ry;
  let row1 = row0 + 4u;
  let row2 = row0 + 8u;
  let row3 = row0 + 12u;
  let rows = params.rows;
  let cols = params.cols;
  var accG0: f32 = 0.0;
  var accG1: f32 = 0.0;
  var accG2: f32 = 0.0;
  var accG3: f32 = 0.0;
  var accU0: f32 = 0.0;
  var accU1: f32 = 0.0;
  var accU2: f32 = 0.0;
  var accU3: f32 = 0.0;
${loop}
${reduce}
}
`;
}

// ---------------------------------------------------------------------------
// 1a3. GPU-side token embedding lookup (tied-embedding models) ---------------
//
// For tied-embedding checkpoints (`manifest.embed.off === manifest.lm_head.off`)
// the quantized token-embedding matrix is byte-identical to the lm_head weight
// tensor and is ALREADY resident in VRAM inside the lm_head chunk buffers. This
// kernel dequantizes the M (<= 16) requested token rows straight into
// `scratch.x`, so `encodeChunk` uploads only `M * 4` bytes of token ids instead
// of `M * E * 4` bytes of f32 embeddings and never round-trips
// `wasm.denno_embed_row` through CPU/WASM.
//
// Layout mirrors the MatVec 32-lane row segments: one 128-lane workgroup covers
// four tokens (`ry = lid.x >> 5`), and each 32-lane segment dequantizes exactly
// one token row. Only the token whose id falls inside the bound chunk's
// `[chunk_row_base, chunk_row_base + chunk_rows)` range writes, so K chunk
// dispatches cover the full vocabulary with no overlap and no races.
const EMBED_WG_TOKENS = 4;
export function embedWgCount(m) {
  return Math.ceil(m / EMBED_WG_TOKENS);
}

// Per-block dequant store generator. Assumes `row`, `bi`, `tid`, `cols` (plus
// the hoisted lane constants for the K-quants) are in scope. `sink(i, colVar,
// valExpr)` emits the store for value `i`; the column index (within the row) is
// bound to `colVar` first so the probe and the shader share one body.
// Task 6260: every K-quant / q8_0 block dequantizes through PACKED u32 word
// reads, matching the MatVec / MatMul / lm_head loaders from task 6210 instead
// of the old byte-granular rd_u8 / rd_i8 paths. Task 6405 completes the
// uniformity: q4k (144 B = 36 u32) and q5k (176 B = 44 u32) now read their
// d|dmin, scales and qs/qh words through DIRECT 4-byte-aligned `w_buf[...]`
// indexing with zero byte-shift helpers, and f32 uses two vec4<f32> word loads
// per lane -- exactly the task 6385 cached MatVec / lm_head form:
//   - q4k / q5k read d+dmin + three scale words + qs (+ qh) as aligned words and
//     feed the resident scale words to `get_scale_min_k4w`.
//   - q6k (210 B, 2-byte aligned) and q8_0 (34 B sub-blocks, 2-byte aligned)
//     complete the sweep: every field (ql/qh words, the packed scale group, the
//     q8_0 int8 words and the f16 d) is a DIRECT 4-byte-aligned `w_buf[...]`
//     word load. A block whose byte base is 2 mod 4 recovers the straddling
//     word with a shift/mask against the single neighbouring word
//     (`select(w, (w >> 16u) | (nxt << 16u), odd)`), so there is never a
//     misaligned storage access and never a byte-granular rd_u8 helper call.
//     The two adjacent q8_0 int8 words share their middle word (three coalesced
//     loads cover qw0..qw1), and the f16 d always lands wholly in one word's low
//     or high half.
function emitEmbedBlock(kind, sink) {
  const store = (i, colExpr, valExpr) => {
    const c = `c${i}`;
    return `let ${c} = ${colExpr};\n${sink(i, c, valExpr)}`;
  };
  if (kind === 'q4k') {
    // Task 6405: 144 B == 36 u32 words. d|dmin at word +0, scales at +1..+3 and
    // the lane's 4 qs bytes at +4+qoff -- every read is a direct 4-byte-aligned
    // `w_buf[...]` word load (no byte-shift helper), exactly like the cached
    // MatVec / lm_head body from task 6385.
    const head = /* wgsl */ `let base = row_off + bi * 144u;
let woff = base >> 2u;
let dqdm = w_buf[woff];
let dq = unpack2x16float(dqdm).x;
let dmin = unpack2x16float(dqdm).y;
let sc0 = w_buf[woff + 1u];
let sc1 = w_buf[woff + 2u];
let sc2 = w_buf[woff + 3u];
let sm1 = get_scale_min_k4w(sc0, sc1, sc2, cq * 2u);
let sm2 = get_scale_min_k4w(sc0, sc1, sc2, cq * 2u + 1u);
let ds1 = dq * sm1.x;
let dm1 = dmin * sm1.y;
let ds2 = dq * sm2.x;
let dm2 = dmin * sm2.y;
let qw = w_buf[woff + 4u + qoff];`;
    const low = ['qw & 0x0fu', '(qw >> 8u) & 0x0fu', '(qw >> 16u) & 0x0fu', '(qw >> 24u) & 0x0fu'];
    const high = ['(qw >> 4u) & 0x0fu', '(qw >> 12u) & 0x0fu', '(qw >> 20u) & 0x0fu', '(qw >> 28u) & 0x0fu'];
    return [
      head,
      ...low.map((e, i) => store(i, `bi * 256u + xo + ${i}u`, `ds1 * f32(${e}) - dm1`)),
      ...high.map((e, i) => store(i + 4, `bi * 256u + xo + ${32 + i}u`, `ds2 * f32(${e}) - dm2`)),
    ].join('\n');
  }
  if (kind === 'q5k') {
    // Task 6405: 176 B == 44 u32 words. d|dmin at +0, scales at +1..+3, qh at
    // +4+qhw and the lane's 4 qs bytes at +12+qoff -- all single aligned word
    // reads, matching the cached MatVec / lm_head body from task 6385.
    const head = /* wgsl */ `let base = row_off + bi * 176u;
let woff = base >> 2u;
let dqdm = w_buf[woff];
let dq = unpack2x16float(dqdm).x;
let dmin = unpack2x16float(dqdm).y;
let sc0 = w_buf[woff + 1u];
let sc1 = w_buf[woff + 2u];
let sc2 = w_buf[woff + 3u];
let sm1 = get_scale_min_k4w(sc0, sc1, sc2, cq * 2u);
let sm2 = get_scale_min_k4w(sc0, sc1, sc2, cq * 2u + 1u);
let ds1 = dq * sm1.x;
let dm1 = dmin * sm1.y;
let ds2 = dq * sm2.x;
let dm2 = dmin * sm2.y;
let qw = w_buf[woff + 12u + qoff];
let hw = w_buf[woff + 4u + qhw];`;
    // Task 6640: bit-shift 5th-bit extraction (mirrors the cached decode body):
    // the qh bit for the t-th low nibble is at (t*8 + cq*2), for the t-th high
    // nibble at (t*8 + cq*2 + 1), so `& 1u << 4u` replaces select(0u,16u,…).
    const low = (t) =>
      `f32(((qw >> ${t * 8}u) & 0x0fu) + (((hw >> (${t * 8}u + q5sh)) & 1u) << 4u))`;
    const high = (t) =>
      `f32(((qw >> ${t * 8 + 4}u) & 0x0fu) + (((hw >> (${t * 8}u + q5sh + 1u)) & 1u) << 4u))`;
    const vals = [];
    for (let t = 0; t < 4; t++) vals.push(store(t, `bi * 256u + xo + ${t}u`, `ds1 * ${low(t)} - dm1`));
    for (let t = 0; t < 4; t++) vals.push(store(t + 4, `bi * 256u + xo + ${32 + t}u`, `ds2 * ${high(t)} - dm2`));
    return [head, ...vals].join('\n');
  }
  if (kind === 'q6k') {
    // Task 6450: 210 B block, so a block base is either 0 or 2 mod 4. Every
    // field (ql word, qh word, the 8-byte scale group, the f16 d) sits at a
    // 4-byte-multiple offset inside the block, so each is ONE direct
    // `w_buf[...]` word load when the base is word-aligned, or a shift/mask of
    // that word with the next word when the base is 2 mod 4. `odd` is the
    // block's 2-mod-4 phase (bit 1 of the byte base); the 2-byte f16 d always
    // lands wholly in one word's low (aligned) or high (odd) half, so it costs
    // one load. No rd_u8 / unaligned rd_u32 helper calls remain. The selected
    // int8 scale byte is sign-extended with the portable `i32(w << k) >> 24`.
    const head = /* wgsl */ `let base = row_off + bi * 210u;
let woff = base >> 2u;
let odd = (base & 2u) != 0u;
let dw = w_buf[woff + 52u];
let dq = unpack2x16float(select(dw & 0xffffu, dw >> 16u, odd)).x;
let qa = w_buf[woff + (qlOff >> 2u)];
let qb = w_buf[woff + (qlOff >> 2u) + 1u];
let qw = select(qa, (qa >> 16u) | (qb << 16u), odd);
let ha = w_buf[woff + (qhOff >> 2u)];
let hb = w_buf[woff + (qhOff >> 2u) + 1u];
let hw = select(ha, (ha >> 16u) | (hb << 16u), odd);
let s0 = w_buf[woff + (sOff >> 2u)];
let s1 = w_buf[woff + (sOff >> 2u) + 1u];
let s2 = w_buf[woff + (sOff >> 2u) + 2u];
let sw0 = select(s0, (s0 >> 16u) | (s1 << 16u), odd);
let sw1 = select(s1, (s1 >> 16u) | (s2 << 16u), odd);
let scA = f32(i32(sw0 << ((3u - isIdx) * 8u)) >> 24);
let scB = f32(i32(sw0 << ((1u - isIdx) * 8u)) >> 24);
let scC = f32(i32(sw1 << ((3u - isIdx) * 8u)) >> 24);
let scD = f32(i32(sw1 << ((1u - isIdx) * 8u)) >> 24);
let dsA = dq * select(scA, scB, hiReg);
let dsB = dq * select(scC, scD, hiReg);`;
    const vA = (t) =>
      `f32(i32(((qw >> ${t * 8}u) & 0x0fu) | (((hw >> (${t * 8}u + sh0)) & 3u) << 4u)) - 32) * dsA`;
    const vB = (t) =>
      `f32(i32(((qw >> ${t * 8 + 4}u) & 0x0fu) | (((hw >> (${t * 8}u + sh1)) & 3u) << 4u)) - 32) * dsB`;
    const vals = [];
    for (let t = 0; t < 4; t++) vals.push(store(t, `bi * 256u + offA + ${t}u`, vA(t)));
    for (let t = 0; t < 4; t++) vals.push(store(t + 4, `bi * 256u + offB + ${t}u`, vB(t)));
    return [head, ...vals].join('\n');
  }
  if (kind === 'q8_0') {
    // Task 6450: the 272-byte super-block is word-aligned, but each 34-byte
    // sub-block makes the lane's data start either 0 or 2 mod 4 (`dodd`/`qodd`
    // are bit 1 of the byte offset). The f16 scale costs one word (its 2 bytes
    // land wholly in the low or high half), and the two packed int8 words share
    // their middle word: three coalesced `w_buf[...]` loads (qa/qb/qc) cover
    // qw0..qw1 with a shift/mask on the 2-mod-4 phase. No rd_* helper calls.
    const head = /* wgsl */ `let base = row_off + bi * 272u;
let dbo = base + q8s * 34u;
let dw = w_buf[dbo >> 2u];
let dodd = (dbo & 2u) != 0u;
let dq = unpack2x16float(select(dw & 0xffffu, dw >> 16u, dodd)).x;
let qbo = base + q8w + 2u;
let qwi = qbo >> 2u;
let qodd = (qbo & 2u) != 0u;
let qa = w_buf[qwi];
let qb = w_buf[qwi + 1u];
let qc = w_buf[qwi + 2u];
let qw0 = select(qa, (qa >> 16u) | (qb << 16u), qodd);
let qw1 = select(qb, (qb >> 16u) | (qc << 16u), qodd);`;
    const s8 = (t, q) => `f32(i32(${q} << ${(3 - t) * 8}u) >> 24)`;
    const vals = [];
    for (let t = 0; t < 4; t++) vals.push(store(t, `bi * 256u + q8x + ${t}u`, `dq * ${s8(t, 'qw0')}`));
    for (let t = 0; t < 4; t++) vals.push(store(t + 4, `bi * 256u + q8x + ${4 + t}u`, `dq * ${s8(t, 'qw1')}`));
    return [head, ...vals].join('\n');
  }
  // f32: 8 floats per lane as two aligned vec4<f32> word loads (matching the
  // task 6385 cached f32 body). `col0` is the lane's 8-column base; the caller
  // strides it by 256 (32 lanes * 8) per tile so the full row is covered.
  {
    const w = (o) => `bitcast<f32>(w_buf[woff + ${o}u])`;
    const head = /* wgsl */ `let woff = row * cols + col0;
let w4a = vec4<f32>(${w('0')}, ${w('1')}, ${w('2')}, ${w('3')});
let w4b = vec4<f32>(${w('4')}, ${w('5')}, ${w('6')}, ${w('7')});`;
    const comps = ['x', 'y', 'z', 'w'];
    const vals = [];
    for (let i = 0; i < 4; i++) vals.push(store(i, `col0 + ${i}u`, `w4a.${comps[i]}`));
    for (let i = 0; i < 4; i++) vals.push(store(i + 4, `col0 + ${4 + i}u`, `w4b.${comps[i]}`));
    return [head, ...vals].join('\n');
  }
}

const EMBED_HOIST = {
  q4k: emitCachedLaneHoist('q4k'),
  q5k: emitCachedLaneHoist('q5k'),
  q6k: emitCachedLaneHoist('q6k'),
  q8_0: emitCachedLaneHoist('q8_0'),
  // Task 6405: f32 now uses the same 8-floats-per-lane lane base (f32x = tid*8)
  // as the cached f32 super-block, driving the two-vec4 word path.
  f32: emitCachedLaneHoist('f32'),
};

// Probe surface for CPU tests: the hoisted lane prelude plus one per-block body
// that stores into `acc[0..N)`. Evaluating the emitted text (not a hand-written
// mirror) proves the shader's lane/column mapping and dequant math stay exact.
// Task 6485: ONE shared per-step header uniform carries every per-token scalar
// (RoPE position, repeat-penalty history length, decode token id) and is
// refreshed with a single queue.writeBuffer per encode step. full_prep and
// full_attn bind it as their params uniform (a 32-byte prefix carrying the
// static model dims after the three per-token words), and penalty_tokens /
// embed_lookup bind the 16-byte prefix. A steady decode token therefore issues
// exactly one header write (plus the delta-only history append) instead of a
// burst of small per-buffer uniform writes.
export const WGSL_STEP_HDR = /* wgsl */ `struct StepHdr {
  base_pos: u32,
  hist_len: u32,
  token: u32,
  _p0: u32,
}
`;

export function buildEmbedLookupProbe(kind) {
  return {
    hoist: EMBED_HOIST[kind] || '',
    body: emitEmbedBlock(kind, (i, _c, v) => `accE[${i}] = ${v};`),
  };
}

export function buildEmbedLookupWgsl(kind) {
  const hoist = EMBED_HOIST[kind] || '';
  const body = emitEmbedBlock(kind, (i, c, v) => `out_buf[tok * cols + ${c}] = ${v};`);
  let loop;
  if (kind === 'f32') {
    // 8 floats per lane as two vec4 word loads. 32 lanes cover 256 columns per
    // tile (stride 256); a scalar tail keeps `cols % 8 != 0` exact.
    loop = /* wgsl */ `let n_vec = cols >> 3u;
${hoist}
for (var col0: u32 = f32x; col0 < (n_vec << 3u); col0 = col0 + 256u) {
${body}
}
for (var c: u32 = (n_vec << 3u) + tid; c < cols; c = c + 32u) {
  out_buf[tok * cols + c] = bitcast<f32>(w_buf[row * cols + c]);
}`;
  } else if (kind === 'q8_0') {
    // 256-column tiles of eight 34-byte blocks; a scalar 32-element tail keeps
    // cols % 256 != 0 correct (rare, but never silently mis-strided).
    loop = /* wgsl */ `let n_tiles = cols >> 8u;
let row_off = row * ((cols >> 5u) * 34u);
${hoist}
for (var bi: u32 = 0u; bi < n_tiles; bi = bi + 1u) {
${body}
}
let tail_blocks = (cols >> 5u) - (n_tiles << 3u);
for (var tb: u32 = 0u; tb < tail_blocks; tb = tb + 1u) {
  let tb_base = row_off + ((n_tiles << 3u) + tb) * 34u;
  let tb_dq = rd_f16(tb_base);
  let tb_qb = rd_u8(tb_base + 2u + tid);
  out_buf[tok * cols + (n_tiles << 8u) + tb * 32u + tid] = tb_dq * f32(select(i32(tb_qb), i32(tb_qb) - 256, tb_qb >= 128u));
}`;
  } else {
    const { bytes } = QUANT_BLOCKS[kind];
    loop = /* wgsl */ `let n_blocks = cols >> 8u;
let row_off = row * n_blocks * ${bytes}u;
${hoist}
for (var bi: u32 = 0u; bi < n_blocks; bi = bi + 1u) {
${body}
}`;
  }
  return /* wgsl */ `struct EmbedParams {
  chunk_row_base: u32,
  chunk_rows: u32,
  cols: u32,
  m: u32,
};
${WGSL_STEP_HDR}
@group(0) @binding(0) var<storage, read> w_buf: array<u32>;
@group(0) @binding(1) var<storage, read> tok_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<uniform> params: EmbedParams;
@group(0) @binding(4) var<uniform> step: StepHdr;
${emitLoaders('', 'w_buf')}
@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.x & 31u;
  let ry = lid.x >> 5u;
  let tok = wid.x * 4u + ry;
  if (tok >= params.m) {
    return;
  }
  // Task 6485: a single-token decode reads the token id from the shared step
  // header (written once per token) instead of a per-token tok_buf upload.
  let id = select(tok_buf[tok], step.token, params.m == 1u);
  if (id < params.chunk_row_base) {
    return;
  }
  if (id >= params.chunk_row_base + params.chunk_rows) {
    return;
  }
  let row = id - params.chunk_row_base;
  let cols = params.cols;
${loop}
}
`;
}

// ---------------------------------------------------------------------------
// 1a4. Fused embed_lookup + layer-0 attn_norm (`embed_norm`) ----------------
//
// Task 6620: the tied-embedding GPU lookup used to dequantize the M token rows
// straight into `scratch.x` (global memory) and the very next dispatch (layer 0's
// `attn_norm`) immediately read that whole row back to compute the RMSNorm into
// `scratch.xn`. That pair costs 2 dispatches and 1 redundant full-hidden global
// read per decode token / prefill chunk.
//
// `embed_norm` keeps the exact same per-token dequant body (same lane -> column
// map, same aligned word loads, byte-identical values) but stages each
// dequantized row in workgroup memory (`xrow`, <= 14 KiB) while it writes it to
// `x`, then reduces the staged row (128-lane tree) and writes `xn` in the SAME
// workgroup. Result: 1 dispatch instead of 2 and no second global read of the
// hidden row, for both M == 1 decode and M > 1 prefill chunks.
//
// Grid: one workgroup per token (`wid.x == tok`), because a workgroup must own a
// whole row for the staged RMSNorm. The chunk-range guard is identical to the
// lookup kernel's, so the K head-chunk dispatches cover the vocabulary with no
// overlap and only the chunk owning a token's row writes its `x`/`xn`.
// Bindings: 5 storage buffers (w_buf / tok_buf / x_buf / xn_buf / w_norm) plus
// the params + step uniforms -- inside the <= 8 storage-binding budget.
export const EMBED_NORM_STAGE_MAX = 3584; // 14 KiB of row staging
export const EMBED_NORM_WG = 128; // lanes (32 dequant + 128-lane reduction tree)
export const EMBED_NORM_RED_LANES = 128;

// Whether the fused kernel can run for this activation width / quant type: the
// dequant tiling rules are the lookup kernel's, plus the row must fit the fixed
// workgroup staging budget.
export function embedNormSupported({ E, ty } = {}) {
  if (!embedLookupSupported({ E, ty })) return false;
  if (!(E > 0) || E > EMBED_NORM_STAGE_MAX) return false;
  return true;
}

// Probe surface for CPU tests: the same hoisted lane prelude + per-block body as
// buildEmbedLookupProbe, so a test can evaluate the emitted dequant text and
// prove the fused kernel's values are byte-identical to the lookup kernel's.
export function buildEmbedNormProbe(kind) {
  return {
    hoist: EMBED_HOIST[kind] || '',
    body: emitEmbedBlock(kind, (i, _c, v) => `accE[${i}] = ${v};`),
  };
}

export function buildEmbedNormWgsl(kind) {
  const hoist = EMBED_HOIST[kind] || '';
  // Every dequantized value lands in BOTH the global hidden row (`x_buf`) and the
  // workgroup staging row (`xrow`) from one register, so the norm pass never
  // re-reads the row from global memory and the dequant math is evaluated once.
  const body = emitEmbedBlock(kind, (i, c, v) => {
    return `let v${i} = ${v};\n    x_buf[tok * cols + ${c}] = v${i};\n    xrow[${c}] = v${i};`;
  });
  let loop;
  if (kind === 'f32') {
    loop = /* wgsl */ `let n_vec = cols >> 3u;
${hoist}
for (var col0: u32 = f32x; col0 < (n_vec << 3u); col0 = col0 + 256u) {
${body}
}
for (var c: u32 = (n_vec << 3u) + tid; c < cols; c = c + 32u) {
  let tv = bitcast<f32>(w_buf[row * cols + c]);
  x_buf[tok * cols + c] = tv;
  xrow[c] = tv;
}`;
  } else if (kind === 'q8_0') {
    loop = /* wgsl */ `let n_tiles = cols >> 8u;
let row_off = row * ((cols >> 5u) * 34u);
${hoist}
for (var bi: u32 = 0u; bi < n_tiles; bi = bi + 1u) {
${body}
}
let tail_blocks = (cols >> 5u) - (n_tiles << 3u);
for (var tb: u32 = 0u; tb < tail_blocks; tb = tb + 1u) {
  let tb_base = row_off + ((n_tiles << 3u) + tb) * 34u;
  let tb_dq = rd_f16(tb_base);
  let tb_qb = rd_u8(tb_base + 2u + tid);
  let tv = tb_dq * f32(select(i32(tb_qb), i32(tb_qb) - 256, tb_qb >= 128u));
  let tcol = (n_tiles << 8u) + tb * 32u + tid;
  x_buf[tok * cols + tcol] = tv;
  xrow[tcol] = tv;
}`;
  } else {
    const { bytes } = QUANT_BLOCKS[kind];
    loop = /* wgsl */ `let n_blocks = cols >> 8u;
let row_off = row * n_blocks * ${bytes}u;
${hoist}
for (var bi: u32 = 0u; bi < n_blocks; bi = bi + 1u) {
${body}
}`;
  }
  return /* wgsl */ `struct EmbedNormParams {
  chunk_row_base: u32,
  chunk_rows: u32,
  cols: u32,
  m: u32,
  eps: f32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};
${WGSL_STEP_HDR}
@group(0) @binding(0) var<storage, read> w_buf: array<u32>;
@group(0) @binding(1) var<storage, read> tok_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> xn_buf: array<f32>;
@group(0) @binding(4) var<storage, read> w_norm: array<f32>;
@group(0) @binding(5) var<uniform> params: EmbedNormParams;
@group(0) @binding(6) var<uniform> step: StepHdr;
${emitLoaders('', 'w_buf')}
var<workgroup> xrow: array<f32, ${EMBED_NORM_STAGE_MAX}>;
var<workgroup> red: array<f32, ${EMBED_NORM_RED_LANES}>;

@compute @workgroup_size(${EMBED_NORM_WG}, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  // One workgroup per token: lanes 0..31 own the 256-column dequant tiles (the
  // lookup kernel's exact 32-lane map), all 128 lanes share the RMS reduction.
  let tid = lid.x & 31u;
  let tok = wid.x;
  if (tok >= params.m) {
    return;
  }
  // Task 6485: a single-token decode reads the token id from the shared step
  // header (written once per token) instead of a per-token tok_buf upload.
  let id = select(tok_buf[tok], step.token, params.m == 1u);
  if (id < params.chunk_row_base) {
    return;
  }
  if (id >= params.chunk_row_base + params.chunk_rows) {
    return;
  }
  let row = id - params.chunk_row_base;
  let cols = params.cols;
  var ss: f32 = 0.0;
  if (lid.x < 32u) {
${loop}
  }
  workgroupBarrier();
  // RMS sum over the staged row: vec4 groups plus an exact scalar tail.
  let nvec = cols >> 2u;
  let tail = nvec << 2u;
  for (var rv: u32 = lid.x; rv < nvec; rv = rv + ${EMBED_NORM_RED_LANES}u) {
    let i = rv << 2u;
    let q4 = vec4<f32>(xrow[i], xrow[i + 1u], xrow[i + 2u], xrow[i + 3u]);
    ss = ss + dot(q4, q4);
  }
  for (var ri: u32 = tail + lid.x; ri < cols; ri = ri + ${EMBED_NORM_RED_LANES}u) {
    let tv = xrow[ri];
    ss = ss + tv * tv;
  }
  // 128-lane barrier tree over the per-lane partial sums. NOTE: tid above is
  // the MASKED dequant lane (lid.x & 31); the reduction must use the full lane
  // id, so every index here is lid.x (one slot per lane, 64/32/.../1 stages).
  red[lid.x] = ss;
  workgroupBarrier();
  {
    var rstride: u32 = ${EMBED_NORM_RED_LANES >> 1}u;
    while (rstride > 0u) {
      if (lid.x < rstride) { red[lid.x] = red[lid.x] + red[lid.x + rstride]; }
      workgroupBarrier();
      rstride = rstride >> 1u;
    }
  }
  let inv = inverseSqrt(red[0] / f32(cols) + params.eps);
  // Normalized write: the row comes from shared memory (no second global read),
  // the per-column norm weight is read once per lane group.
  for (var wv: u32 = lid.x; wv < nvec; wv = wv + ${EMBED_NORM_RED_LANES}u) {
    let i = wv << 2u;
    let q4 = vec4<f32>(xrow[i], xrow[i + 1u], xrow[i + 2u], xrow[i + 3u]);
    let w4 = vec4<f32>(w_norm[i], w_norm[i + 1u], w_norm[i + 2u], w_norm[i + 3u]);
    let y4 = q4 * inv * w4;
    let q = tok * cols + i;
    xn_buf[q] = y4.x;
    xn_buf[q + 1u] = y4.y;
    xn_buf[q + 2u] = y4.z;
    xn_buf[q + 3u] = y4.w;
  }
  for (var wi: u32 = tail + lid.x; wi < cols; wi = wi + ${EMBED_NORM_RED_LANES}u) {
    xn_buf[tok * cols + wi] = xrow[wi] * inv * w_norm[wi];
  }
}
`;
}

// ---------------------------------------------------------------------------
// Packed multi-output matmul: several same-quant projections that share the exact
// same input activation vector (`scratch.xn`) are concatenated into ONE weight
// buffer and computed in ONE dispatch. Each projection writes to its own
// 256-byte-aligned sub-range of a single contiguous output buffer, so downstream
// kernels (gdnConv / gdnStep / fullPrep) keep their natural [M, rows] stride and
// bind only a sliced view of the packed buffer. This removes the 3x-4x redundant
// `scratch.xn` re-reads and the dispatch/barrier overhead of tiny grids (e.g. the
// 16-row ssm_beta / ssm_alpha projections).
// ---------------------------------------------------------------------------

export function alignUp(n, align) {
  const a = align | 0;
  if (a <= 1) return n;
  return Math.ceil(n / a) * a;
}

// Every packed multi-output kernel (batched `buildPackedMatmulWgsl` and the
// single-token decode `buildDecodePackedMatmulWgsl`) resolves a global output row
// through a FOUR-entry region table (`params.rs0/rn0/ob0` .. `rs3/rn3/ob3`), so a
// packed group can never hold more than four projections. Both planners below
// enforce this cap; a fifth same-quant tensor starts a new group instead of
// silently writing past the region table.
export const MAX_PACKED_REGIONS = 4;

// Decide whether a set of input-sharing projections can be packed. Returns a
// pure layout description (no GPU objects) so it can be unit-tested on CPU.
//   specs: [{ name, ty, rows, cols, bytes }]
// Falls back (fused:false) when fewer than two projections share a quant type /
// column count, when the list exceeds the four-entry region table, or when the
// concatenated weight bytes would exceed `maxBytes`
// (104 MiB by default, below WebGPU's 128 MiB maxStorageBufferBindingSize).
export function planProjectionFusion(specs, opts = {}) {
  const maxBytes = opts.maxBytes != null ? opts.maxBytes : 104 * 1024 * 1024;
  const align = opts.align != null ? opts.align : 256;
  const batchCap = opts.batchCap != null ? opts.batchCap : 1;
  const maxRegions = opts.maxRegions != null ? opts.maxRegions : MAX_PACKED_REGIONS;
  const list = (specs || []).filter(Boolean);
  if (list.length < 2) return { fused: false, reason: 'too-few' };
  if (list.length > maxRegions) return { fused: false, reason: 'too-many-regions' };
  const ty = list[0].ty;
  const cols = list[0].cols;
  for (const s of list) {
    if (s.ty !== ty) return { fused: false, reason: 'mixed-quant' };
    if (s.cols !== cols) return { fused: false, reason: 'mixed-cols' };
  }
  let totalWeightBytes = 0;
  for (const s of list) totalWeightBytes += s.bytes;
  if (totalWeightBytes > maxBytes) return { fused: false, reason: 'too-large' };
  const regions = [];
  let cursor = 0;
  let rowStart = 0;
  for (const s of list) {
    const regionBytes = batchCap * s.rows * 4;
    const outOffsetBytes = alignUp(cursor, align);
    regions.push({ name: s.name, rowStart, rows: s.rows, outOffsetBytes, regionBytes });
    cursor = outOffsetBytes + regionBytes;
    rowStart += s.rows;
  }
  return {
    fused: true,
    ty,
    cols,
    rowsTotal: rowStart,
    totalWeightBytes,
    regions,
    outBytes: alignUp(cursor, align),
  };
}

// Group input-sharing projections into the minimal set of same-quant packed
// groups. Unlike planProjectionFusion (all-or-nothing on the whole list), this
// partitions by (ty, cols) so a mixed-quant layer like q(Q5_K), k(Q5_K), v(Q6_K)
// becomes two dispatches: one packed q+k and one regular v matvec, instead of
// three separate dispatches that re-read `scratch.xn` three times. Each returned
// group carries its own pure layout (region offsets re-aligned from 0) so a
// packed group writes into a dedicated output buffer with the same 256-byte
// region alignment as a standalone packed plan.
//   specs: [{ name, ty, rows, cols, bytes }] in natural (q,k,v / qkv,gate,...) order.
// Returns { groups: [...], dispatches } where each group is
//   { ty, cols, fused, single, specs, plan|null, outBytes, totalWeightBytes }.
// A group with >= 2 tensors packs (fused:true); a lone tensor is a regular
// matvec (fused:false, single:true, plan:null). Groups that would exceed the
// per-buffer weight cap are split contiguously so no packed buffer is oversized.
export function planGroupedProjectionFusion(specs, opts = {}) {
  const maxBytes = opts.maxBytes != null ? opts.maxBytes : 104 * 1024 * 1024;
  const align = opts.align != null ? opts.align : 256;
  const batchCap = opts.batchCap != null ? opts.batchCap : 1;
  const maxRegions = opts.maxRegions != null ? opts.maxRegions : MAX_PACKED_REGIONS;
  const list = (specs || []).filter(Boolean);
  // Stable partition preserving input order by (quant type, column count).
  const partitions = [];
  const byKey = new Map();
  for (const s of list) {
    const key = `${s.ty}:${s.cols}`;
    let part = byKey.get(key);
    if (!part) {
      part = { ty: s.ty, cols: s.cols, specs: [] };
      byKey.set(key, part);
      partitions.push(part);
    }
    part.specs.push(s);
  }
  const groups = [];
  let dispatches = 0;
  for (const part of partitions) {
    let chunk = [];
    let chunkBytes = 0;
    const flush = () => {
      if (!chunk.length) return;
      const plan = planProjectionFusion(chunk, { maxBytes, align, batchCap });
      const fused = plan.fused === true;
      groups.push({
        ty: part.ty,
        cols: part.cols,
        fused,
        single: !fused,
        specs: chunk,
        plan: fused ? plan : null,
        outBytes: fused ? plan.outBytes : 0,
        totalWeightBytes: chunk.reduce((a, s) => a + s.bytes, 0),
      });
      dispatches += fused ? 1 : chunk.length;
      chunk = [];
      chunkBytes = 0;
    };
    for (const s of part.specs) {
      // A packed group may hold at most `maxRegions` projections (the WGSL region
      // table has four entries), so a fifth same-quant tensor starts a new group.
      if (chunk.length && (chunkBytes + s.bytes > maxBytes || chunk.length >= maxRegions)) flush();
      chunk.push(s);
      chunkBytes += s.bytes;
    }
    flush();
  }
  return { groups, dispatches };
}

// Build a packed multi-output matmul for one quant type. The weight buffer is the
// row-major concatenation of every packed tensor; the epilogue maps a global row
// back to (projection, local row) and writes to the matching aligned sub-range.
export function buildPackedMatmulWgsl(quantKind, opts = {}) {
  const layout = QUANT_LAYOUT[quantKind] || QUANT_LAYOUT.f32;
  const cached = !!layout.cachedX;
  const f16 = !!opts.shaderF16;
  // Runtime-guarded 1D subgroups: only a fixed 16/32-lane subgroup is safe
  // (32 lanes per output row), and the shader re-checks `subgroup_size` at
  // runtime so a dynamic sg_size can never mix two rows in one subgroupAdd.
  const sgMode = opts.subgroups
    ? chooseSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode === 'subgroup16' || sgMode === 'subgroup32';
  // Optional shader-f16 staging: the cached activation tile `xs_tile` becomes
  // `array<f16, tileM*256>` (2 KiB instead of 4 KiB at tileM = 8) with a
  // clamp-guarded cast, so out-of-range activations saturate to the finite f16
  // max instead of Inf; the reads widen back to f32 before the dot product,
  // keeping accumulation exact.
  // Ping-pong double-buffered prefill staging (task 6295, constant-bank unroll
  // in task 6415): resolved once `tileM` is known. `xStageFor(prefix)` reads the
  // staged tile through a compile-time constant LDS base (`''` = bank 0,
  // `<tileM*256>u + ` = bank 1) so the 2-block unrolled loop folds every
  // activation index; there is no runtime `bank` offset any more.
  let pingPong = false;
  const xStageFor = (prefix) => (e, t) => {
    // Task 6545: `t` is the hoisted per-token tile byte offset (`toff`), not a
    // raw token index, so the 8 activation reads of a block share ONE `t * 256u`
    // multiply instead of recomputing it per element.
    const idx = t === undefined ? e : `${t} + (${e})`;
    const ref = prefix ? `${prefix}${idx}` : idx;
    return f16 ? `f32(xs_tile[${ref}])` : `xs_tile[${ref}]`;
  };

  // FOUR rows per lane (task 6250): the 128-lane 1D workgroup covers 16 output
  // rows per dispatch (row0 = ry, row1 = ry+4, row2 = ry+8, row3 = ry+12), so
  // every staged activation vec4 pair is reused across four weight rows and wgX
  // drops to ceil(rowsTotal / 16). Each row resolves its own packed output
  // region through the params region table, so one workgroup can straddle up to
  // four regions cleanly (rows 15/16, 31/32, ... of the packed buffer).
  const tileM = resolvePrefillTileM(opts);
  pingPong = cached && prefillXsPingPongFits({ tileM, f16, useSg });
  const stageExpr = (biVar) => f16
    ? emitF16Stage(`x_buf[tok * cols + ${biVar} * 256u + (lt & 255u)]`)
    : `x_buf[tok * cols + ${biVar} * 256u + (lt & 255u)]`;
  // Task 6415: the cached tile body is built per bank prefix so the activation
  // read folds to a compile-time constant LDS base inside the unrolled loop.
  const buildBody = cached
    ? (prefix, biVar) => emitCachedTile4(quantKind, xStageFor(prefix), tileM, biVar)
    : () => '';
  // Task 6390: f32 (like q8_0) keeps a live uncached fallback for hidden sizes
  // that are not a multiple of the 256-column super-block.
  const needsFallback = quantKind === 'q8_0' || quantKind === 'f32';
  const uncachedBodies = !cached || needsFallback
    ? MATMUL4_ROWS.map((r) =>
        emitUncachedBody(quantKind, r.sfx, r.acc, (e, mi) => `x_buf[${mi} * cols + ${e}]`, 'w_buf', {
          rowVar: r.row,
        }),
      )
    : [];

  const cachedLoop = emitPrefillCachedLoop({
    quantKind,
    layout,
    tileM,
    buildBody,
    pingPong,
    stageExpr,
  });
  const uncachedLoop = MATMUL4_ROWS.map(
    (r, k) => /* wgsl */ `  if (${r.row} < rows) {
${uncachedBodies[k]}
  }`,
  ).join('\n');
  const loop = !cached
    ? uncachedLoop
    : needsFallback
      ? /* wgsl */ `  if ((cols & 255u) == 0u) {
${cachedLoop}
  } else {
${uncachedLoop}
  }`
      : cachedLoop;

  // Resolve which packed projection a global row belongs to, then write the
  // reduced sum into that projection's aligned sub-range (token-major stride).
  // Called once per row, so any of the four rows may land in different regions.
  const writeTarget = (rowVar, sumExpr, sfx) => /* wgsl */ `
      var wbase${sfx}: u32 = 0u;
      var wrow${sfx}: u32 = 0u;
      var worows${sfx}: u32 = 0u;
      if (${rowVar} >= params.rs0 && ${rowVar} < params.rs0 + params.rn0) {
        wbase${sfx} = params.ob0; wrow${sfx} = ${rowVar} - params.rs0; worows${sfx} = params.rn0;
      } else if (${rowVar} >= params.rs1 && ${rowVar} < params.rs1 + params.rn1) {
        wbase${sfx} = params.ob1; wrow${sfx} = ${rowVar} - params.rs1; worows${sfx} = params.rn1;
      } else if (${rowVar} >= params.rs2 && ${rowVar} < params.rs2 + params.rn2) {
        wbase${sfx} = params.ob2; wrow${sfx} = ${rowVar} - params.rs2; worows${sfx} = params.rn2;
      } else if (${rowVar} >= params.rs3 && ${rowVar} < params.rs3 + params.rn3) {
        wbase${sfx} = params.ob3; wrow${sfx} = ${rowVar} - params.rs3; worows${sfx} = params.rn3;
      }
      y_buf[wbase${sfx} + mi * worows${sfx} + wrow${sfx}] = ${sumExpr};`;

  // The barrier tree reduces down to two lanes per row (st > 1u) and the tid==0
  // write adds smem[idx] + smem[idx + 1u]; running st > 0u would already fold all
  // 32 lanes and the extra +smem[idx+1u] would double-count the odd lanes.
  const reduce = emitReduce4(useSg, (r, sumExpr, k) => writeTarget(r.row, sumExpr, `${k}`));
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, f16 && cached);

  return /* wgsl */ `${enable}${matmulStructs()}
struct PackedMatmulParams {
  rows: u32,
  cols: u32,
  rs0: u32,
  rn0: u32,
  ob0: u32,
  rs1: u32,
  rn1: u32,
  ob1: u32,
  rs2: u32,
  rn2: u32,
  ob2: u32,
  rs3: u32,
  rn3: u32,
  ob3: u32,
  _p0: u32,
  _p1: u32,
}
@group(0) @binding(0) var<storage, read> w_buf: array<u32>;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(3) var<uniform> params: PackedMatmulParams;
@group(0) @binding(4) var<uniform> batch: BatchParams;
${emitLoaders('', 'w_buf')}
var<workgroup> smem: array<f32, 512>;${useSg ? `\nvar<workgroup> part: array<f32, 32>;` : ''}${cached ? `\nvar<workgroup> xs_tile: array<${f16 ? 'f16' : 'f32'}, ${tileM * 256 * (pingPong ? 2 : 1)}>;` : ''}

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  // 1D workgroup: 4 contiguous 32-lane row segments (ry 0..3); four rows per
  // lane cover row0 = wid.x*16 + ry, row1 = row0+4, row2 = row0+8, row3 =
  // row0+12, so no subgroup spans two rows and each row maps to its own region.
  let tid = lid.x & 31u;
  let ry = lid.x >> 5u;
  let row0 = wid.x * 16u + ry;
  let row1 = row0 + 4u;
  let row2 = row0 + 8u;
  let row3 = row0 + 12u;
  let rows = params.rows;
  let cols = params.cols;
  var acc: array<f32, 16>;
  var acc2: array<f32, 16>;
  var acc3: array<f32, 16>;
  var acc4: array<f32, 16>;
  for (var zi: u32 = 0u; zi < 16u; zi = zi + 1u) {
    acc[zi] = 0.0;
    acc2[zi] = 0.0;
    acc3[zi] = 0.0;
    acc4[zi] = 0.0;
  }
${loop}
${reduce}
}
`;
}

// Fused ffn_gate + ffn_up + swiglu: one dispatch computes both projections from
// the same activations and writes silu(gate) * up straight into the ffn output,
// eliminating the ffnUp global round-trip and two dispatches per layer. Only
// valid when gate and up share one quant type (dual weight bindings 0 and 1).
export function buildFusedSwiGLUWgsl(quantKind, opts = {}) {
  const layout = QUANT_LAYOUT[quantKind] || QUANT_LAYOUT.f32;
  const cached = !!layout.cachedX;
  const f16 = !!opts.shaderF16;
  const sgMode = opts.subgroups
    ? chooseSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode === 'subgroup16' || sgMode === 'subgroup32';
  // Optional shader-f16 activation staging (see buildMatmulWgsl): `xs_tile`
  // halves and reads widen back to f32 so the f32 accumulators stay exact.
  // Ping-pong double-buffered prefill staging (task 6295, constant-bank unroll
  // in task 6415): resolved once `tileM` is known. `xStageFor(prefix)` reads the
  // staged tile through a compile-time constant LDS base (`''` = bank 0,
  // `<tileM*256>u + ` = bank 1) so the 2-block unrolled loop folds every
  // activation index; there is no runtime `bank` offset any more.
  let pingPong = false;
  const xStageFor = (prefix) => (e, t) => {
    // Task 6545: `t` is the hoisted per-token tile byte offset (`toff`), not a
    // raw token index, so the 8 activation reads of a block share ONE `t * 256u`
    // multiply instead of recomputing it per element.
    const idx = t === undefined ? e : `${t} + (${e})`;
    const ref = prefix ? `${prefix}${idx}` : idx;
    return f16 ? `f32(xs_tile[${ref}])` : `xs_tile[${ref}]`;
  };
  // Task 6265: FOUR rows per lane. The 128-lane 1D workgroup covers 16 output
  // rows (row0 = ry, row1 = ry+4, row2 = ry+8, row3 = ry+12), so one staged
  // activation vec4 pair is reused across all four rows of BOTH the gate and up
  // projections in a single token loop, and wgX halves to ceil(rows/16) on both
  // the mobile (M = 4, one tile) and desktop (M = 16) chunks. `tileM` is capped
  // at 4 to keep the eight live accumulators from spilling.
  const tileM = resolveFusedTileM(opts);
  pingPong = cached && prefillXsPingPongFits({ tileM, f16, useSg });
  // Task 6390: f32 (like q8_0) keeps a live uncached fallback for hidden sizes
  // that are not a multiple of the 256-column super-block.
  const needsFallback = quantKind === 'q8_0' || quantKind === 'f32';
  const stageExpr = (biVar) => f16
    ? emitF16Stage(`x_buf[tok * cols + ${biVar} * 256u + (lt & 255u)]`)
    : `x_buf[tok * cols + ${biVar} * 256u + (lt & 255u)]`;
  // Task 6415: the fused tile body is built per bank prefix so the activation
  // read folds to a compile-time constant LDS base inside the unrolled loop.
  const buildBody = cached
    ? (prefix, biVar) => emitFusedTile8(quantKind, xStageFor(prefix), tileM, biVar)
    : () => '';
  const uncachedBodies = !cached || needsFallback
    ? FUSED_ROWS.map((r) =>
        emitUncachedBody(
          quantKind,
          r.sfx,
          r.acc,
          (e, mi) => `x_buf[${mi} * cols + ${e}]`,
          r.acc.startsWith('accG') ? 'w_gate' : 'w_up',
          { rowVar: r.row, loaderSfx: r.loader },
        ),
      )
    : [];

  const cachedLoop = emitPrefillCachedLoop({
    quantKind,
    layout,
    tileM,
    buildBody,
    pingPong,
    stageExpr,
  });
  const uncachedLoop = ['row0', 'row1', 'row2', 'row3']
    .map((rv, i) => /* wgsl */ `  if (${rv} < rows) {
${uncachedBodies[i]}
${uncachedBodies[i + 4]}
  }`)
    .join('\n');
  const loop = !cached
    ? uncachedLoop
    : needsFallback
      ? /* wgsl */ `  if ((cols & 255u) == 0u) {
${cachedLoop}
  } else {
${uncachedLoop}
  }`
      : cachedLoop;

  // Two-pass reduction: row0/row1 then row2/row3, reusing `smem`/`smem2` (and
  // `part`) so workgroup memory stays at two 256-float buffers in every variant.
  const reduce = useSg
    ? emitFusedSubgroupReducePair('accG', 'accU', 'accG2', 'accU2', 'row0', 'row1', 'A') +
      emitFusedSubgroupReducePair('accG3', 'accU3', 'accG4', 'accU4', 'row2', 'row3', 'B')
    : emitFusedBarrierReducePair('accG', 'accU', 'accG2', 'accU2', 'row0', 'row1', 'A') +
      emitFusedBarrierReducePair('accG3', 'accU3', 'accG4', 'accU4', 'row2', 'row3', 'B');
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, f16 && cached);

  return /* wgsl */ `${enable}${matmulStructs()}
${WGSL_MATH}
@group(0) @binding(0) var<storage, read> w_gate: array<u32>;
@group(0) @binding(1) var<storage, read> w_up: array<u32>;
@group(0) @binding(2) var<storage, read> x_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(4) var<uniform> params: MatmulParams;
@group(0) @binding(5) var<uniform> batch: BatchParams;
${emitLoaders('G', 'w_gate')}
${emitLoaders('U', 'w_up')}
var<workgroup> smem: array<f32, 256>;
var<workgroup> smem2: array<f32, 256>;${useSg ? `\nvar<workgroup> part: array<f32, 32>;` : ''}${cached ? `\nvar<workgroup> xs_tile: array<${f16 ? 'f16' : 'f32'}, ${tileM * 256 * (pingPong ? 2 : 1)}>;` : ''}

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  // 1D workgroup: 4 contiguous 32-lane row segments; four rows per lane span
  // ry + 0/4/8/12, so a subgroup never spans two rows (see
  // emitFusedSubgroupReducePair / selectSubgroupCombineMode).
  let tid = lid.x & 31u;
  let ry = lid.x >> 5u;
  let row0 = wid.x * 16u + ry;
  let row1 = row0 + 4u;
  let row2 = row0 + 8u;
  let row3 = row0 + 12u;
  let rows = params.rows;
  let cols = params.cols;
  var accG: array<f32, 16>;
  var accU: array<f32, 16>;
  var accG2: array<f32, 16>;
  var accU2: array<f32, 16>;
  var accG3: array<f32, 16>;
  var accU3: array<f32, 16>;
  var accG4: array<f32, 16>;
  var accU4: array<f32, 16>;
  for (var zi: u32 = 0u; zi < 16u; zi = zi + 1u) {
    accG[zi] = 0.0;
    accU[zi] = 0.0;
    accG2[zi] = 0.0;
    accU2[zi] = 0.0;
    accG3[zi] = 0.0;
    accU3[zi] = 0.0;
    accG4[zi] = 0.0;
    accU4[zi] = 0.0;
  }
${loop}
${reduce}
}
`;
}

// ---- 1a2. Specialised high-throughput lm_head shader --------------------------
//
// The lm_head projection dominates decode bandwidth: VOCAB (248,320) rows read
// against an E-wide activation. Because E (1024) fits entirely in workgroup
// shared memory, each workgroup cooperatively stages the whole `xn` vector once
// (x_smem, 8 KiB for E <= 2048) and reuses it across 32 output rows, so the
// activation is read from global memory exactly once per workgroup instead of
// once per row. Each workgroup also fuses the repeat penalty (via a compact
// token bitmap, preserving baseline semantics exactly) and a per-workgroup
// top-2 reduction into a tiny candidate buffer, so the second pass never touches
// the full 993 KiB logits tensor. If E > 2048 the engine falls back to the
// generic MatVec path.

export const LMHEAD_MAX_E = 2048;
// Eight rows per lane: the 256-lane 1D workgroup covers 64 output rows (ry,
// ry+8, ..., ry+56), so every activation vec4 staged in x_smem is reused across
// eight weight rows in registers and wgX drops to ceil(rows/64) -- half the
// launches, xs global loads and candidate-merge work of the old 32-row layout.
// Workgroup memory stays under 16 KiB: x_smem 8 KiB + red 4 KiB (two-pass
// reduction reuses the 32-row slot bank) + 64 candidate pairs 0.5 KiB + subgroup
// partials 0.5 KiB.
export const LMHEAD_ROWS_PER_LANE = 8;
export const LMHEAD_ROWS_PER_WG = 8 * LMHEAD_ROWS_PER_LANE;

// Workgroup counts for the 8-row-per-lane lm_head path and the 2-row-per-lane
// MatVec paths (exported for the dispatch-budget audit and tests). lm_head: 64
// rows/WG, MatVec: 8 rows/WG.
export function lmHeadWgCount(rows) {
  return Math.ceil(rows / LMHEAD_ROWS_PER_WG);
}
export function matvecWgCount(rows) {
  return Math.ceil(rows / MATVEC_ROWS_PER_WG);
}

// Static shader audit helpers (used by getPerfSummary and the CPU test gate).
export function countStorageBindings(src) {
  return (src.match(/@group\(0\)\s*@binding\(\d+\)/g) || []).length;
}
export function sumWorkgroupBytes(src) {
  // Single source of truth with the hygiene linter: counts arrays of scalars /
  // f16 / vec / atomic / matrices AND bare scalar workgroup variables.
  return wgslWorkgroupBytes(src);
}

// Whether the specialised lm_head shader can run for this activation width and
// quant type. E must fit in the fixed 2048-float workgroup staging buffer and be
// a whole number of quant blocks for the block-based formats.
export function lmHeadFusedSupported({ E, ty } = {}) {
  if (!(E > 0) || E > LMHEAD_MAX_E) return false;
  if (ty === GGML_Q4_K || ty === GGML_Q5_K || ty === GGML_Q6_K) return E % 256 === 0;
  if (ty === GGML_Q8_0) return E % 32 === 0;
  if (ty === GGML_F32) return true;
  return false;
}

// Whether the tied-embedding GPU lookup shader can dequantize rows straight out
// of the resident lm_head chunk buffers. Task 6335: this must use the SAME
// block-alignment rule as `lmHeadFusedSupported`, because the lookup shader
// walks whole 256-column K-quant tiles (or whole 32-element q8_0 blocks) with no
// partial-block tail -- an E that is not block-aligned would leave the tail
// columns of every embedding row unwritten (silent zeros), so it must fall back
// to the WASM `denno_embed_row` path. The staging-width cap does NOT apply here:
// the lookup streams weights straight into `out_buf` and never stages the row,
// so an E wider than LMHEAD_MAX_E is still fine.
export function embedLookupSupported({ E, ty } = {}) {
  if (!(E > 0)) return false;
  if (ty === GGML_Q4_K || ty === GGML_Q5_K || ty === GGML_Q6_K) return E % 256 === 0;
  if (ty === GGML_Q8_0) return E % 32 === 0;
  if (ty === GGML_F32) return true;
  return false;
}

// Whether an UNTIED `token_embd` matrix can be streamed row-by-row from the OPFS
// file (`readTensorBytes`) and dequantised in JS, so a header-only slim load can
// generate without keeping the (potentially ~1 GB) embedding matrix resident in
// WASM linear memory. Supports the same quant families as the row dequantiser
// plus f16, which real Q5_K_M / Q8_0 checkpoints commonly use for embeddings.
export function embedRowStreamingSupported(manifest, nEmbd) {
  const emb = manifest && manifest.embed;
  if (!emb || !(emb.rows > 0) || !(emb.cols > 0)) return false;
  if (Number.isFinite(nEmbd) && nEmbd > 0 && emb.cols !== nEmbd) return false;
  if (!(emb.bytes >= emb.rows)) return false;
  const ty = emb.ty;
  if (ty === GGML_F32 || ty === 1 /* f16 */) return true;
  if (ty === GGML_Q4_K || ty === GGML_Q5_K || ty === GGML_Q6_K) return emb.cols % 256 === 0;
  if (ty === GGML_Q8_0) return emb.cols % 32 === 0;
  return false;
}

// Dequantise one embedding row (`raw`, exactly `cols` values worth of blocks) into
// `dst[0..cols]`. Handles f32/f16 directly and delegates the K-quant / q8_0 block
// layouts to the same reference dequantiser the WGSL kernels are validated
// against, so a streamed untied row is bit-identical to the resident path.
export function dequantEmbedRow(ty, raw, cols, dst) {
  const u8 = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
  if (ty === GGML_F32) {
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    for (let i = 0; i < cols; i++) dst[i] = dv.getFloat32(i * 4, true);
    return dst;
  }
  if (ty === 1) {
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    for (let i = 0; i < cols; i++) dst[i] = f16ToF32(dv.getUint16(i * 2, true));
    return dst;
  }
  const kind = TY_KIND[ty];
  const qb = QUANT_BLOCKS[kind];
  if (!qb) throw new Error('dequantEmbedRow: unsupported embed type ' + ty);
  for (let base = 0, col = 0; col < cols; base += qb.bytes, col += qb.cols) {
    const block = dequantBlockRef(kind, u8, base);
    dst.set(block, col);
  }
  return dst;
}

// Maximum byte size of a single lm_head weight chunk for the legacy fixed-cap
// planner. Kept at 104 MiB, below WebGPU's 128 MiB default
// `maxStorageBufferBindingSize`, so a plain (limit not raised) device can still
// bind every chunk.
export const LMHEAD_MAX_CHUNK_BYTES = 104 * 1024 * 1024;

// Adapter-aware head chunk cap (task 6300). On a desktop adapter whose
// `maxStorageBufferBindingSize` is 256 MiB - 1 GiB the lm_head (and the tied
// embedding matrix) can be bound as ONE storage buffer, collapsing the 2-4
// per-token head/embed dispatches to one. We never exceed 256 MiB so a 1 GiB
// limit still keeps a comfortable margin below `maxBufferSize`, and a mobile
// adapter stuck at 128 MiB automatically falls back to its own limit.
export const LMHEAD_HEAD_CAP_BYTES = 256 * 1024 * 1024;
// WebGPU defaults used when a caller (e.g. a CPU mock) omits the limits object.
const HEAD_DEFAULT_STORAGE_LIMIT = 128 * 1024 * 1024;
const HEAD_DEFAULT_BUFFER_LIMIT = 256 * 1024 * 1024;

// Partition `rows` lm_head rows into K >= 1 contiguous, row-aligned chunks
// bounded by the device's real memory limits and a 256 MiB safety cap. This is
// the adapter-aware successor to `planLmHeadChunks`: it derives the chunk size
// from `limits.maxStorageBufferBindingSize` / `limits.maxBufferSize` (defaulting
// to the WebGPU 128 MiB / 256 MiB defaults when omitted) and clamps by
// `opts.maxHeadChunkBytes` when supplied. Every non-final chunk's row count is
// aligned down to `LMHEAD_ROWS_PER_WG` (64 rows) so no partial lm_head workgroup
// straddles a chunk boundary; the final chunk holds the exact remainder.
// Pure/CPU-only so 1-chunk desktop and 2-chunk mobile plans are unit-testable
// without a GPU.
// Shared chunk geometry for the head planner: total rows, per-row byte stride
// and rows-per-chunk after every adapter cap is applied.
function headChunkGeometry(totalRows, rowBytes, limits = {}, opts = {}) {
  const total = Math.max(0, Math.floor(Number(totalRows) || 0));
  const rb = Math.max(1, Math.floor(Number(rowBytes) || 1));
  const lim = limits || {};
  const maxStorage = Math.max(rb, Math.floor(Number(lim.maxStorageBufferBindingSize) || HEAD_DEFAULT_STORAGE_LIMIT));
  const maxBuffer = Math.max(rb, Math.floor(Number(lim.maxBufferSize) || HEAD_DEFAULT_BUFFER_LIMIT));
  const override = opts && opts.maxHeadChunkBytes != null ? Number(opts.maxHeadChunkBytes) : NaN;
  const capBytes = Number.isFinite(override) && override > 0 ? Math.floor(override) : LMHEAD_HEAD_CAP_BYTES;
  const safeBytes = Math.max(rb, Math.min(maxStorage, maxBuffer, capBytes));
  let rowsPerChunk = Math.max(1, Math.floor(safeBytes / rb));
  if (rowsPerChunk >= LMHEAD_ROWS_PER_WG) {
    rowsPerChunk -= rowsPerChunk % LMHEAD_ROWS_PER_WG;
  }
  return { total, rb, rowsPerChunk };
}

export function planHeadChunks(totalRows, rowBytes, limits = {}, opts = {}) {
  const { total, rb, rowsPerChunk } = headChunkGeometry(totalRows, rowBytes, limits, opts);
  const chunks = [];
  for (let rowStart = 0; rowStart < total; rowStart += rowsPerChunk) {
    const n = Math.min(rowsPerChunk, total - rowStart);
    chunks.push({ rowStart, rows: n, bytes: n * rb });
  }
  if (chunks.length === 0) chunks.push({ rowStart: 0, rows: 0, bytes: 0 });
  return chunks;
}

// Closed-form equivalent of summing over planHeadChunks(): same chunk count,
// padded weight bytes and total workgroup count, but O(1) memory so an
// adversarial manifest with an enormous lm_head cannot OOM the estimator by
// materialising billions of chunk objects.
export function summarizeHeadChunks(totalRows, rowBytes, limits = {}, opts = {}) {
  const { total, rb, rowsPerChunk } = headChunkGeometry(totalRows, rowBytes, limits, opts);
  const pad = (n) => Math.max(16, pad4(Math.max(0, n)));
  if (total === 0) return { count: 1, weightBytes: pad(0), wgCount: 0 };
  const full = Math.floor(total / rowsPerChunk);
  const tail = total - full * rowsPerChunk;
  let weightBytes = full * pad(rowsPerChunk * rb);
  let wgCount = full * lmHeadWgCount(rowsPerChunk);
  if (tail > 0) {
    weightBytes += pad(tail * rb);
    wgCount += lmHeadWgCount(tail);
  }
  return { count: full + (tail > 0 ? 1 : 0), weightBytes, wgCount };
}

// Partition `rows` lm_head rows into K >= 1 contiguous, row-aligned chunks whose
// byte length never exceeds `maxChunkBytes` (default 104 MiB). Each chunk is
// described by its first row, row count and byte length. Pure/CPU-only so the
// split for 0.8B (vocab 248320, Q6_K -> K=2) and 2B (-> K=4 under 128 MiB) can be
// unit-tested without a GPU. Every chunk stays a whole number of rows, so the
// fused and generic paths can accumulate candidate / output offsets cleanly.
export function planLmHeadChunks(rows, rowBytes, maxChunkBytes = LMHEAD_MAX_CHUNK_BYTES) {
  const totalRows = Math.max(0, Math.floor(rows));
  const rb = Math.max(1, Math.floor(rowBytes));
  const cap = Math.max(rb, Math.floor(maxChunkBytes)); // always room for >= 1 row
  const rowsPerChunk = Math.max(1, Math.floor(cap / rb));
  const chunks = [];
  for (let rowStart = 0; rowStart < totalRows; rowStart += rowsPerChunk) {
    const n = Math.min(rowsPerChunk, totalRows - rowStart);
    chunks.push({ rowStart, rows: n, bytes: n * rb });
  }
  if (chunks.length === 0) chunks.push({ rowStart: 0, rows: 0, bytes: 0 });
  return chunks;
}

// ---------------------------------------------------------------------------
// Pre-flight VRAM estimator (task 6410)
//
// Pure, deterministic, GPU-free prediction of the WebGPU engine's resident
// footprint for a manifest, so the mobile worker can pick a Jetsam-safe
// `maxBatchCap` BEFORE any buffer is allocated. It mirrors the exact sizing
// logic createWebGpuEngine() uses (weight uploads, KV/GDN state, token-major
// scratch, packed-projection output buffers, uniforms and readback staging), so
// `totalBytes` tracks `engine.getMemorySummary().totalBytes` to within the small
// uniform/readback alignment residual.
//
// No device, adapter or GPU allocation is required: everything is derived from
// `manifest` metadata plus the `maxBatchCap` / `packKv` / `maxCtx` options.
// `recommendedMobileBatchCap` is the mobile auto-tune: `4` for a <= 1.0 GB model,
// `2` for a larger one (both clamped to `[1, 4]`); desktop callers keep 16.
export const MOBILE_LARGE_MODEL_BYTES = 1000 * 1000 * 1000; // 1.0 GB (decimal)
export function estimateModelVramBytes(manifest, opts = {}) {
  const o = opts || {};
  // Degenerate / adversarial manifests (zero, negative, NaN, Infinity or values
  // beyond 2^53) must never throw, OOM, or overflow into a negative / non-finite
  // estimate: coerce every numeric field to a finite non-negative integer. The
  // engine itself only ever sees validated manifests, but this pre-flight
  // estimator is called on whatever the worker has before it decides to load.
  const safeInt = (v) => {
    const n = Number(v);
    if (!Number.isFinite(n) || n <= 0) return 0;
    return Math.min(Math.floor(n), Number.MAX_SAFE_INTEGER);
  };
  const cfg = manifest && manifest.cfg && typeof manifest.cfg === 'object' ? manifest.cfg : {};
  const layers =
    manifest && Array.isArray(manifest.layers)
      ? manifest.layers.filter((ml) => ml && typeof ml === 'object')
      : [];
  const E = safeInt(cfg.n_embd);
  const FF = safeInt(cfg.n_ff);
  const VOCAB = safeInt(cfg.vocab_size);
  const N = cfg.n_layer != null ? safeInt(cfg.n_layer) : layers.length;
  const maxCtx = o.maxCtx != null ? Math.max(1, safeInt(o.maxCtx)) : Math.max(1, safeInt(cfg.max_ctx));
  const ssm_nk = safeInt(cfg.ssm_nk);
  const ssm_dk = safeInt(cfg.ssm_dk);
  const ssm_nv = safeInt(cfg.ssm_nv);
  const ssm_dv = safeInt(cfg.ssm_dv);
  const ssm_d_conv = safeInt(cfg.ssm_d_conv);
  const headDim = safeInt(cfg.head_dim);
  const nHead = safeInt(cfg.n_head);
  const nKvHead = safeInt(cfg.n_kv_head);
  const packKv = o.packKv !== false; // engine always packs f16 KV today
  // Effective batch cap: honour the caller's requested cap (default 16). The
  // engine may shrink it further on a tiny adapter, but the estimator is used to
  // CHOOSE the cap, so it sizes for the requested value.
  const rawCap = o.maxBatchCap != null ? Math.floor(Number(o.maxBatchCap)) : MAX_PREFILL_B;
  const B = Math.max(1, Math.min(MAX_PREFILL_B, Number.isFinite(rawCap) ? rawCap : MAX_PREFILL_B));

  const hasAttnGate = cfg.has_attn_gate !== false;
  const hasQkNorm = cfg.has_qk_norm !== false;
  const QKV_DIM = ssm_nk * ssm_dk * 2 + ssm_nv * ssm_dv;
  const VD = ssm_nv * ssm_dv;
  const KV_DIM = nKvHead * headDim;
  const QG_DIM = nHead * (hasAttnGate ? 2 : 1) * headDim;
  const Q_DIM = nHead * headDim;
  const padded = (n) => Math.max(16, pad4(Math.max(0, n)));
  const SMALL = 16;
  const align = 256;

  // Per-layer grouped projection plan (mirrors layerGroupedPlan in the engine).
  const projNamesFor = (ml) => (ml.kind === 'gdn' ? ['qkv', 'gate', 'beta', 'alpha'] : ['q', 'k', 'v']);
  const layerGroupedPlan = (ml, batchCap) => {
    const specsOrdered = projNamesFor(ml)
      .map((name) => {
        const w = ml[name];
        return w ? { name, ty: w.ty, rows: safeInt(w.rows), cols: safeInt(w.cols), bytes: safeInt(w.bytes) } : null;
      })
      .filter(Boolean);
    const grouped = planGroupedProjectionFusion(specsOrdered, { batchCap, align });
    const groups = grouped.groups.map((g) => ({ ...g, usable: g.fused && TY_KIND[g.ty] !== undefined }));
    const singleNames = new Set();
    let anyPacked = false;
    for (const g of groups) {
      if (g.usable) anyPacked = true;
      else for (const s of g.specs) singleNames.add(s.name);
    }
    return { groups, singleNames, anyPacked, allPacked: singleNames.size === 0 };
  };

  const layerPlans = layers.map((ml) => ({
    ffnFused: ml.ffn_gate && ml.ffn_up && ml.ffn_gate.ty === ml.ffn_up.ty && TY_KIND[ml.ffn_gate.ty] !== undefined,
    gp: layerGroupedPlan(ml, B),
  }));
  const gdnIdx = [];
  const fullIdx = [];
  layers.forEach((ml, i) => (ml.kind === 'gdn' ? gdnIdx : fullIdx).push(i));
  const allFfnFused = layerPlans.length > 0 && layerPlans.every((p) => p.ffnFused);
  const gdnNeed = { qkv: false, gate: false, beta: false, alpha: false };
  const fullNeed = { q: false, k: false, v: false };
  layers.forEach((ml, i) => {
    const need = ml.kind === 'gdn' ? gdnNeed : fullNeed;
    for (const n of layerPlans[i].gp.singleNames) need[n] = true;
  });

  const fusedLmHead = lmHeadFusedSupported({ E, ty: manifest && manifest.lm_head && manifest.lm_head.ty });
  const head =
    manifest && manifest.lm_head && typeof manifest.lm_head === 'object'
      ? manifest.lm_head
      : { bytes: 0, rows: 0, ty: 0 };
  const headRows = safeInt(head.rows);
  const headBytes = safeInt(head.bytes);
  const rowBytes = headRows > 0 ? headBytes / headRows : 0;
  const lim = o.limits || {};
  // Closed-form chunk summary: identical bytes/count to summing planHeadChunks,
  // but O(1) so a huge (adversarial) head cannot allocate billions of objects.
  const headSummary = summarizeHeadChunks(headRows, rowBytes || 1, {
    maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize || 134217728,
    maxBufferSize: lim.maxBufferSize || 268435456,
  });

  // ---- Weight bytes (every tracked weight GPUBuffer) -----------------------
  let weightBytes = padded(E * 4); // output_norm
  for (let i = 0; i < layers.length; i++) {
    const ml = layers[i];
    weightBytes += padded(E * 4); // attn_norm
    weightBytes += padded(E * 4); // post_norm
    weightBytes += padded(ml.ffn_gate ? safeInt(ml.ffn_gate.bytes) : 0);
    weightBytes += padded(ml.ffn_up ? safeInt(ml.ffn_up.bytes) : 0);
    weightBytes += padded(ml.ffn_down ? safeInt(ml.ffn_down.bytes) : 0);
    const gp = layerPlans[i].gp;
    for (const g of gp.groups) {
      if (g.usable && g.plan) weightBytes += padded(g.plan.totalWeightBytes);
      else for (const s of g.specs) weightBytes += padded(s.bytes);
    }
    if (ml.kind === 'gdn') {
      weightBytes += padded(ml.out ? safeInt(ml.out.bytes) : 0);
      weightBytes += padded(QKV_DIM * ssm_d_conv * 4); // conv1d
      weightBytes += padded((ssm_nv * 2 + ssm_dv) * 4); // ssm consts
    } else {
      weightBytes += padded(ml.o ? safeInt(ml.o.bytes) : 0);
      if (hasQkNorm) weightBytes += padded(headDim * 2 * 4);
      else weightBytes += padded((nHead * headDim + KV_DIM * 2) * 4);
    }
  }
  weightBytes += headSummary.weightBytes;
  // The fused head builds a second output-norm op (dynamic row offset) that
  // re-uploads the output_norm weights as its own buffer.
  if (fusedLmHead) weightBytes += padded(E * 4);

  // ---- KV / GDN state bytes -------------------------------------------------
  const KV_WORDS = packKv ? Math.ceil(KV_DIM / 2) : KV_DIM;
  let kvStateBytes = 0;
  for (let i = 0; i < layers.length; i++) {
    if (layers[i].kind === 'gdn') {
      kvStateBytes += padded(QKV_DIM * Math.max(0, ssm_d_conv - 1) * 4); // conv_state
      kvStateBytes += padded(ssm_nv * ssm_dk * ssm_dv * 4); // ssm_state
    } else {
      kvStateBytes += padded(maxCtx * KV_WORDS * 4); // kv_k
      kvStateBytes += padded(maxCtx * KV_WORDS * 4); // kv_v
    }
  }

  // ---- Scratch bytes (token-major scratch + packed output buffers) ----------
  const TOPK_TOTAL = 512;
  const TELEM_BYTES = TOPK_TOTAL * 4 * 2 + N * 4;
  const s = {
    x: padded(B * E * 4),
    xn: padded(B * E * 4),
    attnOut: padded(B * E * 4),
    qkv: gdnIdx.length && gdnNeed.qkv ? padded(B * QKV_DIM * 4) : SMALL,
    convOut: gdnIdx.length ? padded(B * QKV_DIM * 4) : SMALL,
    z: gdnIdx.length && gdnNeed.gate ? padded(B * VD * 4) : SMALL,
    alpha: gdnIdx.length && gdnNeed.alpha ? padded(B * ssm_nv * 4) : SMALL,
    beta: gdnIdx.length && gdnNeed.beta ? padded(B * ssm_nv * 4) : SMALL,
    gdnY: gdnIdx.length ? padded(B * VD * 4) : SMALL,
    qg: fullIdx.length && fullNeed.q ? padded(B * QG_DIM * 4) : SMALL,
    q: fullIdx.length ? padded(B * Q_DIM * 4) : SMALL,
    k: fullIdx.length && fullNeed.k ? padded(B * KV_DIM * 4) : SMALL,
    v: fullIdx.length && fullNeed.v ? padded(B * KV_DIM * 4) : SMALL,
    att: fullIdx.length ? padded(B * Q_DIM * 4) : SMALL,
    ffnGate: padded(B * FF * 4),
    ffnUp: allFfnFused ? SMALL : padded(B * FF * 4),
    logitX: padded(E * 4),
    logitXn: padded(E * 4),
    logits: fusedLmHead ? SMALL : padded(VOCAB * 4),
    controls: padded(N * 4 * 4),
    refusalDirs: padded(N * E * 4),
    telemetry: padded(TELEM_BYTES),
    captureBuf: padded(N * E * 4),
    historyBuf: padded(maxCtx * 4),
  };
  // `ffnOut` is allocated then aliased onto `attnOut` by the engine (the original
  // buffer stays registered and is counted), so one extra B*E*4 buffer always
  // exists alongside `attnOut` regardless of aliasing.
  let scratchBytes = 0;
  for (const v of Object.values(s)) scratchBytes += v;
  scratchBytes += padded(B * E * 4); // ffnOut (aliased / standalone)
  // Packed-projection output buffers (one per usable group, sized at B).
  for (let i = 0; i < layers.length; i++) {
    for (const g of layerPlans[i].gp.groups) {
      if (g.usable && g.plan) scratchBytes += padded(g.plan.outBytes);
    }
  }
  // Fused-head candidate / penalty scratch (allocated after the scratch map).
  if (fusedLmHead) {
    const candWgTotal = headSummary.wgCount;
    scratchBytes += padded(candWgTotal * 2 * 4); // candIds
    scratchBytes += padded(candWgTotal * 2 * 4); // candVals
    // Task 6470: compact unique recent-token list (bounded by the history
    // window, NOT the vocab) plus a 4-byte unique-count word. Replaces the old
    // VOCAB-sized penalty bitmap.
    scratchBytes += padded(maxCtx * 4); // penTokens
    scratchBytes += padded(16); // penCount
    // Task 6495: single-u32 greedy argmax output (4 bytes, padded to 16).
    scratchBytes += padded(4); // greedyOut
  }

  // ---- Uniform + readback staging (reported inside totalBytes) -------------
  let overheadBytes = padded(TELEM_BYTES) + N * E * 4; // readback combined + capture
  let uniforms = 16 * 5 + 32; // batchU, logitBatchU, postFlagsU, swigluU, convU, gdnU(32)
  uniforms += 48 + 32 + 16 + 16; // Task 6485: stepHdrU(48), fullAttnBatchU, repPenU, topkU
  uniforms += 16; // outputNorm
  if (fusedLmHead) uniforms += 16; // outputNormX
  if (fusedLmHead) uniforms += 16 + 16; // penaltyTokensU + topkCandU
  uniforms += (fusedLmHead ? 32 : 16) * headSummary.count;
  for (let i = 0; i < layers.length; i++) {
    uniforms += 16 * 3; // attnNorm + resAddNorm + resPost
    // Task 6455: the fused residual-tail + RMSNorm op (one per layer, plus the
    // output-norm one counted below) carries its own params uniform.
    if (fusedLmHead) uniforms += 16;
    uniforms += layerPlans[i].ffnFused ? 16 : 32; // fused gate/up or two matvecs
    uniforms += 16; // ffnDown
    const gp = layerPlans[i].gp;
    // A packed group's uniform is a 16-word (64 B) array; a single matvec's is
    // 4 words (16 B).
    for (const g of gp.groups) uniforms += g.usable ? 64 : 16 * g.specs.length;
    uniforms += 16; // out / o
  }
  overheadBytes += uniforms;

  const totalBytes = weightBytes + kvStateBytes + scratchBytes + overheadBytes;
  const recommendedMobileBatchCap = Math.max(
    1,
    Math.min(4, weightBytes > MOBILE_LARGE_MODEL_BYTES ? 2 : 4),
  );
  return { weightBytes, kvStateBytes, scratchBytes, totalBytes, recommendedMobileBatchCap };
}

// Uncached f32 single-row dot body: a plain per-row bitcast stream over the
// whole `x_smem` staging buffer, used as the `cols % 256 != 0` fallback and for
// non-cached f32 rows. Shared by emitLmHeadRow / the 4- and 8-row helpers.
function emitLmHeadGeneric1(acc, rowVar = 'row', f16 = false) {
  const xr = (e) => (f16 ? `f32(${e})` : e);
  return /* wgsl */ `
    let rowb = ${rowVar} * cols;
    let nvec = cols >> 2u;
    for (var vv: u32 = tid; vv < nvec; vv = vv + 32u) {
      let k = vv * 4u;
      let w4 = vec4<f32>(
        bitcast<f32>(w_buf[rowb + k]),
        bitcast<f32>(w_buf[rowb + k + 1u]),
        bitcast<f32>(w_buf[rowb + k + 2u]),
        bitcast<f32>(w_buf[rowb + k + 3u]));
      let x4 = vec4<f32>(${xr('x_smem[k]')}, ${xr('x_smem[k + 1u]')}, ${xr('x_smem[k + 2u]')}, ${xr('x_smem[k + 3u]')});
      ${acc}[0] = ${acc}[0] + dot(w4, x4);
    }
    for (var kt: u32 = (nvec << 2u) + tid; kt < cols; kt = kt + 32u) {
      let wv = bitcast<f32>(w_buf[rowb + kt]);
      ${acc}[0] = ${acc}[0] + wv * ${xr('x_smem[kt]')};
    }`;
}

// Single-row dot-product body against the shared x_smem staging buffer. Used for
// the odd row1 tail of a workgroup when rows is not a multiple of 16.
function emitLmHeadRow(kind, acc, rowVar = 'row', f16 = false) {
  const xr = (e) => (f16 ? `f32(${e})` : e);
  if (kind === 'q4k' || kind === 'q5k' || kind === 'q6k') {
    const layout = QUANT_LAYOUT[kind];
    return /* wgsl */ `
    let mi = 0u;
    let n_blocks = cols >> 8u;
    let row_off = ${rowVar} * n_blocks * ${layout.blockBytes}u;
    for (var bi: u32 = 0u; bi < n_blocks; bi = bi + 1u) {
      ${emitCachedBlock(kind, '', acc, (e) => xr(`x_smem[bi * 256u + (${e})]`), { rowOff: 'row_off' })}
    }`;
  }
  if (kind === 'f32') {
    // Task 6390: cached-X f32 super-block with an uncached bitcast fallback for
    // `cols % 256 != 0`.
    const xOf = (e) => xr(`x_smem[bi * 256u + (${e})]`);
    const cachedBody = /* wgsl */ `
    let mi = 0u;
    let n_blocks = cols >> 8u;
    let row_off = ${rowVar} * n_blocks * 1024u;
    for (var bi: u32 = 0u; bi < n_blocks; bi = bi + 1u) {
      ${emitCachedBlock('f32', '', acc, xOf, { rowOff: 'row_off' })}
    }`;
    return /* wgsl */ `  if ((cols & 255u) == 0u) {
${cachedBody}
    } else {
${emitLmHeadGeneric1(acc, rowVar, f16)}
    }`;
  }
  if (kind === 'q8_0') {
    const s8 = (t) =>
      `f32(select(i32((qw >> ${t * 8}u) & 0xffu), i32((qw >> ${t * 8}u) & 0xffu) - 256, ((qw >> ${t * 8}u) & 0xffu) >= 128u))`;
    return /* wgsl */ `
    let nb = cols >> 5u;
    let roff = ${rowVar} * nb * 34u;
    let subq = tid >> 3u;
    let ioq = (tid & 7u) * 4u;
    for (var b0: u32 = 0u; b0 < nb; b0 = b0 + 4u) {
      let bi = b0 + subq;
      if (bi < nb) {
        let base = roff + bi * 34u;
        let dq = rd_f16(base);
        let qw = rd_u32(base + 2u + ioq);
        let xo = bi * 32u + ioq;
        let w4 = vec4<f32>(${s8(0)}, ${s8(1)}, ${s8(2)}, ${s8(3)}) * dq;
        let x4 = vec4<f32>(${xr('x_smem[xo]')}, ${xr('x_smem[xo + 1u]')}, ${xr('x_smem[xo + 2u]')}, ${xr('x_smem[xo + 3u]')});
        ${acc}[0] = ${acc}[0] + dot(w4, x4);
      }
    }`;
  }
  return emitLmHeadGeneric1(acc, rowVar, f16);
}

// Uncached f32 four-row body: one loop, four weight vec4 loads reusing the
// staged x vec4. Shared fallback for `cols % 256 != 0`.
function emitLmHeadGeneric4(accs, f16 = false) {
  const [accA, accB, accC, accD] = accs;
  const xr = (e) => (f16 ? `f32(${e})` : e);
  const rowb = ['rowb', 'rowb1', 'rowb2', 'rowb3'];
  const accList = [accA, accB, accC, accD];
  const mainLoop = accList
    .map((acc, k) => {
      const guard = k === 0 ? '' : `if (row${k} < rows) {`;
      const close = k === 0 ? '' : '}';
      return `      ${guard}
        let w4${k} = vec4<f32>(
          bitcast<f32>(w_buf[${rowb[k]} + kk]),
          bitcast<f32>(w_buf[${rowb[k]} + kk + 1u]),
          bitcast<f32>(w_buf[${rowb[k]} + kk + 2u]),
          bitcast<f32>(w_buf[${rowb[k]} + kk + 3u]));
        ${acc} = ${acc} + dot(w4${k}, x4);
      ${close}`;
    })
    .join('\n');
  const tailLoop = accList
    .map((acc, k) => {
      const guard = k === 0 ? '' : `if (row${k} < rows) {`;
      const close = k === 0 ? '' : '}';
      return `      ${guard}
        ${acc} = ${acc} + bitcast<f32>(w_buf[${rowb[k]} + kt]) * xv;
      ${close}`;
    })
    .join('\n');
  return /* wgsl */ `
    let rowb = row0 * cols;
    let rowb1 = row1 * cols;
    let rowb2 = row2 * cols;
    let rowb3 = row3 * cols;
    let nvec = cols >> 2u;
    for (var vv: u32 = tid; vv < nvec; vv = vv + 32u) {
      let kk = vv * 4u;
      let x4 = vec4<f32>(${xr('x_smem[kk]')}, ${xr('x_smem[kk + 1u]')}, ${xr('x_smem[kk + 2u]')}, ${xr('x_smem[kk + 3u]')});
${mainLoop}
    }
    for (var kt: u32 = (nvec << 2u) + tid; kt < cols; kt = kt + 32u) {
      let xv = ${xr('x_smem[kt]')};
${tailLoop}
    }`;
}

// Shared 2-block unrolled cached-X block loop for the lm_head row bodies
// (task 6420). The whole activation vector is already staged in `x_smem` once
// per workgroup, so unlike the single-token decode kernels there is no
// ping-pong bank to alternate. The unroll still removes dynamic bank-offset
// arithmetic from the inner loop over 151k-248k lm_head rows: `xb = bi * 256u`
// is folded once per block pair, the even block reads the compile-time constant
// base `xb`, and the odd block reads the compile-time constant `xb + 256u`. An
// odd `n_blocks` (e.g. E=5760 -> 22.5, i.e. a non-multiple) takes a clean
// 1-block tail that reuses the `xb` base. No workgroupBarrier() is added -- the
// single pre-loop barrier still guards the whole staged activation.
//
// `sfx[k]` is the per-row local-name suffix ('' | '2' | '3' ...), and `accs[k]`
// the scalar accumulator; rows 1..n reuse row0's staged x4a/x4b pair.
function emitLmHeadCachedUnroll(kind, accs, sfx, f16) {
  const xr = (e) => (f16 ? `f32(${e})` : e);
  const bytes = cachedBlockBytes(kind, QUANT_LAYOUT[kind]);
  const makeBlocks = (bankPrefix, biVar, xbVar) => {
    const xOf = (e) => xr(`x_smem[${xbVar} + ${bankPrefix}(${e})]`);
    return accs
      .map((acc, k) => {
        const body = emitCachedBlock(kind, sfx[k], acc, xOf, {
          rowOff: `row_off${k}`,
          hoisted: true,
          scalarAcc: true,
          biVar,
          ...(k === 0 ? {} : { xNames: { a: 'x4a', b: 'x4b' } }),
        });
        return k === 0 ? `      ${body}` : `      if (row${k} < rows) {\n${body}\n      }`;
      })
      .join('\n');
  };
  const offs = accs.map((_, k) => `    let row_off${k} = row${k} * n_blocks * ${bytes}u;`).join('\n');
  return /* wgsl */ `
    let mi = 0u;
    let n_blocks = cols >> 8u;
${emitCachedLaneHoist(kind)}
${offs}
    for (var bi: u32 = 0u; bi + 1u < n_blocks; bi = bi + 2u) {
      let xb = bi * 256u;
      {
        // Even block: constant x_smem base xb.
${makeBlocks('', 'bi', 'xb')}
      }
      {
        // Odd block: constant x_smem base xb + 256u.
        let bi1 = bi + 1u;
${makeBlocks('256u + ', 'bi1', 'xb')}
      }
    }
    if ((n_blocks & 1u) != 0u) {
      {
        // Odd tail: the final block reuses the xb base.
        let bt = n_blocks - 1u;
        let xb = bt * 256u;
${makeBlocks('', 'bt', 'xb')}
      }
    }`;
}

// Four-row-per-lane dot-product body: rows row0..row3 share each x_smem vec4
// load, so one staged activation is reused across four weight rows in registers
// and wgX drops to ceil(rows/32). row1..row3 are guarded for the odd tail.
function emitLmHeadRows4(kind, accs, f16 = false) {
  const [accA, accB, accC, accD] = accs;
  const xr = (e) => (f16 ? `f32(${e})` : e);
  if (kind === 'q4k' || kind === 'q5k' || kind === 'q6k' || kind === 'q8_0' || kind === 'f32') {
    const cachedBody = emitLmHeadCachedUnroll(kind, accs, ['', '2', '3', '4'], f16);
    if (kind === 'f32') {
      return /* wgsl */ `  if ((cols & 255u) == 0u) {
${cachedBody}
    } else {
${emitLmHeadGeneric4(accs, f16)}
    }`;
    }
    if (kind !== 'q8_0') return cachedBody;
    // q8_0 keeps the 34-byte-block path live for E % 256 != 0.
    const s8 = (t, q = 'qw') =>
      `f32(select(i32((${q} >> ${t * 8}u) & 0xffu), i32((${q} >> ${t * 8}u) & 0xffu) - 256, ((${q} >> ${t * 8}u) & 0xffu) >= 128u))`;
    const extra = [1, 2, 3]
      .map((k) => {
        const acc = [accA, accB, accC, accD][k];
        const roff = ['roff', 'roff1', 'roff2', 'roff3'][k];
        const suf = ['', '2', '3', '4'][k];
        return `        if (row${k} < rows) {
          let base${suf} = ${roff} + bi * 34u;
          let dq${suf} = rd_f16(base${suf});
          let qw${suf} = rd_u32(base${suf} + 2u + ioq);
          let w4${suf} = vec4<f32>(${s8(0, `qw${suf}`)}, ${s8(1, `qw${suf}`)}, ${s8(2, `qw${suf}`)}, ${s8(3, `qw${suf}`)}) * dq${suf};
          ${acc} = ${acc} + dot(w4${suf}, x4);
        }`;
      })
      .join('\n');
    const fallbackBody = /* wgsl */ `
    let nb = cols >> 5u;
    let roff = row0 * nb * 34u;
    let roff1 = row1 * nb * 34u;
    let roff2 = row2 * nb * 34u;
    let roff3 = row3 * nb * 34u;
    let subq = tid >> 3u;
    let ioq = (tid & 7u) * 4u;
    for (var b0: u32 = 0u; b0 < nb; b0 = b0 + 4u) {
      let bi = b0 + subq;
      if (bi < nb) {
        let base = roff + bi * 34u;
        let dq = rd_f16(base);
        let qw = rd_u32(base + 2u + ioq);
        let xo = bi * 32u + ioq;
        let w4 = vec4<f32>(${s8(0)}, ${s8(1)}, ${s8(2)}, ${s8(3)}) * dq;
        let x4 = vec4<f32>(${xr('x_smem[xo]')}, ${xr('x_smem[xo + 1u]')}, ${xr('x_smem[xo + 2u]')}, ${xr('x_smem[xo + 3u]')});
        ${accA} = ${accA} + dot(w4, x4);
${extra}
      }
    }`;
    return /* wgsl */ `  if ((cols & 255u) == 0u) {
${cachedBody}
    } else {
${fallbackBody}
    }`;
  }
  // f32 / generic: one loop, four weight vec4 loads reusing the staged x vec4.
  return emitLmHeadGeneric4(accs, f16);
}

// Uncached f32 eight-row body: one loop, eight weight vec4 loads reusing the
// staged x vec4. Shared fallback for `cols % 256 != 0`.
function emitLmHeadGeneric8(accs, f16 = false) {
  const xr = (e) => (f16 ? `f32(${e})` : e);
  const rowb = ['rowb', 'rowb1', 'rowb2', 'rowb3', 'rowb4', 'rowb5', 'rowb6', 'rowb7'];
  const accList = accs;
  const mainLoop = accList
    .map((acc, k) => {
      const guard = k === 0 ? '' : `if (row${k} < rows) {`;
      const close = k === 0 ? '' : '}';
      return `      ${guard}
        let w4${k} = vec4<f32>(
          bitcast<f32>(w_buf[${rowb[k]} + kk]),
          bitcast<f32>(w_buf[${rowb[k]} + kk + 1u]),
          bitcast<f32>(w_buf[${rowb[k]} + kk + 2u]),
          bitcast<f32>(w_buf[${rowb[k]} + kk + 3u]));
        ${acc} = ${acc} + dot(w4${k}, x4);
      ${close}`;
    })
    .join('\n');
  const tailLoop = accList
    .map((acc, k) => {
      const guard = k === 0 ? '' : `if (row${k} < rows) {`;
      const close = k === 0 ? '' : '}';
      return `      ${guard}
        ${acc} = ${acc} + bitcast<f32>(w_buf[${rowb[k]} + kt]) * xv;
      ${close}`;
    })
    .join('\n');
  const rowDecls = accList.map((_, k) => `    let ${rowb[k]} = row${k} * cols;`).join('\n');
  return /* wgsl */ `
${rowDecls}
    let nvec = cols >> 2u;
    for (var vv: u32 = tid; vv < nvec; vv = vv + 32u) {
      let kk = vv * 4u;
      let x4 = vec4<f32>(${xr('x_smem[kk]')}, ${xr('x_smem[kk + 1u]')}, ${xr('x_smem[kk + 2u]')}, ${xr('x_smem[kk + 3u]')});
${mainLoop}
    }
    for (var kt: u32 = (nvec << 2u) + tid; kt < cols; kt = kt + 32u) {
      let xv = ${xr('x_smem[kt]')};
${tailLoop}
    }`;
}

// Eight-row-per-lane dot-product body: rows row0..row7 share each x_smem vec4
// load, so one staged activation is reused across eight weight rows in registers
// and wgX drops to ceil(rows/64). row1..row7 are guarded for the odd tail.
function emitLmHeadRows8(kind, accs, f16 = false) {
  const xr = (e) => (f16 ? `f32(${e})` : e);
  const sfx = ['', '2', '3', '4', '5', '6', '7', '8'];
  if (kind === 'q4k' || kind === 'q5k' || kind === 'q6k' || kind === 'q8_0' || kind === 'f32') {
    // Task 6400/6420: 2-block unrolled cached-X loop shared with the 4-row body
    // (see emitLmHeadCachedUnroll).
    const cachedBody = emitLmHeadCachedUnroll(kind, accs, sfx, f16);
    if (kind === 'f32') {
      return /* wgsl */ `  if ((cols & 255u) == 0u) {
${cachedBody}
    } else {
${emitLmHeadGeneric8(accs, f16)}
    }`;
    }
    if (kind !== 'q8_0') return cachedBody;
    // q8_0 keeps the 34-byte-block path live for E % 256 != 0.
    const s8 = (t, q = 'qw') =>
      `f32(select(i32((${q} >> ${t * 8}u) & 0xffu), i32((${q} >> ${t * 8}u) & 0xffu) - 256, ((${q} >> ${t * 8}u) & 0xffu) >= 128u))`;
    const extra = accs
      .slice(1)
      .map((acc, i) => {
        const k = i + 1;
        const roff = `roff${k}`;
        const suf = sfx[k];
        return `        if (row${k} < rows) {
          let base${suf} = ${roff} + bi * 34u;
          let dq${suf} = rd_f16(base${suf});
          let qw${suf} = rd_u32(base${suf} + 2u + ioq);
          let w4${suf} = vec4<f32>(${s8(0, `qw${suf}`)}, ${s8(1, `qw${suf}`)}, ${s8(2, `qw${suf}`)}, ${s8(3, `qw${suf}`)}) * dq${suf};
          ${acc} = ${acc} + dot(w4${suf}, x4);
        }`;
      })
      .join('\n');
    const roffs = accs.map((_, k) => `    let roff${k === 0 ? '' : k} = row${k} * nb * 34u;`).join('\n');
    const fallbackBody = /* wgsl */ `
    let nb = cols >> 5u;
${roffs}
    let subq = tid >> 3u;
    let ioq = (tid & 7u) * 4u;
    for (var b0: u32 = 0u; b0 < nb; b0 = b0 + 4u) {
      let bi = b0 + subq;
      if (bi < nb) {
        let base = roff + bi * 34u;
        let dq = rd_f16(base);
        let qw = rd_u32(base + 2u + ioq);
        let xo = bi * 32u + ioq;
        let w4 = vec4<f32>(${s8(0)}, ${s8(1)}, ${s8(2)}, ${s8(3)}) * dq;
        let x4 = vec4<f32>(${xr('x_smem[xo]')}, ${xr('x_smem[xo + 1u]')}, ${xr('x_smem[xo + 2u]')}, ${xr('x_smem[xo + 3u]')});
        ${accs[0]} = ${accs[0]} + dot(w4, x4);
${extra}
      }
    }`;
    return /* wgsl */ `  if ((cols & 255u) == 0u) {
${cachedBody}
    } else {
${fallbackBody}
    }`;
  }
  // f32 / generic: one loop, eight weight vec4 loads reusing the staged x vec4.
  return emitLmHeadGeneric8(accs, f16);
}

// Test/probe surface (task 6420): the exact 4- and 8-row lm_head cached bodies
// wrapped in a minimal but complete WGSL module, so the CPU suite can (a) pin
// the 2-block unrolled constant-bank loop shape and (b) run the full hygiene
// linter on BOTH row variants -- the live 64-rows/WG kernel only embeds the
// 8-row body, and the 4-row body (32 rows/WG) must stay equally lint-clean.
// `opts.rows` is 4 (default) or 8; `opts.f16` selects the f16 staging form.
export function buildLmHeadRowsProbe(kind, opts = {}) {
  const rows = opts.rows === 8 ? 8 : 4;
  const f16 = !!opts.f16;
  const accs = ['accA', 'accB', 'accC', 'accD', 'accE', 'accF', 'accG', 'accH'].slice(0, rows);
  const body = rows === 8 ? emitLmHeadRows8(kind, accs, f16) : emitLmHeadRows4(kind, accs, f16);
  const enable = emitEnableDirectives(false, f16);
  const rowDecls = accs
    .map((_, k) =>
      k === 0 ? `  let row0 = wid.x * ${rows * 8}u + ry;` : `  let row${k} = row0 + ${k * 8}u;`,
    )
    .join('\n');
  const wgsl = /* wgsl */ `${enable}${matmulStructs()}
struct LmHeadProbeParams {
  rows: u32,
  cols: u32,
}
@group(0) @binding(0) var<storage, read> w_buf: array<u32>;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<uniform> params: LmHeadProbeParams;
${emitLoaders('', 'w_buf')}
var<workgroup> x_smem: array<${f16 ? 'f16' : 'f32'}, 2048>;

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.x & 31u;
  let ry = lid.x >> 5u;
  let cols = params.cols;
  let rows = params.rows;
${rowDecls}
  for (var i: u32 = lid.x; i < cols; i = i + 128u) {
    x_smem[i] = ${f16 ? emitF16Stage('x_buf[i]') : 'x_buf[i]'};
  }
  workgroupBarrier();
${accs.map((a) => `  var ${a}: f32 = 0.0;`).join('\n')}
  if (row0 < rows) {
${body}
  }
}`;
  return { rows, f16, body, wgsl };
}

export function buildLmHeadFusedTopkWgsl(quantKind, opts = {}) {
  // Per-workgroup candidate count. The 512-entry telemetry merge (WGSL_TOPK_CAND)
  // keeps the best two of every contiguous group, so emitting the local top-K
  // (K >= 2) per workgroup is sufficient to make the global top-2 exact; K > 2
  // additionally keeps the runner-up candidates for diagnostics without ever
  // materialising the full VOCAB logits row.
  const topK = opts.topK == null ? 2 : Math.trunc(opts.topK);
  if (!(topK >= 1 && topK <= 8)) {
    throw new RangeError(`buildLmHeadFusedTopkWgsl: topK must be in [1, 8], got ${opts.topK}`);
  }
  const sgMode = opts.subgroups
    ? chooseSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode === 'subgroup16' || sgMode === 'subgroup32';
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, !!opts.shaderF16);
  const f16 = !!opts.shaderF16;
  const accs = ['accA', 'accB', 'accC', 'accD', 'accE', 'accF', 'accG', 'accH'];
  const rowBody = emitLmHeadRows8(quantKind, accs, f16);
  const rowVars = ['row0', 'row1', 'row2', 'row3', 'row4', 'row5', 'row6', 'row7'];
  const rowOffs = [0, 8, 16, 24, 32, 40, 48, 56];

  // Penalty + per-row candidate staging, one branch per row (all guarded). The
  // row index within the workgroup is `candBase + k*8` (0..31 for the first pass,
  // 32..63 for the second) and matches the row variable's offset.
  //
  // Task 6470: the penalty is applied only when `params.penalty > 1.0` (the engine
  // writes exactly 1.0 when the repeat penalty is inactive, so the mask scan is
  // skipped and no penalty state is read). Membership is a workgroup-local 64-bit
  // `pen_mask` built once per workgroup from the compact unique-token list; the
  // per-row test is then O(1). The bit index is `ry + 8k` (= `idx`), the row's
  // offset within this workgroup's 64-row block.
  const candFor = (accNames, candBase, mwName = null) =>
    accNames
      .map((acc, k) => {
        const v = `v${acc.slice(3)}`; // accA -> vA, accE -> vE
        const rv = rowVars[candBase / 8 + k];
        const idx = `ry + ${candBase + k * 8}u`;
        // Task 6600: the caller hoists the single per-pass pen_mask word load.
        const maskLoad = mwName ? '' : `      let mw = atomicLoad(&pen_mask[(${idx}) >> 5u]);\n`;
        return `    if (${rv} < rows) {
      let gid = params.row_base + ${rv};
${maskLoad}      if (((mw >> ((${idx}) & 31u)) & 1u) != 0u) {
        ${v} = select(${v} * params.penalty, ${v} / params.penalty, ${v} > 0.0);
      }
      cand_v[${idx}] = ${v};
      cand_i[${idx}] = gid;
    } else {
      cand_v[${idx}] = -1e30;
      cand_i[${idx}] = 0u;
    }`;
      })
      .join('\n');

  // One reduction pass over four row accumulators. The redv slot bank (32 rows x
  // 32 lanes) is reused by the second pass, so all 64 rows fit in 4 KiB.
  //
  // Task 6600: the four accumulators of a pass are packed into ONE vec4<f32> per
  // (ry, lane) instead of four separate f32 slots. The tree then folds vec4
  // values, so each of the five barrier-separated stages issues one vector
  // load/add/store instead of four scalar ones (40 -> 10 shared ops per pass).
  // The byte footprint is unchanged (256 vec4 == 1024 f32 == 4 KiB) and the
  // per-component addition order is identical to the scalar tree, so the
  // reduced logits are bit-identical.
  const emitReducePass = (accNames, candBase) => {
    const pb = (k) => `ry + ${candBase + k * 8}u`;
    const vname = (acc) => `v${acc.slice(3)}`;
    const comps = ['x', 'y', 'z', 'w'];
    // Every row of a pass lives in ONE pen_mask word (indices 0..31 / 32..63),
    // so the penalty bitmask is loaded once per pass instead of once per row.
    const maskWord = candBase >> 5;
    const sgPre = useSg
      ? `\n` +
        accNames.map((a) => `  let p${a} = subgroupAdd(${a});`).join('\n') +
        `\n  if (sg_id == 0u) {\n` +
        accNames.map((a, k) => `    part[(${pb(k)}) * 2u + (tid >> 4u)] = p${a};`).join('\n') +
        `\n  }`
      : '';
    const redWrite = `  redv[ry * 32u + tid] = vec4<f32>(${accNames.join(', ')});`;
    const tree = `  workgroupBarrier();
  for (var s: u32 = 16u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      redv[ry * 32u + tid] = redv[ry * 32u + tid] + redv[ry * 32u + tid + s];
    }
    workgroupBarrier();
  }`;
    const finals = useSg
      ? `    var ${accNames.map(vname).join(': f32;\n    var ')}: f32;
    let rv = redv[ry * 32u];
    if (sg_size == 32u) {
` +
        accNames.map((a, k) => `      ${vname(a)} = part[(${pb(k)}) * 2u];`).join('\n') +
        `\n    } else if (sg_size == 16u) {\n` +
        accNames.map((a, k) => `      ${vname(a)} = part[(${pb(k)}) * 2u] + part[(${pb(k)}) * 2u + 1u];`).join('\n') +
        `\n    } else {\n` +
        accNames.map((a, k) => `      ${vname(a)} = rv.${comps[k]};`).join('\n') +
        `\n    }`
      : `    let rv = redv[ry * 32u];\n` +
        accNames.map((a, k) => `    var ${vname(a)} = rv.${comps[k]};`).join('\n');
    return `
${sgPre}
${redWrite}
${tree}
  if (tid == 0u) {
    let mw = atomicLoad(&pen_mask[${maskWord}u]);
${finals}
${candFor(accNames, candBase, 'mw')}
  }
  workgroupBarrier();`;
  };
  const reduce = emitReducePass(accs.slice(0, 4), 0) + emitReducePass(accs.slice(4), 32);

  // Task 6245: `x_row_base` selects the activation row for fused multi-row
  // verification (0 for the single-token decode path).
  return /* wgsl */ `${enable}${matmulStructs()}
struct LmHeadParams {
  rows: u32,
  cols: u32,
  row_base: u32,
  cand_offset: u32,
  penalty: f32,
  x_row_base: u32,
  _p1: u32,
  _p2: u32,
}
@group(0) @binding(0) var<storage, read> w_buf: array<u32>;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> pen_tokens: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_vals: array<f32>;
@group(0) @binding(5) var<uniform> params: LmHeadParams;
@group(0) @binding(6) var<storage, read> pen_count: array<u32>;
${emitLoaders('', 'w_buf')}${emitLoaders('2', 'w_buf')}${emitLoaders('3', 'w_buf')}${emitLoaders('4', 'w_buf')}

var<workgroup> x_smem: array<${f16 ? 'f16' : 'f32'}, 2048>;
var<workgroup> redv: array<vec4<f32>, 256>;${useSg ? `\nvar<workgroup> part: array<f32, 128>;` : ''}
var<workgroup> cand_v: array<f32, 64>;
var<workgroup> cand_i: array<u32, 64>;
var<workgroup> pen_mask: array<atomic<u32>, 2>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  // 1D workgroup: 8 contiguous 32-lane row segments (ry 0..7), so a subgroup
  // never spans two rows (see the runtime sg_size guard below). Eight rows per
  // lane at offsets 0,8,...,56 give 64 output rows per workgroup.
  let tid = lid.x & 31u;
  let ry = lid.x >> 5u;
  let lin = lid.x;
  let cols = params.cols;
  let rows = params.rows;
  let row0 = wid.x * 64u + ry;
  let row1 = row0 + 8u;
  let row2 = row0 + 16u;
  let row3 = row0 + 24u;
  let row4 = row0 + 32u;
  let row5 = row0 + 40u;
  let row6 = row0 + 48u;
  let row7 = row0 + 56u;

  // Stage the entire activation vector once per workgroup; all 64 rows reuse it.
  if (lin < 2u) { atomicStore(&pen_mask[lin], 0u); }
  for (var i: u32 = lin; i < cols; i = i + 256u) {
    x_smem[i] = ${f16 ? emitF16Stage('x_buf[params.x_row_base + i]') : 'x_buf[params.x_row_base + i]'};
  }
  workgroupBarrier();

  // Task 6470: fold the repeat penalty into this workgroup's 64 output rows by
  // scanning the compact unique-token list ONCE (each lane handles a strided
  // slice, so the total work per workgroup is O(n_pen), not 64 * n_pen). A token
  // that falls inside this block sets its bit in pen_mask; rows outside the
  // list are untouched. Skipped entirely when the penalty is inactive.
  if (params.penalty > 1.0) {
    let n_pen = pen_count[0];
    let blockBase = wid.x * 64u;
    for (var e: u32 = lin; e < n_pen; e = e + 256u) {
      let lrow = pen_tokens[e] - params.row_base;
      if (lrow >= blockBase && lrow < blockBase + 64u) {
        let rel = lrow - blockBase;
        atomicOr(&pen_mask[rel >> 5u], 1u << (rel & 31u));
      }
    }
  }
  workgroupBarrier();

  var accA: f32 = 0.0;
  var accB: f32 = 0.0;
  var accC: f32 = 0.0;
  var accD: f32 = 0.0;
  var accE: f32 = 0.0;
  var accF: f32 = 0.0;
  var accG: f32 = 0.0;
  var accH: f32 = 0.0;
  if (row0 < rows) {
${rowBody}
  }
${reduce}
  if (lin == 0u) {
    // Emit the workgroup's best ${topK} rows, ordered by (value desc, id asc).
    // Task 6600: single-pass top-K insertion over the 64 staged candidates. The
    // old selection sort rescanned all 64 slots once per rank (${topK} x 64
    // shared loads) and blanked each winner with a sentinel store. One pass
    // keeps the running list in ${topK} register pairs, so the shared traffic is
    // halved and nothing is written back. The (value desc, id asc) order and the
    // -1e30 empty-slot sentinel are identical to the old sort, so the emitted
    // ids/values are unchanged.
    var bv: array<f32, ${topK}>;
    var bi: array<u32, ${topK}>;
    for (var kk: u32 = 0u; kk < ${topK}u; kk = kk + 1u) {
      bv[kk] = -1e30;
      bi[kk] = 0u;
    }
    for (var q: u32 = 0u; q < 64u; q = q + 1u) {
      let cv = cand_v[q];
      let ci = cand_i[q];
      // Sentinel / padding rows read as "no candidate" and never enter the list.
      if (cv <= -1e30) { continue; }
      if (cv > bv[${topK - 1}u] || (cv == bv[${topK - 1}u] && ci < bi[${topK - 1}u])) {
        var pos: u32 = ${topK - 1}u;
        for (var kj: u32 = ${topK - 1}u; kj > 0u; kj = kj - 1u) {
          if (cv > bv[kj - 1u] || (cv == bv[kj - 1u] && ci < bi[kj - 1u])) {
            bv[kj] = bv[kj - 1u];
            bi[kj] = bi[kj - 1u];
            pos = kj - 1u;
          } else {
            break;
          }
        }
        bv[pos] = cv;
        bi[pos] = ci;
      }
    }
    let o = (params.cand_offset + wid.x) * ${topK}u;
    for (var kk2: u32 = 0u; kk2 < ${topK}u; kk2 = kk2 + 1u) {
      out_ids[o + kk2] = bi[kk2];
      out_vals[o + kk2] = bv[kk2];
    }
  }
}
`;
}

// Backwards-compatible name. `buildLmHeadWgsl` was the original entry point for
// the shared-x staged head with fused repeat-penalty + per-workgroup top-k; the
// canonical name now states the fusion explicitly. Both build the identical
// single-pass kernel.
export function buildLmHeadWgsl(quantKind, opts = {}) {
  return buildLmHeadFusedTopkWgsl(quantKind, opts);
}

// ---- 1b. CPU-side quant block reference (mirrors the WGSL word-read math) ------
//
// These are used by the CPU test gate to prove that the new 4-byte-at-a-time
// lane mapping dequantizes and dot-products every block exactly like the naive
// byte-by-byte GGML layout, including 2-byte-aligned block starts.

export const QUANT_BLOCKS = {
  q4k: { bytes: 144, cols: 256 },
  q5k: { bytes: 176, cols: 256 },
  q6k: { bytes: 210, cols: 256 },
  q8_0: { bytes: 34, cols: 32 },
};

export function f16ToF32(h) {
  const sign = (h & 0x8000) !== 0 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return sign * f * 2 ** -24;
  if (e === 31) return f ? NaN : sign * Infinity;
  return sign * (1 + f / 1024) * 2 ** (e - 15);
}

export function f32ToF16(v) {
  const buf = new Float32Array(1);
  const u32 = new Uint32Array(buf.buffer);
  buf[0] = v;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  let e = exp - 127 + 15;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    mant = (mant | 0x800000) >>> (1 - e);
    return sign | (mant >>> 13);
  }
  return sign | (e << 10) | (mant >>> 13);
}

function rdF16(buf, off) {
  return f16ToF32(buf[off] | (buf[off + 1] << 8));
}
function rdU32LE(buf, off) {
  return (buf[off] | (buf[off + 1] << 8) | (buf[off + 2] << 16) | (buf[off + 3] << 24)) >>> 0;
}
function rdI8LE(buf, off) {
  const v = buf[off];
  return v >= 128 ? v - 256 : v;
}
function scaleMinK4(buf, scOff, j) {
  if (j < 4) {
    return [buf[scOff + j] & 63, buf[scOff + j + 4] & 63];
  }
  const qj4 = buf[scOff + j + 4];
  const qjm4 = buf[scOff + j - 4];
  const qj = buf[scOff + j];
  return [(qj4 & 0x0f) | ((qjm4 >> 6) << 4), (qj4 >> 4) | ((qj >> 6) << 4)];
}

// Naive byte-by-byte dequant straight from the GGML block layout.
export function dequantBlockRef(kind, buf, base) {
  if (kind === 'q4k') {
    const out = new Float32Array(256);
    const d = rdF16(buf, base);
    const dmin = rdF16(buf, base + 2);
    for (let c = 0; c < 4; c++) {
      const sm1 = scaleMinK4(buf, base + 4, c * 2);
      const sm2 = scaleMinK4(buf, base + 4, c * 2 + 1);
      const ds1 = d * sm1[0];
      const dm1 = dmin * sm1[1];
      const ds2 = d * sm2[0];
      const dm2 = dmin * sm2[1];
      for (let i = 0; i < 32; i++) {
        const qb = buf[base + 16 + c * 32 + i];
        out[c * 64 + i] = ds1 * (qb & 0x0f) - dm1;
        out[c * 64 + 32 + i] = ds2 * (qb >> 4) - dm2;
      }
    }
    return out;
  }
  if (kind === 'q5k') {
    const out = new Float32Array(256);
    const d = rdF16(buf, base);
    const dmin = rdF16(buf, base + 2);
    for (let c = 0; c < 4; c++) {
      const sm1 = scaleMinK4(buf, base + 4, c * 2);
      const sm2 = scaleMinK4(buf, base + 4, c * 2 + 1);
      const ds1 = d * sm1[0];
      const dm1 = dmin * sm1[1];
      const ds2 = d * sm2[0];
      const dm2 = dmin * sm2[1];
      const u1 = 1 << (c * 2);
      const u2 = 2 << (c * 2);
      for (let i = 0; i < 32; i++) {
        const qh = buf[base + 16 + i];
        const ql = buf[base + 48 + c * 32 + i];
        const v1 = (ql & 0x0f) + ((qh & u1) !== 0 ? 16 : 0);
        const v2 = (ql >> 4) + ((qh & u2) !== 0 ? 16 : 0);
        out[c * 64 + i] = ds1 * v1 - dm1;
        out[c * 64 + 32 + i] = ds2 * v2 - dm2;
      }
    }
    return out;
  }
  if (kind === 'q6k') {
    const out = new Float32Array(256);
    const d = rdF16(buf, base + 208);
    for (let half = 0; half < 2; half++) {
      const qlBase = base + half * 64;
      const qhBase = base + 128 + half * 32;
      const scBase = base + 192 + half * 8;
      for (let l = 0; l < 32; l++) {
        const is = l >> 4;
        const ql0 = buf[qlBase + l];
        const ql1 = buf[qlBase + 32 + l];
        const qh = buf[qhBase + l];
        const q1 = ((ql0 & 0x0f) | ((qh & 3) << 4)) - 32;
        const q2 = ((ql1 & 0x0f) | (((qh >> 2) & 3) << 4)) - 32;
        const q3 = ((ql0 >> 4) | (((qh >> 4) & 3) << 4)) - 32;
        const q4 = ((ql1 >> 4) | (((qh >> 6) & 3) << 4)) - 32;
        const i = half * 128;
        out[i + l] = d * rdI8LE(buf, scBase + is) * q1;
        out[i + l + 32] = d * rdI8LE(buf, scBase + is + 2) * q2;
        out[i + l + 64] = d * rdI8LE(buf, scBase + is + 4) * q3;
        out[i + l + 96] = d * rdI8LE(buf, scBase + is + 6) * q4;
      }
    }
    return out;
  }
  // q8_0
  const out = new Float32Array(32);
  const d = rdF16(buf, base);
  for (let i = 0; i < 32; i++) out[i] = d * rdI8LE(buf, base + 2 + i);
  return out;
}

// Word-mapped dequant mirroring the optimized WGSL lane assignment.
export function dequantBlockWord(kind, buf, base, blocks = 1) {
  const out = new Float32Array(QUANT_BLOCKS[kind].cols);
  if (kind === 'q8_0') {
    const nb = blocks;
    for (let lane = 0; lane < 32; lane++) {
      const sub = lane >> 3;
      const io = (lane & 7) * 4;
      for (let b0 = 0; b0 < nb; b0 += 4) {
        const bi = b0 + sub;
        if (bi >= nb) continue;
        const bb = base + bi * 34;
        const d = rdF16(buf, bb);
        const qw = rdU32LE(buf, bb + 2 + io);
        for (let t = 0; t < 4; t++) {
          const qb = (qw >>> (t * 8)) & 0xff;
          out[bi * 32 + io + t] = d * (qb >= 128 ? qb - 256 : qb);
        }
      }
    }
    return out;
  }
  const d = kind === 'q6k' ? rdF16(buf, base + 208) : rdF16(buf, base);
  const dmin = kind === 'q6k' ? 0 : rdF16(buf, base + 2);
  for (let lane = 0; lane < 32; lane++) {
    if (kind === 'q4k') {
      const c = lane >> 3;
      const io = (lane & 7) * 4;
      const sm1 = scaleMinK4(buf, base + 4, c * 2);
      const sm2 = scaleMinK4(buf, base + 4, c * 2 + 1);
      const ds1 = d * sm1[0];
      const dm1 = dmin * sm1[1];
      const ds2 = d * sm2[0];
      const dm2 = dmin * sm2[1];
      const qw = rdU32LE(buf, base + 16 + c * 32 + io);
      for (let t = 0; t < 4; t++) {
        const qb = (qw >>> (t * 8)) & 0xff;
        out[c * 64 + io + t] = ds1 * (qb & 0x0f) - dm1;
        out[c * 64 + 32 + io + t] = ds2 * (qb >>> 4) - dm2;
      }
    } else if (kind === 'q5k') {
      const c = lane >> 3;
      const io = (lane & 7) * 4;
      const sm1 = scaleMinK4(buf, base + 4, c * 2);
      const sm2 = scaleMinK4(buf, base + 4, c * 2 + 1);
      const ds1 = d * sm1[0];
      const dm1 = dmin * sm1[1];
      const ds2 = d * sm2[0];
      const dm2 = dmin * sm2[1];
      const qw = rdU32LE(buf, base + 48 + c * 32 + io);
      const hw = rdU32LE(buf, base + 16 + io);
      const u1 = 1 << (c * 2);
      const u2 = 2 << (c * 2);
      for (let t = 0; t < 4; t++) {
        const qb = (qw >>> (t * 8)) & 0xff;
        const hb = (hw >>> (t * 8)) & 0xff;
        const v1 = (qb & 0x0f) + ((hb & u1) !== 0 ? 16 : 0);
        const v2 = (qb >> 4) + ((hb & u2) !== 0 ? 16 : 0);
        out[c * 64 + io + t] = ds1 * v1 - dm1;
        out[c * 64 + 32 + io + t] = ds2 * v2 - dm2;
      }
    } else {
      const hf = lane >> 4;
      const kk = lane & 15;
      const qlo = kk * 4;
      const qw = rdU32LE(buf, base + hf * 64 + qlo);
      const hiReg = qlo >= 32;
      const lq = hiReg ? qlo - 32 : qlo;
      const hw = rdU32LE(buf, base + 128 + hf * 32 + lq);
      const isIdx = lq >> 4;
      const sbase = base + 192 + hf * 8 + isIdx;
      const scA = rdI8LE(buf, sbase);
      const scB = rdI8LE(buf, sbase + 2);
      const scC = rdI8LE(buf, sbase + 4);
      const scD = rdI8LE(buf, sbase + 6);
      const sh0 = hiReg ? 2 : 0;
      const sh1 = hiReg ? 6 : 4;
      const dsA = d * (hiReg ? scB : scA);
      const dsB = d * (hiReg ? scD : scC);
      const offA = hiReg ? lq + 32 : lq;
      const offB = hiReg ? lq + 96 : lq + 64;
      for (let t = 0; t < 4; t++) {
        const qb = (qw >>> (t * 8)) & 0xff;
        const hb = (hw >>> (t * 8)) & 0xff;
        const vA = ((qb & 0x0f) | (((hb >>> sh0) & 3) << 4)) - 32;
        const vB = ((qb >> 4) | (((hb >>> sh1) & 3) << 4)) - 32;
        out[hf * 128 + offA + t] = dsA * vA;
        out[hf * 128 + offB + t] = dsB * vB;
      }
    }
  }
  return out;
}

// Dot product mirroring the WGSL accumulation order (per lane, 8 columns).
export function dotBlockWord(kind, buf, base, x, blocks = 1) {
  let acc = 0;
  if (kind === 'q8_0') {
    const nb = blocks;
    for (let lane = 0; lane < 32; lane++) {
      const sub = lane >> 3;
      const io = (lane & 7) * 4;
      for (let b0 = 0; b0 < nb; b0 += 4) {
        const bi = b0 + sub;
        if (bi >= nb) continue;
        const bb = base + bi * 34;
        const d = rdF16(buf, bb);
        const qw = rdU32LE(buf, bb + 2 + io);
        for (let t = 0; t < 4; t++) {
          const qb = (qw >>> (t * 8)) & 0xff;
          const q = qb >= 128 ? qb - 256 : qb;
          acc += d * q * x[bi * 32 + io + t];
        }
      }
    }
    return acc;
  }
  const d = kind === 'q6k' ? rdF16(buf, base + 208) : rdF16(buf, base);
  const dmin = kind === 'q6k' ? 0 : rdF16(buf, base + 2);
  for (let lane = 0; lane < 32; lane++) {
    if (kind === 'q4k' || kind === 'q5k') {
      const c = lane >> 3;
      const io = (lane & 7) * 4;
      const sm1 = scaleMinK4(buf, base + 4, c * 2);
      const sm2 = scaleMinK4(buf, base + 4, c * 2 + 1);
      const ds1 = d * sm1[0];
      const dm1 = dmin * sm1[1];
      const ds2 = d * sm2[0];
      const dm2 = dmin * sm2[1];
      const qw = rdU32LE(buf, base + (kind === 'q4k' ? 16 : 48) + c * 32 + io);
      const hw = kind === 'q5k' ? rdU32LE(buf, base + 16 + io) : 0;
      const u1 = 1 << (c * 2);
      const u2 = 2 << (c * 2);
      for (let t = 0; t < 4; t++) {
        const qb = (qw >>> (t * 8)) & 0xff;
        let wlo;
        let whi;
        if (kind === 'q4k') {
          wlo = ds1 * (qb & 0x0f) - dm1;
          whi = ds2 * (qb >>> 4) - dm2;
        } else {
          const hb = (hw >>> (t * 8)) & 0xff;
          const v1 = (qb & 0x0f) + ((hb & u1) !== 0 ? 16 : 0);
          const v2 = (qb >> 4) + ((hb & u2) !== 0 ? 16 : 0);
          wlo = ds1 * v1 - dm1;
          whi = ds2 * v2 - dm2;
        }
        acc += wlo * x[c * 64 + io + t] + whi * x[c * 64 + 32 + io + t];
      }
    } else {
      const hf = lane >> 4;
      const kk = lane & 15;
      const qlo = kk * 4;
      const qw = rdU32LE(buf, base + hf * 64 + qlo);
      const hiReg = qlo >= 32;
      const lq = hiReg ? qlo - 32 : qlo;
      const hw = rdU32LE(buf, base + 128 + hf * 32 + lq);
      const isIdx = lq >> 4;
      const sbase = base + 192 + hf * 8 + isIdx;
      const scA = rdI8LE(buf, sbase);
      const scB = rdI8LE(buf, sbase + 2);
      const scC = rdI8LE(buf, sbase + 4);
      const scD = rdI8LE(buf, sbase + 6);
      const sh0 = hiReg ? 2 : 0;
      const sh1 = hiReg ? 6 : 4;
      const dsA = d * (hiReg ? scB : scA);
      const dsB = d * (hiReg ? scD : scC);
      const offA = hiReg ? lq + 32 : lq;
      const offB = hiReg ? lq + 96 : lq + 64;
      for (let t = 0; t < 4; t++) {
        const qb = (qw >>> (t * 8)) & 0xff;
        const hb = (hw >>> (t * 8)) & 0xff;
        const vA = ((qb & 0x0f) | (((hb >>> sh0) & 3) << 4)) - 32;
        const vB = ((qb >> 4) | (((hb >>> sh1) & 3) << 4)) - 32;
        acc += dsA * vA * x[hf * 128 + offA + t] + dsB * vB * x[hf * 128 + offB + t];
      }
    }
  }
  return acc;
}

// ---- 2. RMSNorm Shader (@workgroup_size(256)) — one workgroup per token ---------

// RMSNorm over one row of E elements. Each lane accumulates `vec4<f32>` column
// groups (coalesced 16-byte reads) plus an exact scalar tail when E % 4 != 0, and
// the row sum uses subgroupAdd when a 16/32/64-lane subgroup is available,
// otherwise the 8-stage shared-memory tree. The second (write) pass reuses the
// same vec4 grouping for x and the per-column norm weight.
export function buildRmsNormWgsl(opts = {}) {
  const sgMode = opts.subgroups
    ? chooseReductionSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode !== 'barrier';
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, false);
  return /* wgsl */ `${enable}
struct NormParams {
  n: u32,
  eps: f32,
  row_offset: u32,
  _p1: u32,
}
@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> w_norm: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(3) var<uniform> params: NormParams;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  let tid = lid.x;
  let n = params.n;
  let base = wid.x * n;
  // Task 6310: row_offset lets one workgroup normalize an arbitrary input row
  // (e.g. row M - 1 of a prefill chunk) while still writing output row wid.x.
  // Keeping the offset in the uniform (not a buffer binding offset) makes it
  // exact for any E, including E % 64 != 0 where (M - 1) * E * 4 is not 256-byte
  // aligned.
  let in_base = (wid.x + params.row_offset) * n;
  let nvec = n >> 2u;
  // Task 6440: one tail base for both passes so the scalar column offset is
  // computed once, and one row pointer per vec4 group so the four components
  // share p instead of repeating in_base + i in every index.
  let tail = nvec << 2u;
  var ss: f32 = 0.0;
  for (var v: u32 = tid; v < nvec; v = v + 256u) {
    let i = v << 2u;
    let p = in_base + i;
    let v4 = vec4<f32>(x_in[p], x_in[p + 1u], x_in[p + 2u], x_in[p + 3u]);
    ss = ss + dot(v4, v4);
  }
  for (var i: u32 = tail + tid; i < n; i = i + 256u) {
    let x = x_in[in_base + i];
    ss = ss + x * x;
  }
${emitFullReduce('ss', useSg, 'smem')}
  let inv = inverseSqrt(smem[0] / f32(n) + params.eps);
  for (var v: u32 = tid; v < nvec; v = v + 256u) {
    let i = v << 2u;
    let p = in_base + i;
    let x4 = vec4<f32>(x_in[p], x_in[p + 1u], x_in[p + 2u], x_in[p + 3u]);
    let w4 = vec4<f32>(w_norm[i], w_norm[i + 1u], w_norm[i + 2u], w_norm[i + 3u]);
    let y4 = x4 * inv * w4;
    let q = base + i;
    y_out[q] = y4.x;
    y_out[q + 1u] = y4.y;
    y_out[q + 2u] = y4.z;
    y_out[q + 3u] = y4.w;
  }
  for (var i: u32 = tail + tid; i < n; i = i + 256u) {
    y_out[base + i] = x_in[in_base + i] * inv * w_norm[i];
  }
}
`;
}

// ---- 3. GDN Depthwise Causal Conv1D + SiLU (sequential over M tokens) -----------

const WGSL_GDN_CONV = /* wgsl */ `
${WGSL_MATH}
struct ConvParams {
  cd: u32,
  d_conv: u32,
  m: u32,
  _p0: u32,
}
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> conv_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> conv_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> conv_out: array<f32>;
@group(0) @binding(4) var<uniform> params: ConvParams;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= params.cd) { return; }
  let dc = params.d_conv;
  let cs = dc - 1u;
  let w_base = c * dc;
  let s_base = c * cs;
  for (var mi: u32 = 0u; mi < params.m; mi = mi + 1u) {
    let toff = mi * params.cd;
    let cur = qkv[toff + c];
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < cs; t = t + 1u) {
      acc = acc + conv_w[w_base + t] * conv_state[s_base + t];
    }
    acc = acc + conv_w[w_base + cs] * cur;
    for (var t: u32 = 0u; t + 1u < cs; t = t + 1u) {
      conv_state[s_base + t] = conv_state[s_base + t + 1u];
    }
    if (cs > 0u) {
      conv_state[s_base + cs - 1u] = cur;
    }
    conv_out[toff + c] = silu(acc);
  }
}
`;

// Vectorized depthwise causal conv1d: one lane owns four contiguous channels of
// the row-major QKV stream, so the per-token input and SiLU output move as
// `vec4<f32>` (coalesced 16-byte transactions). The per-channel conv weight and
// ring-buffer state remain strided scalar reads/writes because their layouts are
// channel-major (c*d_conv + t / c*(d_conv-1) + t), but the four channels are
// advanced independently in one pass. Only valid when cd % 4 == 0; the engine
// keeps WGSL_GDN_CONV as the arbitrary-width scalar fallback.
//
// Task 6275: the `d_conv == 4` fast path (cs == 3, the Qwen3.5 GDN shape) keeps
// the whole 3-tap history in registers (`s0, s1, s2`) for the entire token loop.
// `conv_state` is loaded ONCE per channel group before `mi = 0..M-1`, shifted
// purely in registers (`s0 = s1; s1 = s2; s2 = cur;`) and written back ONCE
// after the loop, instead of the old read+shift+write of all `cs` slots on
// EVERY token. That cuts `conv_state` global traffic by Mx (4x-16x) across all
// 18 GDN layers. The conv weights are loop-invariant too, so they are hoisted
// into `w0..w3` registers. Any other `d_conv` takes the exact generic branch
// below, which still shifts the global ring buffer one token at a time.
export function buildGdnConvVec4Wgsl() {
  const chans = [0, 1, 2, 3];
  const curLoads = chans.map((k) => `qkv[toff + c0 + ${k}u]`).join(', ');
  // Fast path (d_conv == 4): fully unrolled constant state/weight columns.
  const stateAt = (t) => chans.map((k) => `conv_state[(c0 + ${k}u) * cs + ${t}u]`).join(', ');
  const weightAt = (t) => chans.map((k) => `conv_w[(c0 + ${k}u) * dc + ${t}u]`).join(', ');
  const stateStore = (name, t) =>
    chans.map((k) => `conv_state[(c0 + ${k}u) * cs + ${t}u] = ${name}[${k}];`).join('\n    ');
  const outStores = chans.map((k) => `conv_out[toff + c0 + ${k}u] = out4[${k}];`).join('\n      ');
  // Generic fallback (d_conv != 4): dynamic `t` loop over the global ring buffer.
  const sLoads = chans.map((k) => `conv_state[(c0 + ${k}u) * cs + t]`).join(', ');
  const wLoads = chans.map((k) => `conv_w[(c0 + ${k}u) * dc + t]`).join(', ');
  const shift = chans
    .map(
      (k) =>
        `conv_state[(c0 + ${k}u) * cs + t] = conv_state[(c0 + ${k}u) * cs + t + 1u];`,
    )
    .join('\n        ');
  const wTail = chans.map((k) => `conv_w[(c0 + ${k}u) * dc + cs]`).join(', ');
  const sTail = chans
    .map((k) => `conv_state[(c0 + ${k}u) * cs + cs - 1u] = cur[${k}];`)
    .join('\n        ');
  return /* wgsl */ `
${WGSL_MATH}
struct ConvParams {
  cd: u32,
  d_conv: u32,
  m: u32,
  _p0: u32,
}
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> conv_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> conv_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> conv_out: array<f32>;
@group(0) @binding(4) var<uniform> params: ConvParams;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c0 = gid.x * 4u;
  if (c0 >= params.cd) { return; }
  let dc = params.d_conv;
  let cs = dc - 1u;
  // Task 6425: advance the per-token row offset by a running += cd instead of
  // recomputing mi * cd at each token's load and store sites.
  var toff: u32 = 0u;
  if (dc == 4u) {
    // Register-resident 3-tap window: 1 conv_state load + 1 store per chunk.
    var s0 = vec4<f32>(${stateAt(0)});
    var s1 = vec4<f32>(${stateAt(1)});
    var s2 = vec4<f32>(${stateAt(2)});
    let w0 = vec4<f32>(${weightAt(0)});
    let w1 = vec4<f32>(${weightAt(1)});
    let w2 = vec4<f32>(${weightAt(2)});
    let w3 = vec4<f32>(${weightAt(3)});
    for (var mi: u32 = 0u; mi < params.m; mi = mi + 1u) {
      let cur = vec4<f32>(${curLoads});
      let acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
      s0 = s1;
      s1 = s2;
      s2 = cur;
      let out4 = vec4<f32>(silu(acc.x), silu(acc.y), silu(acc.z), silu(acc.w));
      ${outStores}
      toff = toff + params.cd;
    }
    ${stateStore('s0', 0)}
    ${stateStore('s1', 1)}
    ${stateStore('s2', 2)}
  } else {
    // Exact generic fallback: arbitrary d_conv, global ring-buffer shift.
    for (var mi: u32 = 0u; mi < params.m; mi = mi + 1u) {
      let cur = vec4<f32>(${curLoads});
      var acc = vec4<f32>(0.0);
      for (var t: u32 = 0u; t < cs; t = t + 1u) {
        acc = acc + vec4<f32>(${wLoads}) * vec4<f32>(${sLoads});
      }
      acc = acc + vec4<f32>(${wTail}) * cur;
      for (var t: u32 = 0u; t + 1u < cs; t = t + 1u) {
        ${shift}
      }
      if (cs > 0u) {
        ${sTail}
      }
      let out4 = vec4<f32>(silu(acc.x), silu(acc.y), silu(acc.z), silu(acc.w));
      ${outStores}
      toff = toff + params.cd;
    }
  }
}
`;
}

// Select the vec4 conv when the channel count is 4-aligned, else the scalar path.
export function buildGdnConvWgsl(opts = {}) {
  return opts.vec4 ? buildGdnConvVec4Wgsl() : WGSL_GDN_CONV;
}

// ---- 4. GDN Recurrence + L2-Norm + Gated RMSNorm (16 workgroups x 128 threads) -
// Sequential over M tokens (causal state); 7 storage bindings + 1 uniform (<= 8).

// Task 6605: shared emission pieces for the GDN step kernels' hoisted gate
// (decay/beta) path and token-invariant L2 scale. `opts.chunkGates` precomputes
// the whole chunk's per-token `exp(ssm_const[h] * softplus(alpha + ssm_const[nv+h]))`
// and `sigmoid(beta)` in parallel (one lane per token, 128 tokens per pass) into
// shared arrays BEFORE the token loop, so the M sequential transcendental chains
// leave the token-loop critical path and the loop only reads the arrays. The f32
// formula and inputs are unchanged, so eg/b stay bit-identical. Tokens at index
// >= 128 (never produced by the engine, whose prefill chunk is clamped to <= 128)
// fall back to the exact lane-0 computation, keeping the kernel correct for any
// M. `dk_rsqrt = inverseSqrt(f32(dk))` is token-invariant and hoisted in both
// modes.
function gdnGatePieces(opts = {}) {
  const chunkGates = opts.chunkGates === true;
  const gateArrays = chunkGates
    ? `var<workgroup> s_egv: array<f32, 128>;
var<workgroup> s_bv: array<f32, 128>;
`
    : '';
  const gatePre = chunkGates
    ? `
  // Task 6605: chunk-wide gate precompute, one lane per token, before the loop.
  for (var g: u32 = j; g < min(params.m, 128u); g = g + 128u) {
    s_egv[g] = exp(ssm_const[h] * softplus(alpha_buf[g * nv + h] + ssm_const[nv + h]));
    s_bv[g] = sigmoid(beta_buf[g * nv + h]);
  }
  workgroupBarrier();
`
    : '';
  const gateLane0 = chunkGates
    ? ''
    : `    if (j == 0u) {
      s_eg = exp(ssm_const[h] * softplus(alpha_buf[mi * nv + h] + ssm_const[nv + h]));
      s_b = sigmoid(beta_buf[mi * nv + h]);
    }
`;
  const gatePick = chunkGates
    ? `    var eg_tok: f32 = 0.0;
    var b_tok: f32 = 0.0;
    if (mi < 128u) {
      eg_tok = s_egv[mi];
      b_tok = s_bv[mi];
    } else {
      if (j == 0u) {
        s_eg = exp(ssm_const[h] * softplus(alpha_buf[mi * nv + h] + ssm_const[nv + h]));
        s_b = sigmoid(beta_buf[mi * nv + h]);
      }
      workgroupBarrier();
      eg_tok = s_eg;
      b_tok = s_b;
    }
`
    : '';
  return {
    chunkGates,
    gateArrays,
    gatePre,
    gateLane0,
    gatePick,
    gateBind: chunkGates ? '    let eg = eg_tok;\n    let b = b_tok;' : '    let eg = s_eg;\n    let b = s_b;',
    dkRsqrt: 'dk_rsqrt',
  };
}

// Vectorized fast path: one lane owns four contiguous `dv` columns, so the
// `nv * dk * dv` recurrent state is read/written as `vec4<f32>` along the
// innermost dimension (coalesced 16-byte transactions) instead of scalar strided
// accesses. `q`/`k` are L2-normalized once per token into shared memory, and the
// per-head gate decay (`exp`/`softplus`) and beta sigmoid are computed exactly
// once (lane 0) rather than redundantly in every lane. Requires dv % 4 == 0;
// otherwise the engine selects WGSL_GDN_STEP_SCALAR below.
//
// Reduction shape (task 6150). The workgroup is 128 lanes, all inside one head,
// so it is 1D-safe for any 16/32/64-lane subgroup: `emitFullReduce` drops each
// of the three 7-stage barrier trees (q L2, k L2, out RMSNorm) to one
// subgroupAdd + two barriers. With `subgroups: false` the exact 7-stage tree is
// kept. Lane 0's `s_eg`/`s_b` write is folded under the first q-reduction
// barrier instead of taking its own barrier, and the end-of-token barrier keeps
// `red`/`sq`/`sk` race-free across iterations.
export function buildGdnStepWgsl(opts = {}) {
  const sgMode = opts.subgroups
    ? chooseReductionSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode !== 'barrier';
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, false);
  const qReduce = emitFullReduce('q_raw * q_raw', useSg, 'red', 128);
  const kReduce = emitFullReduce('k_raw * k_raw', useSg, 'red', 128);
  const oReduce = emitFullReduce('dot(out4, out4)', useSg, 'red', 128);
  // Task 6605: hoisted chunk-wide decay/beta + token-invariant L2 scale.
  const { chunkGates, gateArrays, gatePre, gateLane0, gatePick, gateBind, dkRsqrt } = gdnGatePieces(opts);
  // Task 6660: the loop-tail barrier is only needed by the subgroup reduction.
  // Subgroup mode writes `red[tid / sg_size]` as the FIRST shared-memory action
  // of the next token (before any barrier), so without a trailing barrier that
  // store could race this token's `red[0]` read (`o_inv`). Barrier mode stages
  // sq/sk and takes a full workgroup barrier BEFORE it touches `red` again, and
  // that barrier already orders every lane's pass-2 sq/sk reads and `red[0]`
  // read ahead of the next token, so the extra barrier is redundant there.
  const loopTailBarrier = useSg
    ? `    // Task 6660: subgroup mode stores red[] before its first barrier, so keep
    // the trailing barrier that orders it after this token's red[0] read.
    workgroupBarrier();
`
    : `    // Task 6660: barrier mode's qkReduce stages sq/sk and barriers before it
    // touches red again, so the o-reduction barriers already order this token's
    // pass-2 reads (and red[0]) ahead of the next token: no trailing barrier.
`;
  // Task 6195. Default (barrier) path: fuse the q and k squared-norm reductions
  // into ONE two-array shared-memory tree. Both partials stage into sq/sk before
  // the first barrier, so each of the 7 stages costs a single barrier instead of
  // two sequential 7-stage trees (14 barriers -> 7), and the separate sq/sk
  // publish barriers fold into the tree's first/final barriers. The math order
  // per array is unchanged (identical tree), so results stay bit-identical. The
  // subgroup path keeps its two 1-2 barrier subgroupAdd folds.
  const qkReduce = useSg
    ? `${qReduce}
    let q_inv = inverseSqrt(red[0] + params.eps) * ${dkRsqrt};
${gateBind}
    sq[j] = q_raw * q_inv;
    workgroupBarrier();
${kReduce}
    let k_inv = inverseSqrt(red[0] + params.eps);
    sk[j] = k_raw * k_inv;
    workgroupBarrier();`
    : `{
  sq[j] = q_raw * q_raw;
  sk[j] = k_raw * k_raw;
  workgroupBarrier();
  var stride: u32 = 64u;
  while (stride > 0u) {
    if (j < stride) {
      sq[j] = sq[j] + sq[j + stride];
      sk[j] = sk[j] + sk[j + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
}
    let q_inv = inverseSqrt(sq[0] + params.eps) * ${dkRsqrt};
    let k_inv = inverseSqrt(sk[0] + params.eps);
${gateBind}
    workgroupBarrier();
    sq[j] = q_raw * q_inv;
    sk[j] = k_raw * k_inv;
    workgroupBarrier();`;
  // Task 6225: 4-row register tile over dk. Each step hoists four `sk`/`sq` row
  // scalars into a vec4 register and streams four contiguous state rows, which
  // removes three quarters of the loop-control instructions and lets the driver
  // coalesce the row reads. `dk % 4 != 0` falls through to a scalar tail, so the
  // vec4 path only requires `dv % 4 == 0` (the 16-byte inner dimension).
  const tileDecls = [1, 2, 3].map((i) => `        let i${i} = i${i - 1} + dv;`).join('\n');
  const p1Rows = [0, 1, 2, 3]
    .map((i) => {
      const idx = i === 0 ? 'i0' : `i${i}`;
      const c = 'xyzw'[i];
      return `        sk_dot = sk_dot + sk4p1.${c} * vec4<f32>(ssm_state[${idx}], ssm_state[${idx} + 1u], ssm_state[${idx} + 2u], ssm_state[${idx} + 3u]);`;
    })
    .join('\n');
  const p2Rows = [0, 1, 2, 3]
    .map((i) => {
      const idx = i === 0 ? 'i0' : `i${i}`;
      const c = 'xyzw'[i];
      return `        let sv${i} = vec4<f32>(ssm_state[${idx}], ssm_state[${idx} + 1u], ssm_state[${idx} + 2u], ssm_state[${idx} + 3u]) * eg + sk4p2.${c} * delta;
        ssm_state[${idx}] = sv${i}.x;
        ssm_state[${idx} + 1u] = sv${i}.y;
        ssm_state[${idx} + 2u] = sv${i}.z;
        ssm_state[${idx} + 3u] = sv${i}.w;
        out4 = out4 + sq4p2.${c} * sv${i};`;
    })
    .join('\n');
  return /* wgsl */ `${enable}${WGSL_MATH}
struct GdnParams {
  nk: u32,
  nv: u32,
  dk: u32,
  dv: u32,
  eps: f32,
  m: u32,
  _p0: u32,
  _p1: u32,
}
@group(0) @binding(0) var<storage, read> conv_out: array<f32>;
@group(0) @binding(1) var<storage, read> z_buf: array<f32>;
@group(0) @binding(2) var<storage, read> alpha_buf: array<f32>;
@group(0) @binding(3) var<storage, read> beta_buf: array<f32>;
@group(0) @binding(4) var<storage, read> ssm_const: array<f32>;
@group(0) @binding(5) var<storage, read_write> ssm_state: array<f32>;
@group(0) @binding(6) var<storage, read_write> gdn_y: array<f32>;
@group(0) @binding(7) var<uniform> params: GdnParams;

var<workgroup> sq: array<f32, 128>;
var<workgroup> sk: array<f32, 128>;
var<workgroup> red: array<f32, 128>;
var<workgroup> s_eg: f32;
var<workgroup> s_b: f32;
${gateArrays}
@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  let h = wid.x;
  let j = lid.x;
  let tid = j;
  let dk = params.dk;
  let dv = params.dv;
  let nv = params.nv;
  let kd = params.nk * dk;
  let vd = nv * dv;
  let qkv_dim = 2u * kd + vd;
  let kh = h % params.nk;
  let s_base = h * dk * dv;
  let c0 = j * 4u;
  let is_active = c0 < dv;
  // Task 6660: this lane's state base (head slice + first owned column) is
  // token-invariant, so hoist it into one register. The recurrence then indexes
  // a row with a single ssmOff + r * dv add instead of re-deriving
  // s_base + r * dv + c0 at every load/store site.
  let ssmOff = s_base + c0;
  // Task 6605: token-invariant q L2 scale, hoisted out of the token loop.
  let dk_rsqrt = inverseSqrt(f32(dk));

  // Task 6425: the per-column gated-RMSNorm weight (ssm_const[2*nv + c0..]) is
  // token-invariant, so hoist it into a register once per lane instead of
  // reloading it from global memory on every token. Guarded by is_active so
  // inactive lanes never index past the dv-wide weight region.
  var nrm4 = vec4<f32>(0.0);
  if (is_active) {
    nrm4 = vec4<f32>(
      ssm_const[2u * nv + c0],
      ssm_const[2u * nv + c0 + 1u],
      ssm_const[2u * nv + c0 + 2u],
      ssm_const[2u * nv + c0 + 3u],
    );
  }

${gatePre}
  var toff: u32 = 0u;
  var yoff: u32 = h * dv + c0;
  for (var mi: u32 = 0u; mi < params.m; mi = mi + 1u) {
    // Per-token output base (z_buf / gdn_y share the same [M, nv*dv] layout),
    // advanced by a running += instead of re-deriving mi*vd + h*dv + c0 at each
    // of the eight load/store sites (task 6605).
${gatePick}
    // 1. Per-head gate scalars. Written before the first barrier of the q
    // reduction so the q tree synchronises them for free (no dedicated
    // s_eg/s_b barrier). The end-of-token barrier guards the next write.
    // Task 6605: opts.chunkGates replaces this per-token lane-0 chain with
    // the chunk-wide precompute above (eg_tok/b_tok); the legacy lane-0 block
    // is emitted only when chunkGates is off.
${gateLane0}
    // 2. L2-normalize q and k once per token into shared. Both raw vectors are
    //    loaded up front so the default path can fold their squared-norm
    //    reductions into one two-array tree (see qkReduce).
    let q_raw = select(0.0, conv_out[toff + kh * dk + j], j < dk);
    let k_raw = select(0.0, conv_out[toff + kd + kh * dk + j], j < dk);
${qkReduce}

    // 3. Delta-rule recurrence: vec4 over the contiguous dv axis, 4-row
    //    register tile over dk (task 6225). One lane owns four contiguous dv
    //    columns; each step hoists four sk/sq row scalars into a vec4 and
    //    advances four state rows back-to-back, so only dk/4 loop iterations
    //    remain. dk % 4 != 0 runs the scalar tail below, keeping the vec4
    //    shader valid for any dk as long as dv % 4 == 0.
    var out4 = vec4<f32>(0.0);
    if (is_active) {
      let v4 = vec4<f32>(
        conv_out[toff + 2u * kd + h * dv + c0],
        conv_out[toff + 2u * kd + h * dv + c0 + 1u],
        conv_out[toff + 2u * kd + h * dv + c0 + 2u],
        conv_out[toff + 2u * kd + h * dv + c0 + 3u],
      );
      var sk_dot = vec4<f32>(0.0);
      let dk_tile = dk - (dk % 4u);
      // Pass 1: accumulate sk . state WITHOUT writing the decayed state back to
      // global memory. Task 6425 hoists the per-token decay out of the inner dot
      // loop: eg is a uniform scalar, so sum_r sk[r]*(state[r]*eg) ==
      // (sum_r sk[r]*state[r]) * eg. Accumulating the raw dot and folding eg
      // into delta once removes one multiply per state element from pass 1
      // (dk*4 multiplies per lane) while staying within 1e-4 parity.
      for (var r: u32 = 0u; r < dk_tile; r = r + 4u) {
        let sk4p1 = vec4<f32>(sk[r], sk[r + 1u], sk[r + 2u], sk[r + 3u]);
        let i0 = ssmOff + r * dv;
${tileDecls}
${p1Rows}
      }
      for (var r: u32 = dk_tile; r < dk; r = r + 1u) {
        let idxA = ssmOff + r * dv;
        let svA = vec4<f32>(
          ssm_state[idxA], ssm_state[idxA + 1u],
          ssm_state[idxA + 2u], ssm_state[idxA + 3u],
        );
        sk_dot = sk_dot + sk[r] * svA;
      }
      let delta = b * (v4 - sk_dot * eg);
      // Pass 2: single write of the new state (eg * state + sk * delta).
      for (var r: u32 = 0u; r < dk_tile; r = r + 4u) {
        let sk4p2 = vec4<f32>(sk[r], sk[r + 1u], sk[r + 2u], sk[r + 3u]);
        let sq4p2 = vec4<f32>(sq[r], sq[r + 1u], sq[r + 2u], sq[r + 3u]);
        let i0 = ssmOff + r * dv;
${tileDecls}
${p2Rows}
      }
      for (var r: u32 = dk_tile; r < dk; r = r + 1u) {
        let idxB = ssmOff + r * dv;
        let svB = vec4<f32>(
          ssm_state[idxB], ssm_state[idxB + 1u],
          ssm_state[idxB + 2u], ssm_state[idxB + 3u],
        ) * eg + sk[r] * delta;
        ssm_state[idxB] = svB.x;
        ssm_state[idxB + 1u] = svB.y;
        ssm_state[idxB + 2u] = svB.z;
        ssm_state[idxB + 3u] = svB.w;
        out4 = out4 + sq[r] * svB;
      }
    }

    // 4. Per-head RMSNorm over dv (vec4 partial sums) + SiLU(z) gate.
${oReduce}
    let o_inv = inverseSqrt(red[0] / f32(dv) + params.eps);
    if (is_active) {
      let z4 = vec4<f32>(
        z_buf[yoff],
        z_buf[yoff + 1u],
        z_buf[yoff + 2u],
        z_buf[yoff + 3u],
      );
      let y4 = out4 * o_inv * nrm4 * vec4<f32>(silu(z4.x), silu(z4.y), silu(z4.z), silu(z4.w));
      gdn_y[yoff] = y4.x;
      gdn_y[yoff + 1u] = y4.y;
      gdn_y[yoff + 2u] = y4.z;
      gdn_y[yoff + 3u] = y4.w;
    }
    // Task 6605: advance the per-token row offsets by a running add.
    toff = toff + qkv_dim;
    yoff = yoff + vd;
${loopTailBarrier}  }
}
`;
}

// Scalar fallback for models whose ssm_dv is not a multiple of 4 (the vec4 fast
// path above requires a 16-byte-aligned inner dimension). Identical math, one
// lane per dv column, kept for full generality.
const WGSL_GDN_STEP_SCALAR = /* wgsl */ `
${WGSL_MATH}
struct GdnParams {
  nk: u32,
  nv: u32,
  dk: u32,
  dv: u32,
  eps: f32,
  m: u32,
  _p0: u32,
  _p1: u32,
}
@group(0) @binding(0) var<storage, read> conv_out: array<f32>;
@group(0) @binding(1) var<storage, read> z_buf: array<f32>;
@group(0) @binding(2) var<storage, read> alpha_buf: array<f32>;
@group(0) @binding(3) var<storage, read> beta_buf: array<f32>;
@group(0) @binding(4) var<storage, read> ssm_const: array<f32>;
@group(0) @binding(5) var<storage, read_write> ssm_state: array<f32>;
@group(0) @binding(6) var<storage, read_write> gdn_y: array<f32>;
@group(0) @binding(7) var<uniform> params: GdnParams;

var<workgroup> sq: array<f32, 128>;
var<workgroup> sk: array<f32, 128>;
var<workgroup> red: array<f32, 128>;
var<workgroup> s_eg: f32;
var<workgroup> s_b: f32;

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let h = wid.x;
  let j = lid.x;
  let dk = params.dk;
  let dv = params.dv;
  let nv = params.nv;
  let kd = params.nk * dk;
  let vd = nv * dv;
  let qkv_dim = 2u * kd + vd;
  let kh = h % params.nk;
  let s_base = h * dk * dv;

  for (var mi: u32 = 0u; mi < params.m; mi = mi + 1u) {
    let toff = mi * qkv_dim;

    let q_raw = select(0.0, conv_out[toff + kh * dk + j], j < dk);
    let k_raw = select(0.0, conv_out[toff + kd + kh * dk + j], j < dk);
    red[j] = q_raw * q_raw;
    workgroupBarrier();
    for (var s: u32 = 64u; s > 0u; s = s >> 1u) {
      if (j < s) { red[j] = red[j] + red[j + s]; }
      workgroupBarrier();
    }
    let q_inv = inverseSqrt(red[0] + params.eps) * inverseSqrt(f32(dk));
    sq[j] = q_raw * q_inv;
    workgroupBarrier();

    red[j] = k_raw * k_raw;
    workgroupBarrier();
    for (var s: u32 = 64u; s > 0u; s = s >> 1u) {
      if (j < s) { red[j] = red[j] + red[j + s]; }
      workgroupBarrier();
    }
    let k_inv = inverseSqrt(red[0] + params.eps);
    sk[j] = k_raw * k_inv;
    workgroupBarrier();

    if (j == 0u) {
      s_eg = exp(ssm_const[h] * softplus(alpha_buf[mi * nv + h] + ssm_const[nv + h]));
      s_b = sigmoid(beta_buf[mi * nv + h]);
    }
    workgroupBarrier();
    let eg = s_eg;
    let b = s_b;
    let v_j = select(0.0, conv_out[toff + 2u * kd + h * dv + j], j < dv);

    var sk_dot: f32 = 0.0;
    if (j < dv) {
      // Pass 1: dot(sk, eg*state) without a redundant state store; the decay is
      // recomputed from the original state in pass 2 (bit-identical, one store).
      for (var r: u32 = 0u; r < dk; r = r + 1u) {
        let idx = s_base + r * dv + j;
        sk_dot = sk_dot + sk[r] * (ssm_state[idx] * eg);
      }
    }
    let delta_j = b * (v_j - sk_dot);
    var out_j: f32 = 0.0;
    if (j < dv) {
      for (var r: u32 = 0u; r < dk; r = r + 1u) {
        let idx = s_base + r * dv + j;
        let sv = ssm_state[idx] * eg + sk[r] * delta_j;
        ssm_state[idx] = sv;
        out_j = out_j + sq[r] * sv;
      }
    }

    red[j] = select(0.0, out_j * out_j, j < dv);
    workgroupBarrier();
    for (var s: u32 = 64u; s > 0u; s = s >> 1u) {
      if (j < s) { red[j] = red[j] + red[j + s]; }
      workgroupBarrier();
    }
    let o_inv = inverseSqrt(red[0] / f32(dv) + params.eps);
    if (j < dv) {
      let z_val = z_buf[mi * vd + h * dv + j];
      let norm_j = ssm_const[2u * nv + j];
      gdn_y[mi * vd + h * dv + j] = out_j * o_inv * norm_j * silu(z_val);
    }
    workgroupBarrier();
  }
}
`;

// ---- 4b. Fused GDN conv1d + SiLU + delta-rule step (single dispatch) ---------
// Task 6465: when the model's value-head count equals its key-head count
// (`ssm_nv == ssm_nk`, the Qwen3.5 GDN shape: 16 == 16), each value head `h`
// owns a *distinct* q/k channel range `[h*dk, h*dk+dk)` (and `kd + ...`), so a
// single 128-lane workgroup per head can advance the depthwise conv_state for
// its own q/k/v channels exactly once, keep the conv+SiLU result in registers,
// and feed it straight into the L2-norm reduction and the recurrence. That
// removes the separate gdnConv dispatch and the whole [M, qkv_dim] `conv_out`
// global round-trip (write + re-read) across every GDN layer, cutting one
// dispatch and one full qkv-width buffer pass per token per GDN layer.
//
// Correctness note (why `ssm_nv == ssm_nk` is required): gdnStep workgroup `h`
// reads q/k channels for `kh = h % nk`. When `nv > nk` several heads share one
// q/k range, so folding the conv in would advance the same conv_state ring
// buffer once per sharing head; when `nv < nk` some q/k ranges would never be
// convolved. Only `nv == nk` gives each workgroup a private q/k channel set, so
// the engine selects this kernel exactly then (else it keeps the two-dispatch
// conv + step pair).
//
// Bindings (8 storage <= 8 + 1 uniform): the depthwise conv weights are appended
// to the `ssm_const` buffer at `params.convBase` (= 2*nv + dv), so this kernel
// needs no extra binding beyond the existing ssm_const one; conv_state is the
// only new storage buffer versus buildGdnStepWgsl (conv_out is gone).
export function buildGdnConvStepWgsl(opts = {}) {
  const sgMode = opts.subgroups
    ? chooseReductionSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode !== 'barrier';
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, false);
  const qReduce = emitFullReduce('q_raw * q_raw', useSg, 'red', 128);
  const kReduce = emitFullReduce('k_raw * k_raw', useSg, 'red', 128);
  const oReduce = emitFullReduce('dot(out4, out4)', useSg, 'red', 128);
  // Task 6605: same token-invariant hoists as buildGdnStepWgsl -- the q L2
  // scale's `inverseSqrt(f32(dk))` becomes one register, and `opts.chunkGates`
  // moves the per-token decay/beta off the token-loop critical path into a
  // parallel chunk-wide precompute (one lane per token, 128 tokens per pass).
  const { chunkGates, gateArrays, gatePre, gateLane0, gatePick, gateBind, dkRsqrt } = gdnGatePieces(opts);
  // Task 6660: same loop-tail barrier rule as buildGdnStepWgsl. Subgroup mode's
  // next-token red[] store precedes its first barrier, so it keeps the trailing
  // barrier; barrier mode's qkReduce already barriers before touching red again,
  // so the extra per-token barrier is redundant and elided.
  const loopTailBarrier = useSg
    ? `    // Task 6660: subgroup mode stores red[] before its first barrier, so keep
    // the trailing barrier that orders it after this token's red[0] read.
    workgroupBarrier();
`
    : `    // Task 6660: barrier mode's qkReduce stages sq/sk and barriers before it
    // touches red again, so the o-reduction barriers already order this token's
    // pass-2 reads (and red[0]) ahead of the next token: no trailing barrier.
`;
  // Same fused q/k squared-norm tree as buildGdnStepWgsl (task 6195).
  const qkReduce = useSg
    ? `${qReduce}
    let q_inv = inverseSqrt(red[0] + params.eps) * ${dkRsqrt};
${gateBind}
    sq[j] = q_raw * q_inv;
    workgroupBarrier();
${kReduce}
    let k_inv = inverseSqrt(red[0] + params.eps);
    sk[j] = k_raw * k_inv;
    workgroupBarrier();`
    : `{
  sq[j] = q_raw * q_raw;
  sk[j] = k_raw * k_raw;
  workgroupBarrier();
  var stride: u32 = 64u;
  while (stride > 0u) {
    if (j < stride) {
      sq[j] = sq[j] + sq[j + stride];
      sk[j] = sk[j] + sk[j + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
}
    let q_inv = inverseSqrt(sq[0] + params.eps) * ${dkRsqrt};
    let k_inv = inverseSqrt(sk[0] + params.eps);
${gateBind}
    workgroupBarrier();
    sq[j] = q_raw * q_inv;
    sk[j] = k_raw * k_inv;
    workgroupBarrier();`;
  const tileDecls = [1, 2, 3].map((i) => `        let i${i} = i${i - 1} + dv;`).join('\n');
  const p1Rows = [0, 1, 2, 3]
    .map((i) => {
      const idx = i === 0 ? 'i0' : `i${i}`;
      const c = 'xyzw'[i];
      return `        sk_dot = sk_dot + sk4p1.${c} * vec4<f32>(gdn_state[${idx}], gdn_state[${idx} + 1u], gdn_state[${idx} + 2u], gdn_state[${idx} + 3u]);`;
    })
    .join('\n');
  const p2Rows = [0, 1, 2, 3]
    .map((i) => {
      const idx = i === 0 ? 'i0' : `i${i}`;
      const c = 'xyzw'[i];
      return `        let sv${i} = vec4<f32>(gdn_state[${idx}], gdn_state[${idx} + 1u], gdn_state[${idx} + 2u], gdn_state[${idx} + 3u]) * eg + sk4p2.${c} * delta;
        gdn_state[${idx}] = sv${i}.x;
        gdn_state[${idx} + 1u] = sv${i}.y;
        gdn_state[${idx} + 2u] = sv${i}.z;
        gdn_state[${idx} + 3u] = sv${i}.w;
        out4 = out4 + sq4p2.${c} * sv${i};`;
    })
    .join('\n');
  // Depthwise conv over one channel: read the ring buffer, fold the new sample,
  // shift the history, write the new sample, return silu(acc). Kept as an inline
  // expansion (no helper fn) so `cv`/`acc` are distinct per channel.
  const convChan = (name, chanExpr) => `        let cv${name} = ${chanExpr};
        var acc${name}: f32 = 0.0;
        for (var t: u32 = 0u; t < cs; t = t + 1u) {
          acc${name} = acc${name} + ssm_const[params.convBase + cv${name} * dc + t] * gdn_state[cv${name} * cs + t];
        }
        acc${name} = acc${name} + ssm_const[params.convBase + cv${name} * dc + cs] * qkv[toff + cv${name}];
        for (var t: u32 = 0u; t + 1u < cs; t = t + 1u) {
          gdn_state[cv${name} * cs + t] = gdn_state[cv${name} * cs + t + 1u];
        }
        if (cs > 0u) { gdn_state[cv${name} * cs + cs - 1u] = qkv[toff + cv${name}]; }`;
  const vChans = [0, 1, 2, 3]
    .map((k) => convChan(`v${k}`, `2u * kd + h * dv + c0 + ${k}u`))
    .join('\n');
  // Task 6585: d_conv == 4 (cs == 3, the Qwen3.5 GDN shape) register-resident
  // conv window. The generic `convChan` above shifts the global conv ring buffer
  // on EVERY token (read cs taps + shift + write the new sample), so a fused
  // M-token chunk does Mx redundant conv_state global traffic per channel. This
  // fast path keeps each lane's 3-tap history AND its four conv weights in
  // registers for the whole token loop: conv_state is read once before the loop
  // and written once after it, exactly like the standalone vec4 conv kernel
  // (task 6275). The q/k channels are one-per-lane (j < dk); the v channels are
  // the four contiguous columns this lane owns (c0..c0+3). Declarations are
  // function-scope so the loop body can read/shift them; they stay unused (and
  // are stripped by the compiler) when dc != 4 takes the generic branch.
  const convPreFast = `
  // Task 6585: register-resident 3-tap conv window for d_conv == 4.
  var s0q: f32 = 0.0;
  var s1q: f32 = 0.0;
  var s2q: f32 = 0.0;
  var wq0: f32 = 0.0;
  var wq1: f32 = 0.0;
  var wq2: f32 = 0.0;
  var wq3: f32 = 0.0;
  var s0k: f32 = 0.0;
  var s1k: f32 = 0.0;
  var s2k: f32 = 0.0;
  var wk0: f32 = 0.0;
  var wk1: f32 = 0.0;
  var wk2: f32 = 0.0;
  var wk3: f32 = 0.0;
  var s0v = vec4<f32>(0.0);
  var s1v = vec4<f32>(0.0);
  var s2v = vec4<f32>(0.0);
  var wv0 = vec4<f32>(0.0);
  var wv1 = vec4<f32>(0.0);
  var wv2 = vec4<f32>(0.0);
  var wv3 = vec4<f32>(0.0);
  if (dc == 4u) {
    if (j < dk) {
      let qb = (h * dk + j) * cs;
      s0q = gdn_state[qb];
      s1q = gdn_state[qb + 1u];
      s2q = gdn_state[qb + 2u];
      let qw = params.convBase + (h * dk + j) * dc;
      wq0 = ssm_const[qw];
      wq1 = ssm_const[qw + 1u];
      wq2 = ssm_const[qw + 2u];
      wq3 = ssm_const[qw + 3u];
      let kb = (kd + h * dk + j) * cs;
      s0k = gdn_state[kb];
      s1k = gdn_state[kb + 1u];
      s2k = gdn_state[kb + 2u];
      let kw = params.convBase + (kd + h * dk + j) * dc;
      wk0 = ssm_const[kw];
      wk1 = ssm_const[kw + 1u];
      wk2 = ssm_const[kw + 2u];
      wk3 = ssm_const[kw + 3u];
    }
    if (is_active) {
      let vb = (2u * kd + h * dv + c0) * cs;
      s0v = vec4<f32>(gdn_state[vb], gdn_state[vb + cs], gdn_state[vb + 2u * cs], gdn_state[vb + 3u * cs]);
      s1v = vec4<f32>(gdn_state[vb + 1u], gdn_state[vb + cs + 1u], gdn_state[vb + 2u * cs + 1u], gdn_state[vb + 3u * cs + 1u]);
      s2v = vec4<f32>(gdn_state[vb + 2u], gdn_state[vb + cs + 2u], gdn_state[vb + 2u * cs + 2u], gdn_state[vb + 3u * cs + 2u]);
      let vw = params.convBase + (2u * kd + h * dv + c0) * dc;
      wv0 = vec4<f32>(ssm_const[vw], ssm_const[vw + dc], ssm_const[vw + 2u * dc], ssm_const[vw + 3u * dc]);
      wv1 = vec4<f32>(ssm_const[vw + 1u], ssm_const[vw + dc + 1u], ssm_const[vw + 2u * dc + 1u], ssm_const[vw + 3u * dc + 1u]);
      wv2 = vec4<f32>(ssm_const[vw + 2u], ssm_const[vw + dc + 2u], ssm_const[vw + 2u * dc + 2u], ssm_const[vw + 3u * dc + 2u]);
      wv3 = vec4<f32>(ssm_const[vw + 3u], ssm_const[vw + dc + 3u], ssm_const[vw + 2u * dc + 3u], ssm_const[vw + 3u * dc + 3u]);
    }
  }
`;
  const convFastBody = `      if (j < dk) {
        let curq = qkv[toff + h * dk + j];
        let accq = wq0 * s0q + wq1 * s1q + wq2 * s2q + wq3 * curq;
        s0q = s1q;
        s1q = s2q;
        s2q = curq;
        qc = silu(accq);
        let curk = qkv[toff + kd + h * dk + j];
        let acck = wk0 * s0k + wk1 * s1k + wk2 * s2k + wk3 * curk;
        s0k = s1k;
        s1k = s2k;
        s2k = curk;
        kc = silu(acck);
      }
      if (is_active) {
        let curv = vec4<f32>(
          qkv[toff + 2u * kd + h * dv + c0],
          qkv[toff + 2u * kd + h * dv + c0 + 1u],
          qkv[toff + 2u * kd + h * dv + c0 + 2u],
          qkv[toff + 2u * kd + h * dv + c0 + 3u],
        );
        let accv = wv0 * s0v + wv1 * s1v + wv2 * s2v + wv3 * curv;
        s0v = s1v;
        s1v = s2v;
        s2v = curv;
        vconv4 = vec4<f32>(silu(accv.x), silu(accv.y), silu(accv.z), silu(accv.w));
      }`;
  const convPostFast = `
  // Task 6585: write the advanced 3-tap windows back to conv_state ONCE, after
  // the whole token loop (the Mx reduction in global conv_state traffic).
  if (dc == 4u) {
    if (j < dk) {
      let qb = (h * dk + j) * cs;
      gdn_state[qb] = s0q;
      gdn_state[qb + 1u] = s1q;
      gdn_state[qb + 2u] = s2q;
      let kb = (kd + h * dk + j) * cs;
      gdn_state[kb] = s0k;
      gdn_state[kb + 1u] = s1k;
      gdn_state[kb + 2u] = s2k;
    }
    if (is_active) {
      let vb = (2u * kd + h * dv + c0) * cs;
      gdn_state[vb] = s0v.x;
      gdn_state[vb + cs] = s0v.y;
      gdn_state[vb + 2u * cs] = s0v.z;
      gdn_state[vb + 3u * cs] = s0v.w;
      gdn_state[vb + 1u] = s1v.x;
      gdn_state[vb + cs + 1u] = s1v.y;
      gdn_state[vb + 2u * cs + 1u] = s1v.z;
      gdn_state[vb + 3u * cs + 1u] = s1v.w;
      gdn_state[vb + 2u] = s2v.x;
      gdn_state[vb + cs + 2u] = s2v.y;
      gdn_state[vb + 2u * cs + 2u] = s2v.z;
      gdn_state[vb + 3u * cs + 2u] = s2v.w;
    }
  }
`;
  return /* wgsl */ `${enable}${WGSL_MATH}
struct GdnParams {
  nk: u32,
  nv: u32,
  dk: u32,
  dv: u32,
  eps: f32,
  m: u32,
  dconv: u32,
  convBase: u32,
}
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> z_buf: array<f32>;
@group(0) @binding(2) var<storage, read> alpha_buf: array<f32>;
@group(0) @binding(3) var<storage, read> beta_buf: array<f32>;
@group(0) @binding(4) var<storage, read> ssm_const: array<f32>;
@group(0) @binding(5) var<storage, read_write> gdn_state: array<f32>;
@group(0) @binding(6) var<storage, read_write> gdn_y: array<f32>;
@group(0) @binding(7) var<uniform> params: GdnParams;

var<workgroup> sq: array<f32, 128>;
var<workgroup> sk: array<f32, 128>;
var<workgroup> red: array<f32, 128>;
var<workgroup> s_eg: f32;
var<workgroup> s_b: f32;
${gateArrays}
@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  let h = wid.x;
  let j = lid.x;
  let tid = j;
  let dk = params.dk;
  let dv = params.dv;
  let nv = params.nv;
  let kd = params.nk * dk;
  let vd = nv * dv;
  let qkv_dim = 2u * kd + vd;
  let kh = h % params.nk;
  let s_base = h * dk * dv;
  let c0 = j * 4u;
  let is_active = c0 < dv;
  let dc = params.dconv;
  let cs = dc - 1u;
  // Task 6465: conv ring buffer lives at [0, qkv_dim*(dconv-1)); the delta-rule
  // matrix state follows at ssmBase, so a single gdn_state binding (7 storage
  // bindings total) carries both without a second buffer.
  let ssmBase = qkv_dim * cs;
  // Task 6660: hoist this lane's recurrence state base (delta-rule matrix slice
  // + first owned column) into one register, so a row is ssmOff + r * dv
  // instead of ssmBase + s_base + r * dv + c0 at every load/store site.
  let ssmOff = ssmBase + s_base + c0;
  // Task 6605: token-invariant q L2 scale, hoisted out of the token loop.
  let dk_rsqrt = inverseSqrt(f32(dk));

  // Task 6425: hoist the token-invariant gated-RMSNorm weight into a register.
  var nrm4 = vec4<f32>(0.0);
  if (is_active) {
    nrm4 = vec4<f32>(
      ssm_const[2u * nv + c0],
      ssm_const[2u * nv + c0 + 1u],
      ssm_const[2u * nv + c0 + 2u],
      ssm_const[2u * nv + c0 + 3u],
    );
  }
${convPreFast}
${gatePre}
  var toff: u32 = 0u;
  var yoff: u32 = h * dv + c0;
  for (var mi: u32 = 0u; mi < params.m; mi = mi + 1u) {
    // 1. Depthwise conv1d + SiLU for this head's own q/k channels (one per lane,
    //    j < dk) and the four contiguous v columns this lane owns. nv == nk, so
    //    every q/k channel belongs to exactly one workgroup -> conv_state is
    //    advanced exactly once per token with no cross-workgroup race.
    var qc: f32 = 0.0;
    var kc: f32 = 0.0;
    var vconv4 = vec4<f32>(0.0);
    if (dc == 4u) {
${convFastBody}
    } else {
      if (j < dk) {
${convChan('q', 'h * dk + j')}
        qc = silu(accq);
${convChan('k', 'kd + h * dk + j')}
        kc = silu(acck);
      }
      if (is_active) {
${vChans}
        vconv4 = vec4<f32>(silu(accv0), silu(accv1), silu(accv2), silu(accv3));
      }
    }

    // 2. Per-head gate scalars. Written before the first reduction barrier so
    //    the q tree synchronises them for free. Task 6605: opts.chunkGates
    //    reads the chunk-wide precompute (eg_tok/b_tok) instead; the legacy
    //    lane-0 chain is emitted only when chunkGates is off.
${gatePick}${gateLane0}
    // 3. L2-normalize the register-resident conv q/k once per token.
    let q_raw = select(0.0, qc, j < dk);
    let k_raw = select(0.0, kc, j < dk);
${qkReduce}

    // 4. Delta-rule recurrence over vec4 dv columns, 4-row register tile over dk.
    var out4 = vec4<f32>(0.0);
    if (is_active) {
      let v4 = vconv4;
      var sk_dot = vec4<f32>(0.0);
      let dk_tile = dk - (dk % 4u);
      for (var r: u32 = 0u; r < dk_tile; r = r + 4u) {
        let sk4p1 = vec4<f32>(sk[r], sk[r + 1u], sk[r + 2u], sk[r + 3u]);
        let i0 = ssmOff + r * dv;
${tileDecls}
${p1Rows}
      }
      for (var r: u32 = dk_tile; r < dk; r = r + 1u) {
        let idxA = ssmOff + r * dv;
        let svA = vec4<f32>(
          gdn_state[idxA], gdn_state[idxA + 1u],
          gdn_state[idxA + 2u], gdn_state[idxA + 3u],
        );
        sk_dot = sk_dot + sk[r] * svA;
      }
      let delta = b * (v4 - sk_dot * eg);
      for (var r: u32 = 0u; r < dk_tile; r = r + 4u) {
        let sk4p2 = vec4<f32>(sk[r], sk[r + 1u], sk[r + 2u], sk[r + 3u]);
        let sq4p2 = vec4<f32>(sq[r], sq[r + 1u], sq[r + 2u], sq[r + 3u]);
        let i0 = ssmOff + r * dv;
${tileDecls}
${p2Rows}
      }
      for (var r: u32 = dk_tile; r < dk; r = r + 1u) {
        let idxB = ssmOff + r * dv;
        let svB = vec4<f32>(
          gdn_state[idxB], gdn_state[idxB + 1u],
          gdn_state[idxB + 2u], gdn_state[idxB + 3u],
        ) * eg + sk[r] * delta;
        gdn_state[idxB] = svB.x;
        gdn_state[idxB + 1u] = svB.y;
        gdn_state[idxB + 2u] = svB.z;
        gdn_state[idxB + 3u] = svB.w;
        out4 = out4 + sq[r] * svB;
      }
    }

    // 5. Per-head RMSNorm over dv + SiLU(z) gate.
${oReduce}
    let o_inv = inverseSqrt(red[0] / f32(dv) + params.eps);
    if (is_active) {
      let z4 = vec4<f32>(
        z_buf[yoff],
        z_buf[yoff + 1u],
        z_buf[yoff + 2u],
        z_buf[yoff + 3u],
      );
      let y4 = out4 * o_inv * nrm4 * vec4<f32>(silu(z4.x), silu(z4.y), silu(z4.z), silu(z4.w));
      gdn_y[yoff] = y4.x;
      gdn_y[yoff + 1u] = y4.y;
      gdn_y[yoff + 2u] = y4.z;
      gdn_y[yoff + 3u] = y4.w;
    }
    // Task 6605: advance the per-token row offsets by a running add.
    toff = toff + qkv_dim;
    yoff = yoff + vd;
${loopTailBarrier}  }
${convPostFast}}
`;
}

// ---- 5. Full Attention: QK-Norm + Partial Interleaved RoPE + KV Write -----------
// 2D grid: workgroup_id.x = head slot, workgroup_id.y = token index within chunk.

// Full-attention KV cache storage. `packKv` stores two f16 values per u32 via
// `pack2x16float`/`unpack2x16float`, which are CORE WGSL builtins (no `shader-f16`
// feature required) and halve KV bandwidth + VRAM on every WebGPU device. The
// `packKv=false` variant keeps f32 KV as a plain fallback for introspection.
export function buildFullPrepWgsl(packKv = true, opts = {}) {
  const hasAttnGate = opts.hasAttnGate !== false;
  const hasQkNorm = opts.hasQkNorm !== false;
  const ropeNeox = opts.ropeNeox === true;
  // Workgroup specialisation by head dim (task 6140). Each lane owns four
  // contiguous head-dim columns (d4 = tid*4), so only ceil(dh/4) lanes ever load
  // a vec4 and the NeoX RoPE half-rotation needs half_rot = dh/2 <= 64 lanes for
  // dh <= 128. Launching 256 lanes left 192+ threads idle on TinySwallow /
  // Qwen2 / Qwen3 shapes:
  //   dh <= 128 -> 64 lanes (covers nvec=32 and half_rot=64 with no idle lane)
  //   dh <= 256 -> 128 lanes (nvec=64, half_rot=128)
  //   unset / else -> 256 lanes (conservative, all head dims covered)
  // The reduction tree and `red` staging shrink to the same width.
  const dhOpt = Number(opts.dh) > 0 ? Math.floor(Number(opts.dh)) : 0;
  const wgSize = dhOpt === 0 ? 256 : dhOpt <= 128 ? 64 : dhOpt <= 256 ? 128 : 256;
  // Staging buffers hold one f32 per head-dim column (plus a lane's 4-wide
  // group); never smaller than the workgroup so every lane has a red slot.
  const smem = Math.max(wgSize, dhOpt || 256);
  const sgMode = opts.subgroups
    ? chooseReductionSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode !== 'barrier';
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, false);
  // q projection stride per head: [q | gate] (2*dh) for qwen35, plain q (dh) otherwise.
  const qStride = hasAttnGate ? '2u' : '1u';
  // Task 6560: an aligned head dim (dh % 4 == 0) writes the KV cache through ONE
  // vector store per lane -- 8 bytes (two packed f16 pairs) or 16 bytes (four
  // f32 columns) -- instead of two u32 / four f32 scalar stores. The cache row
  // base `pos * kv_dim + h * dh` is 4-column aligned, so the same element index
  // `(kv_off + d4) >> 2u` addresses both layouts:
  //   packed f16 -> array<vec2<u32>>, element = 2 words = 4 columns
  //   f32        -> array<vec4<f32>>, element = 4 columns
  // An unknown head dim (dhOpt == 0) or a head dim that is NOT a multiple of 4
  // keeps the scalar array<u32> / array<f32> declaration and the parity-paired
  // tail write, so an odd row never straddles a vector element. The declaration
  // is keyed off the SAME dhOpt specialisation as wgSize, so the host must build
  // the pipeline with the model head_dim (it already does, task 6140).
  const kvVec = dhOpt > 0 && dhOpt % 4 === 0;
  const kvType = kvVec
    ? packKv
      ? 'array<vec2<u32>>'
      : 'array<vec4<f32>>'
    : packKv
      ? 'array<u32>'
      : 'array<f32>';
  // KV write for one vec4 column group (packed f16: two u32 words, f32: four
  // scalars). d4 is 4-aligned so the packed word offset stays word-aligned.
  // When there is no QK-norm, aux_w carries the packed [q_bias | k_bias | v_bias]
  // and the V bias is folded in here (vb_off = v_bias_base + h * dh).
  const vBias4 = hasQkNorm
    ? ''
    : ` + vec4<f32>(aux_w[vb_off + d4], aux_w[vb_off + d4 + 1u], aux_w[vb_off + d4 + 2u], aux_w[vb_off + d4 + 3u])`;
  const vBiasTail = hasQkNorm ? '' : ' + aux_w[vb_off + d]';
  // Task 6560: K/V input row (`k_off`) and KV-cache row (`kv_off`) bases are
  // hoisted in main(), so every store below is one add off a register instead of
  // re-deriving `mi * kv_dim + h * dh` / `pos * kv_dim + h * dh` per column.
  const kvWriteVec4 = kvVec
    ? packKv
      ? /* wgsl */ `
      let kv4 = (kv_off + d4) >> 2u;
      let vv4 = vec4<f32>(
        v_in[k_off + d4], v_in[k_off + d4 + 1u],
        v_in[k_off + d4 + 2u], v_in[k_off + d4 + 3u])${vBias4};
      kv_k[kv4] = vec2<u32>(pack2x16float(vec2<f32>(v0, v1)), pack2x16float(vec2<f32>(v2, v3)));
      kv_v[kv4] = vec2<u32>(pack2x16float(vec2<f32>(vv4.x, vv4.y)), pack2x16float(vec2<f32>(vv4.z, vv4.w)));`
      : /* wgsl */ `
      let kv4 = (kv_off + d4) >> 2u;
      let vv4 = vec4<f32>(
        v_in[k_off + d4], v_in[k_off + d4 + 1u],
        v_in[k_off + d4 + 2u], v_in[k_off + d4 + 3u])${vBias4};
      kv_k[kv4] = vec4<f32>(v0, v1, v2, v3);
      kv_v[kv4] = vv4;`
    : packKv
      ? /* wgsl */ `
      let off_u = (kv_off + d4) >> 1u;
      kv_k[off_u] = pack2x16float(vec2<f32>(v0, v1));
      kv_k[off_u + 1u] = pack2x16float(vec2<f32>(v2, v3));
      let vv4 = vec4<f32>(
        v_in[k_off + d4], v_in[k_off + d4 + 1u],
        v_in[k_off + d4 + 2u], v_in[k_off + d4 + 3u])${vBias4};
      kv_v[off_u] = pack2x16float(vec2<f32>(vv4.x, vv4.y));
      kv_v[off_u + 1u] = pack2x16float(vec2<f32>(vv4.z, vv4.w));`
      : /* wgsl */ `
      let off = kv_off + d4;
      kv_k[off] = v0; kv_k[off + 1u] = v1; kv_k[off + 2u] = v2; kv_k[off + 3u] = v3;
      kv_v[off] = v_in[k_off + d4]${hasQkNorm ? '' : ' + aux_w[vb_off + d4]'};
      kv_v[off + 1u] = v_in[k_off + d4 + 1u]${hasQkNorm ? '' : ' + aux_w[vb_off + d4 + 1u]'};
      kv_v[off + 2u] = v_in[k_off + d4 + 2u]${hasQkNorm ? '' : ' + aux_w[vb_off + d4 + 2u]'};
      kv_v[off + 3u] = v_in[k_off + d4 + 3u]${hasQkNorm ? '' : ' + aux_w[vb_off + d4 + 3u]'};`;
  // Tail (dh % 4 != 0) scalar KV write; packed path keeps the even-lane pairing.
  // Only emitted for the scalar declaration: with an aligned head dim the vector
  // store above already covers every column and the tail lane is unreachable.
  const kvWriteTail = kvVec
    ? ''
    : packKv
      ? /* wgsl */ `
      if ((d & 1u) == 0u) {
        let lo = vec_sh[d];
        let hi = vec_sh[d + 1u];
        let off_u = (kv_off + d) >> 1u;
        kv_k[off_u] = pack2x16float(vec2<f32>(lo, hi));
        let vlo = v_in[k_off + d]${vBiasTail};
        let vhi = v_in[k_off + d + 1u]${vBiasTail};
        kv_v[off_u] = pack2x16float(vec2<f32>(vlo, vhi));
      }`
      : /* wgsl */ `
      let off = kv_off + d;
      kv_k[off] = vec_sh[d];
      kv_v[off] = v_in[k_off + d]${vBiasTail};`;

  // Step 1: per-head QK-norm (aux_w = [q_norm | k_norm]) or bias add
  // (aux_w = [q_bias | k_bias | v_bias]). Both write normalized/biased values
  // into the vec_sh staging buffer for RoPE.
  const step1 = hasQkNorm
    ? /* wgsl */ `  // 1. QK-norm: each lane owns a vec4 column group (scalar tail for dh % 4).
  var raw4 = vec4<f32>(0.0);
  var rawT: f32 = 0.0;
  var ss: f32 = 0.0;
  if (tid < nvec) {
    if (is_q) {
      let o = qg_off + d4;
      raw4 = vec4<f32>(qg_buf[o], qg_buf[o + 1u], qg_buf[o + 2u], qg_buf[o + 3u]);
    } else {
      let o = k_off + d4;
      raw4 = vec4<f32>(k_in[o], k_in[o + 1u], k_in[o + 2u], k_in[o + 3u]);
    }
    ss = dot(raw4, raw4);
  } else {
    let d = tstart + (tid - nvec);
    if (d < dh) {
      if (is_q) {
        rawT = qg_buf[qg_off + d];
      } else {
        rawT = k_in[k_off + d];
      }
      ss = rawT * rawT;
    }
  }
${emitFullReduce('ss', useSg, 'red', wgSize)}
  let inv = inverseSqrt(red[0] / f32(dh) + params.eps);
  if (tid < nvec) {
    var nw4: vec4<f32>;
    if (is_q) {
      nw4 = vec4<f32>(aux_w[d4], aux_w[d4 + 1u], aux_w[d4 + 2u], aux_w[d4 + 3u]);
    } else {
      nw4 = vec4<f32>(
        aux_w[dh + d4], aux_w[dh + d4 + 1u],
        aux_w[dh + d4 + 2u], aux_w[dh + d4 + 3u]);
    }
    let n4 = raw4 * inv * nw4;
    vec_sh[d4] = n4.x;
    vec_sh[d4 + 1u] = n4.y;
    vec_sh[d4 + 2u] = n4.z;
    vec_sh[d4 + 3u] = n4.w;
  } else {
    let d = tstart + (tid - nvec);
    if (d < dh) {
      let nw = select(aux_w[dh + d], aux_w[d], is_q);
      vec_sh[d] = rawT * inv * nw;
    }
  }
  workgroupBarrier();
`
    : /* wgsl */ `  // 1. No QK-norm: add the Q/K projection biases (aux_w = [q_bias | k_bias | v_bias]).
  if (tid < nvec) {
    if (is_q) {
      let o = qg_off + d4;
      let b4 = vec4<f32>(aux_w[hbase + d4], aux_w[hbase + d4 + 1u], aux_w[hbase + d4 + 2u], aux_w[hbase + d4 + 3u]);
      let n4 = vec4<f32>(qg_buf[o], qg_buf[o + 1u], qg_buf[o + 2u], qg_buf[o + 3u]) + b4;
      vec_sh[d4] = n4.x;
      vec_sh[d4 + 1u] = n4.y;
      vec_sh[d4 + 2u] = n4.z;
      vec_sh[d4 + 3u] = n4.w;
    } else {
      let o = k_off + d4;
      let bo = kb_off + d4;
      let b4 = vec4<f32>(aux_w[bo], aux_w[bo + 1u], aux_w[bo + 2u], aux_w[bo + 3u]);
      let n4 = vec4<f32>(k_in[o], k_in[o + 1u], k_in[o + 2u], k_in[o + 3u]) + b4;
      vec_sh[d4] = n4.x;
      vec_sh[d4 + 1u] = n4.y;
      vec_sh[d4 + 2u] = n4.z;
      vec_sh[d4 + 3u] = n4.w;
    }
  } else {
    let d = tstart + (tid - nvec);
    if (d < dh) {
      if (is_q) {
        vec_sh[d] = qg_buf[qg_off + d] + aux_w[hbase + d];
      } else {
        vec_sh[d] = k_in[k_off + d] + aux_w[kb_off + d];
      }
    }
  }
  workgroupBarrier();
`;

  // Step 2: RoPE. NeoX pairs (d, d+half_rot); the interleaved path pairs (2p, 2p+1).
  // NEVER name a WGSL identifier `half` (reserved word) -- use `half_rot`.
  const step2 = ropeNeox
    ? /* wgsl */ `  // 2. NeoX split-half RoPE: pair (d, d + half_rot). Snapshot the head first so
  //    a lane never reads a partner column another lane is concurrently rotating.
  //    Task 6275: cos/sin depend only on (pos, j) and the split-half pairing reads
  //    the SAME j from both halves, so each j's rotation entry is computed ONCE
  //    per workgroup into rope_c/rope_s instead of twice per lane (the old code
  //    recomputed pow+cos+sin for both d and its +/- half_rot partner). posf is
  //    hoisted to one f32(pos) per invocation, shared by both halves and the tail.
  if (params.rope_theta > 0.0) {
    let half_rot = params.n_rot >> 1u;
    let rope_theta = params.rope_theta;
    for (var j: u32 = tid; j < half_rot; j = j + ${wgSize}u) {
      let ang = posf * pow(rope_theta, -2.0 * f32(j) / f32(params.n_rot));
      rope_c[j] = cos(ang);
      rope_s[j] = sin(ang);
    }
    for (var i: u32 = tid; i < dh; i = i + ${wgSize}u) {
      rope_sh[i] = vec_sh[i];
    }
    workgroupBarrier();
    if (tid < nvec) {
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let d = d4 + k;
        if (d < params.n_rot) {
          let is_lo = d < half_rot;
          var xp: f32;
          var jj: u32;
          if (is_lo) { xp = rope_sh[d + half_rot]; jj = d; }
          else { xp = rope_sh[d - half_rot]; jj = d - half_rot; }
          let xd = rope_sh[d];
          let c = rope_c[jj];
          let s = rope_s[jj];
          if (is_lo) { vec_sh[d] = xd * c - xp * s; }
          else { vec_sh[d] = xp * s + xd * c; }
        }
      }
    } else if (tid == nvec) {
      let tlen = dh - tstart;
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let d = tstart + k;
        if (k < tlen && d < params.n_rot) {
          let is_lo = d < half_rot;
          var xp: f32;
          var jj: u32;
          if (is_lo) { xp = rope_sh[d + half_rot]; jj = d; }
          else { xp = rope_sh[d - half_rot]; jj = d - half_rot; }
          let xd = rope_sh[d];
          let c = rope_c[jj];
          let s = rope_s[jj];
          if (is_lo) { vec_sh[d] = xd * c - xp * s; }
          else { vec_sh[d] = xp * s + xd * c; }
        }
      }
    }
    workgroupBarrier();
  }
`
    : /* wgsl */ `  // 2. Interleaved RoPE on pairs (2*p, 2*p+1). Task 6440: a pair's cos/sin
  //    depends only on (pos, p), so the workgroup computes every pair entry
  //    ONCE into rope_c/rope_s before rotating. Each lane then reads the table
  //    instead of running pow+cos+sin per pair, and the partial-group / tail
  //    columns reuse one entry for both components of a pair. Pairs are
  //    lane-disjoint (d4 is a multiple of 4), so each lane snapshots its four
  //    columns before storing and no cross-lane half-rotation is observable.
  if (params.rope_theta > 0.0) {
    let npair = (params.n_rot + 1u) >> 1u;
    let rope_theta = params.rope_theta;
    let n_rotf = f32(params.n_rot);
    for (var p: u32 = tid; p < npair; p = p + ${wgSize}u) {
      let ang = posf * pow(rope_theta, -2.0 * f32(p) / n_rotf);
      rope_c[p] = cos(ang);
      rope_s[p] = sin(ang);
    }
    workgroupBarrier();
    if (tid < nvec) {
      let x0 = vec_sh[d4];
      let x1 = vec_sh[d4 + 1u];
      let x2 = vec_sh[d4 + 2u];
      let x3 = vec_sh[d4 + 3u];
      if (d4 + 3u < params.n_rot) {
        // Task 6560: two pairs per vec4, each pair rotated with one vec2 cos/sin
        // load instead of four scalar table reads. Pairs are lane-disjoint.
        let p0 = d4 >> 1u;
        let cs0 = vec2<f32>(rope_c[p0], rope_s[p0]);
        let cs1 = vec2<f32>(rope_c[p0 + 1u], rope_s[p0 + 1u]);
        vec_sh[d4] = x0 * cs0.x - x1 * cs0.y;
        vec_sh[d4 + 1u] = x0 * cs0.y + x1 * cs0.x;
        vec_sh[d4 + 2u] = x2 * cs1.x - x3 * cs1.y;
        vec_sh[d4 + 3u] = x2 * cs1.y + x3 * cs1.x;
      } else {
        // Partial group: rotate only d < n_rot, reading the unmodified
        // normalized values into a temp before any store so adjacent pairs in
        // the same vec4 never observe a half-rotated neighbour.
        var tmp: array<f32, 4>;
        tmp[0] = x0;
        tmp[1] = x1;
        tmp[2] = x2;
        tmp[3] = x3;
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
          let d = d4 + k;
          if (d < params.n_rot) {
            let pair = d >> 1u;
            let c = rope_c[pair];
            let s = rope_s[pair];
            let a = vec_sh[pair * 2u];
            let b = vec_sh[pair * 2u + 1u];
            tmp[k] = select(a * s + b * c, a * c - b * s, (d & 1u) == 0u);
          }
        }
        vec_sh[d4] = tmp[0];
        vec_sh[d4 + 1u] = tmp[1];
        vec_sh[d4 + 2u] = tmp[2];
        vec_sh[d4 + 3u] = tmp[3];
      }
    } else if (tid == nvec) {
      // Tail (dh % 4) is handled by a single lane so the pair read/write never
      // races across lanes: snapshot the tail, rotate, then store.
      var ttmp: array<f32, 4>;
      let tlen = dh - tstart;
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        if (k < tlen) { ttmp[k] = vec_sh[tstart + k]; }
      }
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let d = tstart + k;
        if (k < tlen && d < params.n_rot) {
          let pair = d >> 1u;
          let c = rope_c[pair];
          let s = rope_s[pair];
          let a = vec_sh[pair * 2u];
          let b = vec_sh[pair * 2u + 1u];
          ttmp[k] = select(a * s + b * c, a * c - b * s, (d & 1u) == 0u);
        }
      }
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        if (k < tlen) { vec_sh[tstart + k] = ttmp[k]; }
      }
    }
    workgroupBarrier();
  }
`;

  // Task 6440: both RoPE layouts share one per-position cos/sin table. NeoX
  // indexes it by j < n_rot/2; interleaved indexes it by pair < ceil(n_rot/2),
  // so the table is sized ceil(smem/2) to keep the odd-dh last pair in bounds.
  const ropeTab = Math.max(1, (smem + 1) >> 1);
  const ropeTables = `var<workgroup> rope_c: array<f32, ${ropeTab}>;\nvar<workgroup> rope_s: array<f32, ${ropeTab}>;\n`;
  // Task 6560: with an aligned head dim the scalar KV tail write is omitted
  // entirely (the vector store covers all dh columns and the tail lane is
  // unreachable), so the emitted `else` only carries the q_out tail store.
  const kvTailBranch = kvVec ? '' : ` else {\n        ${kvWriteTail}\n      }`;

  return /* wgsl */ `${enable}
struct FullPrepParams {
  base_pos: u32,
  hist_len: u32,
  token: u32,
  _p0: u32,
  n_head: u32,
  n_kv_head: u32,
  dh: u32,
  n_rot: u32,
  max_ctx: u32,
  rope_theta: f32,
  eps: f32,
  _p1: u32,
}
@group(0) @binding(0) var<storage, read> qg_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read> aux_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> kv_k: ${kvType};
@group(0) @binding(6) var<storage, read_write> kv_v: ${kvType};
@group(0) @binding(7) var<uniform> params: FullPrepParams;

var<workgroup> vec_sh: array<f32, ${smem}>;
var<workgroup> red: array<f32, ${wgSize}>;
var<workgroup> rope_sh: array<f32, ${smem}>;
${ropeTables}
@compute @workgroup_size(${wgSize}, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  let w = wid.x;
  let mi = wid.y;
  let pos = params.base_pos + mi;
  let posf = f32(pos);
  let tid = lid.x;
  let dh = params.dh;
  let qg_dim = params.n_head * ${hasAttnGate ? '2u' : '1u'} * dh;
  let q_dim = params.n_head * dh;
  let kv_dim = params.n_kv_head * dh;
  let v_bias_base = q_dim + kv_dim;
  let is_q = w < params.n_head;
  let h = select(w - params.n_head, w, is_q);
  let d4 = tid << 2u;
  let nvec = dh >> 2u;
  let tstart = nvec << 2u;
  // Task 6560: hoist every per-(token, head) row base ONCE. K and V inputs share
  // the same token-major [M, kv_dim] layout, so k_off serves both; qg_buf uses
  // its own token row (2*dh per head when the sigmoid gate is present); q_out and
  // the KV cache use their own token rows plus the same hbase column offset.
  // The aux_w bias triple also indexes off hbase. This removes the repeated
  // mi * kv_dim + h * dh + col / pos * kv_dim + h * dh + col arithmetic
  // (previously 4x for the V columns, 2x for the packed K words).
  let hbase = h * dh;
  let qg_off = mi * qg_dim + h * ${qStride} * dh;
  let k_off = mi * kv_dim + hbase;
  let kv_off = pos * kv_dim + hbase;
  let q_off = mi * q_dim + hbase;
  let kb_off = q_dim + hbase;
  let vb_off = v_bias_base + hbase;

${step1}
${step2}
  // 3. Write q_out / KV. q is dense vec4; KV is either packed f16 pairs or f32.
  //    Task 6560: the row bases are hoisted, and an aligned head dim writes the
  //    KV cache with ONE vector store per lane (see kvWriteVec4).
  if (tid < nvec) {
    if (is_q) {
      let o = q_off + d4;
      q_out[o] = vec_sh[d4];
      q_out[o + 1u] = vec_sh[d4 + 1u];
      q_out[o + 2u] = vec_sh[d4 + 2u];
      q_out[o + 3u] = vec_sh[d4 + 3u];
    } else {
      let v0 = vec_sh[d4];
      let v1 = vec_sh[d4 + 1u];
      let v2 = vec_sh[d4 + 2u];
      let v3 = vec_sh[d4 + 3u];
      ${kvWriteVec4}
    }
  } else {
    let d = tstart + (tid - nvec);
    if (d < dh) {
      if (is_q) {
        q_out[q_off + d] = vec_sh[d];
      }${kvTailBranch}
    }
  }
}
`;
}

// ---- 6a-0. Task 6435: head_dim vec4 alignment for the attention kernels -------
//
// All four attention builders (decode, GQA decode, batched prefill, GQA batched
// prefill) map lane j to the four contiguous head-dim columns [4j, 4j+4) and fold
// them with one `dot()` / one vec4 V accumulation per KV position. That is exact
// when dh % 4 == 0 (64 / 128 / 256 ...). For a head dim that is NOT a multiple of
// 4 the last active lane straddles the row end, so the emitted kernel gains three
// things -- and only in that case, so the aligned hot path stays byte-identical:
//   - `c1..c3 = min(c0 + k, dh - 1)`: every tail read is clamped inside the KV
//     row, so it decodes to a finite value instead of the next row's (possibly
//     NaN / Inf) f16 garbage. 0 * NaN would poison the whole score.
//   - `qmask`: the out-of-range q4 components are zeroed once per kernel, so the
//     per-position dot() ignores the duplicated clamped column and the hot loop
//     keeps exactly one dot() per KV position.
//   - guarded `att_out` stores: no column past dh - 1 is ever written.
export function attnDhAligned(dh) {
  const d = Math.floor(Number(dh) || 0);
  return d <= 0 || d % 4 === 0;
}

// Per-lane tail clamp declarations, empty for an aligned head dim. `c0` must
// already be in scope; `dh` is the runtime head dim.
function attnTailLaneDecl(aligned, indent = '  ') {
  if (aligned) return '';
  return `${indent}let c1 = min(c0 + 1u, dh - 1u);
${indent}let c2 = min(c0 + 2u, dh - 1u);
${indent}let c3 = min(c0 + 3u, dh - 1u);
${indent}let qmask = vec4<f32>(
${indent}  1.0, select(0.0, 1.0, c0 + 1u < dh),
${indent}  select(0.0, 1.0, c0 + 2u < dh), select(0.0, 1.0, c0 + 3u < dh),
${indent});
`;
}

// Tail-lane vec4 K/V read at the four lane columns. `row` is the row base
// WITHOUT c0. Packed f16 picks the half-word by column parity, so an odd head dim
// (rows not word-aligned) stays exact instead of reading the wrong word.
function attnTailKvExpr(arr, row, packed) {
  const idx = ['c0', 'c1', 'c2', 'c3'].map((c) => `${row} + ${c}`);
  if (!packed) return `vec4<f32>(${idx.map((i) => `${arr}[${i}]`).join(', ')})`;
  const half = (i) =>
    `select(unpack2x16float(${arr}[(${i}) >> 1u]).y, unpack2x16float(${arr}[(${i}) >> 1u]).x, ((${i}) & 1u) == 0u)`;
  return `vec4<f32>(${idx.map(half).join(', ')})`;
}

// Task 6580: vectorised KV-cache READ for an aligned head dim. The full_prep
// writer (task 6560) stores four contiguous columns with ONE vector store at
// `off >> 2u` (`array<vec2<u32>>` for packed f16, `array<vec4<f32>>` for f32),
// so the attention readers declare the same vector view and issue a single
// aligned vector load per lane instead of two u32 loads + two unpack calls (or
// four scalar f32 loads). Every lane base is a multiple of four columns
// (`c0 = j * 4u`, `kvh * dh` with dh % 4 == 0), hence `base >> 2u` is exact.
// `tag` names the temporaries so K and V never collide in one block.
export function attnVecKvLoadExpr(arr, baseExpr, dest, packKv, tag) {
  if (!packKv) return `${dest} = ${arr}[${baseExpr} >> 2u];`;
  return `let ${tag}w = ${arr}[${baseExpr} >> 2u];
      let ${tag}a = unpack2x16float(${tag}w.x);
      let ${tag}b = unpack2x16float(${tag}w.y);
      ${dest} = vec4<f32>(${tag}a.x, ${tag}a.y, ${tag}b.x, ${tag}b.y);`;
}

// Declared storage type of the KV cache for one KV layout: the vector view on an
// aligned head dim, the plain scalar array (with the clamped tail read) otherwise.
export function attnKvArrayType(packKv, dhAligned) {
  if (!dhAligned) return packKv ? 'array<u32>' : 'array<f32>';
  return packKv ? 'array<vec2<u32>>' : 'array<vec4<f32>>';
}

// att_out stores for one lane: four plain writes when aligned, per-column guarded
// writes otherwise so a straddling lane never touches a column past dh - 1.
function attnStore4(aligned, indent, obase, y) {
  const out = [`${indent}att_out[${obase}] = ${y}.x;`];
  const rest = [['1u', 'y'], ['2u', 'z'], ['3u', 'w']];
  for (const [off, comp] of rest) {
    out.push(
      aligned
        ? `${indent}att_out[${obase} + ${off}] = ${y}.${comp};`
        : `${indent}if (c0 + ${off} < dh) { att_out[${obase} + ${off}] = ${y}.${comp}; }`,
    );
  }
  return out.join('\n');
}

// ---- 6. Full Attention Decode + Sigmoid Output Gate (2D grid: head x token) ------

export function buildFullAttnWgsl(packKv = true, opts = {}) {
  const hasAttnGate = opts.hasAttnGate !== false;
  // Lane specialisation (task 6120). Each lane owns four contiguous head-dim
  // columns, so only ceil(dh/4) lanes are ever active. Size the workgroup to the
  // head dim instead of always launching 256 lanes (which left 224 lanes idle
  // for the common dh=128 TinySwallow / dh=256 Qwen3.5 shapes):
  //   dh <= 128 -> 32 lanes (32*4 = 128 cols)
  //   dh <= 256 -> 64 lanes (64*4 = 256 cols)
  //   else / unknown -> 256 lanes
  // The reduction tree shrinks from 8 stages (256 lanes) to 5 (32) / 6 (64).
  const dhOpt = Number(opts.dh) > 0 ? Number(opts.dh) : 0;
  const wgSize = dhOpt === 0 ? 256 : dhOpt <= 128 ? 32 : dhOpt <= 256 ? 64 : 256;
  const redHalf = wgSize >> 1;
  // Task 6435: dh % 4 != 0 -> clamped tail lane + qmask (see attnTailLaneDecl).
  const dhAligned = attnDhAligned(dhOpt);
  // Optional 1D-safe subgroup reduction: when a single subgroup spans the whole
  // workgroup (subgroupSize == wgSize) subgroupAdd folds Q.K across every lane
  // and broadcasts the sum, so the KV scan runs with zero barriers per position.
  const useSg = opts.subgroups === true && Number(opts.subgroupSize) === wgSize;
  const enable = emitEnableDirectives(useSg, false);
  const kvType = packKv ? 'array<u32>' : 'array<f32>';
  // Each lane owns four contiguous head-dim columns. Packed KV stores two f16
  // values per u32 word, so a vec4 spans two words (w0 holds columns c0,c0+1).
  // Task 6435: a non-multiple-of-4 head dim reads the clamped tail columns so a
  // straddling lane never touches the next KV row.
  const kLoad = dhAligned
    ? packKv
      ? /* wgsl */ `let w0 = unpack2x16float(kv_k[base >> 1u]);
      let w1 = unpack2x16float(kv_k[(base >> 1u) + 1u]);
      k4 = vec4<f32>(w0.x, w0.y, w1.x, w1.y);`
      : /* wgsl */ `k4 = vec4<f32>(kv_k[base], kv_k[base + 1u], kv_k[base + 2u], kv_k[base + 3u]);`
    : /* wgsl */ `k4 = ${attnTailKvExpr('kv_k', 'rb', packKv)};`;
  const vLoad = dhAligned
    ? packKv
      ? /* wgsl */ `let u0 = unpack2x16float(kv_v[base >> 1u]);
      let u1 = unpack2x16float(kv_v[(base >> 1u) + 1u]);
      v4 = vec4<f32>(u0.x, u0.y, u1.x, u1.y);`
      : /* wgsl */ `v4 = vec4<f32>(kv_v[base], kv_v[base + 1u], kv_v[base + 2u], kv_v[base + 3u]);`
    : /* wgsl */ `v4 = ${attnTailKvExpr('kv_v', 'rb', packKv)};`;
  // Binding layout: qwen35 keeps qg_buf (sigmoid gate); standard qwen2/llama/qwen3
  // drop it -> 5 bindings total (q, kv_k, kv_v, att_out, params).
  const qgBinding = hasAttnGate
    ? '@group(0) @binding(1) var<storage, read> qg_buf: array<f32>;\n'
    : '';
  const kvKBinding = hasAttnGate
    ? '@group(0) @binding(2) var<storage, read> kv_k: '
    : '@group(0) @binding(1) var<storage, read> kv_k: ';
  const kvVBinding = hasAttnGate
    ? '@group(0) @binding(3) var<storage, read> kv_v: '
    : '@group(0) @binding(2) var<storage, read> kv_v: ';
  const outBinding = hasAttnGate
    ? '@group(0) @binding(4) var<storage, read_write> att_out: array<f32>;\n@group(0) @binding(5) var<uniform> params: FullAttnParams;'
    : '@group(0) @binding(3) var<storage, read_write> att_out: array<f32>;\n@group(0) @binding(4) var<uniform> params: FullAttnParams;';
  const qgDimDecl = hasAttnGate ? '  let qg_dim = params.n_head * 2u * dh;\n' : '';
  const outEpilogue = hasAttnGate
    ? dhAligned
      ? /* wgsl */ `    let gbase = mi * qg_dim + h * 2u * dh + dh + c0;
    let gate4 = vec4<f32>(
      sigmoid(qg_buf[gbase]), sigmoid(qg_buf[gbase + 1u]),
      sigmoid(qg_buf[gbase + 2u]), sigmoid(qg_buf[gbase + 3u]),
    );
    let y4 = acc * inv_p * gate4;`
      : /* wgsl */ `    let gbase = mi * qg_dim + h * 2u * dh + dh;
    let gate4 = vec4<f32>(
      sigmoid(qg_buf[gbase + c0]), sigmoid(qg_buf[gbase + c1]),
      sigmoid(qg_buf[gbase + c2]), sigmoid(qg_buf[gbase + c3]),
    );
    let y4 = acc * inv_p * gate4;`
    : /* wgsl */ `    let y4 = acc * inv_p;`;
  // Task 6435: lane column base + (tail only) clamped c1..c3 / qmask decl.
  const laneDecl = dhAligned
    ? '  let qbase = mi * q_dim + h * dh + c0;'
    : `  let qbase = mi * q_dim + h * dh;\n${attnTailLaneDecl(false).trimEnd()}`;
  const qLoad4 = dhAligned
    ? `vec4<f32>(
      q_buf[qbase], q_buf[qbase + 1u], q_buf[qbase + 2u], q_buf[qbase + 3u],
    )`
    : `vec4<f32>(q_buf[qbase + c0], q_buf[qbase + c1], q_buf[qbase + c2], q_buf[qbase + c3]) * qmask`;
  const rowBase = dhAligned
    ? '    let base = t * kv_dim + kvh * dh + c0;'
    : '    let rb = t * kv_dim + kvh * dh;';
  const storeOut = attnStore4(dhAligned, '    ', 'obase', 'y4');
  return /* wgsl */ `${enable}
${WGSL_MATH}
struct FullAttnParams {
  base_pos: u32,
  hist_len: u32,
  token: u32,
  _p0: u32,
  n_head: u32,
  n_kv_head: u32,
  dh: u32,
  _p1: u32,
}
@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
${qgBinding}${kvKBinding}${kvType};
${kvVBinding}${kvType};
${outBinding}

${useSg ? '' : `var<workgroup> red: array<f32, ${wgSize}>;`}

@compute @workgroup_size(${wgSize}, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let h = wid.x;
  let mi = wid.y;
  let pos = params.base_pos + mi;
  let j = lid.x;
  let dh = params.dh;
  let q_dim = params.n_head * dh;
${qgDimDecl}  let kv_dim = params.n_kv_head * dh;
  let group = params.n_head / params.n_kv_head;
  let kvh = h / group;
  let scale = inverseSqrt(f32(dh));
  // Lane j owns columns [c0, c0+4); inactive lanes still join the reductions.
  let c0 = j * 4u;
  let is_active = c0 < dh;
${laneDecl}

  // Q stays register-resident across the whole KV scan (no shared re-read).
  var q4 = vec4<f32>(0.0);
  if (is_active) {
    q4 = ${qLoad4};
  }

  // Single-pass online softmax: running max, running denominator, running V acc.
  // No per-position score scratch and no multi-pass KV re-reads.
  var max_s: f32 = -1e30;
  var sum_p: f32 = 0.0;
  var acc = vec4<f32>(0.0);
  let t_len = pos + 1u;

  for (var t: u32 = 0u; t < t_len; t = t + 1u) {
${rowBase}
    var k4 = vec4<f32>(0.0);
    var v4 = vec4<f32>(0.0);
    if (is_active) {
      ${kLoad}
      ${vLoad}
    }
    let partial = dot(q4, k4);
${useSg
    ? `    // Single-subgroup reduction: subgroupAdd folds every lane and returns the
    // total to all lanes, so no shared memory and no barrier per KV position.
    let score = subgroupAdd(select(0.0, partial, is_active)) * scale;`
    : `    red[j] = select(0.0, partial, is_active);
    workgroupBarrier();
    for (var s: u32 = ${redHalf}u; s > 0u; s = s >> 1u) {
      if (j < s) { red[j] = red[j] + red[j + s]; }
      workgroupBarrier();
    }
    let score = red[0] * scale;`}
    let new_max = max(max_s, score);
    let corr = exp(max_s - new_max);
    let w = exp(score - new_max);
    sum_p = sum_p * corr + w;
    acc = acc * corr + w * v4;
    max_s = new_max;
${useSg ? '' : '    workgroupBarrier();'}
  }

  if (is_active) {
    let inv_p = select(0.0, 1.0 / sum_p, sum_p > 0.0);
${outEpilogue}
    let obase = mi * q_dim + h * dh + c0;
${storeOut}
  }
}
`;
}

// ---- 6a-2. GQA-grouped single-token decode attention --------------------------
//
// `buildFullAttnWgsl` launches one workgroup per query head, so every KV token in
// [0..pos] is fetched from VRAM once per head and the barrier reduction runs once
// per head per position. For GQA (group = n_head / n_kv_head >= 2) the query heads
// in a group share the same KV head, so their K/V rows are byte-identical.
//
// This kernel folds `G_TILE` query heads of the same kv head into ONE workgroup:
//   - every slot's q4 is loaded once into registers before the KV scan,
//   - each KV position loads k4/v4 ONCE and reuses them across all G_TILE slots,
//   - all G_TILE partial dots share one batched shared-memory reduction per
//     position (one barrier tree over G_TILE slots), so barriers per position
//     drop from G_TILE x (1 + log2(wgSize) + 1) to (1 + log2(wgSize) + 1).
// KV bandwidth drops by up to G_TILE x and barrier latency by the same factor.
// Workgroups launched = n_kv_head * ceil(group / G_TILE).
//
// `G_TILE` is chosen so the whole group usually fits one workgroup:
//   group <= 6 -> G_TILE = group (1 WG per kv head); group > 6 -> G_TILE = 4.
export function gqaTileForGroup(group) {
  const g = Math.floor(Number(group));
  if (!(g >= 2)) return 1;
  return g <= 6 ? g : 4;
}

export function buildFullAttnGqaWgsl(packKv = true, opts = {}) {
  const hasAttnGate = opts.hasAttnGate !== false;
  const dhOpt = Number(opts.dh) > 0 ? Math.floor(Number(opts.dh)) : 0;
  const wgSize = dhOpt === 0 ? 256 : dhOpt <= 128 ? 32 : dhOpt <= 256 ? 64 : 256;
  const redHalf = wgSize >> 1;
  const group = Number(opts.group) > 0 ? Math.floor(Number(opts.group)) : 0;
  const gTile = Math.max(1, Math.floor(Number(opts.gTile) > 0 ? Number(opts.gTile) : gqaTileForGroup(group)));
  const useSg = opts.subgroups === true && Number(opts.subgroupSize) === wgSize;
  const enable = emitEnableDirectives(useSg, false);
  // Task 6435: dh % 4 != 0 -> clamped tail lane + qmask (see attnTailLaneDecl).
  const dhAligned = attnDhAligned(dhOpt);
  // Task 6580: aligned head dims declare the same vector KV view the full_prep
  // writer stores through (vec2<u32> packed f16 / vec4<f32>), so one vector load
  // covers a lane's four columns; the odd-dh fallback keeps the scalar array.
  const kvType = attnKvArrayType(packKv, dhAligned);
  const kLoad = dhAligned
    ? attnVecKvLoadExpr('kv_k', 'base', 'k4', packKv, 'k')
    : /* wgsl */ `k4 = ${attnTailKvExpr('kv_k', 'rb', packKv)};`;
  const vLoad = dhAligned
    ? attnVecKvLoadExpr('kv_v', 'base', 'v4', packKv, 'v')
    : /* wgsl */ `v4 = ${attnTailKvExpr('kv_v', 'rb', packKv)};`;
  const qgBinding = hasAttnGate ? '@group(0) @binding(1) var<storage, read> qg_buf: array<f32>;\n' : '';
  const kvKBinding = hasAttnGate
    ? '@group(0) @binding(2) var<storage, read> kv_k: '
    : '@group(0) @binding(1) var<storage, read> kv_k: ';
  const kvVBinding = hasAttnGate
    ? '@group(0) @binding(3) var<storage, read> kv_v: '
    : '@group(0) @binding(2) var<storage, read> kv_v: ';
  const outBinding = hasAttnGate
    ? '@group(0) @binding(4) var<storage, read_write> att_out: array<f32>;\n@group(0) @binding(5) var<uniform> params: FullAttnParams;'
    : '@group(0) @binding(3) var<storage, read_write> att_out: array<f32>;\n@group(0) @binding(4) var<uniform> params: FullAttnParams;';
  const qgDimDecl = hasAttnGate ? '  let qg_dim = params.n_head * 2u * dh;\n' : '';

  const slots = [...Array(gTile).keys()];
  // Per-slot head ids / validity (tile covers group heads of the same kv head).
  const headDecl = slots
    .map((g) => `  let h${g} = kvh * group + gbase + ${g}u;`)
    .join('\n');
  const validDecl = slots
    .map((g) => `  let a${g} = gbase + ${g}u < group;`)
    .join('\n');
  const qDecl = slots.map((g) => `  var q${g} = vec4<f32>(0.0);`).join('\n');
  const qLoad = slots
    .map(
      (g) => `    if (a${g}) {
      let qb${g} = mi * q_dim + h${g} * dh${dhAligned ? ' + c0' : ''};
      q${g} = ${
        dhAligned
          ? `vec4<f32>(q_buf[qb${g}], q_buf[qb${g} + 1u], q_buf[qb${g} + 2u], q_buf[qb${g} + 3u]) * scale`
          : `vec4<f32>(q_buf[qb${g} + c0], q_buf[qb${g} + c1], q_buf[qb${g} + c2], q_buf[qb${g} + c3]) * qmask * scale`
      };
    }`,
    )
    .join('\n');
  const softDecl = slots
    .map((g) => `  var max${g}: f32 = -1e30;\n  var sum${g}: f32 = 0.0;\n  var acc${g} = vec4<f32>(0.0);`)
    .join('\n');
  const partials = slots.map((g) => `    let p${g} = dot(q${g}, k4);`).join('\n');
  const redWrite = slots
    .map((g) => `    red[${g * wgSize}u + j] = select(0.0, p${g}, is_active);`)
    .join('\n');
  const treeBody = slots
    .map((g) => `        red[${g * wgSize}u + j] = red[${g * wgSize}u + j] + red[${g * wgSize}u + j + s];`)
    .join('\n');
  const scoreDecl = slots
    .map((g) =>
      useSg
        ? `    let s${g} = subgroupAdd(select(0.0, p${g}, is_active));`
        : `    let s${g} = red[${g * wgSize}u];`,
    )
    .join('\n');
  const softmax = slots
    .map(
      (g) => `    let nm${g} = max(max${g}, s${g});
    let corr${g} = exp(max${g} - nm${g});
    let w${g} = exp(s${g} - nm${g});
    max${g} = nm${g};
    sum${g} = sum${g} * corr${g} + w${g};
    acc${g} = acc${g} * corr${g} + w${g} * v4;`,
    )
    .join('\n');
  const reduceBlock = useSg
    ? `${scoreDecl}`
    : `    ${redWrite}
    workgroupBarrier();
    for (var s: u32 = ${redHalf}u; s > 0u; s = s >> 1u) {
      if (j < s) {
${treeBody}
      }
      workgroupBarrier();
    }
${scoreDecl}`;

  // ---- 4-step KV unroll (default barrier path) ------------------------------
  // On real browsers the default flags are { disableSubgroups: true,
  // disableShaderF16: true }, so the barrier reduction above runs once per KV
  // position. On a 512-token chat across 28 full-attention layers that is
  // ~512 * 6 * 28 ~= 86k workgroupBarrier() calls per generated token. Loading
  // T_STEP KV rows (t..t+T_STEP-1), packing all T_STEP * G_TILE partial dots into
  // ONE shared-memory tree, then applying an exact T_STEP-way online-softmax
  // update per slot cuts the barrier count by ~T_STEP x and raises KV-read MLP.
  // Workgroup memory = G_TILE * wgSize * T_STEP * 4 B; T_STEP is clamped so it
  // never exceeds the 16 KiB budget (e.g. 6 * 64 * 4 * 4 = 6144 B for the
  // TinySwallow / Qwen3.5 shapes).
  const T_STEP = useSg
    ? 1
    : Math.max(1, Math.min(4, Math.floor((16 * 1024) / (gTile * wgSize * 4))));
  const unroll = !useSg && T_STEP >= 2;

  const kvVarDecl = [];
  const kvLoadBlocks = [];
  const uPartials = [];
  const uRedWrite = [];
  const uTree = [];
  const uScores = [];
  const uSoft = [];
  if (unroll) {
    for (let i = 0; i < T_STEP; i++) {
      kvVarDecl.push(`    var k4_${i} = vec4<f32>(0.0);\n    var v4_${i} = vec4<f32>(0.0);`);
      if (dhAligned) {
        kvLoadBlocks.push(`      let kb${i} = (t + ${i}u) * kv_dim + kvOff;
      ${attnVecKvLoadExpr('kv_k', `kb${i}`, `k4_${i}`, packKv, `k${i}`)}
      ${attnVecKvLoadExpr('kv_v', `kb${i}`, `v4_${i}`, packKv, `v${i}`)}`);
      } else {
        // Task 6435: clamped tail columns (rb${i} excludes c0).
        kvLoadBlocks.push(`      let rb${i} = (t + ${i}u) * kv_dim + kvOff;
      k4_${i} = ${attnTailKvExpr('kv_k', `rb${i}`, packKv)};
      v4_${i} = ${attnTailKvExpr('kv_v', `rb${i}`, packKv)};`);
      }
    }
    for (const g of slots) {
      for (let i = 0; i < T_STEP; i++) uPartials.push(`    let p_${g}_${i} = dot(q${g}, k4_${i});`);
    }
    for (let i = 0; i < T_STEP; i++) {
      for (const g of slots) {
        const r = (i * gTile + g) * wgSize;
        uRedWrite.push(`    red[${r}u + j] = select(0.0, p_${g}_${i}, is_active);`);
        uTree.push(`        red[${r}u + j] = red[${r}u + j] + red[${r}u + j + s];`);
      }
    }
    for (const g of slots) {
      const terms = [];
      for (let i = 0; i < T_STEP; i++) {
        const r = (i * gTile + g) * wgSize;
        uScores.push(`    let sc_${g}_${i} = red[${r}u];`);
        terms.push(`sc_${g}_${i}`);
      }
      let m4 = terms[0];
      for (let k = 1; k < terms.length; k++) m4 = `max(${m4}, ${terms[k]})`;
      const wDecl = terms.map((_, i) => `    let w${g}_${i} = exp(sc_${g}_${i} - nm${g});`).join('\n');
      const wSum = terms.map((_, i) => `w${g}_${i}`).join(' + ');
      const accSum = terms.map((_, i) => `w${g}_${i} * v4_${i}`).join(' + ');
      uSoft.push(`    let nm${g} = max(max${g}, ${m4});
    let corr${g} = exp(max${g} - nm${g});
${wDecl}
    max${g} = nm${g};
    sum${g} = sum${g} * corr${g} + ${wSum};
    acc${g} = acc${g} * corr${g} + ${accSum};`);
    }
  }

  const singleStepLoop = (startExpr) => `  for (var t: u32 = ${startExpr}; t < t_len; t = t + 1u) {
${dhAligned ? '    let base = t * kv_dim + kvOff;' : '    let rb = t * kv_dim + kvOff;'}
    var k4 = vec4<f32>(0.0);
    var v4 = vec4<f32>(0.0);
    if (is_active) {
      ${kLoad}
      ${vLoad}
    }
${partials}
${reduceBlock}
${softmax}
${useSg ? '' : '    workgroupBarrier();'}
  }`;

  const loopBody = unroll
    ? `  // 4-step KV unroll: load t..t+${T_STEP - 1}, batch ${T_STEP} * G_TILE partial dots
  // into ONE shared reduction tree, then apply an exact ${T_STEP}-way online-softmax
  // update per slot. Barriers per ${T_STEP} KV positions: 1 + log2(wgSize) + 1.
  for (var t: u32 = 0u; t + ${T_STEP}u <= t_len; t = t + ${T_STEP}u) {
${kvVarDecl.join('\n')}
    if (is_active) {
${kvLoadBlocks.join('\n')}
    }
${uPartials.join('\n')}
${uRedWrite.join('\n')}
    workgroupBarrier();
    for (var s: u32 = ${redHalf}u; s > 0u; s = s >> 1u) {
      if (j < s) {
${uTree.join('\n')}
      }
      workgroupBarrier();
    }
${uScores.join('\n')}
${uSoft.join('\n')}
    workgroupBarrier();
  }
  // Exact scalar tail for the remaining 0..${T_STEP - 1} KV positions.
${singleStepLoop(`(t_len / ${T_STEP}u) * ${T_STEP}u`)}`
    : singleStepLoop('0u');
  const epilogue = slots
    .map((g) => {
      const gate = hasAttnGate
        ? dhAligned
          ? `      let gq${g} = mi * qg_dim + h${g} * 2u * dh + dh + c0;
      let gate${g} = vec4<f32>(
        sigmoid(qg_buf[gq${g}]), sigmoid(qg_buf[gq${g} + 1u]),
        sigmoid(qg_buf[gq${g} + 2u]), sigmoid(qg_buf[gq${g} + 3u]),
      );
      let y${g} = acc${g} * inv${g} * gate${g};`
          : `      let gq${g} = mi * qg_dim + h${g} * 2u * dh + dh;
      let gate${g} = vec4<f32>(
        sigmoid(qg_buf[gq${g} + c0]), sigmoid(qg_buf[gq${g} + c1]),
        sigmoid(qg_buf[gq${g} + c2]), sigmoid(qg_buf[gq${g} + c3]),
      );
      let y${g} = acc${g} * inv${g} * gate${g};`
        : `      let y${g} = acc${g} * inv${g};`;
      return `    if (a${g}) {
      let inv${g} = select(0.0, 1.0 / sum${g}, sum${g} > 0.0);
${gate}
      let ob${g} = mi * q_dim + h${g} * dh + c0;
${attnStore4(dhAligned, '      ', `ob${g}`, `y${g}`)}
    }`;
    })
    .join('\n');

  return /* wgsl */ `${enable}
${WGSL_MATH}
struct FullAttnParams {
  base_pos: u32,
  hist_len: u32,
  token: u32,
  _p0: u32,
  n_head: u32,
  n_kv_head: u32,
  dh: u32,
  _p1: u32,
}
@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
${qgBinding}${kvKBinding}${kvType};
${kvVBinding}${kvType};
${outBinding}

${useSg ? '' : `var<workgroup> red: array<f32, ${gTile * wgSize * T_STEP}>;`}

@compute @workgroup_size(${wgSize}, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  // One workgroup handles G_TILE query heads sharing kvh; wid.x enumerates
  // (kvh, tile). All slots share the same KV head, so k4/v4 load once.
  let j = lid.x;
  let dh = params.dh;
  let group = params.n_head / params.n_kv_head;
  let tiles = (group + ${gTile}u - 1u) / ${gTile}u;
  let kvh = wid.x / tiles;
  let tile = wid.x % tiles;
  let mi = wid.y;
  let pos = params.base_pos + mi;
  let q_dim = params.n_head * dh;
${qgDimDecl}  let kv_dim = params.n_kv_head * dh;
  let scale = inverseSqrt(f32(dh));
  let c0 = j * 4u;
  let is_active = c0 < dh;
${attnTailLaneDecl(dhAligned)}  let gbase = tile * ${gTile}u;
  // Task 6580: the lane-invariant KV row offset depends only on (kv head, lane),
  // never on the KV position, so it is computed once here; each scan step is then
  // one t * kv_dim multiply plus a constant add.
  let kvOff = kvh * dh${dhAligned ? ' + c0' : ''};
  let t_len = pos + 1u;
${headDecl}
${validDecl}

  // Each slot's q4 stays register-resident across the whole KV scan.
${qDecl}
  if (is_active) {
${qLoad}
  }
${softDecl}

${loopBody}

  if (is_active) {
${epilogue}
  }
}
`;
}

// ---- 6a-2b. Split-K GQA decode attention (long context) -----------------------
//
// `buildFullAttnGqaWgsl` launches one workgroup per (kv head, tile), i.e. only
// n_kv_head * ceil(group / G_TILE) workgroups total (2-4 on Qwen3.5 / TinySwallow).
// At long contexts (kv_len >= SPLIT_K_THRESHOLD) that under-occupies every mobile
// and desktop GPU and each workgroup scans the whole KV prefix serially. This path
// partitions the KV range into `splits` contiguous chunks: one workgroup per
// (kv head, tile, split) runs the exact online-softmax recurrence over its chunk
// only and writes the partial (max, un-normalised exp sum, weighted V accumulator)
// to a pre-allocated scratch buffer. A tiny second pass per (kv head, tile) merges
// the `splits` partials with the log-sum-exp identity:
//   gmax  = max_s pmax_s
//   gsum  = sum_s psum_s * exp(pmax_s - gmax)
//   gacc  = sum_s pacc_s * exp(pmax_s - gmax)
//   out   = gacc / gsum * sigmoid(gate)
// which is mathematically identical to the single-pass kernel (parity is exact up
// to f32 rounding). Short contexts keep the 1-pass kernel via splitKPartitionsFor.
// Both scratch buffers are sized once at engine init, so a decode token never
// allocates a GPUBuffer / GPUBindGroup.
export const SPLIT_K_THRESHOLD = 256;
export const SPLIT_K_DEFAULT = 4;

// 1 below the threshold, `splits` (default 4) at or above it.
export function splitKPartitionsFor(kvLen, opts = {}) {
  const threshold =
    Number(opts.threshold) > 0 ? Math.floor(Number(opts.threshold)) : SPLIT_K_THRESHOLD;
  const splits = Math.max(
    1,
    Math.floor(Number(opts.splits) > 0 ? Number(opts.splits) : SPLIT_K_DEFAULT),
  );
  return Number(kvLen) >= threshold ? splits : 1;
}

function splitKDims(opts) {
  const dhOpt = Number(opts.dh) > 0 ? Math.floor(Number(opts.dh)) : 0;
  const wgSize = dhOpt === 0 ? 256 : dhOpt <= 128 ? 32 : dhOpt <= 256 ? 64 : 256;
  const group = Number(opts.group) > 0 ? Math.floor(Number(opts.group)) : 0;
  const gTile = Math.max(
    1,
    Math.floor(Number(opts.gTile) > 0 ? Number(opts.gTile) : gqaTileForGroup(group)),
  );
  const splits = Math.max(
    1,
    Math.floor(Number(opts.splits) > 0 ? Number(opts.splits) : SPLIT_K_DEFAULT),
  );
  const useSg = opts.subgroups === true && Number(opts.subgroupSize) === wgSize;
  return { dhOpt, wgSize, group, gTile, splits, useSg, dhAligned: attnDhAligned(dhOpt) };
}

// Pass 1: per-(kv head, tile, split) partial online softmax over [t0, t1).
// Grid: wid.x enumerates (kv head, tile, split); wid.y is the query token.
export function buildFullAttnGqaSplitKWgsl(packKv = true, opts = {}) {
  const { wgSize, gTile, splits, useSg, dhAligned } = splitKDims(opts);
  const redHalf = wgSize >> 1;
  const enable = emitEnableDirectives(useSg, false);
  // Task 6580: same vector KV view as the 1-pass GQA kernel (see attnKvArrayType).
  const kvType = attnKvArrayType(packKv, dhAligned);
  const kLoad = dhAligned
    ? attnVecKvLoadExpr('kv_k', 'base', 'k4', packKv, 'k')
    : /* wgsl */ `k4 = ${attnTailKvExpr('kv_k', 'rb', packKv)};`;
  const vLoad = dhAligned
    ? attnVecKvLoadExpr('kv_v', 'base', 'v4', packKv, 'v')
    : /* wgsl */ `v4 = ${attnTailKvExpr('kv_v', 'rb', packKv)};`;

  const slots = [...Array(gTile).keys()];
  const headDecl = slots
    .map((g) => `  let h${g} = kvh * group + gbase + ${g}u;`)
    .join('\n');
  const validDecl = slots.map((g) => `  let a${g} = gbase + ${g}u < group;`).join('\n');
  const qDecl = slots.map((g) => `  var q${g} = vec4<f32>(0.0);`).join('\n');
  const qLoad = slots
    .map(
      (g) => `    if (a${g}) {
      let qb${g} = mi * q_dim + h${g} * dh${dhAligned ? ' + c0' : ''};
      q${g} = ${
        dhAligned
          ? `vec4<f32>(q_buf[qb${g}], q_buf[qb${g} + 1u], q_buf[qb${g} + 2u], q_buf[qb${g} + 3u]) * scale`
          : `vec4<f32>(q_buf[qb${g} + c0], q_buf[qb${g} + c1], q_buf[qb${g} + c2], q_buf[qb${g} + c3]) * qmask * scale`
      };
    }`,
    )
    .join('\n');
  const softDecl = slots
    .map((g) => `  var max${g}: f32 = -1e30;\n  var sum${g}: f32 = 0.0;\n  var acc${g} = vec4<f32>(0.0);`)
    .join('\n');
  const partials = slots.map((g) => `    let p${g} = dot(q${g}, k4);`).join('\n');
  const redWrite = slots
    .map((g) => `    red[${g * wgSize}u + j] = select(0.0, p${g}, is_active);`)
    .join('\n');
  const treeBody = slots
    .map(
      (g) => `        red[${g * wgSize}u + j] = red[${g * wgSize}u + j] + red[${g * wgSize}u + j + s];`,
    )
    .join('\n');
  const scoreDecl = slots
    .map((g) =>
      useSg
        ? `    let s${g} = subgroupAdd(select(0.0, p${g}, is_active));`
        : `    let s${g} = red[${g * wgSize}u];`,
    )
    .join('\n');
  const softmax = slots
    .map(
      (g) => `    let nm${g} = max(max${g}, s${g});
    let corr${g} = exp(max${g} - nm${g});
    let w${g} = exp(s${g} - nm${g});
    max${g} = nm${g};
    sum${g} = sum${g} * corr${g} + w${g};
    acc${g} = acc${g} * corr${g} + w${g} * v4;`,
    )
    .join('\n');
  const reduceBlock = useSg
    ? `${scoreDecl}`
    : `    ${redWrite}
    workgroupBarrier();
    for (var s: u32 = ${redHalf}u; s > 0u; s = s >> 1u) {
      if (j < s) {
${treeBody}
      }
      workgroupBarrier();
    }
${scoreDecl}`;

  const loopBody = `  let t_len = pos + 1u;
  let chunk = (t_len + ${splits}u - 1u) / ${splits}u;
  let t0 = sp * chunk;
  let t1 = min(t0 + chunk, t_len);
  for (var t: u32 = t0; t < t1; t = t + 1u) {
${dhAligned ? '    let base = t * kv_dim + kvOff;' : '    let rb = t * kv_dim + kvOff;'}
    var k4 = vec4<f32>(0.0);
    var v4 = vec4<f32>(0.0);
    if (is_active) {
      ${kLoad}
      ${vLoad}
    }
${partials}
${reduceBlock}
${softmax}
${useSg ? '' : '    workgroupBarrier();'}
  }`;

  const statWrites = slots
    .map(
      (g) => `    pstats[pst + ${g * 2}u] = max${g};\n    pstats[pst + ${g * 2 + 1}u] = sum${g};`,
    )
    .join('\n');
  const accWrites = slots
    .map((g) => {
      const comps = [['x', '0u'], ['y', '1u'], ['z', '2u'], ['w', '3u']];
      const lines = comps.map(([c, off]) => {
        if (off === '0u') return `      pacc[pb${g}] = acc${g}.${c};`;
        return dhAligned
          ? `      pacc[pb${g} + ${off}] = acc${g}.${c};`
          : `      if (c0 + ${off} < dh) { pacc[pb${g} + ${off}] = acc${g}.${c}; }`;
      });
      return `    let pb${g} = (wid.x * ${gTile}u + ${g}u) * dh + c0;\n${lines.join('\n')}`;
    })
    .join('\n');

  return /* wgsl */ `${enable}
${WGSL_MATH}
struct FullAttnParams {
  base_pos: u32,
  hist_len: u32,
  token: u32,
  _p0: u32,
  n_head: u32,
  n_kv_head: u32,
  dh: u32,
  _p1: u32,
}
@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> kv_k: ${kvType};
@group(0) @binding(2) var<storage, read> kv_v: ${kvType};
@group(0) @binding(3) var<storage, read_write> pacc: array<f32>;
@group(0) @binding(4) var<storage, read_write> pstats: array<f32>;
@group(0) @binding(5) var<uniform> params: FullAttnParams;

${useSg ? '' : `var<workgroup> red: array<f32, ${gTile * wgSize}>;`}

@compute @workgroup_size(${wgSize}, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  // wid.x enumerates (kv head, tile, split); wid.y is the query token.
  let j = lid.x;
  let dh = params.dh;
  let group = params.n_head / params.n_kv_head;
  let tiles = (group + ${gTile}u - 1u) / ${gTile}u;
  let per_head = tiles * ${splits}u;
  let kvh = wid.x / per_head;
  let r = wid.x % per_head;
  let tile = r / ${splits}u;
  let sp = r % ${splits}u;
  let mi = wid.y;
  let pos = params.base_pos + mi;
  let q_dim = params.n_head * dh;
  let kv_dim = params.n_kv_head * dh;
  let scale = inverseSqrt(f32(dh));
  let c0 = j * 4u;
  let is_active = c0 < dh;
${attnTailLaneDecl(dhAligned)}  let gbase = tile * ${gTile}u;
  // Task 6580: hoisted lane-invariant KV row offset (see buildFullAttnGqaWgsl).
  let kvOff = kvh * dh${dhAligned ? ' + c0' : ''};
${headDecl}
${validDecl}

  // Each slot's q4 stays register-resident across this split's KV scan.
${qDecl}
  if (is_active) {
${qLoad}
  }
${softDecl}

${loopBody}

  // Persist this split's partial (max, sum, weighted V) for the merge pass.
  if (j == 0u) {
    let pst = wid.x * ${gTile}u * 2u;
${statWrites}
  }
  if (is_active) {
${accWrites}
  }
}
`;
}

// Pass 2: merge the `splits` partials with the log-sum-exp identity and apply the
// optional sigmoid output gate. Grid: wid.x enumerates (kv head, tile).
export function buildFullAttnGqaSplitKCombineWgsl(packKv = true, opts = {}) {
  const { wgSize, gTile, splits, dhAligned } = splitKDims(opts);
  const hasAttnGate = opts.hasAttnGate !== false;
  const enable = emitEnableDirectives(false, false);
  const qgBinding = hasAttnGate ? '@group(0) @binding(0) var<storage, read> qg_buf: array<f32>;\n' : '';
  const paccBind = hasAttnGate ? 1 : 0;
  const pstatBind = paccBind + 1;
  const outBind = pstatBind + 1;
  const paramBind = outBind + 1;
  const qgDimDecl = hasAttnGate ? '  let qg_dim = params.n_head * 2u * dh;\n' : '';
  const slots = [...Array(gTile).keys()];
  const headDecl = slots
    .map((g) => `  let h${g} = kvh * group + gbase + ${g}u;`)
    .join('\n');
  const validDecl = slots.map((g) => `  let a${g} = gbase + ${g}u < group;`).join('\n');
  const paccRead = (g) =>
    dhAligned
      ? `vec4<f32>(pacc[ab${g}], pacc[ab${g} + 1u], pacc[ab${g} + 2u], pacc[ab${g} + 3u])`
      : `vec4<f32>(pacc[ab${g}], pacc[ab${g} + min(1u, dh - 1u - c0)], pacc[ab${g} + min(2u, dh - 1u - c0)], pacc[ab${g} + min(3u, dh - 1u - c0)])`;
  const slotBodies = slots
    .map((g) => {
      const gate = hasAttnGate
        ? dhAligned
          ? `    let gq${g} = mi * qg_dim + h${g} * 2u * dh + dh + c0;
    let gate${g} = vec4<f32>(
      sigmoid(qg_buf[gq${g}]), sigmoid(qg_buf[gq${g} + 1u]),
      sigmoid(qg_buf[gq${g} + 2u]), sigmoid(qg_buf[gq${g} + 3u]),
    );
    let y${g} = gacc${g} * inv${g} * gate${g};`
          : `    let gq${g} = mi * qg_dim + h${g} * 2u * dh + dh;
    let gate${g} = vec4<f32>(
      sigmoid(qg_buf[gq${g} + c0]), sigmoid(qg_buf[gq${g} + c1]),
      sigmoid(qg_buf[gq${g} + c2]), sigmoid(qg_buf[gq${g} + c3]),
    );
    let y${g} = gacc${g} * inv${g} * gate${g};`
        : `    let y${g} = gacc${g} * inv${g};`;
      return `  if (a${g}) {
    var gm${g}: f32 = -1e30;
    for (var sa${g}: u32 = 0u; sa${g} < ${splits}u; sa${g} = sa${g} + 1u) {
      let pb${g} = ((wid.x * ${splits}u + sa${g}) * ${gTile}u + ${g}u) * 2u;
      gm${g} = max(gm${g}, pstats[pb${g}]);
    }
    var gsum${g}: f32 = 0.0;
    var gacc${g} = vec4<f32>(0.0);
    for (var sb${g}: u32 = 0u; sb${g} < ${splits}u; sb${g} = sb${g} + 1u) {
      let pc${g} = ((wid.x * ${splits}u + sb${g}) * ${gTile}u + ${g}u) * 2u;
      let pm${g} = pstats[pc${g}];
      let ps${g} = pstats[pc${g} + 1u];
      let resc${g} = exp(pm${g} - gm${g});
      gsum${g} = gsum${g} + resc${g} * ps${g};
      let ab${g} = ((wid.x * ${splits}u + sb${g}) * ${gTile}u + ${g}u) * dh + c0;
      gacc${g} = gacc${g} + resc${g} * ${paccRead(g)};
    }
    let inv${g} = select(0.0, 1.0 / gsum${g}, gsum${g} > 0.0);
${gate}
    let ob${g} = mi * q_dim + h${g} * dh + c0;
${attnStore4(dhAligned, '    ', `ob${g}`, `y${g}`)}
  }`;
    })
    .join('\n');

  return /* wgsl */ `${enable}
${WGSL_MATH}
struct FullAttnParams {
  base_pos: u32,
  hist_len: u32,
  token: u32,
  _p0: u32,
  n_head: u32,
  n_kv_head: u32,
  dh: u32,
  _p1: u32,
}
${qgBinding}@group(0) @binding(${paccBind}) var<storage, read> pacc: array<f32>;
@group(0) @binding(${pstatBind}) var<storage, read> pstats: array<f32>;
@group(0) @binding(${outBind}) var<storage, read_write> att_out: array<f32>;
@group(0) @binding(${paramBind}) var<uniform> params: FullAttnParams;

@compute @workgroup_size(${wgSize}, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  // wid.x enumerates (kv head, tile); wid.y is the query token.
  let j = lid.x;
  let dh = params.dh;
  let group = params.n_head / params.n_kv_head;
  let tiles = (group + ${gTile}u - 1u) / ${gTile}u;
  let kvh = wid.x / tiles;
  let tile = wid.x % tiles;
  let mi = wid.y;
  let q_dim = params.n_head * dh;
  let c0 = j * 4u;
  let is_active = c0 < dh;
${attnTailLaneDecl(dhAligned)}  let gbase = tile * ${gTile}u;
${qgDimDecl}${headDecl}
${validDecl}

  if (is_active) {
${slotBodies}
  }
}
`;
}

// ---- 6a-3. Permanent WGSL hygiene linter --------------------------------------
//
// Single source of truth for the compliance invariants every generated shader must
// satisfy on real WebGPU hardware. Exported so the CPU test gate (and any future
// tooling) can lint any builder variant:
//   - no WGSL reserved word used as an identifier
//   - no same-lexical-block redeclaration (identifier shadowing)
//   - no `workgroupBarrier()` under non-uniform control flow
//   - <= 8 storage bindings
//   - <= 16 KiB workgroup (shared) memory
//   - Q6_K half-block column offset stays `hf * 128u + ...`
export const WGSL_RESERVED_IDENTIFIERS = [
  'active', 'filter', 'input', 'output', 'partition', 'patch', 'sample',
  'shared', 'static', 'super', 'target', 'union', 'using', 'ref', 'self',
  'type', 'match', 'in', 'out', 'sizeof', 'typedef', 'template', 'this',
  'void', 'namespace', 'operator', 'private', 'protected', 'public',
  'register', 'virtual', 'volatile', 'typename', 'nullptr', 'half',
];

function wgslStripComments(src) {
  return src.replace(/\/\*[\s\S]*?\*\//g, ' ').replace(/\/\/[^\n]*/g, ' ');
}

function wgslLintTokens(src) {
  return wgslStripComments(src).match(/[A-Za-z_][A-Za-z0-9_]*|[{}()<>]|[^\s]/g) || [];
}

function wgslSameBlockRedeclarations(src) {
  const toks = wgslLintTokens(src);
  const scopes = [new Set()];
  const dups = [];
  let paren = 0;
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i];
    if (t === '(') { paren++; continue; }
    if (t === ')') { paren--; continue; }
    if (t === '{') { scopes.push(new Set()); continue; }
    if (t === '}') { if (scopes.length > 1) scopes.pop(); continue; }
    if (paren > 0) continue;
    if (t === 'var' || t === 'let' || t === 'const') {
      let j = i + 1;
      if (t === 'var' && toks[j] === '<') {
        while (j < toks.length && toks[j] !== '>') j++;
        j++;
      }
      const name = toks[j];
      if (name && /^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) {
        const cur = scopes[scopes.length - 1];
        if (cur.has(name)) dups.push(name);
        cur.add(name);
        i = j;
      }
    }
  }
  return dups;
}

// A barrier is only legal under uniform control flow. Flag any workgroupBarrier
// lexically enclosed by an `if (...)` whose condition depends on the local
// invocation id (lid / tid / j / sg_id / local_invocation_id).
function wgslNonUniformBarriers(src) {
  const toks = wgslLintTokens(src);
  const stack = []; // { nonUniform }
  const bad = [];
  let pendingIf = null; // nonUniform flag for the next block
  let pendingNonUniform = false;
  const nonUniformId = new Set(['lid', 'tid', 'j', 'sg_id', 'local_invocation_id', 'local_index']);
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i];
    if (t === 'if' || t === 'for' || t === 'while') {
      // capture the header ( ... )
      let depth = 0;
      let k = i + 1;
      const cond = [];
      while (k < toks.length) {
        const u = toks[k];
        if (u === '(') { depth++; if (depth === 1) { k++; continue; } }
        if (u === ')') { depth--; if (depth === 0) break; }
        if (depth >= 1) cond.push(u);
        k++;
      }
      pendingNonUniform = cond.some((u) => nonUniformId.has(u));
      pendingIf = t;
      i = k;
      continue;
    }
    if (t === '{') {
      stack.push({ nonUniform: pendingNonUniform });
      pendingNonUniform = false;
      pendingIf = null;
      continue;
    }
    if (t === '}') { stack.pop(); continue; }
    if (t === 'workgroupBarrier' && stack.some((s) => s.nonUniform)) bad.push('workgroupBarrier');
  }
  return bad;
}

// Task 6365: `subgroupAdd` is a subgroup-wide collective -- every active lane in
// the subgroup must reach it in the SAME dynamic instance. Calling it inside a
// branch guarded by a per-lane id (`if (tid < ...)`, `if (row < rows)`, `if (j
// == 0u)`) yields non-uniform control flow and an undefined / partial sum on
// real hardware. Mirror `wgslNonUniformBarriers` for the subgroup collectives so
// the same divergence bug class is caught statically.
function wgslDivergentSubgroupAdds(src) {
  const toks = wgslLintTokens(src);
  const stack = []; // { nonUniform }
  const bad = [];
  let pendingNonUniform = false;
  const nonUniformId = new Set(['lid', 'tid', 'j', 'sg_id', 'local_invocation_id', 'local_index']);
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i];
    if (t === 'if' || t === 'for' || t === 'while') {
      let depth = 0;
      let k = i + 1;
      const cond = [];
      while (k < toks.length) {
        const u = toks[k];
        if (u === '(') { depth++; if (depth === 1) { k++; continue; } }
        if (u === ')') { depth--; if (depth === 0) break; }
        if (depth >= 1) cond.push(u);
        k++;
      }
      pendingNonUniform = cond.some((u) => nonUniformId.has(u));
      i = k;
      continue;
    }
    if (t === '{') {
      stack.push({ nonUniform: pendingNonUniform });
      pendingNonUniform = false;
      continue;
    }
    if (t === '}') { stack.pop(); continue; }
    if (t === 'subgroupAdd' && stack.some((s) => s.nonUniform)) bad.push('subgroupAdd');
  }
  return bad;
}

// Task 6665: general shared-memory write-after-read (WAR) hazard detector.
//
// A workgroup array element read at a CONSTANT index (`sq[0]`, `sk[0]`,
// `red[0]`, ...) is a broadcast reduction result every lane depends on. If a
// later UNIFORM write to the same array -- at a lane-varying index that may alias
// the read slot (e.g. `sq[j]`, where lane 0 writes `sq[0]`) or at the same
// constant -- lands in the SAME barrier-delimited region, a warp that runs ahead
// (Apple GPU SIMD32 async warps) clobbers the slot before slower warps have read
// it. That is exactly the GDN q/k NaN race: `inverseSqrt(negative)` after lane 0
// overwrote `sq[0]`/`sk[0]` while warps 1..3 had not yet read the norm. Every such
// read must be separated from the rewrite by a `workgroupBarrier()`.
//
// Per-lane branches (`if (tid == 0u)`, `if (j < s)`, `if (g == 0u)`, ...) are
// exempt: a lane only rewrites slots it already read, and a read-modify-write of
// a lane's own slot is ordered within that lane. Atomics are their own sync
// primitive and are skipped. Workgroup scalars (`var<workgroup> s_eg: f32;`) are
// tracked too: a broadcast scalar read followed by a uniform rewrite without an
// intervening barrier is the same hazard.
function wgslWorkgroupWarHazards(src) {
  const code = wgslStripComments(src);
  const arrays = new Set();
  const scalars = new Set();
  const declRe = /var<workgroup>\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^;]+);/g;
  let dm;
  while ((dm = declRe.exec(code)) !== null) {
    const type = dm[2].replace(/\s+/g, '');
    if (/^atomic</.test(type)) continue;
    if (/^array\s*</.test(type)) arrays.add(dm[1]);
    else scalars.add(dm[1]);
  }
  if (arrays.size === 0 && scalars.size === 0) return [];

  const toks = [];
  {
    const re = /[A-Za-z_][A-Za-z0-9_]*|[{}()<>\[\]]|[^\s]/g;
    let m;
    while ((m = re.exec(code)) !== null) toks.push(m[0]);
  }

  // Mark every token lexically inside a per-lane (non-uniform) branch. Mirrors
  // `wgslNonUniformBarriers`' notion of a lane-dependent condition.
  const nonUniform = new Array(toks.length).fill(false);
  const stack = [];
  let pending = false;
  const laneIds = new Set(['lid', 'tid', 'j', 'sg_id', 'local_invocation_id', 'local_index']);
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i];
    if (t === 'if' || t === 'for' || t === 'while') {
      let depth = 0;
      let k = i + 1;
      const cond = [];
      while (k < toks.length) {
        const u = toks[k];
        if (u === '(') { depth++; if (depth === 1) { k++; continue; } }
        if (u === ')') { depth--; if (depth === 0) break; }
        if (depth >= 1) cond.push(u);
        k++;
      }
      pending = cond.some((u) => laneIds.has(u));
      i = k;
      continue;
    }
    if (t === '{') { stack.push(pending); pending = false; continue; }
    if (t === '}') { stack.pop(); continue; }
    if (stack.some(Boolean)) nonUniform[i] = true;
  }

  // A constant index is a bare integer literal (optionally `u`-suffixed).
  const constantIndex = (inner) => {
    if (inner.length === 1 && /^\d+$/.test(inner[0])) return Number(inner[0]);
    if (inner.length === 2 && /^\d+$/.test(inner[0]) && inner[1] === 'u') return Number(inner[0]);
    return null; // lane-varying / expression
  };
  const isAssign = (a, b) =>
    (a === '=' && b !== '=') ||
    ((a === '+' || a === '-' || a === '*' || a === '/') && b === '=');

  // Classify the workgroup access at token i, or null. `end` is the last token
  // of the access (the `]` for arrays) so the caller can skip past it.
  const classify = (i) => {
    const t = toks[i];
    const isArr = arrays.has(t);
    const isScalar = scalars.has(t);
    if (!isArr && !isScalar) return null;
    if (toks[i + 1] === ':') return null; // declaration
    if (isArr) {
      if (toks[i + 1] !== '[') return null;
      let depth = 0;
      let j = i + 1;
      for (; j < toks.length; j++) {
        if (toks[j] === '[') depth++;
        else if (toks[j] === ']') { depth--; if (depth === 0) break; }
      }
      if (j >= toks.length) return null;
      return {
        name: t,
        write: isAssign(toks[j + 1], toks[j + 2]),
        cidx: constantIndex(toks.slice(i + 2, j)),
        end: j,
      };
    }
    const write = isAssign(toks[i + 1], toks[i + 2]);
    return { name: t, write, cidx: write ? null : 0, end: i };
  };

  const violations = [];
  const report = (name, idx) => {
    violations.push({
      rule: 'workgroup-war',
      detail: idx === null
        ? `${name}[0] read then rewritten at a lane-varying index without workgroupBarrier()`
        : `${name}[${idx}] read then rewritten without workgroupBarrier()`,
    });
  };

  // Pass 1: straight-line (intra-iteration) read-then-write within one barrier
  // epoch. This is the GDN q/k class: `sq[0]` read, then `sq[j]` rewritten.
  let reads = new Map();
  for (let i = 0; i < toks.length; i++) {
    if (toks[i] === 'workgroupBarrier') { reads = new Map(); continue; }
    const c = classify(i);
    if (!c) continue;
    if (!nonUniform[i]) {
      if (c.write) {
        const live = reads.get(c.name) || [];
        for (const r of live) {
          if (c.cidx === null || c.cidx === r) { report(c.name, r); break; }
        }
        if (live.length) reads.delete(c.name);
      } else if (c.cidx !== null) {
        if (!reads.has(c.name)) reads.set(c.name, []);
        reads.get(c.name).push(c.cidx);
      }
    }
    i = c.end;
  }

  // Pass 2: loop-carried WAR across the back edge. A barrier at the END of the
  // body does not protect a read that happens after it from a write at the TOP
  // of the next iteration -- the loop-tail barrier is exactly what separates
  // them (task 6660/6665). For each `for`/`while` body: a uniform constant read
  // of A after the LAST barrier and a uniform write of A before the FIRST
  // barrier is a write-after-read across the back edge.
  const match = new Array(toks.length).fill(-1);
  {
    const st = [];
    for (let i = 0; i < toks.length; i++) {
      if (toks[i] === '{') st.push(i);
      else if (toks[i] === '}') {
        const o = st.pop();
        if (o !== undefined) { match[o] = i; match[i] = o; }
      }
    }
  }
  for (let i = 0; i < toks.length; i++) {
    if (toks[i] !== 'for' && toks[i] !== 'while') continue;
    let b = i + 1;
    while (b < toks.length && toks[b] !== '{') b++;
    if (b >= toks.length || match[b] < 0) continue;
    const e = match[b];
    const bars = [];
    for (let k = b + 1; k < e; k++) if (toks[k] === 'workgroupBarrier') bars.push(k);
    const firstBar = bars.length ? bars[0] : e;
    const lastBar = bars.length ? bars[bars.length - 1] : b;
    const proWrites = new Set();
    for (let k = b + 1; k < firstBar; k++) {
      const c = classify(k);
      if (c && c.write && !nonUniform[k]) { proWrites.add(c.name); k = c.end; }
    }
    if (proWrites.size === 0) continue;
    for (let k = lastBar + 1; k < e; k++) {
      const c = classify(k);
      if (c && !c.write && c.cidx !== null && !nonUniform[k] && proWrites.has(c.name)) {
        report(c.name, c.cidx);
        k = c.end;
      }
    }
  }
  return violations;
}

// Total bytes of every `var<workgroup>` declaration. Handles arrays of scalars,
// f16 / vectors / atomic<u32> / matrices AND bare scalar workgroup variables
// (`var<workgroup> s_eg: f32;`), which the previous array-only regex silently
// undercounted toward the 16 KiB limit.
function wgslWorkgroupBytes(src) {
  const code = wgslStripComments(src);
  const sizeOfScalar = (type) => {
    const t = type.replace(/\s+/g, '');
    if (t === 'f32' || t === 'u32' || t === 'i32') return 4;
    if (t === 'f16') return 2;
    if (/^atomic<(u32|i32)>$/.test(t)) return 4;
    const vec = /^vec([234])<(.+)>$/.exec(t);
    if (vec) return sizeOfScalar(vec[2]) * Number(vec[1]);
    const mat = /^mat([234])x([234])<(.+)>$/.exec(t);
    if (mat) return sizeOfScalar(mat[3]) * Number(mat[1]) * Number(mat[2]);
    // Unknown struct / type: assume 4 bytes per element (conservative floor;
    // the concrete shaders only use the scalar / vector / atomic forms above).
    return 4;
  };
  const sizeOf = (type) => {
    const t = type.trim();
    const arr = /^array\s*<\s*(.+?)\s*,\s*(\d+)\s*>$/.exec(t);
    if (arr) return sizeOfScalar(arr[1]) * Number(arr[2]);
    return sizeOfScalar(t);
  };
  let total = 0;
  const re = /var<workgroup>\s+\w+\s*:\s*([^;]+);/g;
  let m;
  while ((m = re.exec(code)) !== null) total += sizeOf(m[1]);
  return total;
}

export function lintWgslHygiene(src) {
  const violations = [];
  const code = wgslStripComments(src);
  const reserved = new Set(WGSL_RESERVED_IDENTIFIERS);
  const toks = code.match(/[A-Za-z_][A-Za-z0-9_]*/g) || [];
  const hit = new Set();
  for (const t of toks) if (reserved.has(t)) hit.add(t);
  if (hit.size) violations.push({ rule: 'reserved-identifier', detail: [...hit].join(',') });

  const dups = wgslSameBlockRedeclarations(src);
  if (dups.length) violations.push({ rule: 'shadowing', detail: [...new Set(dups)].join(',') });

  const barriers = wgslNonUniformBarriers(src);
  if (barriers.length) violations.push({ rule: 'non-uniform-barrier', detail: `${barriers.length}` });

  // Task 6665: general shared-memory WAR hazard across every workgroup array /
  // scalar (supersedes the single GDN q/k pattern below, which is kept as a
  // precise, greppable regression guard).
  const war = wgslWorkgroupWarHazards(src);
  if (war.length) violations.push({ rule: 'workgroup-war', detail: war[0].detail });

  const storage = (code.match(/var<storage/g) || []).length;
  if (storage > 8) violations.push({ rule: 'storage-bindings', detail: `${storage}` });

  const bytes = wgslWorkgroupBytes(src);
  if (bytes > 16 * 1024) violations.push({ rule: 'workgroup-memory', detail: `${bytes}` });

  // Task 6220: unpack4xI8 is not part of the guaranteed WGSL core profile, so a
  // shader that uses it can fail to compile on some Chrome / Safari / Firefox
  // builds. Signed byte recovery must go through the portable
  // `i32(word << shift) >> 24` bit-shift instead.
  if (/\bunpack4xI8\b/.test(code)) violations.push({ rule: 'unpack4xI8', detail: 'non-core builtin' });

  // WGSL has no C/JS ternary operator `cond ? a : b`; it must use `if/else` or `select()`.
  if (code.includes('?')) violations.push({ rule: 'wgsl-ternary', detail: 'illegal ? operator in WGSL' });
  // Apple GPU (SIMD32) regression guard: GDN in-place q/k reduction must cross
  // a workgroupBarrier() between reading sq[0]/sk[0] and overwriting sq[j]/sk[j].
  {
    const seg = code.match(/inverseSqrt\(\s*sk\[0\][\s\S]{0,160}?\bsq\[j\]\s*=/);
    if (seg && !/workgroupBarrier\s*\(\s*\)/.test(seg[0])) {
      violations.push({ rule: 'gdn-qk-war-barrier', detail: 'missing workgroupBarrier() between reading sq[0]/sk[0] and overwriting sq[j]/sk[j]' });
    }
  }

  // Apple GPU (2D workgroup) regression guard: when a compute shader uses a 2D
  // workgroup (`@workgroup_size(X, Y, 1)` with Y > 1) and `g = lid.y`, a
  // shared-memory reduction write `red[<const> * ... + j] =` without `g` causes
  // a Y-way unsynchronized RMW data race across concurrent SIMD32 warps.
  {
    const wg2d = code.match(/@workgroup_size\s*\(\s*(\d+)\s*,\s*(\d+)/);
    if (wg2d && Number(wg2d[2]) > 1 && /\blet\s+g\s*=\s*lid\.y\b/.test(code)) {
      if (/\bred\[\s*\d+\s*\*\s*\d+u\s*\+\s*j\s*\]\s*=/.test(code)) {
        violations.push({
          rule: 'batch-gqa-2d-red-race',
          detail: '2D workgroup reduction writes constant-slot red[r * wg + j] across all lid.y lanes instead of indexing by g',
        });
      }
    }
  }

  // Operator-precedence regression guard: residual-epilogue decode MatVec must
  // parenthesise `(red[...] + red[... + 1u])` when multiplying by `scale`.
  if (/\bscale\s*\*\s*red\[[^\]]+\]\s*\+\s*red\[/.test(code)) {
    violations.push({
      rule: 'residual-scale-paren',
      detail: 'missing parentheses around reduced sum in `scale * (red[idx] + red[idx + 1u])`',
    });
  }

  // Task 6560 regression guard: full_prep vector KV writes must include lane column offset `+ d4`.
  if (/\blet\s+kv4\s*=\s*kv_off\s*>>\s*2u\s*;/.test(code)) {
    violations.push({ rule: 'full-prep-kv4-offset', detail: 'kv4 missing + d4 lane column offset' });
  }

  // Task 6525 regression guard: Split-K combine pacc reads must include lane column offset `+ c0`.
  if (/\blet\s+ab\d+\s*=\s*\([^;]+\)\s*\*\s*dh\s*;/.test(code)) {
    violations.push({ rule: 'splitk-combine-ab-offset', detail: 'ab missing + c0 lane column offset' });
  }

  if (/\b210u\b/.test(code)) {
    const okA = /let offA\w* = hf\w* \* 128u \+/.test(code);
    const okB = /let offB\w* = hf\w* \* 128u \+/.test(code);
    if (!okA || !okB) violations.push({ rule: 'q6k-hf-128', detail: 'offA/offB' });
  }

  // Exact loader suffixes: every rd_* / get_scale_min_k4* helper call must
  // resolve to a `fn` declared in the same module. A per-row variable suffix
  // ('2'|'3'|'4'|'G2'|'U2') leaking into a loader call (e.g. rd_f16G2) is not a
  // WGSL error the driver reports usefully -- it fails as "unresolved call
  // target" at pipeline creation -- so the linter pins it statically.
  const fns = new Set();
  const fnRe = /\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/g;
  let fm;
  while ((fm = fnRe.exec(code)) !== null) fns.add(fm[1]);
  const unresolved = new Set();
  const callRe = /\b(rd_[A-Za-z0-9_]+|get_scale_min_k4[A-Za-z0-9_]*)\s*\(/g;
  let cm;
  while ((cm = callRe.exec(code)) !== null) if (!fns.has(cm[1])) unresolved.add(cm[1]);
  if (unresolved.size) violations.push({ rule: 'loader-suffix', detail: [...unresolved].join(',') });

  // Task 6365: subgroup uniformity & guard. A shader that uses the
  // `subgroupAdd` collective must (a) declare `enable subgroups;`, (b) never call
  // it from a branch guarded by a per-lane id, and (c) if it declares the
  // `subgroup_id` builtin (multi-subgroup combine) also consult the runtime
  // `subgroup_size` builtin so a non-16/32 subgroup can fall back to the barrier
  // tree instead of mixing rows across subgroups.
  if (/\bsubgroupAdd\s*\(/.test(code)) {
    if (!/\benable subgroups\s*;/.test(code)) {
      violations.push({ rule: 'subgroup-enable-missing', detail: 'subgroupAdd' });
    }
    const divergent = wgslDivergentSubgroupAdds(src);
    if (divergent.length) violations.push({ rule: 'subgroup-divergent-add', detail: `${divergent.length}` });
    const hasSubgroupId = /@builtin\(\s*subgroup_id\s*\)/.test(code) || /\bsg_id\b/.test(code);
    const hasSubgroupSize = /@builtin\(\s*subgroup_size\s*\)/.test(code) || /\bsg_size\b/.test(code);
    if (hasSubgroupId && !hasSubgroupSize) {
      violations.push({ rule: 'subgroup-guard-missing', detail: 'subgroup_id without subgroup_size' });
    }
  }

  // Task 6365: shader-f16 clamp. Every `array<f16, ...>` activation tile stages
  // an f32 value through a cast; any |x| > 65504 (or an Inf / NaN) would round to
  // f16 Inf and poison the whole tile. All such writes MUST funnel through
  // emitF16Stage -> `f16(clamp(x, -65504.0, 65504.0))`. A raw `f16(x_buf[...])`
  // activation cast is a hard bug; also flag an f16 tile / cast without the
  // matching `enable f16;` directive.
  const f16Tile = /\barray<\s*f16\s*,/.test(code);
  const rawF16 = [];
  {
    const castRe = /\bf16\s*\(/g;
    let fm2;
    while ((fm2 = castRe.exec(code)) !== null) {
      const argStart = fm2.index + fm2[0].length;
      const arg = code.slice(argStart, argStart + 80);
      if (/^\s*clamp\b/.test(arg)) continue;
      const readsActivation =
        /^\s*\w*_buf\s*\[/.test(arg) || /^\s*(?:xs|xs_tile|x_smem)\s*\[/.test(arg);
      if (f16Tile || readsActivation) rawF16.push(code.slice(fm2.index, argStart + 16).replace(/\s+/g, ' '));
    }
  }
  if (rawF16.length) violations.push({ rule: 'f16-unclamped', detail: rawF16[0] });
  if ((f16Tile || /\bf16\s*\(/.test(code)) && !/\benable f16\s*;/.test(code)) {
    violations.push({ rule: 'f16-enable-missing', detail: 'enable f16;' });
  }
  return violations;
}

// Task 6365: opt-in, CPU-only full-matrix WGSL safety self-check. Builds every
// engine shader across quant x subgroups x shaderF16 x hasAttnGate x packKv and
// runs `lintWgslHygiene` on each, returning the aggregated violations (an empty
// array means every shader is subgroup-uniform, guard-complete and f16-clamped).
// It never touches the GPU and never changes the shipping defaults
// ({ disableSubgroups: true, disableShaderF16: true }); a dev console can call it
// once on real hardware to prove the fast paths are statically safe before the
// worker opts into them.
export function lintAllEngineShaders(opts = {}) {
  const labels = opts && Array.isArray(opts.labels) ? opts.labels : null;
  const kinds = ['q4k', 'q5k', 'q6k', 'q8_0', 'f32'];
  const sgModes = [
    { label: 'barrier', opts: {} },
    { label: 'sg16', opts: { subgroups: true, subgroupSize: 16 } },
    { label: 'sg32', opts: { subgroups: true, subgroupSize: 32 } },
    { label: 'sg64', opts: { subgroups: true, subgroupSize: 64 } },
  ];
  const results = [];
  const check = (label, build) => {
    if (labels) labels.push(label);
    let src;
    try {
      src = build();
    } catch (err) {
      results.push({ shader: label, rule: 'build-error', detail: String((err && err.message) || err) });
      return;
    }
    for (const v of lintWgslHygiene(src)) results.push({ shader: label, ...v });
  };
  for (const kind of kinds) {
    // Tied-embedding dequant lookup: quant-dependent, no subgroup / f16 / gate
    // axis, so lint each kind once. It was previously only covered by ad-hoc
    // per-test lints, never by the full-matrix self-check.
    check(`embed/${kind}`, () => buildEmbedLookupWgsl(kind));
    // Task 6620: the fused embed+norm kernel shares the dequant body, so it gets
    // the same full-matrix hygiene coverage (workgroup staging, 5 storage
    // bindings, uniform barrier).
    check(`embed_norm/${kind}`, () => buildEmbedNormWgsl(kind));
    for (const sg of sgModes) {
      for (const f16 of [false, true]) {
        for (const gate of [false, true]) {
          for (const packKv of [false, true]) {
            const tag = `${kind}/${sg.label}/f16=${f16}/gate=${gate}/pk=${packKv}`;
            const o = { ...sg.opts, shaderF16: f16 };
            check(`matmul/${tag}`, () => buildMatmulWgsl(kind, o));
            check(`lm_head/${tag}`, () => buildLmHeadWgsl(kind, o));
            check(`packed/${tag}`, () => buildPackedMatmulWgsl(kind, o));
            check(`fused/${tag}`, () => buildFusedSwiGLUWgsl(kind, o));
            check(`matvec4/${tag}`, () => buildMatvecDecode4Wgsl(kind, o));
            // Task 6555: the 1-row/lane (4 rows/WG) small-N variant must be just
            // as lint-clean across every quant x subgroup x f16 combination.
            check(`matvec4_smalln/${tag}`, () => buildMatvecDecodeSmallNWgsl(kind, o));
            // Task 6455: residual-epilogue decode MatVec + fused residual tail.
            check(`matvec4_res/${tag}`, () => buildMatvecDecodeResidualWgsl(kind, o));
            check(`decode_packed/${tag}`, () => buildDecodePackedMatmulWgsl(kind, o));
            check(`decode_fused/${tag}`, () => buildDecodeFusedSwiGLUWgsl(kind, o));
            check(`lm_head_fused/${tag}`, () => buildLmHeadFusedTopkWgsl(kind, o));
            check(`full_prep/${tag}`, () => buildFullPrepWgsl(packKv, { ...o, hasAttnGate: gate }));
            check(`full_attn/${tag}`, () => buildFullAttnWgsl(packKv, { ...o, dh: 128, hasAttnGate: gate }));
            check(`full_attn_gqa/${tag}`, () => buildFullAttnGqaWgsl(packKv, { ...o, dh: 128, hasAttnGate: gate }));
            check(`full_attn_batch/${tag}`, () => buildFullAttnBatchWgsl(packKv, { ...o, dh: 128, hasAttnGate: gate }));
            check(`full_attn_batch_gqa/${tag}`, () => buildFullAttnBatchGqaWgsl(packKv, { ...o, dh: 128, hasAttnGate: gate }));
            // Task 6435: the non-multiple-of-4 head dim path (clamped tail lane +
            // qmask + guarded stores) is linted alongside the aligned one.
            check(`full_attn_tail/${tag}`, () => buildFullAttnWgsl(packKv, { ...o, dh: 130, hasAttnGate: gate }));
            check(`full_attn_gqa_tail/${tag}`, () => buildFullAttnGqaWgsl(packKv, { ...o, dh: 130, hasAttnGate: gate }));
            check(`full_attn_batch_tail/${tag}`, () => buildFullAttnBatchWgsl(packKv, { ...o, dh: 130, hasAttnGate: gate }));
            check(`full_attn_batch_gqa_tail/${tag}`, () => buildFullAttnBatchGqaWgsl(packKv, { ...o, dh: 130, hasAttnGate: gate }));
          }
        }
      }
      const tag = `${kind}/${sg.label}`;
      check(`rms_norm/${tag}`, () => buildRmsNormWgsl(sg.opts));
      check(`post_layer/${tag}`, () => buildPostLayerWgsl(sg.opts));
      check(`res_add_rms_norm/${tag}`, () => buildResAddRmsNormWgsl(sg.opts));
      check(`res_post_norm/${tag}`, () => buildResidualPostNormWgsl(sg.opts));
      check(`res_post_norm_prefill/${tag}`, () => buildResidualPostNormPrefillWgsl(sg.opts));
      check(`gdn_step/${tag}`, () => buildGdnStepWgsl(sg.opts));
      check(`gdn_conv_step_fused/${tag}`, () => buildGdnConvStepWgsl(sg.opts));
      check(`gdn_conv/${tag}`, () => buildGdnConvWgsl(sg.opts));
      check(`topk_cand/${tag}`, () => buildTopkCandWgsl(sg.opts));
      check(`greedy_argmax/${tag}`, () => buildGreedyArgmaxWgsl());
    }
  }
  // Vec4 GDN conv fast path (d_conv == 4): a standalone shader the runtime
  // selects per layer, with no quant / subgroup / f16 axis.
  check('gdn_conv_vec4', () => buildGdnConvVec4Wgsl());
  // Task 6665: Split-K decode attention -- the split scan (barrier and subgroup
  // reductions) plus the log-sum-exp merge pass -- for the aligned and clamped
  // tail head dims. These are the two shaders the long-context decode path
  // swaps in, so they must be covered by the same workgroup-WAR audit.
  for (const o of [{ dh: 128 }, { dh: 130 }, { dh: 128, group: 4 }, { dh: 128, subgroups: true, subgroupSize: 32 }]) {
    check(`full_attn_splitk/${JSON.stringify(o)}`, () => buildFullAttnGqaSplitKWgsl(true, o));
    check(`full_attn_splitk_combine/${JSON.stringify(o)}`, () => buildFullAttnGqaSplitKCombineWgsl(true, o));
  }
  return results;
}

// ---- 6b. Batched causal prefill attention (M queries per head, one KV scan) ---
//
// During batched prefill (M <= MAX_PREFILL_B = 16) the decode kernel above runs
// (n_head, M) workgroups that each re-read the full KV prefix [0..base_pos] per
// token, so the same prefix is fetched M times per head per layer. On a
// 28-layer all-full-attention model (TinySwallow-1.5B) that is M redundant KV
// sweeps. This kernel keeps ONE workgroup per head and advances all M causal
// queries in the same scan: each KV step t is loaded once into registers and
// applied to every query slot mi with t <= base_pos + mi. The KV bandwidth drops
// by up to Mx while the softmax state stays per-query in registers.
//
// Task 6595: strict-causal work model for the M>1 prefill attention kernels.
// A query tile of `m` rows at absolute position `pos0` attends KV positions
// [0, pos0 + m) -- the loop bound is exactly `pos0 + mi_tile_end`. The shared
// prefix [0, pos0) is attended by every slot, while the diagonal block
// [pos0, pos0 + m) is a lower triangle (slot mi starts at t == pos0 + mi). Both
// the kept and the naive mask-only update counts are returned so the
// upper-triangle saving is auditable on CPU, without a GPU.
export function fullAttnCausalSkipPlan(pos0, m) {
  const p0 = Math.max(0, Math.floor(Number(pos0) || 0));
  const rows = Math.max(0, Math.min(16, Math.floor(Number(m) || 0)));
  const prefixUpdates = p0 * rows; // every slot attends [0, pos0)
  const diagUpdates = (rows * (rows + 1)) / 2; // lower triangle incl. diagonal
  const keptUpdates = prefixUpdates + diagUpdates;
  const naiveUpdates = (p0 + rows) * rows; // mask-only: every slot, every t
  const skippedUpdates = naiveUpdates - keptUpdates;
  return {
    pos0: p0,
    m: rows,
    kvEnd: p0 + rows,
    prefixUpdates,
    diagUpdates,
    keptUpdates,
    naiveUpdates,
    skippedUpdates,
    savedFraction: naiveUpdates > 0 ? skippedUpdates / naiveUpdates : 0,
  };
}

// Lane mapping mirrors buildFullAttnWgsl (four head-dim columns per lane), so the
// same head-dim specialisation and 1D-safe subgroup reduction apply. The decode
// shader is untouched and still used for M == 1.
export function buildFullAttnBatchWgsl(packKv = true, opts = {}) {
  const hasAttnGate = opts.hasAttnGate !== false;
  const dhOpt = Number(opts.dh) > 0 ? Math.floor(Number(opts.dh)) : 0;
  const wgSize = dhOpt === 0 ? 256 : dhOpt <= 128 ? 32 : dhOpt <= 256 ? 64 : 256;
  const redHalf = wgSize >> 1;
  const useSg = opts.subgroups === true && Number(opts.subgroupSize) === wgSize;
  const enable = emitEnableDirectives(useSg, false);
  // Task 6435: dh % 4 != 0 -> clamped tail lane + qmask (see attnTailLaneDecl).
  const dhAligned = attnDhAligned(dhOpt);
  // Task 6580: vector KV view (see attnKvArrayType) for an aligned head dim.
  const kvType = attnKvArrayType(packKv, dhAligned);
  const kLoad = dhAligned
    ? attnVecKvLoadExpr('kv_k', 'base', 'k4', packKv, 'k')
    : /* wgsl */ `k4 = ${attnTailKvExpr('kv_k', 'rb', packKv)};`;
  const vLoad = dhAligned
    ? attnVecKvLoadExpr('kv_v', 'base', 'v4', packKv, 'v')
    : /* wgsl */ `v4 = ${attnTailKvExpr('kv_v', 'rb', packKv)};`;
  // Bindings: q_buf, optional qg_buf, kv_k, kv_v, att_out, params (<= 6 storage).
  const qgBinding = hasAttnGate ? '@group(0) @binding(1) var<storage, read> qg_buf: array<f32>;\n' : '';
  const kvKBinding = hasAttnGate
    ? '@group(0) @binding(2) var<storage, read> kv_k: '
    : '@group(0) @binding(1) var<storage, read> kv_k: ';
  const kvVBinding = hasAttnGate
    ? '@group(0) @binding(3) var<storage, read> kv_v: '
    : '@group(0) @binding(2) var<storage, read> kv_v: ';
  const outBinding = hasAttnGate
    ? '@group(0) @binding(4) var<storage, read_write> att_out: array<f32>;\n@group(0) @binding(5) var<uniform> params: FullAttnBatchParams;'
    : '@group(0) @binding(3) var<storage, read_write> att_out: array<f32>;\n@group(0) @binding(4) var<uniform> params: FullAttnBatchParams;';
  const qgDimDecl = hasAttnGate ? '  let qg_dim = params.n_head * 2u * dh;\n' : '';
  const outEpilogue = hasAttnGate
    ? dhAligned
      ? /* wgsl */ `      let gbase = mi * qg_dim + h * 2u * dh + dh + c0;
      let gate4 = vec4<f32>(
        sigmoid(qg_buf[gbase]), sigmoid(qg_buf[gbase + 1u]),
        sigmoid(qg_buf[gbase + 2u]), sigmoid(qg_buf[gbase + 3u]),
      );
      let y4 = acc[mi] * inv_p * gate4;`
      : /* wgsl */ `      let gbase = mi * qg_dim + h * 2u * dh + dh;
      let gate4 = vec4<f32>(
        sigmoid(qg_buf[gbase + c0]), sigmoid(qg_buf[gbase + c1]),
        sigmoid(qg_buf[gbase + c2]), sigmoid(qg_buf[gbase + c3]),
      );
      let y4 = acc[mi] * inv_p * gate4;`
    : /* wgsl */ `      let y4 = acc[mi] * inv_p;`;
  const reduceScore = useSg
    ? /* wgsl */ `      // Single-subgroup reduction: every lane folds its vec4 partial and the
      // sum is broadcast, so all M queries share zero-barrier KV steps.
      let score = subgroupAdd(select(0.0, partial, is_active));`
    : /* wgsl */ `      red[j] = select(0.0, partial, is_active);
      workgroupBarrier();
      for (var s: u32 = ${redHalf}u; s > 0u; s = s >> 1u) {
        if (j < s) { red[j] = red[j] + red[j + s]; }
        workgroupBarrier();
      }
      let score = red[0];
      workgroupBarrier();`;
  return /* wgsl */ `${enable}
${WGSL_MATH}
struct FullAttnBatchParams {
  n_head: u32,
  n_kv_head: u32,
  dh: u32,
  base_pos: u32,
  m: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}
@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
${qgBinding}${kvKBinding}${kvType};
${kvVBinding}${kvType};
${outBinding}

${useSg ? '' : `var<workgroup> red: array<f32, ${wgSize}>;`}

@compute @workgroup_size(${wgSize}, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let h = wid.x;
  let j = lid.x;
  let dh = params.dh;
  let q_dim = params.n_head * dh;
${qgDimDecl}  let kv_dim = params.n_kv_head * dh;
  let group = params.n_head / params.n_kv_head;
  let kvh = h / group;
  let scale = inverseSqrt(f32(dh));
  let base_pos = params.base_pos;
  let m = min(params.m, 16u);
  let t_end = base_pos + m;
  // Lane j owns columns [c0, c0+4); inactive lanes still join the reductions.
  let c0 = j * 4u;
  let is_active = c0 < dh;
${attnTailLaneDecl(dhAligned)}
  // Task 6580: hoisted lane-invariant KV row offset (see buildFullAttnGqaWgsl).
  let kvOff = kvh * dh${dhAligned ? ' + c0' : ''};
  // Per-query registers: Q stays resident for the whole KV scan and each slot
  // keeps its own online-softmax running max / denominator / V accumulator.
  var qreg: array<vec4<f32>, 16>;
  var acc: array<vec4<f32>, 16>;
  var max_s: array<f32, 16>;
  var sum_p: array<f32, 16>;
  for (var mi: u32 = 0u; mi < 16u; mi = mi + 1u) {
    qreg[mi] = vec4<f32>(0.0);
    if (mi < m && is_active) {
      // q_buf / qg_buf / att_out hold the M rows of THIS chunk (row-relative),
      // while KV positions are absolute [0, base_pos + m).
      let qbase = mi * q_dim + h * dh${dhAligned ? ' + c0' : ''};
      qreg[mi] = ${
        dhAligned
          ? `vec4<f32>(
        q_buf[qbase], q_buf[qbase + 1u], q_buf[qbase + 2u], q_buf[qbase + 3u],
      ) * scale`
          : `vec4<f32>(q_buf[qbase + c0], q_buf[qbase + c1], q_buf[qbase + c2], q_buf[qbase + c3]) * qmask * scale`
      };
    }
    acc[mi] = vec4<f32>(0.0);
    max_s[mi] = -1e30;
    sum_p[mi] = 0.0;
  }

  // Task 6595: strict-causal split of the KV scan. Positions [0, base_pos) are
  // attended by EVERY query slot of the tile, so the shared prefix runs one
  // unmasked update per slot. The diagonal block [base_pos, base_pos + m) is a
  // lower triangle: slot mi only attends up to base_pos + mi, so the loop starts
  // at mi = t - base_pos and the upper-triangle dot products / KV applications
  // are never issued. t - base_pos is workgroup-uniform, so the barrier tree
  // stays uniform. The loop bound t_end = base_pos + m is exactly
  // pos0 + mi_tile_end; dropping the masked iterations is numerically exact
  // because a masked update is the identity (w = 0, corr = 1).
  for (var t: u32 = 0u; t < base_pos; t = t + 1u) {
${dhAligned ? '    let base = t * kv_dim + kvOff;' : '    let rb = t * kv_dim + kvOff;'}
    var k4 = vec4<f32>(0.0);
    var v4 = vec4<f32>(0.0);
    if (is_active) {
      ${kLoad}
      ${vLoad}
    }
    for (var mi: u32 = 0u; mi < m; mi = mi + 1u) {
      let partial = dot(qreg[mi], k4);
${reduceScore}
      let new_max = max(max_s[mi], score);
      let corr = exp(max_s[mi] - new_max);
      let w = exp(score - new_max);
      max_s[mi] = new_max;
      sum_p[mi] = sum_p[mi] * corr + w;
      acc[mi] = acc[mi] * corr + w * v4;
    }
  }
  for (var t: u32 = base_pos; t < t_end; t = t + 1u) {
${dhAligned ? '    let base = t * kv_dim + kvOff;' : '    let rb = t * kv_dim + kvOff;'}
    var k4 = vec4<f32>(0.0);
    var v4 = vec4<f32>(0.0);
    if (is_active) {
      ${kLoad}
      ${vLoad}
    }
    for (var mi: u32 = t - base_pos; mi < m; mi = mi + 1u) {
      let partial = dot(qreg[mi], k4);
${reduceScore}
      let new_max = max(max_s[mi], score);
      let corr = exp(max_s[mi] - new_max);
      let w = exp(score - new_max);
      max_s[mi] = new_max;
      sum_p[mi] = sum_p[mi] * corr + w;
      acc[mi] = acc[mi] * corr + w * v4;
    }
  }

  if (is_active) {
    for (var mi: u32 = 0u; mi < m; mi = mi + 1u) {
      let inv_p = select(0.0, 1.0 / sum_p[mi], sum_p[mi] > 0.0);
${outEpilogue}
      let obase = mi * q_dim + h * dh + c0;
${attnStore4(dhAligned, '      ', 'obase', 'y4')}
    }
  }
}
`;
}

// ---- 6b-2. GQA-grouped batched prefill attention (M > 1) ----------------------
//
// `buildFullAttnBatchWgsl` launches one workgroup per query head, so during
// prefill (M > 1) every KV token in the prefix is fetched once per head: 12
// workgroups / 12x KV traffic on TinySwallow-1.5B (n_head = 12, n_kv_head = 2)
// and 8 on Qwen3.5 (n_head = 8, n_kv_head = 2), even though the heads of a GQA
// group share one KV head and therefore read byte-identical K/V rows.
//
// This kernel folds `G_TILE` query heads of the same kv head into ONE
// workgroup laid out as a 2D grid `@workgroup_size(wgSize, G_TILE, 1)`:
//   - lane (j, g) owns four contiguous head-dim columns of query head `g`,
//   - head 0's lanes load each KV position's k4/v4 ONCE into `kstage`/`vstage`
//     workgroup memory and every head reads them back, so the global KV
//     bandwidth drops by up to G_TILE x,
//   - each lane keeps only its OWN head's M-slot softmax state in registers
//     (qreg/acc/max_s/sum_p of 16 slots, exactly like the per-head batch
//     kernel), so register pressure is unchanged,
//   - the reduction tree is indexed `red[g * wgSize + j]`, so all heads reduce
//     in one barrier tree per position instead of G_TILE separate ones.
// Workgroups launched = n_kv_head * ceil(group / G_TILE); with the default tile
// (group <= 6 -> G_TILE = group) that is n_kv_head: 2 on both TinySwallow and
// Qwen3.5, i.e. 6x / 4x fewer KV reads than the per-head batch kernel.
export function gqaBatchTileFor(group, wgSize) {
  const g = Math.floor(Number(group));
  if (!(g >= 2)) return 1;
  const want = g <= 6 ? g : 4;
  // The 2D workgroup is wgSize * G_TILE lanes; WebGPU caps it at 256.
  const maxTile = Math.max(1, Math.floor(256 / Math.max(1, Math.floor(Number(wgSize) || 1))));
  return Math.max(1, Math.min(want, maxTile));
}

// Task 6260: KV-unroll step for the GQA batched prefill attention. Unrolling
// T_STEP positions needs T_STEP copies of the staged k4/v4 tile plus one
// T_STEP-way reduction buffer:
//   red    = T_STEP * gTile * wgSize * 4 B
//   kstage = T_STEP * wgSize * 16 B
//   vstage = T_STEP * wgSize * 16 B
// => T_STEP * wgSize * (gTile * 4 + 32) bytes. The largest step that keeps the
// total workgroup memory strictly <= 16384 B is returned, clamped to [1, maxStep].
// wgSize = 256 (dh > 256) only fits T_STEP = 1, so those shapes keep the plain
// per-position loop.
export function gqaBatchKvUnrollStep(wgSize, gTile, maxStep = 4) {
  const wg = Math.max(1, Math.floor(Number(wgSize) || 1));
  const gt = Math.max(1, Math.floor(Number(gTile) || 1));
  const perStep = wg * (gt * 4 + 32);
  const fit = Math.floor((16 * 1024) / perStep);
  const cap = Math.max(1, Math.floor(Number(maxStep) || 1));
  return Math.max(1, Math.min(cap, fit));
}

export function buildFullAttnBatchGqaWgsl(packKv = true, opts = {}) {
  const hasAttnGate = opts.hasAttnGate !== false;
  const dhOpt = Number(opts.dh) > 0 ? Math.floor(Number(opts.dh)) : 0;
  const wgSize = dhOpt === 0 ? 256 : dhOpt <= 128 ? 32 : dhOpt <= 256 ? 64 : 256;
  const redHalf = wgSize >> 1;
  const group = Number(opts.group) > 0 ? Math.floor(Number(opts.group)) : 2;
  const gTile = Math.max(
    1,
    Math.floor(
      Number(opts.gTile) > 0 ? Number(opts.gTile) : gqaBatchTileFor(group, wgSize),
    ),
  );
  const useSg = opts.subgroups === true && Number(opts.subgroupSize) === wgSize;
  // Task 6260: on the default barrier path unroll T_STEP KV positions per shared
  // reduction tree. `useSg` keeps the single-position loop (the subgroupAdd path
  // already costs zero barriers per position).
  const T_STEP = useSg ? 1 : gqaBatchKvUnrollStep(wgSize, gTile);
  const unroll = !useSg && T_STEP >= 2;
  const enable = emitEnableDirectives(useSg, false);
  // Task 6435: dh % 4 != 0 -> clamped tail lane + qmask (see attnTailLaneDecl).
  const dhAligned = attnDhAligned(dhOpt);
  // Task 6580: vector KV view (see attnKvArrayType) for an aligned head dim.
  const kvType = attnKvArrayType(packKv, dhAligned);
  const kLoad = dhAligned
    ? attnVecKvLoadExpr('kv_k', 'base', 'k4', packKv, 'k')
    : /* wgsl */ `k4 = ${attnTailKvExpr('kv_k', 'rb', packKv)};`;
  const vLoad = dhAligned
    ? attnVecKvLoadExpr('kv_v', 'base', 'v4', packKv, 'v')
    : /* wgsl */ `v4 = ${attnTailKvExpr('kv_v', 'rb', packKv)};`;
  // Unrolled staging: `b` is the per-step base expression (`lb${i}`), declared in
  // its own `{ }` block so k4/v4 and the unpack temporaries never shadow across
  // steps.
  const kLoadAt = (b, tag) =>
    dhAligned
      ? attnVecKvLoadExpr('kv_k', b, 'k4', packKv, tag)
      : `k4 = ${attnTailKvExpr('kv_k', b, packKv)};`;
  const vLoadAt = (b, tag) =>
    dhAligned
      ? attnVecKvLoadExpr('kv_v', b, 'v4', packKv, tag)
      : `v4 = ${attnTailKvExpr('kv_v', b, packKv)};`;
  // Bindings mirror buildFullAttnBatchWgsl exactly (q, optional qg, kv_k, kv_v,
  // att_out, params), so the engine reuses the batched-prefill uniform + buffers.
  const qgBinding = hasAttnGate ? '@group(0) @binding(1) var<storage, read> qg_buf: array<f32>;\n' : '';
  const kvKBinding = hasAttnGate
    ? '@group(0) @binding(2) var<storage, read> kv_k: '
    : '@group(0) @binding(1) var<storage, read> kv_k: ';
  const kvVBinding = hasAttnGate
    ? '@group(0) @binding(3) var<storage, read> kv_v: '
    : '@group(0) @binding(2) var<storage, read> kv_v: ';
  const outBinding = hasAttnGate
    ? '@group(0) @binding(4) var<storage, read_write> att_out: array<f32>;\n@group(0) @binding(5) var<uniform> params: FullAttnBatchParams;'
    : '@group(0) @binding(3) var<storage, read_write> att_out: array<f32>;\n@group(0) @binding(4) var<uniform> params: FullAttnBatchParams;';
  const qgDimDecl = hasAttnGate ? '  let qg_dim = params.n_head * 2u * dh;\n' : '';
  const outEpilogue = hasAttnGate
    ? dhAligned
      ? /* wgsl */ `      let gbase = mi * qg_dim + h * 2u * dh + dh + c0;
      let gate4 = vec4<f32>(
        sigmoid(qg_buf[gbase]), sigmoid(qg_buf[gbase + 1u]),
        sigmoid(qg_buf[gbase + 2u]), sigmoid(qg_buf[gbase + 3u]),
      );
      let y4 = acc[mi] * inv_p * gate4;`
      : /* wgsl */ `      let gbase = mi * qg_dim + h * 2u * dh + dh;
      let gate4 = vec4<f32>(
        sigmoid(qg_buf[gbase + c0]), sigmoid(qg_buf[gbase + c1]),
        sigmoid(qg_buf[gbase + c2]), sigmoid(qg_buf[gbase + c3]),
      );
      let y4 = acc[mi] * inv_p * gate4;`
    : /* wgsl */ `      let y4 = acc[mi] * inv_p;`;
  const reduceScore = useSg
    ? /* wgsl */ `      let score = subgroupAdd(select(0.0, partial, is_active));`
    : /* wgsl */ `      red[g * ${wgSize}u + j] = select(0.0, partial, is_active);
      workgroupBarrier();
      for (var s: u32 = ${redHalf}u; s > 0u; s = s >> 1u) {
        if (j < s) { red[g * ${wgSize}u + j] = red[g * ${wgSize}u + j] + red[g * ${wgSize}u + j + s]; }
        workgroupBarrier();
      }
      let score = red[g * ${wgSize}u];
      workgroupBarrier();`;

  // ---- Task 6260: T_STEP-way KV unroll (default barrier path) ----------------
  // Every lane (j, g) stages T_STEP KV rows in kstage/vstage (head 0 loads, the
  // whole tile reuses), then ONE reduction tree reduces T_STEP * G_TILE slots.
  // Per query slot mi the T_STEP scores feed a single exact T_STEP-way
  // online-softmax update (m4 = max of the scores, corr rescales the old state).
  // This cuts workgroupBarrier() calls by up to T_STEP x on the prefix.
  const uSlot = (i) => `(${i * gTile}u + g)`;
  const uStage = (i) => `${i * wgSize}u + j`;
  const uLoad = [];
  const uPartials = [];
  const uRedWrite = [];
  const uTree = [];
  const uScores = [];
  const uSoft = [];
  if (unroll) {
    for (let i = 0; i < T_STEP; i++) {
      // `base0` is hoisted out of the `g == 0` guard by the loop body; each step
      // reuses it plus a constant stride, so the address arithmetic per step is
      // one multiply (base0) shared across the whole step group.
      const lb = i === 0 ? 'base0' : `base0 + ${i}u * kv_dim`;
      uLoad.push(`    {
      let lb${i} = ${lb};
      var k4 = vec4<f32>(0.0);
      var v4 = vec4<f32>(0.0);
      if (is_active) {
        ${kLoadAt(`lb${i}`, `k${i}`)}
        ${vLoadAt(`lb${i}`, `v${i}`)}
      }
      kstage[${uStage(i)}] = k4;
      vstage[${uStage(i)}] = v4;
    }`);
    }
    for (let i = 0; i < T_STEP; i++) {
      uPartials.push(`      let p_${i} = dot(qreg[mi], kstage[${uStage(i)}]);`);
    }
    for (let i = 0; i < T_STEP; i++) {
      uRedWrite.push(`      red[${uSlot(i)} * ${wgSize}u + j] = select(0.0, p_${i}, is_active);`);
    }
    // Apple GPU (SIMD32) fix: each 2D workgroup row `g = lid.y` owns ONLY its
    // own `T_STEP` slots (`uSlot(i) = i * gTile + g`). Looping over all
    // `0..T_STEP*gTile-1` inside every `g` caused a gTile-way unsynchronized
    // RMW data race on `red[]` whenever warps ran asynchronously, and did
    // gTile x redundant shared-memory work.
    for (let i = 0; i < T_STEP; i++) {
      uTree.push(`          red[${uSlot(i)} * ${wgSize}u + j] = red[${uSlot(i)} * ${wgSize}u + j] + red[${uSlot(i)} * ${wgSize}u + j + s];`);
    }
    for (let i = 0; i < T_STEP; i++) {
      uScores.push(`      let sc_${i} = red[${uSlot(i)} * ${wgSize}u];`);
    }
    const scs = Array.from({ length: T_STEP }, (_, i) => `sc_${i}`);
    let m4 = scs[0];
    for (let i = 1; i < scs.length; i++) m4 = `max(${m4}, ${scs[i]})`;
    const wDecl = scs.map((_, i) => `      let w_${i} = exp(sc_${i} - nm);`).join('\n');
    const wSum = scs.map((_, i) => `w_${i}`).join(' + ');
    const accSum = scs.map((_, i) => `w_${i} * vstage[${uStage(i)}]`).join(' + ');
    uSoft.push(`      let nm = max(max_s[mi], ${m4});
      let corr = exp(max_s[mi] - nm);
${wDecl}
      max_s[mi] = nm;
      sum_p[mi] = sum_p[mi] * corr + (${wSum});
      acc[mi] = acc[mi] * corr + ${accSum};
      workgroupBarrier();`);
  }
  const prefixEnd = `(base_pos / ${T_STEP}u) * ${T_STEP}u`;
  // Exact causal 1-step loop: head 0 stages one position, every head reuses it.
  // Task 6595: positions [0, base_pos) are attended by every query slot, so the
  // loop starts slot 0; in the diagonal block [base_pos, base_pos + m) slot mi
  // only attends up to base_pos + mi, so the loop starts at mi = t - base_pos and
  // the upper-triangle dot products / KV applications are skipped. mi0 is
  // workgroup-uniform (t, base_pos and m are uniform), so the reduction barriers
  // stay uniform.
  const singleStepLoop = (startExpr) => `  for (var t: u32 = ${startExpr}; t < t_end; t = t + 1u) {
    let ${dhAligned ? 'base' : 'rb'} = t * kv_dim + kvOff;
    if (g == 0u) {
      var k4 = vec4<f32>(0.0);
      var v4 = vec4<f32>(0.0);
      if (is_active) {
        ${kLoad}
        ${vLoad}
      }
      kstage[j] = k4;
      vstage[j] = v4;
    }
    workgroupBarrier();
    let kv4 = kstage[j];
    let vv4 = vstage[j];
    let mi0 = select(0u, t - base_pos, t >= base_pos);
    for (var mi: u32 = mi0; mi < m; mi = mi + 1u) {
      let partial = dot(qreg[mi], kv4);
${reduceScore}
      let new_max = max(max_s[mi], score);
      let corr = exp(max_s[mi] - new_max);
      let w = exp(score - new_max);
      max_s[mi] = new_max;
      sum_p[mi] = sum_p[mi] * corr + w;
      acc[mi] = acc[mi] * corr + w * vv4;
    }
    workgroupBarrier();
  }`;
  const loopBody = unroll
    ? `  // ${T_STEP}-step KV unroll: prefix positions [0, ${T_STEP}*floor(base_pos/${T_STEP})) are
  // attended by EVERY query slot, so they batch into one shared reduction tree and
  // one ${T_STEP}-way online-softmax update per slot. Barriers per ${T_STEP} KV positions:
  // 1 (stage) + m * (1 + log2(wgSize) + 1).
  for (var t: u32 = 0u; t + ${T_STEP}u <= base_pos; t = t + ${T_STEP}u) {
    let base0 = t * kv_dim + kvOff;
    if (g == 0u) {
${uLoad.join('\n')}
    }
    workgroupBarrier();
    for (var mi: u32 = 0u; mi < m; mi = mi + 1u) {
${uPartials.join('\n')}
${uRedWrite.join('\n')}
      workgroupBarrier();
      for (var s: u32 = ${redHalf}u; s > 0u; s = s >> 1u) {
        if (j < s) {
${uTree.join('\n')}
        }
        workgroupBarrier();
      }
${uScores.join('\n')}
${uSoft.join('\n')}
    }
  }
  // Exact causal 1-step loop for the remaining positions [prefixEnd, base_pos + m).
${singleStepLoop(prefixEnd)}`
    : singleStepLoop('0u');
  return /* wgsl */ `${enable}
${WGSL_MATH}
struct FullAttnBatchParams {
  n_head: u32,
  n_kv_head: u32,
  dh: u32,
  base_pos: u32,
  m: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}
@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
${qgBinding}${kvKBinding}${kvType};
${kvVBinding}${kvType};
${outBinding}

${useSg ? '' : `var<workgroup> red: array<f32, ${T_STEP * gTile * wgSize}>;`}
var<workgroup> kstage: array<vec4<f32>, ${T_STEP * wgSize}>;
var<workgroup> vstage: array<vec4<f32>, ${T_STEP * wgSize}>;

@compute @workgroup_size(${wgSize}, ${gTile}, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  // Lane (j, g): g selects one query head of the tile, j owns columns [c0, c0+4).
  let j = lid.x;
  let g = lid.y;
  let dh = params.dh;
  let group = params.n_head / params.n_kv_head;
  let tiles = (group + ${gTile}u - 1u) / ${gTile}u;
  let kvh = wid.x / tiles;
  let tile = wid.x % tiles;
  let h = kvh * group + tile * ${gTile}u + g;
  // Slots past the last head of a group (when group % G_TILE != 0) are inert.
  let valid = tile * ${gTile}u + g < group;
  let q_dim = params.n_head * dh;
${qgDimDecl}  let kv_dim = params.n_kv_head * dh;
  let scale = inverseSqrt(f32(dh));
  let base_pos = params.base_pos;
  let m = min(params.m, 16u);
  let t_end = base_pos + m;
  let c0 = j * 4u;
  let is_active = c0 < dh;
${attnTailLaneDecl(dhAligned)}  // Task 6500: lane-invariant KV row offset. kvh * dh [+ c0] depends only
  // on the workgroup/lane, never on the KV position, so it is computed ONCE here
  // instead of being re-derived at every step of the inner KV scan. The unrolled
  // prefix loop then issues one t * kv_dim multiply per step group plus constant
  // adds, and the scalar tail loop a single multiply plus one add per position.
  let kvOff = kvh * dh${dhAligned ? ' + c0' : ''};
  // Per-head, per-query registers: identical footprint to the per-head batch
  // kernel (each lane only ever holds its own head's 16 query slots).
  var qreg: array<vec4<f32>, 16>;
  var acc: array<vec4<f32>, 16>;
  var max_s: array<f32, 16>;
  var sum_p: array<f32, 16>;
  for (var mi: u32 = 0u; mi < 16u; mi = mi + 1u) {
    qreg[mi] = vec4<f32>(0.0);
    if (mi < m && is_active && valid) {
      let qbase = mi * q_dim + h * dh${dhAligned ? ' + c0' : ''};
      qreg[mi] = ${
        dhAligned
          ? `vec4<f32>(
        q_buf[qbase], q_buf[qbase + 1u], q_buf[qbase + 2u], q_buf[qbase + 3u],
      ) * scale`
          : `vec4<f32>(q_buf[qbase + c0], q_buf[qbase + c1], q_buf[qbase + c2], q_buf[qbase + c3]) * qmask * scale`
      };
    }
    acc[mi] = vec4<f32>(0.0);
    max_s[mi] = -1e30;
    sum_p[mi] = 0.0;
  }

  // One KV scan: head 0 stages k4/v4 for the position, every head reuses them.
${loopBody}

  if (is_active && valid) {
    for (var mi: u32 = 0u; mi < m; mi = mi + 1u) {
      let inv_p = select(0.0, 1.0 / sum_p[mi], sum_p[mi] > 0.0);
${outEpilogue}
      let obase = mi * q_dim + h * dh + c0;
${attnStore4(dhAligned, '      ', 'obase', 'y4')}
    }
  }
}
`;
}

// ---- 7. SwiGLU, Residual Add, Abliteration + RMS + Hidden Capture --------------

// Task 6430: each lane consumes FOUR contiguous columns (vec4 load/compute/store)
// and the grid is ceil(n / 4 / 256), so an aligned FFN width (1024, 1536, 2048,
// 3584, 8960, ...) dispatches up to 4x fewer workgroups and issues 4x fewer
// scalar global accesses than the old one-element-per-lane body. A length not
// divisible by 4 falls through to a per-lane scalar tail over the last 1-3
// columns, so odd FFN sizes stay exact.
const WGSL_SWIGLU = /* wgsl */ `
${WGSL_MATH}
struct VecParams { n: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<storage, read_write> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<uniform> params: VecParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x << 2u;
  if (i + 3u < params.n) {
    let g4 = vec4<f32>(gate[i], gate[i + 1u], gate[i + 2u], gate[i + 3u]);
    let u4 = vec4<f32>(up[i], up[i + 1u], up[i + 2u], up[i + 3u]);
    let y4 = vec4<f32>(silu(g4.x), silu(g4.y), silu(g4.z), silu(g4.w)) * u4;
    gate[i] = y4.x;
    gate[i + 1u] = y4.y;
    gate[i + 2u] = y4.z;
    gate[i + 3u] = y4.w;
  } else {
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
      let j = i + k;
      if (j < params.n) {
        gate[j] = silu(gate[j]) * up[j];
      }
    }
  }
}
`;

// Task 6430: vec4 fast path for the batched residual add. Each lane folds four
// contiguous elements per iteration (one vec4 load of x, one of delta, one vec4
// store) with a scalar tail for `n * m` not divisible by 4. The scale / control
// vec4 is still read once per lane outside the loop.
const WGSL_RESIDUAL_ADD = /* wgsl */ `
struct ResParams {
  n: u32,
  layer: u32,
  is_ffn: u32,
  _pad: u32,
}
struct BatchParams {
  m: u32,
  _a: u32,
  _b: u32,
  _c: u32,
}
@group(0) @binding(0) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> delta_buf: array<f32>;
@group(0) @binding(2) var<storage, read> controls: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: ResParams;
@group(0) @binding(4) var<uniform> batch: BatchParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total = params.n * batch.m;
  let i = gid.x << 2u;
  let ctrl = controls[params.layer];
  let scale = select(ctrl.x, ctrl.y, params.is_ffn != 0u);
  if (i + 3u < total) {
    let x4 = vec4<f32>(x_buf[i], x_buf[i + 1u], x_buf[i + 2u], x_buf[i + 3u]);
    let d4 = vec4<f32>(delta_buf[i], delta_buf[i + 1u], delta_buf[i + 2u], delta_buf[i + 3u]);
    let y4 = x4 + scale * d4;
    x_buf[i] = y4.x;
    x_buf[i + 1u] = y4.y;
    x_buf[i + 2u] = y4.z;
    x_buf[i + 3u] = y4.w;
  } else {
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
      let j = i + k;
      if (j < total) {
        x_buf[j] = x_buf[j] + scale * delta_buf[j];
      }
    }
  }
}
`;

export function buildPostLayerWgsl(opts = {}) {
  const sgMode = opts.subgroups
    ? chooseReductionSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode !== 'barrier';
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, false);
  return /* wgsl */ `${enable}
struct PostParams {
  n: u32,
  layer: u32,
  _p0: u32,
  _p1: u32,
}
struct PostFlags {
  refusal_ready: u32,
  capture_flag: u32,
  m: u32,
  _pad: u32,
}
@group(0) @binding(0) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> controls: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> refusal_dirs: array<f32>;
@group(0) @binding(3) var<storage, read_write> layer_rms: array<f32>;
@group(0) @binding(4) var<storage, read_write> capture_buf: array<f32>;
@group(0) @binding(5) var<uniform> params: PostParams;
@group(0) @binding(6) var<uniform> flags: PostFlags;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  let tid = lid.x;
  let mi = wid.x;
  let n = params.n;
  let li = params.layer;
  let base = mi * n;
  let ctrl = controls[li];
  let ablit = ctrl.z;
  let r_base = li * n;
  let is_last = mi == flags.m - 1u;
  let nvec = n >> 2u;

  // 1. Contrastive refusal-direction abliteration projection removal (uniform control flow!)
  if (flags.refusal_ready != 0u) {
    var dsum: f32 = 0.0;
    for (var v: u32 = tid; v < nvec; v = v + 256u) {
      let i = v << 2u;
      let x4 = vec4<f32>(
        x_buf[base + i], x_buf[base + i + 1u],
        x_buf[base + i + 2u], x_buf[base + i + 3u]);
      let d4 = vec4<f32>(
        refusal_dirs[r_base + i], refusal_dirs[r_base + i + 1u],
        refusal_dirs[r_base + i + 2u], refusal_dirs[r_base + i + 3u]);
      dsum = dsum + dot(x4, d4);
    }
    for (var i: u32 = (nvec << 2u) + tid; i < n; i = i + 256u) {
      dsum = dsum + x_buf[base + i] * refusal_dirs[r_base + i];
    }
${emitFullReduce('dsum', useSg, 'red')}
    if (ablit > 0.0) {
      let coef = ablit * red[0];
      for (var v: u32 = tid; v < nvec; v = v + 256u) {
        let i = v << 2u;
        let x4 = vec4<f32>(
          x_buf[base + i], x_buf[base + i + 1u],
          x_buf[base + i + 2u], x_buf[base + i + 3u]);
        let d4 = vec4<f32>(
          refusal_dirs[r_base + i], refusal_dirs[r_base + i + 1u],
          refusal_dirs[r_base + i + 2u], refusal_dirs[r_base + i + 3u]);
        let y4 = x4 - coef * d4;
        x_buf[base + i] = y4.x;
        x_buf[base + i + 1u] = y4.y;
        x_buf[base + i + 2u] = y4.z;
        x_buf[base + i + 3u] = y4.w;
      }
      for (var i: u32 = (nvec << 2u) + tid; i < n; i = i + 256u) {
        x_buf[base + i] = x_buf[base + i] - coef * refusal_dirs[r_base + i];
      }
    }
    workgroupBarrier();
  }

  // 2. Layer RMS telemetry (+ optional hidden capture for fast GPU calibration)
  var ss: f32 = 0.0;
  for (var v: u32 = tid; v < nvec; v = v + 256u) {
    let i = v << 2u;
    let x4 = vec4<f32>(
      x_buf[base + i], x_buf[base + i + 1u],
      x_buf[base + i + 2u], x_buf[base + i + 3u]);
    ss = ss + dot(x4, x4);
    if (flags.capture_flag != 0u && is_last) {
      capture_buf[r_base + i] = x4.x;
      capture_buf[r_base + i + 1u] = x4.y;
      capture_buf[r_base + i + 2u] = x4.z;
      capture_buf[r_base + i + 3u] = x4.w;
    }
  }
  for (var i: u32 = (nvec << 2u) + tid; i < n; i = i + 256u) {
    let v = x_buf[base + i];
    ss = ss + v * v;
    if (flags.capture_flag != 0u && is_last) {
      capture_buf[r_base + i] = v;
    }
  }
${emitFullReduce('ss', useSg, 'red')}
  if (tid == 0u && is_last) {
    layer_rms[li] = sqrt(red[0] / f32(n));
  }
}
`;
}

// Task 6515/6535: the largest hidden width (in f32 elements) whose residual row
// is staged in workgroup memory. 3584 f32 = 14 KiB, leaving 1 KiB for the 256-lane
// reduction tree inside the fixed 16 KiB workgroup budget. Shared by the
// attention->FFN `res_add_norm` kernel and the FFN->next-layer / final-norm
// `res_post_norm` kernel so both staging paths report the same budget.
export const RES_ADD_NORM_STAGE_MAX = 3584;

// ---- 7b. Fused residual-2 epilogue tail + RMSNorm (single-token decode) -----
//
// Task 6455: the FFN down-projection now writes `x[row] += ffn_scale * acc`
// through the residual epilogue of the decode MatVec, so the standalone
// residual-2 add is gone. What is left of the old res_post pass is
//   (a) refusal-direction abliteration,
//   (b) the layer RMS telemetry (+ the per-layer hidden capture), and
//   (c) the post-FFN RMSNorm that opens the next layer.
// (c) already reads every element of x in one 256-lane workgroup and runs a full
// reduction over it, so (a) and (b) fold into the same dispatch for free: one
// dispatch replaces the res_post + attn_norm pair, removing one dispatch per
// transformer layer (24 for Qwen3.5-0.8B/2B, 28 for TinySwallow-1.5B) with no
// extra global memory traffic. The last layer's tail folds into the output norm
// instead. The capture is per layer (res_post captured every layer's post-FFN
// hidden state), so `params.capture_flag` keeps that exact behaviour.
//
// Task 6535: the residual row is now staged in workgroup memory (`srow`) during
// the RMS-sum pass, so the RMSNorm epilogue reads the accumulated (post-
// abliteration) row back from shared memory instead of issuing a SECOND
// full-width global load of x_buf. The residual itself is still written to
// x_buf exactly once (it is the live hidden state the next layer reads), so the
// fusion adds zero VRAM and removes one full hidden-state read per layer. Rows
// wider than RES_ADD_NORM_STAGE_MAX fall back to re-reading x_buf (exact, just
// the old traffic) so the fixed 16 KiB workgroup budget is never exceeded. Every
// lane stages and reads back only the columns it owns, so no barrier beyond the
// reduction tree is needed.
export function buildResidualPostNormWgsl(opts = {}) {
  const sgMode = opts.subgroups
    ? chooseReductionSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode !== 'barrier';
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, false);
  return /* wgsl */ `${enable}
struct RpnParams {
  n: u32,
  eps: f32,
  layer: u32,
  refusal_ready: u32,
  capture_flag: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}
@group(0) @binding(0) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> w_norm: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(3) var<storage, read> refusal_dirs: array<f32>;
@group(0) @binding(4) var<storage, read> controls: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> layer_rms: array<f32>;
@group(0) @binding(6) var<storage, read_write> capture_buf: array<f32>;
@group(0) @binding(7) var<uniform> params: RpnParams;

var<workgroup> red: array<f32, 256>;
// Task 6535: per-lane residual staging so the RMSNorm epilogue reads the
// accumulated row from shared memory instead of re-loading x_buf from global.
var<workgroup> srow: array<f32, ${RES_ADD_NORM_STAGE_MAX}>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  let tid = lid.x;
  let mi = wid.x;
  let n = params.n;
  let li = params.layer;
  let base = mi * n;
  let r_base = li * n;
  let nvec = n >> 2u;
  let tail = nvec << 2u;
  let staged = n <= ${RES_ADD_NORM_STAGE_MAX}u;
  let ctrl = controls[li];
  let ablit = ctrl.z;

  // 1. Contrastive refusal-direction abliteration projection removal.
  if (params.refusal_ready != 0u) {
    var dsum: f32 = 0.0;
    for (var v: u32 = tid; v < nvec; v = v + 256u) {
      let i = v << 2u;
      let p = base + i;
      let x4 = vec4<f32>(x_buf[p], x_buf[p + 1u], x_buf[p + 2u], x_buf[p + 3u]);
      let d4 = vec4<f32>(
        refusal_dirs[r_base + i], refusal_dirs[r_base + i + 1u],
        refusal_dirs[r_base + i + 2u], refusal_dirs[r_base + i + 3u]);
      dsum = dsum + dot(x4, d4);
    }
    for (var i: u32 = tail + tid; i < n; i = i + 256u) {
      dsum = dsum + x_buf[base + i] * refusal_dirs[r_base + i];
    }
${emitFullReduce('dsum', useSg, 'red')}
    if (ablit > 0.0) {
      let coef = ablit * red[0];
      for (var v: u32 = tid; v < nvec; v = v + 256u) {
        let i = v << 2u;
        let p = base + i;
        let x4 = vec4<f32>(x_buf[p], x_buf[p + 1u], x_buf[p + 2u], x_buf[p + 3u]);
        let d4 = vec4<f32>(
          refusal_dirs[r_base + i], refusal_dirs[r_base + i + 1u],
          refusal_dirs[r_base + i + 2u], refusal_dirs[r_base + i + 3u]);
        let y4 = x4 - coef * d4;
        x_buf[p] = y4.x;
        x_buf[p + 1u] = y4.y;
        x_buf[p + 2u] = y4.z;
        x_buf[p + 3u] = y4.w;
      }
      for (var i: u32 = tail + tid; i < n; i = i + 256u) {
        x_buf[base + i] = x_buf[base + i] - coef * refusal_dirs[r_base + i];
      }
    }
  }
  workgroupBarrier();

  // 2. Layer RMS telemetry (+ the optional per-layer hidden capture).
  var ss: f32 = 0.0;
  for (var v: u32 = tid; v < nvec; v = v + 256u) {
    let i = v << 2u;
    let p = base + i;
    let x4 = vec4<f32>(x_buf[p], x_buf[p + 1u], x_buf[p + 2u], x_buf[p + 3u]);
    ss = ss + dot(x4, x4);
    if (staged) {
      srow[i] = x4.x;
      srow[i + 1u] = x4.y;
      srow[i + 2u] = x4.z;
      srow[i + 3u] = x4.w;
    }
    if (params.capture_flag != 0u) {
      capture_buf[r_base + i] = x4.x;
      capture_buf[r_base + i + 1u] = x4.y;
      capture_buf[r_base + i + 2u] = x4.z;
      capture_buf[r_base + i + 3u] = x4.w;
    }
  }
  for (var i: u32 = tail + tid; i < n; i = i + 256u) {
    let v = x_buf[base + i];
    ss = ss + v * v;
    if (staged) { srow[i] = v; }
    if (params.capture_flag != 0u) {
      capture_buf[r_base + i] = v;
    }
  }
${emitFullReduce('ss', useSg, 'red')}
  if (tid == 0u) {
    layer_rms[li] = sqrt(red[0] / f32(n));
  }
  let inv = inverseSqrt(red[0] / f32(n) + params.eps);

  // 3. RMSNorm into the next layer's activation buffer. Task 6535: read the
  //    accumulated row back from the shared staging buffer when it fits.
  for (var v: u32 = tid; v < nvec; v = v + 256u) {
    let i = v << 2u;
    let p = base + i;
    var x4: vec4<f32>;
    if (staged) {
      x4 = vec4<f32>(srow[i], srow[i + 1u], srow[i + 2u], srow[i + 3u]);
    } else {
      x4 = vec4<f32>(x_buf[p], x_buf[p + 1u], x_buf[p + 2u], x_buf[p + 3u]);
    }
    let w4 = vec4<f32>(w_norm[i], w_norm[i + 1u], w_norm[i + 2u], w_norm[i + 3u]);
    let y4 = x4 * inv * w4;
    y_out[p] = y4.x;
    y_out[p + 1u] = y4.y;
    y_out[p + 2u] = y4.z;
    y_out[p + 3u] = y4.w;
  }
  for (var i: u32 = tail + tid; i < n; i = i + 256u) {
    var xv: f32;
    if (staged) {
      xv = srow[i];
    } else {
      xv = x_buf[base + i];
    }
    y_out[base + i] = xv * inv * w_norm[i];
  }
}
`;
}

// ---- 7b-2. Fused prefill residual-tail + next-layer RMSNorm ------------------
// Task 6540: the M > 1 prefill walk emitted, per layer, a standalone `res_post`
// (residual-2 add + refusal abliteration + last-row RMS telemetry) followed by
// the NEXT layer's `attn_norm` (RMSNorm into scratch.xn). Those are two adjacent
// elementwise passes over the whole hidden state -- one workgroup per chunk row
// each. This kernel folds them into ONE per-row dispatch: it adds the FFN
// residual, runs the abliteration, writes the layer RMS telemetry / capture for
// the last chunk row only, and RMS-normalises the accumulated row with the next
// layer's attn-norm weight straight into xn_buf. That is the prefill analogue of
// the single-token `res_post_norm` fusion (task 6455/6535); it removes one
// dispatch and one full hidden-state read per transformer layer while keeping
// every row of the residual in x_buf (the live hidden state) exactly once.
//
// The residual row is staged in workgroup memory during the RMS-sum pass so the
// norm epilogue reads it back from shared memory instead of issuing a SECOND
// full-width global load. Rows wider than RES_ADD_NORM_STAGE_MAX fall back to
// re-reading x_buf (exact, just the old traffic) so the fixed 16 KiB workgroup
// budget is never exceeded. `params.m` selects the last row for telemetry/capture
// (earlier prefill rows never surface their RMS), so the per-row workgroups never
// race on layer_rms.
export function buildResidualPostNormPrefillWgsl(opts = {}) {
  const sgMode = opts.subgroups
    ? chooseReductionSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode !== 'barrier';
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, false);
  return /* wgsl */ `${enable}
// Task 6540: one combined uniform carries the token-invariant n / eps / layer
// and the per-encode m / refusal / capture / needle-scale fields. Folding the
// per-layer control scale + abliteration strength in here (instead of binding
// the whole controls array) keeps the kernel at exactly EIGHT bind groups: seven
// storage buffers plus this uniform -- within both the 8-storage-per-stage cap
// and the engine's <= 8 binding budget.
struct RppParams {
  n: u32,
  eps: f32,
  layer: u32,
  m: u32,
  refusal_ready: u32,
  capture_flag: u32,
  scale: f32,
  ablit: f32,
}
@group(0) @binding(0) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> delta_buf: array<f32>;
@group(0) @binding(2) var<storage, read> w_norm: array<f32>;
@group(0) @binding(3) var<storage, read_write> xn_buf: array<f32>;
@group(0) @binding(4) var<storage, read> refusal_dirs: array<f32>;
@group(0) @binding(5) var<storage, read_write> layer_rms: array<f32>;
@group(0) @binding(6) var<storage, read_write> capture_buf: array<f32>;
@group(0) @binding(7) var<uniform> params: RppParams;

var<workgroup> red: array<f32, 256>;
// Task 6540: per-lane residual staging so the RMSNorm epilogue reads the
// accumulated row from shared memory instead of re-loading x_buf from global.
var<workgroup> srow: array<f32, ${RES_ADD_NORM_STAGE_MAX}>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  let tid = lid.x;
  let mi = wid.x;
  let n = params.n;
  let li = params.layer;
  let base = mi * n;
  let r_base = li * n;
  let nvec = n >> 2u;
  let tail = nvec << 2u;
  let staged = n <= ${RES_ADD_NORM_STAGE_MAX}u;
  let is_last = mi == params.m - 1u;
  let scale = params.scale;
  let ablit = params.ablit;

  // 1. Residual 2 (needle ffn_scale): x += scale * delta. vec4 load/compute/store
  //    with a scalar tail for n % 4 != 0.
  for (var v: u32 = tid; v < nvec; v = v + 256u) {
    let i = v << 2u;
    let p = base + i;
    let x4 = vec4<f32>(x_buf[p], x_buf[p + 1u], x_buf[p + 2u], x_buf[p + 3u]);
    let d4 = vec4<f32>(delta_buf[p], delta_buf[p + 1u], delta_buf[p + 2u], delta_buf[p + 3u]);
    let r4 = x4 + scale * d4;
    x_buf[p] = r4.x;
    x_buf[p + 1u] = r4.y;
    x_buf[p + 2u] = r4.z;
    x_buf[p + 3u] = r4.w;
  }
  for (var i: u32 = tail + tid; i < n; i = i + 256u) {
    x_buf[base + i] = x_buf[base + i] + scale * delta_buf[base + i];
  }
  workgroupBarrier();

  // 2. Contrastive refusal-direction abliteration projection removal.
  if (params.refusal_ready != 0u) {
    var dsum: f32 = 0.0;
    for (var v: u32 = tid; v < nvec; v = v + 256u) {
      let i = v << 2u;
      let p = base + i;
      let x4 = vec4<f32>(x_buf[p], x_buf[p + 1u], x_buf[p + 2u], x_buf[p + 3u]);
      let d4 = vec4<f32>(
        refusal_dirs[r_base + i], refusal_dirs[r_base + i + 1u],
        refusal_dirs[r_base + i + 2u], refusal_dirs[r_base + i + 3u]);
      dsum = dsum + dot(x4, d4);
    }
    for (var i: u32 = tail + tid; i < n; i = i + 256u) {
      dsum = dsum + x_buf[base + i] * refusal_dirs[r_base + i];
    }
${emitFullReduce('dsum', useSg, 'red')}
    if (ablit > 0.0) {
      let coef = ablit * red[0];
      for (var v: u32 = tid; v < nvec; v = v + 256u) {
        let i = v << 2u;
        let p = base + i;
        let x4 = vec4<f32>(x_buf[p], x_buf[p + 1u], x_buf[p + 2u], x_buf[p + 3u]);
        let d4 = vec4<f32>(
          refusal_dirs[r_base + i], refusal_dirs[r_base + i + 1u],
          refusal_dirs[r_base + i + 2u], refusal_dirs[r_base + i + 3u]);
        let y4 = x4 - coef * d4;
        x_buf[p] = y4.x;
        x_buf[p + 1u] = y4.y;
        x_buf[p + 2u] = y4.z;
        x_buf[p + 3u] = y4.w;
      }
      for (var i: u32 = tail + tid; i < n; i = i + 256u) {
        x_buf[base + i] = x_buf[base + i] - coef * refusal_dirs[r_base + i];
      }
    }
    workgroupBarrier();
  }

  // 3. Layer RMS sum over the post-abliteration row, staging the row in shared
  //    memory and (last chunk row only) writing the layer telemetry / capture.
  var ss: f32 = 0.0;
  for (var v: u32 = tid; v < nvec; v = v + 256u) {
    let i = v << 2u;
    let p = base + i;
    let x4 = vec4<f32>(x_buf[p], x_buf[p + 1u], x_buf[p + 2u], x_buf[p + 3u]);
    ss = ss + dot(x4, x4);
    if (staged) {
      srow[i] = x4.x;
      srow[i + 1u] = x4.y;
      srow[i + 2u] = x4.z;
      srow[i + 3u] = x4.w;
    }
    if (is_last && params.capture_flag != 0u) {
      capture_buf[r_base + i] = x4.x;
      capture_buf[r_base + i + 1u] = x4.y;
      capture_buf[r_base + i + 2u] = x4.z;
      capture_buf[r_base + i + 3u] = x4.w;
    }
  }
  for (var i: u32 = tail + tid; i < n; i = i + 256u) {
    let v = x_buf[base + i];
    ss = ss + v * v;
    if (staged) { srow[i] = v; }
    if (is_last && params.capture_flag != 0u) {
      capture_buf[r_base + i] = v;
    }
  }
${emitFullReduce('ss', useSg, 'red')}
  if (is_last && tid == 0u) {
    layer_rms[li] = sqrt(red[0] / f32(n));
  }
  let inv = inverseSqrt(red[0] / f32(n) + params.eps);

  // 4. RMSNorm into the next layer's activation buffer (shared staging when the
  //    row fits, exact global re-read otherwise).
  for (var v: u32 = tid; v < nvec; v = v + 256u) {
    let i = v << 2u;
    let p = base + i;
    var x4: vec4<f32>;
    if (staged) {
      x4 = vec4<f32>(srow[i], srow[i + 1u], srow[i + 2u], srow[i + 3u]);
    } else {
      x4 = vec4<f32>(x_buf[p], x_buf[p + 1u], x_buf[p + 2u], x_buf[p + 3u]);
    }
    let w4 = vec4<f32>(w_norm[i], w_norm[i + 1u], w_norm[i + 2u], w_norm[i + 3u]);
    let y4 = x4 * inv * w4;
    xn_buf[p] = y4.x;
    xn_buf[p + 1u] = y4.y;
    xn_buf[p + 2u] = y4.z;
    xn_buf[p + 3u] = y4.w;
  }
  for (var i: u32 = tail + tid; i < n; i = i + 256u) {
    var xv: f32;
    if (staged) {
      xv = srow[i];
    } else {
      xv = x_buf[base + i];
    }
    xn_buf[base + i] = xv * inv * w_norm[i];
  }
}
`;
}


// Fused residual-2 + post-layer pass: x += scale*delta (needle ffn_scale) followed
// by refusal-direction abliteration and the layer RMS reduction / hidden capture,
// all in ONE per-token workgroup dispatch. This replaces the separate resAdd +
// postLayer pair (24 fewer dispatches per token) and removes a full scratch.x
// global read/write round-trip per layer. The RMS reduction is skipped for every
// non-final prefill token (only the last token's hidden state is reported).
const WGSL_RESIDUAL_POST = /* wgsl */ `
struct ResPostParams {
  n: u32,
  layer: u32,
  is_ffn: u32,
  _p0: u32,
}
struct PostFlags {
  refusal_ready: u32,
  capture_flag: u32,
  m: u32,
  _pad: u32,
}
@group(0) @binding(0) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> delta_buf: array<f32>;
@group(0) @binding(2) var<storage, read> controls: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> refusal_dirs: array<f32>;
@group(0) @binding(4) var<storage, read_write> layer_rms: array<f32>;
@group(0) @binding(5) var<storage, read_write> capture_buf: array<f32>;
@group(0) @binding(6) var<uniform> params: ResPostParams;
@group(0) @binding(7) var<uniform> flags: PostFlags;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.x;
  let mi = wid.x;
  let n = params.n;
  let li = params.layer;
  let base = mi * n;
  let ctrl = controls[li];
  let scale = select(ctrl.x, ctrl.y, params.is_ffn != 0u);
  let r_base = li * n;
  let is_last = mi == flags.m - 1u;
  let nvec = n >> 2u;

  // 1. Residual 2 (needle ffn_scale) folded straight into x_buf. Task 6430:
  //    vec4 load/compute/store, four contiguous columns per lane per step, with
  //    a scalar tail for n % 4 != 0.
  for (var v: u32 = tid; v < nvec; v = v + 256u) {
    let i = v << 2u;
    let x4 = vec4<f32>(
      x_buf[base + i], x_buf[base + i + 1u],
      x_buf[base + i + 2u], x_buf[base + i + 3u]);
    let d4 = vec4<f32>(
      delta_buf[base + i], delta_buf[base + i + 1u],
      delta_buf[base + i + 2u], delta_buf[base + i + 3u]);
    let y4 = x4 + scale * d4;
    x_buf[base + i] = y4.x;
    x_buf[base + i + 1u] = y4.y;
    x_buf[base + i + 2u] = y4.z;
    x_buf[base + i + 3u] = y4.w;
  }
  for (var i: u32 = (nvec << 2u) + tid; i < n; i = i + 256u) {
    x_buf[base + i] = x_buf[base + i] + scale * delta_buf[base + i];
  }
  workgroupBarrier();

  // 2. Contrastive refusal-direction abliteration projection removal.
  if (flags.refusal_ready != 0u) {
    var dsum: f32 = 0.0;
    for (var v: u32 = tid; v < nvec; v = v + 256u) {
      let i = v << 2u;
      let x4 = vec4<f32>(
        x_buf[base + i], x_buf[base + i + 1u],
        x_buf[base + i + 2u], x_buf[base + i + 3u]);
      let d4 = vec4<f32>(
        refusal_dirs[r_base + i], refusal_dirs[r_base + i + 1u],
        refusal_dirs[r_base + i + 2u], refusal_dirs[r_base + i + 3u]);
      dsum = dsum + dot(x4, d4);
    }
    for (var i: u32 = (nvec << 2u) + tid; i < n; i = i + 256u) {
      dsum = dsum + x_buf[base + i] * refusal_dirs[r_base + i];
    }
    red[tid] = dsum;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
      if (tid < s) { red[tid] = red[tid] + red[tid + s]; }
      workgroupBarrier();
    }
    let ablit = ctrl.z;
    if (ablit > 0.0) {
      let coef = ablit * red[0];
      for (var v: u32 = tid; v < nvec; v = v + 256u) {
        let i = v << 2u;
        let x4 = vec4<f32>(
          x_buf[base + i], x_buf[base + i + 1u],
          x_buf[base + i + 2u], x_buf[base + i + 3u]);
        let d4 = vec4<f32>(
          refusal_dirs[r_base + i], refusal_dirs[r_base + i + 1u],
          refusal_dirs[r_base + i + 2u], refusal_dirs[r_base + i + 3u]);
        let y4 = x4 - coef * d4;
        x_buf[base + i] = y4.x;
        x_buf[base + i + 1u] = y4.y;
        x_buf[base + i + 2u] = y4.z;
        x_buf[base + i + 3u] = y4.w;
      }
      for (var i: u32 = (nvec << 2u) + tid; i < n; i = i + 256u) {
        x_buf[base + i] = x_buf[base + i] - coef * refusal_dirs[r_base + i];
      }
    }
    workgroupBarrier();
  }

  // 3. Layer RMS telemetry (+ hidden capture) only for the final token of the
  //    chunk: earlier prefill tokens never surface their RMS. vec4 partial sums
  //    with a scalar tail keep E % 4 != 0 exact.
  if (is_last) {
    var ss: f32 = 0.0;
    for (var v: u32 = tid; v < nvec; v = v + 256u) {
      let i = v << 2u;
      let x4 = vec4<f32>(
        x_buf[base + i], x_buf[base + i + 1u],
        x_buf[base + i + 2u], x_buf[base + i + 3u]);
      ss = ss + dot(x4, x4);
      if (flags.capture_flag != 0u) {
        capture_buf[r_base + i] = x4.x;
        capture_buf[r_base + i + 1u] = x4.y;
        capture_buf[r_base + i + 2u] = x4.z;
        capture_buf[r_base + i + 3u] = x4.w;
      }
    }
    for (var i: u32 = (nvec << 2u) + tid; i < n; i = i + 256u) {
      let v = x_buf[base + i];
      ss = ss + v * v;
      if (flags.capture_flag != 0u) {
        capture_buf[r_base + i] = v;
      }
    }
    red[tid] = ss;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
      if (tid < s) { red[tid] = red[tid] + red[tid + s]; }
      workgroupBarrier();
    }
    if (tid == 0u) {
      layer_rms[li] = sqrt(red[0] / f32(n));
    }
  }
}
`;

// ---- 7b. Fused residual-1 + post-norm (RMSNorm before FFN) -------------------
// `resAdd` (x += needle_attn_scale * attnOut) and the following `postNorm`
// (RMSNorm into scratch.xn) are fused into ONE per-token workgroup dispatch:
// the residual is added and the norm is reduced from the just-written x_buf in a
// single pass. This removes 24 dispatches/token and 24 full scratch.x global
// read/write round-trips while keeping the needle `attn_scale` inhibition
// bit-for-bit identical (the scale is read from the same controls vec4).
//
// Task 6515: the residual row is staged in workgroup memory (`srow`) while it is
// being accumulated, so the post-reduction norm reads it back from shared memory
// instead of issuing a SECOND full-width global load of x_buf. A separate
// residual_add + rmsnorm pair reads the whole hidden state twice (once per pass);
// this fused kernel reads it once, writes the residual once, and streams the
// normalized row to xn_buf. Rows wider than RES_ADD_NORM_STAGE_MAX fall back to
// re-reading x_buf (exact, just the old traffic) so the fixed 16 KiB workgroup
// budget is never exceeded. Every lane stages and reads back only the columns it
// owns, so no barrier beyond the reduction tree is needed.
export function buildResAddRmsNormWgsl(opts = {}) {
  const sgMode = opts.subgroups
    ? chooseReductionSubgroupMode({
        hasSubgroups: true,
        subgroupMinSize: opts.subgroupSize,
        subgroupMaxSize: opts.subgroupSize,
      })
    : 'barrier';
  const useSg = sgMode !== 'barrier';
  const sgParams = useSg
    ? `,
  @builtin(subgroup_size) sg_size: u32,
  @builtin(subgroup_invocation_id) sg_id: u32`
    : '';
  const enable = emitEnableDirectives(useSg, false);
  return /* wgsl */ `${enable}
struct ResAddNormParams {
  n: u32,
  layer: u32,
  is_ffn: u32,
  eps: f32,
}
@group(0) @binding(0) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> delta_buf: array<f32>;
@group(0) @binding(2) var<storage, read> controls: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> w_norm: array<f32>;
@group(0) @binding(4) var<storage, read_write> xn_buf: array<f32>;
@group(0) @binding(5) var<uniform> params: ResAddNormParams;

var<workgroup> red: array<f32, 256>;
// Task 6515: per-lane residual staging so the norm reads the accumulated row
// from shared memory instead of re-loading x_buf from global memory.
var<workgroup> srow: array<f32, ${RES_ADD_NORM_STAGE_MAX}>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  let tid = lid.x;
  let mi = wid.x;
  let n = params.n;
  let base = mi * n;
  let ctrl = controls[params.layer];
  let scale = select(ctrl.x, ctrl.y, params.is_ffn != 0u);
  let nvec = n >> 2u;
  let tail = nvec << 2u;
  let staged = n <= ${RES_ADD_NORM_STAGE_MAX}u;
  var ss: f32 = 0.0;
  for (var v: u32 = tid; v < nvec; v = v + 256u) {
    let i = v << 2u;
    let x4 = vec4<f32>(
      x_buf[base + i], x_buf[base + i + 1u],
      x_buf[base + i + 2u], x_buf[base + i + 3u]);
    let d4 = vec4<f32>(
      delta_buf[base + i], delta_buf[base + i + 1u],
      delta_buf[base + i + 2u], delta_buf[base + i + 3u]);
    let r4 = x4 + scale * d4;
    x_buf[base + i] = r4.x;
    x_buf[base + i + 1u] = r4.y;
    x_buf[base + i + 2u] = r4.z;
    x_buf[base + i + 3u] = r4.w;
    if (staged) {
      srow[i] = r4.x;
      srow[i + 1u] = r4.y;
      srow[i + 2u] = r4.z;
      srow[i + 3u] = r4.w;
    }
    ss = ss + dot(r4, r4);
  }
  for (var i: u32 = tail + tid; i < n; i = i + 256u) {
    let v = x_buf[base + i] + scale * delta_buf[base + i];
    x_buf[base + i] = v;
    if (staged) { srow[i] = v; }
    ss = ss + v * v;
  }
${emitFullReduce('ss', useSg, 'red')}
  let inv = inverseSqrt(red[0] / f32(n) + params.eps);
  for (var v: u32 = tid; v < nvec; v = v + 256u) {
    let i = v << 2u;
    var x4: vec4<f32>;
    if (staged) {
      x4 = vec4<f32>(srow[i], srow[i + 1u], srow[i + 2u], srow[i + 3u]);
    } else {
      x4 = vec4<f32>(
          x_buf[base + i], x_buf[base + i + 1u],
          x_buf[base + i + 2u], x_buf[base + i + 3u]);
    }
    let w4 = vec4<f32>(
      w_norm[i], w_norm[i + 1u], w_norm[i + 2u], w_norm[i + 3u]);
    let y4 = x4 * inv * w4;
    xn_buf[base + i] = y4.x;
    xn_buf[base + i + 1u] = y4.y;
    xn_buf[base + i + 2u] = y4.z;
    xn_buf[base + i + 3u] = y4.w;
  }
  for (var i: u32 = tail + tid; i < n; i = i + 256u) {
    var xv: f32;
    if (staged) {
      xv = srow[i];
    } else {
      xv = x_buf[base + i];
    }
    xn_buf[base + i] = xv * inv * w_norm[i];
  }
}
`;
}

// ---- 8. Repeat Penalty + GPU Top-K Reduction (256 workgroups x 2 -> 512 cands) -

const WGSL_REPEAT_PENALTY = /* wgsl */ `
struct RepParams {
  hist_len: u32,
  vocab_size: u32,
  penalty: f32,
  _pad: u32,
}
@group(0) @binding(0) var<storage, read_write> logits: array<f32>;
@group(0) @binding(1) var<storage, read> history: array<u32>;
@group(0) @binding(2) var<uniform> params: RepParams;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.hist_len) { return; }
  let tok = history[i];
  if (tok < params.vocab_size) {
    // Only apply once per unique token by letting the first matching index win.
    for (var j: u32 = 0u; j < i; j = j + 1u) {
      if (history[j] == tok) { return; }
    }
    let v = logits[tok];
    logits[tok] = select(v * params.penalty, v / params.penalty, v > 0.0);
  }
}
`;

const WGSL_TOPK_REDUCE = /* wgsl */ `
struct TopkParams {
  vocab_size: u32,
  num_groups: u32,
  _p0: u32,
  _p1: u32,
}
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_vals: array<f32>;
@group(0) @binding(3) var<uniform> params: TopkParams;

var<workgroup> s_val1: array<f32, 256>;
var<workgroup> s_id1: array<u32, 256>;
var<workgroup> s_val2: array<f32, 256>;
var<workgroup> s_id2: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.x;
  let g = wid.x;
  let stride = params.num_groups * 256u;
  var best1_v: f32 = -1e30;
  var best1_i: u32 = 0u;
  var best2_v: f32 = -1e30;
  var best2_i: u32 = 0u;

  for (var idx: u32 = g * 256u + tid; idx < params.vocab_size; idx = idx + stride) {
    let v = logits[idx];
    if (v > best1_v) {
      best2_v = best1_v;
      best2_i = best1_i;
      best1_v = v;
      best1_i = idx;
    } else if (v > best2_v) {
      best2_v = v;
      best2_i = idx;
    }
  }

  s_val1[tid] = best1_v;
  s_id1[tid] = best1_i;
  s_val2[tid] = best2_v;
  s_id2[tid] = best2_i;
  workgroupBarrier();

  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      let o = tid + s;
      // Merge 2 pairs into top-2
      var b1v = s_val1[tid]; var b1i = s_id1[tid];
      var b2v = s_val2[tid]; var b2i = s_id2[tid];
      let c1v = s_val1[o];   let c1i = s_id1[o];
      let c2v = s_val2[o];   let c2i = s_id2[o];
      if (c1v > b1v) {
        b2v = b1v; b2i = b1i;
        b1v = c1v; b1i = c1i;
      } else if (c1v > b2v) {
        b2v = c1v; b2i = c1i;
      }
      if (c2v > b2v) {
        b2v = c2v; b2i = c2i;
      }
      s_val1[tid] = b1v; s_id1[tid] = b1i;
      s_val2[tid] = b2v; s_id2[tid] = b2i;
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    out_ids[g * 2u] = s_id1[0];
    out_vals[g * 2u] = s_val1[0];
    out_ids[g * 2u + 1u] = s_id2[0];
    out_vals[g * 2u + 1u] = s_val2[0];
  }
}
`;

// Task 6470: compact unique-token list for the fused lm_head repeat penalty.
//
// The old fused path rebuilt a VOCAB-sized bitmap (`ceil(VOCAB/32)` words, ~31 KiB
// for a 248k vocab) every decode token: one clearBuffer of the whole bitmap plus
// a bit test per output row. That buffer is proportional to the VOCAB, not to the
// handful of tokens that actually appear in the recent window.
//
// This kernel walks the history window ONCE with a single 256-lane workgroup,
// dedupes it (first occurrence wins, exactly like the baseline first-index-wins
// scan in WGSL_REPEAT_PENALTY) and appends each unique token id to a compact
// `tokens` buffer; `count[0]` receives the number of unique ids. The fused
// lm_head then folds the penalty in by testing membership against this short list
// (see buildLmHeadFusedTopkWgsl), so the penalty cost is O(unique recent tokens)
// rather than O(VOCAB), and nothing VOCAB-sized is scanned or cleared.
const WGSL_PENALTY_TOKENS = /* wgsl */ `
${WGSL_STEP_HDR}struct PenParams {
  hist_len: u32,
  vocab_size: u32,
  max_tokens: u32,
  _p0: u32,
}
@group(0) @binding(0) var<storage, read_write> tokens: array<u32>;
@group(0) @binding(1) var<storage, read> history: array<u32>;
@group(0) @binding(2) var<storage, read_write> count: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> params: PenParams;
@group(0) @binding(4) var<uniform> step: StepHdr;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let lane = gid.x;
  for (var i: u32 = lane; i < step.hist_len; i = i + 256u) {
    let tok = history[i];
    if (tok >= params.vocab_size) { continue; }
    // Only the first occurrence of a token is emitted; later duplicates skip.
    var dup: bool = false;
    for (var j: u32 = 0u; j < i; j = j + 1u) {
      if (history[j] == tok) { dup = true; break; }
    }
    if (dup) { continue; }
    let slot = atomicAdd(&count[0], 1u);
    if (slot < params.max_tokens) { tokens[slot] = tok; }
  }
}
`;

// Parallel 256-lane top-K reduction over the compact lm_head candidate buffer.
//
// Each workgroup owns one contiguous slice of the candidate array; every lane
// keeps its own sorted top-K registers while striding
//   `for (idx = start + tid; idx < end; idx += 256)`
// (with `num_groups == 1` this is exactly the global `idx = tid; idx < n_cand;
// idx += 256` strided scan), then the workgroup folds the 256 per-lane lists
// with a log2(256) = 8-stage shared-memory merge tree. K is baked at build time
// (1..8): K = 2 reproduces the historical 512-entry telemetry layout
// (256 groups x top-2), while larger K keeps extra runner-ups for diagnostics.
//
// Ordering is the exact (value desc, id asc) total order used by the fused
// lm_head staging pass: NaN never compares greater, and values <= -1e30 are the
// empty-slot sentinel, so they read as "no candidate" downstream exactly like
// the lm_head candidate buffer's padding rows. Shared memory is
// 256*K*(4+4) bytes, i.e. 16 KiB at K = 8 (the hard workgroup limit).
export function buildTopkCandWgsl(opts = {}) {
  const topK = opts.topK == null ? 2 : Math.trunc(opts.topK);
  if (!(topK >= 1 && topK <= 8)) {
    throw new RangeError(`buildTopkCandWgsl: topK must be in [1, 8], got ${opts.topK}`);
  }
  const smem = 256 * topK; // per-workgroup entries per array (val + id)
  return /* wgsl */ `
struct TopkParams {
  vocab_size: u32,
  num_groups: u32,
  _p0: u32,
  _p1: u32,
}
@group(0) @binding(0) var<storage, read> cand_ids: array<u32>;
@group(0) @binding(1) var<storage, read> cand_vals: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_vals: array<f32>;
@group(0) @binding(4) var<uniform> params: TopkParams;

var<workgroup> s_val: array<f32, ${smem}>;
var<workgroup> s_id: array<u32, ${smem}>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.x;
  let g = wid.x;
  let chunk = (params.vocab_size + params.num_groups - 1u) / params.num_groups;
  let start = g * chunk;
  let end = min(start + chunk, params.vocab_size);

  // Per-lane sorted top-K registers. Sentinel -1e30 / id 0 mirrors the lm_head
  // staging buffer's empty slot so trailing slots stay "no candidate".
  var lv: array<f32, ${topK}>;
  var li: array<u32, ${topK}>;
  for (var k0: u32 = 0u; k0 < ${topK}u; k0 = k0 + 1u) {
    lv[k0] = -1e30;
    li[k0] = 0u;
  }
  for (var idx: u32 = start + tid; idx < end; idx = idx + 256u) {
    let v = cand_vals[idx];
    let id = cand_ids[idx];
    var pos: u32 = ${topK}u;
    for (var k1: u32 = 0u; k1 < ${topK}u; k1 = k1 + 1u) {
      if (v > lv[k1] || (v == lv[k1] && id < li[k1])) {
        pos = k1;
        break;
      }
    }
    if (pos < ${topK}u) {
      for (var k2: u32 = ${topK - 1}u; k2 > pos; k2 = k2 - 1u) {
        lv[k2] = lv[k2 - 1u];
        li[k2] = li[k2 - 1u];
      }
      lv[pos] = v;
      li[pos] = id;
    }
  }

  for (var k3: u32 = 0u; k3 < ${topK}u; k3 = k3 + 1u) {
    s_val[tid * ${topK}u + k3] = lv[k3];
    s_id[tid * ${topK}u + k3] = li[k3];
  }
  workgroupBarrier();

  // log2(256) = 8-stage merge tree: each stage folds lane tid with lane tid + s.
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      var av: array<f32, ${topK}>;
      var ai: array<u32, ${topK}>;
      var bv: array<f32, ${topK}>;
      var bi: array<u32, ${topK}>;
      for (var k4: u32 = 0u; k4 < ${topK}u; k4 = k4 + 1u) {
        av[k4] = s_val[tid * ${topK}u + k4];
        ai[k4] = s_id[tid * ${topK}u + k4];
        bv[k4] = s_val[(tid + s) * ${topK}u + k4];
        bi[k4] = s_id[(tid + s) * ${topK}u + k4];
      }
      var ia: u32 = 0u;
      var ib: u32 = 0u;
      for (var k5: u32 = 0u; k5 < ${topK}u; k5 = k5 + 1u) {
        var takeA: bool = false;
        if (ia < ${topK}u && ib < ${topK}u) {
          takeA = (av[ia] > bv[ib]) || (av[ia] == bv[ib] && ai[ia] < bi[ib]);
        } else if (ia < ${topK}u) {
          takeA = true;
        }
        if (takeA) {
          s_val[tid * ${topK}u + k5] = av[ia];
          s_id[tid * ${topK}u + k5] = ai[ia];
          ia = ia + 1u;
        } else {
          s_val[tid * ${topK}u + k5] = bv[ib];
          s_id[tid * ${topK}u + k5] = bi[ib];
          ib = ib + 1u;
        }
      }
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    for (var k6: u32 = 0u; k6 < ${topK}u; k6 = k6 + 1u) {
      out_ids[g * ${topK}u + k6] = s_id[k6];
      out_vals[g * ${topK}u + k6] = s_val[k6];
    }
  }
}
`;
}

// Default instance used by the engine and the static shader catalogue: the
// historical top-2 per group, i.e. 256 groups x 2 = the 512-entry telemetry
// candidate buffer.
const WGSL_TOPK_CAND = buildTopkCandWgsl({ topK: 2 });

// Task 6495: single-workgroup greedy final argmax over the per-WG candidate
// buffer.
//
// Greedy decode (temperature <= 0 or topK == 1) only needs the single winning
// token id, never the ranked candidate list. This 256-lane kernel scans the
// exact same per-workgroup lm_head candidates the topk_cand merge consumes and
// folds them to ONE u32 id with the identical (value desc, id asc) total order:
// NaN never compares greater, values <= -1e30 are the empty-slot sentinel, and
// the lowest id wins on an equal logit. Because each lm_head workgroup already
// emits its two best rows ordered (value desc, id asc), the lowest-id member of
// any tie is always present, so the argmax over candidates is bit-identical to
// a full-vocab argmax. The engine copies exactly 4 bytes back instead of the
// 2 KiB candidate/telemetry block. Temperature / top-p sampling keeps the full
// ranked path (WGSL_TOPK_CAND).
export function buildGreedyArgmaxWgsl() {
  return /* wgsl */ `
struct GreedyParams {
  n_cand: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}
@group(0) @binding(0) var<storage, read> cand_ids: array<u32>;
@group(0) @binding(1) var<storage, read> cand_vals: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_id: array<u32>;
@group(0) @binding(3) var<uniform> params: GreedyParams;

var<workgroup> s_val: array<f32, 256>;
var<workgroup> s_id: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  // Per-lane best. Sentinel -1e30 / id 0 mirrors the candidate buffer's empty
  // slot, so a lane that sees no real candidate never wins the merge.
  var bv: f32 = -1e30;
  var bi: u32 = 0u;
  for (var idx: u32 = tid; idx < params.n_cand; idx = idx + 256u) {
    let v = cand_vals[idx];
    let id = cand_ids[idx];
    // Sentinel rows read as "no candidate"; NaN never compares greater.
    if (v <= -1e30) { continue; }
    if (v > bv || (v == bv && id < bi)) {
      bv = v;
      bi = id;
    }
  }
  s_val[tid] = bv;
  s_id[tid] = bi;
  workgroupBarrier();

  // log2(256) = 8-stage max merge: each stage folds lane tid with lane tid + s
  // under the same (value desc, id asc) order.
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      let av = s_val[tid];
      let ai = s_id[tid];
      let cv = s_val[tid + s];
      let ci = s_id[tid + s];
      if (cv > av || (cv == av && ci < ai)) {
        s_val[tid] = cv;
        s_id[tid] = ci;
      }
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    out_id[0] = s_id[0];
  }
}
`;
}

const WGSL_GREEDY_ARGMAX = buildGreedyArgmaxWgsl();

// Task 6495: JS mirror of buildGreedyArgmaxWgsl. Folds a per-workgroup candidate
// buffer to the single winning {id, val} with the exact (value desc, id asc)
// total order (NaN ignored, <= -1e30 = empty slot, lowest id wins on a tie).
export function jsGreedyArgmax(candIds, candVals) {
  let bv = -1e30;
  let bi = 0;
  const n = candVals.length;
  for (let i = 0; i < n; i++) {
    const v = candVals[i];
    if (!(v > -1e30)) continue; // empty-slot sentinel and NaN
    const id = candIds[i] >>> 0;
    if (v > bv || (v === bv && id < bi)) {
      bv = v;
      bi = id;
    }
  }
  return { id: bi >>> 0, val: bv };
}

// Static shader catalogue (used by the invariant tests and for introspection).
export function shaderSources() {
  return {
    matmul_q4k: buildMatmulWgsl('q4k'),
    matmul_q5k: buildMatmulWgsl('q5k'),
    matmul_q6k: buildMatmulWgsl('q6k'),
    matmul_q8_0: buildMatmulWgsl('q8_0'),
    matmul_f32: buildMatmulWgsl('f32'),
    matmul_q4k_sg32: buildMatmulWgsl('q4k', { subgroups: true, subgroupSize: 32 }),
    matmul_q6k_sg16: buildMatmulWgsl('q6k', { subgroups: true, subgroupSize: 16 }),
    mvdec_q4k: buildMatvecDecode4Wgsl('q4k'),
    mvdec_q5k: buildMatvecDecode4Wgsl('q5k'),
    mvdec_q6k: buildMatvecDecode4Wgsl('q6k'),
    mvdec_q8_0: buildMatvecDecode4Wgsl('q8_0'),
    mvdec_f32: buildMatvecDecode4Wgsl('f32'),
    mvdec_q4k_f16: buildMatvecDecode4Wgsl('q4k', { shaderF16: true }),
    mvdec_q4k_sg32: buildMatvecDecode4Wgsl('q4k', { subgroups: true, subgroupSize: 32 }),
    mvdec_q6k_sg16: buildMatvecDecode4Wgsl('q6k', { subgroups: true, subgroupSize: 16 }),
    // Task 6555: 1-row/lane (4 rows/WG) small-N high-occupancy variant.
    mvdec_small_q4k: buildMatvecDecodeSmallNWgsl('q4k'),
    mvdec_small_q5k: buildMatvecDecodeSmallNWgsl('q5k'),
    mvdec_small_q6k: buildMatvecDecodeSmallNWgsl('q6k'),
    mvdec_small_q8_0: buildMatvecDecodeSmallNWgsl('q8_0'),
    mvdec_small_f32: buildMatvecDecodeSmallNWgsl('f32'),
    mvdec_small_q4k_sg32: buildMatvecDecodeSmallNWgsl('q4k', { subgroups: true, subgroupSize: 32 }),
    mvdec_small_q6k_f16: buildMatvecDecodeSmallNWgsl('q6k', { shaderF16: true }),
    // Task 6455: residual-epilogue decode MatVec (FFN down-projection fusion).
    mvdec_res_q4k: buildMatvecDecodeResidualWgsl('q4k'),
    mvdec_res_q5k: buildMatvecDecodeResidualWgsl('q5k'),
    mvdec_res_q6k: buildMatvecDecodeResidualWgsl('q6k'),
    mvdec_res_q8_0: buildMatvecDecodeResidualWgsl('q8_0'),
    mvdec_res_f32: buildMatvecDecodeResidualWgsl('f32'),
    mvdec_res_q4k_sg32: buildMatvecDecodeResidualWgsl('q4k', { subgroups: true, subgroupSize: 32 }),
    mvdec_res_q6k_f16: buildMatvecDecodeResidualWgsl('q6k', { shaderF16: true }),
    fused_swiglu_q4k: buildFusedSwiGLUWgsl('q4k'),
    fused_swiglu_q8_0: buildFusedSwiGLUWgsl('q8_0'),
    fused_swiglu_f32: buildFusedSwiGLUWgsl('f32'),
    fused_swiglu_q4k_f16: buildFusedSwiGLUWgsl('q4k', { shaderF16: true }),
    fused_swiglu_q4k_sg32: buildFusedSwiGLUWgsl('q4k', { subgroups: true, subgroupSize: 32 }),
    fused_swiglu_q6k_sg16: buildFusedSwiGLUWgsl('q6k', { subgroups: true, subgroupSize: 16 }),
    rmsnorm: buildRmsNormWgsl(),
    rmsnorm_sg16: buildRmsNormWgsl({ subgroups: true, subgroupSize: 16 }),
    rmsnorm_sg32: buildRmsNormWgsl({ subgroups: true, subgroupSize: 32 }),
    rmsnorm_sg64: buildRmsNormWgsl({ subgroups: true, subgroupSize: 64 }),
    gdn_conv: WGSL_GDN_CONV,
    gdn_conv_vec4: buildGdnConvVec4Wgsl(),
    gdn_step: buildGdnStepWgsl(),
    // Task 6605: the chunk-wide hoisted decay/beta emission the engine ships.
    gdn_step_chunk_gates: buildGdnStepWgsl({ chunkGates: true }),
    gdn_step_chunk_gates_sg32: buildGdnStepWgsl({ chunkGates: true, subgroups: true, subgroupSize: 32 }),
    gdn_conv_step_fused: buildGdnConvStepWgsl(),
    gdn_conv_step_fused_chunk_gates: buildGdnConvStepWgsl({ chunkGates: true }),
    gdn_conv_step_fused_chunk_gates_sg32: buildGdnConvStepWgsl({ chunkGates: true, subgroups: true, subgroupSize: 32 }),
    gdn_conv_step_fused_sg16: buildGdnConvStepWgsl({ subgroups: true, subgroupSize: 16 }),
    gdn_conv_step_fused_sg32: buildGdnConvStepWgsl({ subgroups: true, subgroupSize: 32 }),
    gdn_conv_step_fused_sg64: buildGdnConvStepWgsl({ subgroups: true, subgroupSize: 64 }),
    gdn_step_sg16: buildGdnStepWgsl({ subgroups: true, subgroupSize: 16 }),
    gdn_step_sg32: buildGdnStepWgsl({ subgroups: true, subgroupSize: 32 }),
    gdn_step_sg64: buildGdnStepWgsl({ subgroups: true, subgroupSize: 64 }),
    gdn_step_scalar: WGSL_GDN_STEP_SCALAR,
    full_prep: buildFullPrepWgsl(true),
    full_prep_f32kv: buildFullPrepWgsl(false),
    full_prep_sg32: buildFullPrepWgsl(true, { subgroups: true, subgroupSize: 32 }),
    full_prep_sg64: buildFullPrepWgsl(true, { subgroups: true, subgroupSize: 64 }),
    full_prep_qwen2: buildFullPrepWgsl(true, { hasAttnGate: false, hasQkNorm: false, ropeNeox: true }),
    full_prep_qwen3: buildFullPrepWgsl(true, { hasAttnGate: false, hasQkNorm: true, ropeNeox: true }),
    full_attn: buildFullAttnWgsl(true),
    full_attn_f32kv: buildFullAttnWgsl(false),
    full_attn_nogate: buildFullAttnWgsl(true, { hasAttnGate: false }),
    full_attn_dh128: buildFullAttnWgsl(true, { dh: 128 }),
    full_attn_dh256: buildFullAttnWgsl(true, { dh: 256 }),
    full_attn_dh128_sg32: buildFullAttnWgsl(true, { dh: 128, subgroups: true, subgroupSize: 32 }),
    full_attn_dh256_sg64: buildFullAttnWgsl(true, { dh: 256, subgroups: true, subgroupSize: 64 }),
    full_attn_gqa_g4_dh128: buildFullAttnGqaWgsl(true, { group: 4, dh: 128 }),
    full_attn_gqa_g4_dh256: buildFullAttnGqaWgsl(true, { group: 4, dh: 256 }),
    full_attn_gqa_g6_dh128: buildFullAttnGqaWgsl(true, { group: 6, dh: 128 }),
    full_attn_gqa_g2_nogate_f32kv: buildFullAttnGqaWgsl(false, { group: 2, dh: 64, hasAttnGate: false }),
    // Task 6525: long-context split-K decode. Pass 1 writes per-split partials,
    // pass 2 merges them with the log-sum-exp identity and applies the gate.
    full_attn_gqa_splitk_g4_dh128: buildFullAttnGqaSplitKWgsl(true, { group: 4, dh: 128 }),
    full_attn_gqa_splitk_g6_dh256: buildFullAttnGqaSplitKWgsl(true, { group: 6, dh: 256 }),
    full_attn_gqa_splitk_combine_g4_dh128: buildFullAttnGqaSplitKCombineWgsl(true, { group: 4, dh: 128 }),
    full_attn_gqa_splitk_combine_g6_dh256: buildFullAttnGqaSplitKCombineWgsl(true, { group: 6, dh: 256 }),
    full_attn_batch: buildFullAttnBatchWgsl(true),
    full_attn_batch_f32kv: buildFullAttnBatchWgsl(false),
    full_attn_batch_dh128: buildFullAttnBatchWgsl(true, { dh: 128 }),
    full_attn_batch_dh256: buildFullAttnBatchWgsl(true, { dh: 256 }),
    full_attn_batch_dh128_sg32: buildFullAttnBatchWgsl(true, { dh: 128, subgroups: true, subgroupSize: 32 }),
    full_attn_batch_nogate: buildFullAttnBatchWgsl(true, { hasAttnGate: false }),
    full_attn_batch_gqa_g6_dh128: buildFullAttnBatchGqaWgsl(true, { group: 6, dh: 128 }),
    full_attn_batch_gqa_g4_dh256: buildFullAttnBatchGqaWgsl(true, { group: 4, dh: 256 }),
    full_attn_batch_gqa_g2_nogate_f32kv: buildFullAttnBatchGqaWgsl(false, { group: 2, dh: 64, hasAttnGate: false }),
    full_attn_batch_gqa_g2_dh64_sg32: buildFullAttnBatchGqaWgsl(true, { group: 2, dh: 64, subgroups: true, subgroupSize: 32 }),
    full_prep_dh128: buildFullPrepWgsl(true, { dh: 128 }),
    full_prep_dh256: buildFullPrepWgsl(true, { dh: 256 }),
    full_prep_dh128_sg32: buildFullPrepWgsl(true, { dh: 128, subgroups: true, subgroupSize: 32 }),
    swiglu: WGSL_SWIGLU,
    res_add: WGSL_RESIDUAL_ADD,
    res_add_norm: buildResAddRmsNormWgsl(),
    res_add_norm_sg32: buildResAddRmsNormWgsl({ subgroups: true, subgroupSize: 32 }),
    res_add_norm_sg64: buildResAddRmsNormWgsl({ subgroups: true, subgroupSize: 64 }),
    packed_matmul_q4k: buildPackedMatmulWgsl('q4k'),
    packed_matmul_f32: buildPackedMatmulWgsl('f32'),
    packed_matmul_q4k_f16: buildPackedMatmulWgsl('q4k', { shaderF16: true }),
    packed_matmul_f32_f16: buildPackedMatmulWgsl('f32', { shaderF16: true }),
    packed_matmul_q4k_sg32: buildPackedMatmulWgsl('q4k', { subgroups: true, subgroupSize: 32 }),
    packed_matmul_q6k_sg16: buildPackedMatmulWgsl('q6k', { subgroups: true, subgroupSize: 16 }),
    packed_matmul_q4k_f16_sg32: buildPackedMatmulWgsl('q4k', { shaderF16: true, subgroups: true, subgroupSize: 32 }),
    // Single-token decode (M == 1) scalar-accumulator packed / fused kernels.
    pkdec_q4k: buildDecodePackedMatmulWgsl('q4k'),
    pkdec_q5k: buildDecodePackedMatmulWgsl('q5k'),
    pkdec_q6k: buildDecodePackedMatmulWgsl('q6k'),
    pkdec_q8_0: buildDecodePackedMatmulWgsl('q8_0'),
    pkdec_f32: buildDecodePackedMatmulWgsl('f32'),
    pkdec_q4k_sg32: buildDecodePackedMatmulWgsl('q4k', { subgroups: true, subgroupSize: 32 }),
    pkdec_q6k_f16: buildDecodePackedMatmulWgsl('q6k', { shaderF16: true }),
    fsdec_q4k: buildDecodeFusedSwiGLUWgsl('q4k'),
    fsdec_q5k: buildDecodeFusedSwiGLUWgsl('q5k'),
    fsdec_q6k: buildDecodeFusedSwiGLUWgsl('q6k'),
    fsdec_q8_0: buildDecodeFusedSwiGLUWgsl('q8_0'),
    fsdec_f32: buildDecodeFusedSwiGLUWgsl('f32'),
    fsdec_q4k_sg32: buildDecodeFusedSwiGLUWgsl('q4k', { subgroups: true, subgroupSize: 32 }),
    fsdec_q6k_f16: buildDecodeFusedSwiGLUWgsl('q6k', { shaderF16: true }),
    res_post: WGSL_RESIDUAL_POST,
    res_post_norm: buildResidualPostNormWgsl(),
    res_post_norm_sg32: buildResidualPostNormWgsl({ subgroups: true, subgroupSize: 32 }),
    post_layer: buildPostLayerWgsl(),
    post_layer_sg32: buildPostLayerWgsl({ subgroups: true, subgroupSize: 32 }),
    post_layer_sg64: buildPostLayerWgsl({ subgroups: true, subgroupSize: 64 }),
    rep_penalty: WGSL_REPEAT_PENALTY,
    topk: WGSL_TOPK_REDUCE,
    penalty_tokens: WGSL_PENALTY_TOKENS,
    topk_cand: WGSL_TOPK_CAND,
    greedy_argmax: WGSL_GREEDY_ARGMAX,
    lm_head_q4k: buildLmHeadWgsl('q4k'),
    lm_head_q5k: buildLmHeadWgsl('q5k'),
    lm_head_q6k: buildLmHeadWgsl('q6k'),
    lm_head_q8_0: buildLmHeadWgsl('q8_0'),
    lm_head_f32: buildLmHeadWgsl('f32'),
    lm_head_q4k_sg32: buildLmHeadWgsl('q4k', { subgroups: true, subgroupSize: 32 }),
    embed_lookup_q4k: buildEmbedLookupWgsl('q4k'),
    embed_lookup_q5k: buildEmbedLookupWgsl('q5k'),
    embed_lookup_q6k: buildEmbedLookupWgsl('q6k'),
    embed_lookup_q8_0: buildEmbedLookupWgsl('q8_0'),
    embed_lookup_f32: buildEmbedLookupWgsl('f32'),
    // Task 6620: fused embed_lookup + layer-0 attn_norm (one dispatch, one
    // workgroup per token, row staged in workgroup memory).
    embed_norm_q4k: buildEmbedNormWgsl('q4k'),
    embed_norm_q5k: buildEmbedNormWgsl('q5k'),
    embed_norm_q6k: buildEmbedNormWgsl('q6k'),
    embed_norm_q8_0: buildEmbedNormWgsl('q8_0'),
    embed_norm_f32: buildEmbedNormWgsl('f32'),
  };
}

// ---- JS Sampler over GPU Top-512 Candidates -----------------------------------

// xorshift64* driven RNG shared by the sampler, the stochastic verifier and the
// CPU tests (exported so the exact 64-bit stream can be reproduced off-GPU).
export function createRng(seed) {
  let st = BigInt((seed >>> 0) || 1) * 0x9e3779b97f4a7c15n ^ 0x51a7n;
  if (st === 0n) st = 1n;
  return () => {
    st ^= st >> 12n;
    st ^= (st << 25n) & 0xffffffffffffffffn;
    st ^= st >> 27n;
    const out = (st * 0x2545f4914f6cdd1dn) & 0xffffffffffffffffn;
    return Number(out >> 40n) / 16777216;
  };
}

// `scratch` is an optional reusable { ids, vals, order, probs } holder. When
// supplied, the non-greedy path reuses pre-allocated typed arrays instead of
// building an array of { id, v, p } objects and sorting it per token. Greedy
// (temperature <= 0 or topK <= 1) is a zero-allocation argmax over `vals` and
// never touches softmax / exp / the RNG.
// Task 6565: hoisted descending-value index comparator. Both the sampler and the
// speculative verifier sort a typed-array index list on every sampled token; a
// per-call arrow closure is one function allocation per token. The comparator is
// module-level and reads the active value array through `sortCtx`, which is safe
// because Array.prototype.sort is synchronous and neither call site can re-enter
// the other while sorting.
let sortCtx = null;
function byValDesc(a, b) {
  return sortCtx[b] - sortCtx[a];
}

// Invalid (non-finite) candidate values are parked at this finite sentinel so
// the index sort can run over the WHOLE scratch array instead of allocating a
// `subarray` view of the first `m` entries. Every real value is > -1e20, so the
// sentinel always sorts to the tail and the leading `m` indices are exactly the
// valid ones in the same descending order as before.
const SORT_INVALID = -3.4e38;

export function sampleTopCandidates(ids, vals, temperature, topK, topP, rng, scratch) {
  const n = ids.length;
  if (n === 0) return 0;
  // Greedy fast path: exact argmax, no candidate list, no RNG draw.
  if (!(temperature > 1e-4) || topK <= 1) {
    let bestIdx = 0;
    let bestVal = vals[0];
    for (let i = 1; i < n; i++) {
      if (vals[i] > bestVal) {
        bestVal = vals[i];
        bestIdx = i;
      }
    }
    return ids[bestIdx];
  }
  const st = scratch || {};
  // Task 6565: the four scratch arrays must be EXACTLY n long so the whole-array
  // in-place index sort (below) can never see a stale entry past the live window.
  const candIds = st.ids && st.ids.length === n ? st.ids : (st.ids = new Uint32Array(n));
  const candVals = st.vals && st.vals.length === n ? st.vals : (st.vals = new Float32Array(n));
  const order = st.order && st.order.length === n ? st.order : (st.order = new Int32Array(n));
  const probs = st.probs && st.probs.length === n ? st.probs : (st.probs = new Float32Array(n));
  let m = 0;
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    if (Number.isFinite(v) && v > -1e20) {
      candIds[m] = ids[i];
      candVals[m] = v;
      order[m] = m;
      m += 1;
    }
  }
  if (m === 0) return 0;
  // Task 6565: park the invalid tail and sort the WHOLE scratch array in place
  // (no `order.subarray(0, m)` view allocation, no per-call comparator closure).
  for (let i = m; i < n; i++) candVals[i] = SORT_INVALID;
  sortCtx = candVals;
  order.sort(byValDesc);
  sortCtx = null;
  const ord = order;
  const k = Math.min(m, Math.max(1, topK || 32));
  const maxV = candVals[ord[0]];
  const invT = 1 / temperature;
  let sum = 0;
  for (let i = 0; i < k; i++) {
    const p = Math.exp((candVals[ord[i]] - maxV) * invT);
    probs[i] = p;
    sum += p;
  }
  for (let i = 0; i < k; i++) probs[i] /= sum;
  // Nucleus top-p cutoff
  const topPcut = topP || 0.9;
  let cum = 0;
  let cut = k;
  for (let i = 0; i < k; i++) {
    cum += probs[i];
    if (cum >= topPcut) {
      cut = i + 1;
      break;
    }
  }
  let pSum = 0;
  for (let i = 0; i < cut; i++) pSum += probs[i];
  let r = rng() * pSum;
  for (let i = 0; i < cut; i++) {
    r -= probs[i];
    if (r <= 0) return candIds[ord[i]];
  }
  return candIds[ord[cut - 1]];
}

// ---- Exact stochastic draft verification (task 6360) --------------------------
// Prompt-lookup drafts are DETERMINISTIC guesses: the drafter's proposal
// distribution is the point mass `q(d) = 1` on the draft token `d`. That makes
// speculative decoding mathematically lossless at ANY temperature via rejection
// sampling:
//
//   u ~ U(0,1);  accept `d` iff u < p(d)
//   otherwise resample from the residual (p(x) - q(x))+ renormalized, which for
//   a point-mass draft is exactly p(x) / (1 - p(d)) over x != d.
//
// The returned token is therefore distributed EXACTLY as the target `p(x)` --
// the same temperature / top-K / top-P filtered softmax `sampleTopCandidates`
// uses for 1-token decode -- no matter which draft was proposed. Accepting
// consumes one RNG draw, rejecting consumes two, so the stream stays aligned
// with the 1-token path in the (overwhelmingly common) accept case.
//
// Returns `{ accepted, token, pDraft }`:
//   accepted : the draft token survived verification (caller may emit `d`)
//   token    : the token to use when `accepted === false` (a residual draw);
//              equal to `d` when accepted
//   pDraft   : the exact filtered probability p(d), for telemetry/tests
// Pure and non-mutating; `scratch` is an optional reusable array holder.
export function verifyDraftStepStochastic(draftToken, topKIds, topKLogits, samplingOpts, rng, scratch) {
  const n = topKIds ? topKIds.length : 0;
  const d = draftToken >>> 0;
  if (n === 0 || !topKLogits) return { accepted: false, token: 0, pDraft: 0 };
  const opts = samplingOpts || {};
  const temperature = opts.temperature > 0 ? opts.temperature : 0;
  const topK = opts.topK > 0 ? Math.trunc(opts.topK) : 32;
  // Greedy: exact argmax match, identical arithmetic to the sampler fast path.
  if (!(temperature > 1e-4) || topK <= 1) {
    let bestIdx = 0;
    let bestVal = topKLogits[0];
    for (let i = 1; i < n; i++) {
      if (topKLogits[i] > bestVal) { bestVal = topKLogits[i]; bestIdx = i; }
    }
    const tok = topKIds[bestIdx] >>> 0;
    return { accepted: tok === d, token: tok, pDraft: tok === d ? 1 : 0 };
  }
  const st = scratch || {};
  const candIds = st.vIds && st.vIds.length === n ? st.vIds : (st.vIds = new Uint32Array(n));
  const candVals = st.vVals && st.vVals.length === n ? st.vVals : (st.vVals = new Float32Array(n));
  const order = st.vOrder && st.vOrder.length === n ? st.vOrder : (st.vOrder = new Int32Array(n));
  const probs = st.vProbs && st.vProbs.length === n ? st.vProbs : (st.vProbs = new Float32Array(n));
  let m = 0;
  for (let i = 0; i < n; i++) {
    const v = topKLogits[i];
    if (Number.isFinite(v) && v > -1e20) {
      candIds[m] = topKIds[i];
      candVals[m] = v;
      order[m] = m;
      m += 1;
    }
  }
  if (m === 0) return { accepted: false, token: 0, pDraft: 0 };
  // Task 6565: same allocation-free index sort as the sampler -- invalid tail
  // parked at the sentinel, whole scratch array sorted in place.
  for (let i = m; i < n; i++) candVals[i] = SORT_INVALID;
  sortCtx = candVals;
  order.sort(byValDesc);
  sortCtx = null;
  const ord = order;
  const k = Math.min(m, Math.max(1, topK));
  const maxV = candVals[ord[0]];
  const invT = 1 / temperature;
  let sum = 0;
  for (let i = 0; i < k; i++) {
    const p = Math.exp((candVals[ord[i]] - maxV) * invT);
    probs[i] = p;
    sum += p;
  }
  for (let i = 0; i < k; i++) probs[i] /= sum;
  // Nucleus top-p cutoff (identical rule + float32 storage to the sampler).
  const topPcut = opts.topP || 0.9;
  let cum = 0;
  let cut = k;
  for (let i = 0; i < k; i++) {
    cum += probs[i];
    if (cum >= topPcut) { cut = i + 1; break; }
  }
  let pSum = 0;
  for (let i = 0; i < cut; i++) pSum += probs[i];
  if (!(pSum > 0)) return { accepted: false, token: candIds[ord[0]] >>> 0, pDraft: 0 };
  // Exact target probability of the draft token (duplicate ids accumulate).
  let pDraft = 0;
  for (let i = 0; i < cut; i++) if ((candIds[ord[i]] >>> 0) === d) pDraft += probs[i];
  pDraft /= pSum;
  // Degenerate support: nothing left to resample from once `d` is excluded, so
  // `d` is the only outcome the filtered distribution allows -- accept it.
  if (pDraft >= 1 - 1e-7) return { accepted: true, token: d, pDraft };
  const u = rng();
  if (u < pDraft) return { accepted: true, token: d, pDraft };
  // Residual draw: p(x) restricted to x != d, renormalized by (1 - pDraft).
  const resid = pSum - pDraft * pSum;
  if (!(resid > 1e-12)) return { accepted: true, token: d, pDraft };
  let r = rng() * resid;
  let last = -1;
  for (let i = 0; i < cut; i++) {
    const id = candIds[ord[i]] >>> 0;
    if (id === d) continue;
    last = id;
    r -= probs[i];
    if (r <= 0) return { accepted: false, token: id, pDraft };
  }
  return { accepted: false, token: last >= 0 ? last : (candIds[ord[0]] >>> 0), pDraft };
}

// ---- Deterministic prompt-lookup / n-gram drafter (tasks 6090, 6245) ---------
// Zero-parameter speculative drafter: find the most recent occurrence of the
// history tail (trying the longest 4-gram down to `minMatch`) and return the
// tokens that followed it. The match must END before the tail starts, so the
// draft never trivially replays the tail itself. Pure, zero-allocation and
// deterministic: identical history always yields the identical draft, with zero
// model weights and no RNG.
//   history  : token id array (prompt + already emitted tokens)
//   maxDraft : hard cap on returned tokens (default 4)
//   minMatch : shortest suffix n-gram to consider (default 3); the longest
//              available match (up to `nMax`) always wins.
//   nMax     : longest suffix n-gram to consider (default 4). The legacy
//              `speculative` path passes 3 to keep its exact old drafts.
export function proposeNgramDraft(history, maxDraft = 4, minMatch = 3, nMax = 4) {
  const n = history ? history.length : 0;
  const cap = Math.max(0, Math.trunc(maxDraft));
  if (n < 2 || cap === 0) return [];
  const lo = Math.max(1, Math.trunc(minMatch));
  const hi = Math.max(lo, Math.trunc(nMax));
  const out = [];
  for (let len = Math.min(hi, n - 1); len >= lo; len--) {
    const tailStart = n - len;
    // Most-recent-first scan over earlier occurrences of the tail n-gram.
    for (let j = tailStart - len; j >= 0; j--) {
      let match = true;
      for (let t = 0; t < len; t++) {
        if ((history[j + t] >>> 0) !== (history[tailStart + t] >>> 0)) { match = false; break; }
      }
      if (!match) continue;
      out.length = 0;
      // Only tokens strictly BEFORE the tail are usable (no overlap).
      for (let t = 0; t < cap && j + len + t < tailStart; t++) out.push(history[j + len + t] >>> 0);
      if (out.length > 0) return out;
    }
  }
  return [];
}

// ---- Prefill chunk planner ----------------------------------------------------

// Split `n` tokens into contiguous chunks of at most `B` tokens (clean tail
// handling). `B` is clamped to [1, MAX_PREFILL_B] so a caller can never request a
// chunk larger than the fixed `acc: array<f32, 16>` per-lane accumulator or a
// non-positive step. Every returned chunk reports its exact token count `m`, so
// the batched dispatch grids are always sized to the real chunk size (never to a
// padded `MAX_PREFILL_B`), which keeps short Turn 2+ delta prefills waste-free.
export function planPrefillChunks(n, B = MAX_PREFILL_B) {
  const total = Math.max(0, n | 0);
  const step = Math.min(MAX_PREFILL_B, Math.max(1, B | 0));
  const chunks = [];
  for (let start = 0; start < total; start += step) {
    chunks.push({ start, m: Math.min(step, total - start) });
  }
  return chunks;
}

// Pick the largest safe batched-prefill chunk size for a device's memory limits.
//
// Every token-major scratch buffer and every fused-projection output buffer holds
// `B * rowWidth` f32 elements, so the per-token row width (`rowWidths`, in f32
// elements) times the batch size times 4 must fit the smaller of
// `maxStorageBufferBindingSize` and `maxBufferSize`. We start at `maxCap`
// (<= MAX_PREFILL_B) and halve down to a safe fallback (16 -> 8 -> 4 -> 2 -> 1) so
// a low-end / mobile adapter that cannot bind a full B=16 activation block still
// gets the largest batch that fits. Returns at least 1.
export function computePrefillBatchCap(limits, rowWidths, maxCap = MAX_PREFILL_B) {
  const maxStorage = Math.max(0, (limits && limits.maxStorageBufferBindingSize) || 134217728);
  const maxBuffer = Math.max(0, (limits && limits.maxBufferSize) || 268435456);
  const cap = Math.min(maxStorage, maxBuffer);
  let maxWidth = 1;
  if (Array.isArray(rowWidths)) {
    for (const w of rowWidths) {
      const v = Math.floor(Number(w));
      if (Number.isFinite(v) && v > maxWidth) maxWidth = v;
    }
  }
  let B = Math.max(1, Math.min(maxCap | 0, MAX_PREFILL_B));
  while (B > 1 && B * maxWidth * 4 > cap) B = Math.floor(B / 2);
  return B;
}

// ---- Incremental history buffer bookkeeping -----------------------------------
//
// The repeat-penalty history buffer is uploaded ONCE on prefill, then each decode
// step appends only the single new 4-byte token. This planner decides, for a
// history of `total` tokens, whether the GPU buffer already holds the requested
// window and how much to append. When the window slides past max_ctx (wrap) or a
// fresh generation begins, it falls back to a full window rewrite.
export class HistoryUploader {
  constructor(maxCtx) {
    this.maxCtx = Math.max(1, maxCtx | 0);
    // Task 6590: lifetime count of plan objects this uploader had to allocate.
    // The engine passes a reusable `out` object on the steady decode path, so a
    // steady token contributes ZERO (the counter is asserted by the JS suite).
    this.planAllocs = 0;
    this.reset();
  }

  reset() {
    this.written = 0;
    this.windowStart = 0;
  }

  // Task 6590: `out` lets the caller supply a reusable plan object, so the
  // per-token steady-state decode path performs no object allocation here.
  plan(total, out) {
    const p = out || { mode: 'none', histStart: 0, count: 0, bufferOffset: 0, histLen: 0 };
    if (!out) this.planAllocs += 1;
    const maxCtx = this.maxCtx;
    if (!(total > 0)) {
      p.mode = 'none'; p.histStart = 0; p.count = 0; p.bufferOffset = 0; p.histLen = 0;
      return p;
    }
    const histLen = Math.min(total, maxCtx);
    const windowStart = total - histLen;
    // Window moved (wrap past max_ctx) or the buffer is stale/empty: rewrite.
    if (windowStart !== this.windowStart || this.written > histLen || this.written === 0) {
      this.written = histLen;
      this.windowStart = windowStart;
      p.mode = 'full'; p.histStart = windowStart; p.count = histLen; p.bufferOffset = 0; p.histLen = histLen;
      return p;
    }
    if (this.written < histLen) {
      const count = histLen - this.written;
      const bufferOffset = this.written;
      const histStart = windowStart + this.written;
      this.written = histLen;
      p.mode = 'append'; p.histStart = histStart; p.count = count; p.bufferOffset = bufferOffset; p.histLen = histLen;
      return p;
    }
    p.mode = 'none'; p.histStart = windowStart + this.written; p.count = 0; p.bufferOffset = this.written; p.histLen = histLen;
    return p;
  }
}

// Layout of the single consolidated telemetry readback buffer:
//   [0 .. TOPK_TOTAL)        topIds   (u32)
//   [TOPK_TOTAL .. 2*TOPK)   topVals  (f32)
//   [2*TOPK .. 2*TOPK+N)     layerRms (f32)
export function unpackTelemetry(arrayBuffer, { topkTotal, nLayer }) {
  const u32 = new Uint32Array(arrayBuffer);
  const f32 = new Float32Array(arrayBuffer);
  const ids = u32.slice(0, topkTotal);
  const vals = f32.slice(topkTotal, topkTotal * 2);
  const rms = f32.slice(topkTotal * 2, topkTotal * 2 + nLayer);
  return { ids, vals, rms };
}

// ---- CPU references for the fused lm_head + repeat-penalty + top-k pipeline ---
//
// These mirror the WGSL math exactly so the CPU gate can prove the fused path is
// numerically identical to the baseline `lm_head -> repPenalty -> topk` chain,
// including repeated history tokens, negative logits, ties and the split-chunk
// vocab index offsets (row_base == halfRows for the second weight chunk).

// Baseline repeat-penalty semantics: apply once per unique history token,
// dividing positive logits and multiplying non-positive ones.
export function applyRepeatPenaltyInPlace(logits, history, penalty) {
  if (!(penalty > 1.001) || !history || history.length === 0) return logits;
  const seen = new Set();
  for (let i = 0; i < history.length; i++) {
    const tok = history[i] >>> 0;
    if (tok >= logits.length || seen.has(tok)) continue;
    seen.add(tok);
    const v = logits[tok];
    logits[tok] = v > 0 ? v / penalty : v * penalty;
  }
  return logits;
}

// Task 6470: JS mirror of WGSL_PENALTY_TOKENS. Returns the first-occurrence
// unique token ids of the history window, skipping ids >= `vocab`. The GPU kernel
// appends in first-index-wins order too; the penalty math is order-independent.
export function buildUniquePenaltyTokens(history, vocab = Infinity) {
  const out = [];
  const seen = new Set();
  const n = history ? history.length : 0;
  for (let i = 0; i < n; i++) {
    const tok = history[i] >>> 0;
    if (tok >= vocab || seen.has(tok)) continue;
    seen.add(tok);
    out.push(tok);
  }
  return out;
}

// Task 6470: sparse repeat penalty -- apply the baseline math to ONLY the unique
// recent token ids, exactly what the fused lm_head does. `penalty > 1.0` matches
// the shader's `params.penalty > 1.0` activation test; the engine writes exactly
// 1.0 when the penalty is inactive, so this is a clean no-op then. Mutates in
// place and returns `logits`.
export function applySparseRepeatPenalty(logits, history, penalty, vocab = logits.length) {
  if (!(penalty > 1.0) || !history || history.length === 0) return logits;
  for (const tok of buildUniquePenaltyTokens(history, vocab)) {
    if (tok >= logits.length) continue;
    const v = logits[tok];
    logits[tok] = v > 0 ? v / penalty : v * penalty;
  }
  return logits;
}

// Task 6470: full-vocab reference penalty used by the parity test. It scans
// EVERY vocab index and checks membership in the history window, so it never
// relies on the unique-list build; a sparse implementation that matches this
// element-for-element is provably applying the penalty to exactly the right ids.
export function applyFullVocabReferencePenalty(logits, history, penalty) {
  if (!(penalty > 1.0) || !history || history.length === 0) return logits;
  const inHist = new Set();
  for (let i = 0; i < history.length; i++) inHist.add(history[i] >>> 0);
  for (let tok = 0; tok < logits.length; tok++) {
    if (!inHist.has(tok)) continue;
    const v = logits[tok];
    logits[tok] = v > 0 ? v / penalty : v * penalty;
  }
  return logits;
}

// Per-workgroup candidate extraction: split [start,end) into blocks of
// `rowsPerWg` rows, keep each block's top-`candPerWg` by (value desc, id asc),
// with global ids (row index). Mirrors buildLmHeadWgsl.
export function jsLmHeadCandidates(logits, start, end, { rowsPerWg = LMHEAD_ROWS_PER_WG, candPerWg = 2 } = {}) {
  const ids = [];
  const vals = [];
  for (let b = start; b < end; b += rowsPerWg) {
    const block = [];
    const stop = Math.min(b + rowsPerWg, end);
    for (let i = b; i < stop; i++) block.push({ id: i, v: logits[i] });
    block.sort((a, c) => (c.v - a.v) || (a.id - c.id));
    const keep = Math.min(candPerWg, block.length);
    for (let k = 0; k < keep; k++) {
      ids.push(block[k].id);
      vals.push(block[k].v);
    }
  }
  return { ids, vals };
}

// Final contiguous-group top-K reduction over a candidate buffer. Mirrors
// WGSL_TOPK_CAND / buildTopkCandWgsl: `numGroups` contiguous groups, each keeping
// its top-`topK` by the exact (value desc, id asc) total order, empty slots left
// at -1e30 / id 0. K = 2 and numGroups = 256 reproduce the historical 512-entry
// telemetry layout. NaN never compares greater; values <= -1e30 are the empty
// sentinel, matching the lm_head candidate buffer's padding rows.
export function jsTopkCandGroups(candIds, candVals, numGroups = 256, topK = 2) {
  const n = candIds.length;
  const outIds = new Uint32Array(numGroups * topK);
  const outVals = new Float32Array(numGroups * topK).fill(-1e30);
  const chunk = Math.max(1, Math.ceil(n / numGroups));
  for (let g = 0; g < numGroups; g++) {
    const s = g * chunk;
    const e = Math.min(s + chunk, n);
    const lv = new Array(topK).fill(-1e30);
    const li = new Array(topK).fill(0);
    for (let i = s; i < e; i++) {
      const v = candVals[i];
      const id = candIds[i];
      let pos = topK;
      for (let k = 0; k < topK; k++) {
        if (v > lv[k] || (v === lv[k] && id < li[k])) {
          pos = k;
          break;
        }
      }
      if (pos < topK) {
        for (let k = topK - 1; k > pos; k--) {
          lv[k] = lv[k - 1];
          li[k] = li[k - 1];
        }
        lv[pos] = v;
        li[pos] = id;
      }
    }
    for (let k = 0; k < topK; k++) {
      outIds[g * topK + k] = li[k];
      outVals[g * topK + k] = lv[k];
    }
  }
  return { ids: outIds, vals: outVals };
}

export function jsFinalTopk(candIds, candVals, numGroups = 256) {
  return jsTopkCandGroups(candIds, candVals, numGroups, 2);
}

// Global top-K over the whole candidate buffer (numGroups = 1): the JS mirror of
// buildTopkCandWgsl dispatched as a single 256-lane workgroup, i.e. the strided
// `idx = tid; idx < n_cand; idx += 256` scan followed by the merge tree.
export function jsParallelTopkCand(candIds, candVals, topK = 2) {
  return jsTopkCandGroups(candIds, candVals, 1, topK);
}

// Full fused pipeline reference: penalise, extract per-block candidates over the
// weight chunks, then final top-k reduce. By default the vocab splits into two
// chunks at `halfRows`; pass `chunks` (e.g. planLmHeadChunks output) to exercise
// an arbitrary K-way split while keeping the candidate offsets contiguous.
export function jsLmHeadTopkFused(logits, history, penalty, opts = {}) {
  const { rowsPerWg = LMHEAD_ROWS_PER_WG, candPerWg = 2, numGroups = 256, halfRows, chunks } = opts;
  const pen = Float32Array.from(logits);
  applyRepeatPenaltyInPlace(pen, history, penalty);
  const vocab = pen.length;
  let parts;
  if (Array.isArray(chunks) && chunks.length > 0) {
    parts = chunks;
  } else {
    const half = halfRows == null ? Math.floor(vocab / 2) : halfRows;
    parts = [{ rowStart: 0, rows: half }, { rowStart: half, rows: vocab - half }];
  }
  let allIds = [];
  let allVals = [];
  for (const c of parts) {
    const cc = jsLmHeadCandidates(pen, c.rowStart, c.rowStart + c.rows, { rowsPerWg, candPerWg });
    allIds = allIds.concat(cc.ids);
    allVals = allVals.concat(cc.vals);
  }
  return jsFinalTopk(allIds, allVals, numGroups);
}

// f16 packing helpers mirroring WGSL pack2x16float/unpack2x16float (little-endian:
// low 16 bits = first component).
export function packF16Pair(a, b) {
  return ((f32ToF16(b) & 0xffff) << 16) | (f32ToF16(a) & 0xffff);
}
export function unpackF16Pair(word) {
  return [f16ToF32(word & 0xffff), f16ToF32((word >>> 16) & 0xffff)];
}

// JS mirror of WGSL_RESIDUAL_POST for CPU parity tests. Mutates `x` in place and
// returns per-token RMS (only the final token's entry is meaningful, matching the
// shader's non-final prefill skip).
export function jsFusedResidualPost(x, delta, opts) {
  const {
    n,
    layer,
    isFfn = true,
    controls,
    refusalReady = false,
    refusalDirs = null,
    capture = false,
    m = 1,
    captureBuf = null,
  } = opts;
  const ctrl = (controls && controls[layer]) || { attn: 1, ffn: 1, ablit: 0 };
  const scale = isFfn ? ctrl.ffn : ctrl.attn;
  const rmsOut = new Float32Array(m);
  for (let mi = 0; mi < m; mi++) {
    const base = mi * n;
    for (let i = 0; i < n; i++) x[base + i] += scale * delta[base + i];
    if (refusalReady && refusalDirs) {
      let dot = 0;
      for (let i = 0; i < n; i++) dot += x[base + i] * refusalDirs[layer * n + i];
      if (ctrl.ablit > 0) {
        const coef = ctrl.ablit * dot;
        for (let i = 0; i < n; i++) x[base + i] -= coef * refusalDirs[layer * n + i];
      }
    }
    if (mi === m - 1) {
      let ss = 0;
      for (let i = 0; i < n; i++) {
        const v = x[base + i];
        ss += v * v;
        if (capture && captureBuf) captureBuf[layer * n + i] = v;
      }
      rmsOut[mi] = Math.sqrt(ss / n);
    }
  }
  return rmsOut;
}

// JS mirror of buildResAddRmsNormWgsl for CPU parity tests. Applies
// `x += scale * delta` in place and returns the RMSNormed output
// (`x * inv * w`), matching the fused GPU pass exactly.
export function jsFusedResidualAddNorm(x, delta, opts) {
  const {
    n,
    layer,
    isFfn = false,
    controls,
    w,
    eps = 1e-6,
    m = 1,
    xnOut = null,
  } = opts;
  const ctrl = (controls && controls[layer]) || { attn: 1, ffn: 1, ablit: 0 };
  const scale = isFfn ? ctrl.ffn : ctrl.attn;
  const xn = xnOut || new Float32Array(m * n);
  for (let mi = 0; mi < m; mi++) {
    const base = mi * n;
    let ss = 0;
    for (let i = 0; i < n; i++) {
      const v = x[base + i] + scale * delta[base + i];
      x[base + i] = v;
      ss += v * v;
    }
    const inv = 1 / Math.sqrt(ss / n + eps);
    for (let i = 0; i < n; i++) xn[base + i] = x[base + i] * inv * w[i];
  }
  return xn;
}

// JS mirror of buildResidualPostNormWgsl (task 6535). Applies the FFN residual
// tail `x += ffn_scale * delta`, the optional refusal-direction abliteration,
// the per-layer RMS telemetry (+ hidden capture) and finally the RMSNorm into
// `y` — exactly the single fused dispatch the GPU runs. `rms[mi]` mirrors
// `layer_rms[li]` (the shader writes it for every dispatched row, so the last
// row's value wins on a multi-row dispatch).
export function jsFusedResidualPostNorm(x, delta, opts) {
  const {
    n,
    layer,
    controls,
    refusalReady = false,
    refusalDirs = null,
    capture = false,
    m = 1,
    captureBuf = null,
    w,
    eps = 1e-6,
    yOut = null,
  } = opts;
  const ctrl = (controls && controls[layer]) || { attn: 1, ffn: 1, ablit: 0 };
  const scale = ctrl.ffn;
  const y = yOut || new Float32Array(m * n);
  const rms = new Float32Array(m);
  for (let mi = 0; mi < m; mi++) {
    const base = mi * n;
    for (let i = 0; i < n; i++) x[base + i] += scale * delta[base + i];
    if (refusalReady && refusalDirs) {
      let dot = 0;
      for (let i = 0; i < n; i++) dot += x[base + i] * refusalDirs[layer * n + i];
      if (ctrl.ablit > 0) {
        const coef = ctrl.ablit * dot;
        for (let i = 0; i < n; i++) x[base + i] -= coef * refusalDirs[layer * n + i];
      }
    }
    let ss = 0;
    for (let i = 0; i < n; i++) {
      const v = x[base + i];
      ss += v * v;
      if (capture && captureBuf) captureBuf[layer * n + i] = v;
    }
    rms[mi] = Math.sqrt(ss / n);
    const inv = 1 / Math.sqrt(ss / n + eps);
    for (let i = 0; i < n; i++) y[base + i] = x[base + i] * inv * w[i];
  }
  return { y, rms };
}

// JS mirror of buildResidualPostNormPrefillWgsl (task 6540). Applies the FFN
// residual tail `x += ffn_scale * delta`, the optional refusal-direction
// abliteration, the per-layer RMS telemetry / hidden capture (last chunk row
// only) and finally the RMSNorm into `y` with the NEXT layer's attn-norm weight
// -- exactly the single fused prefill dispatch the GPU runs. `rms[mi]` mirrors
// `layer_rms[li]`; only `rms[m - 1]` is written by the kernel (earlier rows are
// never surfaced), so a multi-row dispatch reports the last row's value.
export function jsFusedResidualPostNormPrefill(x, delta, opts) {
  const {
    n,
    layer,
    controls,
    refusalReady = false,
    refusalDirs = null,
    capture = false,
    m = 1,
    captureBuf = null,
    w,
    eps = 1e-6,
    yOut = null,
  } = opts;
  const ctrl = (controls && controls[layer]) || { attn: 1, ffn: 1, ablit: 0 };
  const scale = ctrl.ffn;
  const y = yOut || new Float32Array(m * n);
  const rms = new Float32Array(m);
  for (let mi = 0; mi < m; mi++) {
    const base = mi * n;
    const isLast = mi === m - 1;
    for (let i = 0; i < n; i++) x[base + i] += scale * delta[base + i];
    if (refusalReady && refusalDirs) {
      let dot = 0;
      for (let i = 0; i < n; i++) dot += x[base + i] * refusalDirs[layer * n + i];
      if (ctrl.ablit > 0) {
        const coef = ctrl.ablit * dot;
        for (let i = 0; i < n; i++) x[base + i] -= coef * refusalDirs[layer * n + i];
      }
    }
    let ss = 0;
    for (let i = 0; i < n; i++) {
      const v = x[base + i];
      ss += v * v;
      if (capture && captureBuf && isLast) captureBuf[layer * n + i] = v;
    }
    rms[mi] = Math.sqrt(ss / n);
    const inv = 1 / Math.sqrt(ss / n + eps);
    for (let i = 0; i < n; i++) y[base + i] = x[base + i] * inv * w[i];
  }
  return { y, rms };
}

// ---- WebGPU Engine Factory ----------------------------------------------------

function pad4(n) {
  // Non-bitwise so a very large (adversarial) byte count stays finite and
  // positive instead of wrapping negative at 2^31. Inputs are non-negative
  // integer byte lengths, where this is identical to `(n + 3) & ~3`.
  return Math.ceil(n / 4) * 4;
}

// Upload `byteLen` bytes starting at `srcOffset` in `memoryBuffer` into a fresh
// STORAGE buffer, with as little CPU copying as possible:
//   - when the source offset is 4-byte aligned we hand writeBuffer a zero-copy
//     Uint32Array view of WASM linear memory (no slice()/copy at all);
//   - when it is not aligned we still write the whole-word prefix straight from
//     a Uint8Array view with an explicit element count (no copy);
//   - only the trailing 1-3 bytes that fall outside the word grid go through a
//     tiny 4-byte tail buffer, because WebGPU requires 4-byte-multiple writes.
// This keeps peak JS/WASM memory flat while uploading ~538 MiB of weights and
// never reads past `memoryBuffer` (views are bounded by byteLen).
export function uploadBytesFromMemory(device, memoryBuffer, srcOffset, byteLen) {
  const padded = Math.max(16, pad4(byteLen));
  const buf = device.createBuffer({
    size: padded,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  writeBytesToBuffer(device, memoryBuffer, srcOffset, byteLen, buf);
  return buf;
}

// Alignment-safe copy of `byteLen` bytes from WASM linear memory into `buf`.
// Split out so an already-created buffer (task 6305 prefetch) can be filled with
// the exact same write pattern, including the 4-byte tail fix-up.
export function writeBytesToBuffer(device, memoryBuffer, srcOffset, byteLen, buf) {
  const alignedLen = byteLen & ~3;
  if (alignedLen > 0) {
    if ((srcOffset & 3) === 0) {
      device.queue.writeBuffer(buf, 0, new Uint32Array(memoryBuffer, srcOffset, alignedLen >>> 2));
    } else {
      device.queue.writeBuffer(buf, 0, new Uint8Array(memoryBuffer, srcOffset, alignedLen), 0, alignedLen);
    }
  }
  const tail = byteLen - alignedLen;
  if (tail > 0) {
    const tailBuf = new Uint8Array(4);
    tailBuf.set(new Uint8Array(memoryBuffer, srcOffset + alignedLen, tail));
    device.queue.writeBuffer(buf, alignedLen, tailBuf);
  }
}

// ---- Task 6355: coalesced small-tensor streaming reads ----------------------
// A 28-layer checkpoint interleaves ~100-150 tiny 1D tensors (RMSNorm weights,
// SSM a/dt/norm, QK-norm / QKV biases, conv1d) -- 512 B to 16 KiB each -- next to
// the multi-MiB projection weights. A zero-peak-RAM streaming init that issued
// one `readTensorBytes(off, len)` per tiny tensor would pay one async IPC /
// file-seek round-trip for every one of them (~150+ on cold start). Instead we
// group *small* nearby spans into one bounded read window, serve each tensor as
// a sub-view of that window, and drop the window before the next one loads.
//
// These are pure, side-effect-free helpers so the grouping policy is unit
// testable on CPU without a GPU or a real OPFS handle.
export const COALESCE_WINDOW_MAX_BYTES = 2 * 1024 * 1024;
export const COALESCE_MAX_GAP_BYTES = 64 * 1024;
export const COALESCE_SMALL_SPAN_MAX_BYTES = 64 * 1024;

// Group `spans` ([{ off, bytes }, ...], byte offsets into the caller's file) into
// read windows. Only spans <= `smallSpanMax` are eligible to be merged; a larger
// tensor always gets its own window (so a 100 MiB projection never drags a
// neighbour in and blows the streaming peak). Two spans merge when the gap
// between them is <= `maxGap` AND the merged window stays <= `windowMax`.
// Returns windows sorted by offset: [{ start, end, indices }], where `indices`
// are indexes into the caller's `spans` array.
export function planCoalescedWindows(spans, opts = {}) {
  const windowMax = opts.windowMax != null ? opts.windowMax : COALESCE_WINDOW_MAX_BYTES;
  const maxGap = opts.maxGap != null ? opts.maxGap : COALESCE_MAX_GAP_BYTES;
  const smallSpanMax = opts.smallSpanMax != null ? opts.smallSpanMax : COALESCE_SMALL_SPAN_MAX_BYTES;
  const list = spans || [];
  const order = list.map((_s, i) => i).sort((a, b) => list[a].off - list[b].off || a - b);
  const windows = [];
  let cur = null;
  const flush = () => {
    if (cur) {
      windows.push(cur);
      cur = null;
    }
  };
  for (const idx of order) {
    const s = list[idx];
    const start = s.off;
    const end = s.off + s.bytes;
    const mergeable = s.bytes <= smallSpanMax && s.bytes <= windowMax;
    if (!mergeable) {
      flush();
      windows.push({ start, end, indices: [idx] });
      continue;
    }
    if (cur) {
      const mergedEnd = Math.max(cur.end, end);
      if (start - cur.end <= maxGap && mergedEnd - cur.start <= windowMax) {
        cur.end = mergedEnd;
        cur.indices.push(idx);
        continue;
      }
    }
    flush();
    cur = { start, end, indices: [idx] };
  }
  flush();
  return windows;
}

// Wrap a caller-supplied byte source (`readTensorBytes(off, len)` -> Uint8Array
// or Promise<Uint8Array>) with window coalescing. `read(i)` returns the exact
// bytes of `spans[i]` as a sub-view of its window, loading a window on demand and
// releasing the previous one immediately, so at most one window is resident.
// `stats.readCalls` proves the coalescing win (calls << spans.length) and
// `stats.peakWindowBytes` is the largest single slice ever requested.
export function createCoalescedTensorReader(readTensorBytes, spans, opts = {}) {
  if (typeof readTensorBytes !== 'function') {
    throw new TypeError('createCoalescedTensorReader requires a readTensorBytes function');
  }
  const list = (spans || []).map((s, i) => {
    if (!s || typeof s.off !== 'number' || typeof s.bytes !== 'number' || s.off < 0 || s.bytes < 0) {
      throw new TypeError(`span[${i}] must be { off: number >= 0, bytes: number >= 0 }`);
    }
    return { off: s.off, bytes: s.bytes };
  });
  const windows = planCoalescedWindows(list, opts);
  const spanWindow = new Int32Array(list.length).fill(-1);
  for (let wi = 0; wi < windows.length; wi++) {
    for (const idx of windows[wi].indices) spanWindow[idx] = wi;
  }
  for (const w of windows) w.data = null;
  const stats = {
    tensorCount: list.length,
    windowCount: windows.length,
    readCalls: 0,
    peakWindowBytes: 0,
    liveWindowBytes: 0,
    peakLiveWindowBytes: 0,
  };
  let current = -1;

  function releaseWindow(wi) {
    const w = windows[wi];
    if (w && w.data) {
      stats.liveWindowBytes -= w.data.byteLength;
      w.data = null;
    }
  }
  function release() {
    if (current >= 0) releaseWindow(current);
    current = -1;
  }
  async function loadWindow(wi) {
    const w = windows[wi];
    const len = w.end - w.start;
    let data = await readTensorBytes(w.start, len);
    if (data instanceof ArrayBuffer) data = new Uint8Array(data);
    else if (ArrayBuffer.isView(data)) data = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    if (!data || typeof data.byteLength !== 'number') {
      throw new Error('readTensorBytes must return a Uint8Array (or a Promise of one)');
    }
    if (data.byteLength !== len) {
      throw new Error(`readTensorBytes(${w.start}, ${len}) returned ${data.byteLength} bytes`);
    }
    stats.readCalls += 1;
    if (len > stats.peakWindowBytes) stats.peakWindowBytes = len;
    w.data = data;
    stats.liveWindowBytes += data.byteLength;
    if (stats.liveWindowBytes > stats.peakLiveWindowBytes) stats.peakLiveWindowBytes = stats.liveWindowBytes;
  }
  async function read(index) {
    if (!(index >= 0 && index < list.length)) throw new RangeError(`span index ${index} out of range`);
    const wi = spanWindow[index];
    if (wi !== current) {
      if (current >= 0) releaseWindow(current);
      await loadWindow(wi);
      current = wi;
    }
    const s = list[index];
    const w = windows[wi];
    const rel = s.off - w.start;
    let view = w.data.subarray(rel, rel + s.bytes);
    // Keep the returned view 4-byte aligned so a caller can hand it straight to
    // queue.writeBuffer without a surprise element-offset validation error.
    if ((view.byteOffset & 3) !== 0) view = view.slice();
    return view;
  }
  async function readAll(handler) {
    try {
      for (let i = 0; i < list.length; i++) {
        const view = await read(i);
        if (handler) await handler(view, i);
      }
    } finally {
      release();
    }
  }
  return { spans: list, windows, stats, read, readAll, release };
}

// Task 6355: write `bytes` into `buf` at `byteOffset`, enforcing WebGPU's strict
// 4-byte rule on BOTH the write offset and the byte length. A non-4-multiple
// length is zero-padded into a tiny scratch buffer (never mutating the caller's
// view); an unaligned source view is copied once. This is the single guard every
// streaming upload write goes through.
export function writeAlignedBufferSlice(device, buf, byteOffset, bytes) {
  if ((byteOffset & 3) !== 0) {
    throw new RangeError(`writeBuffer offset ${byteOffset} must be a multiple of 4`);
  }
  if (!bytes || bytes.byteLength === 0) return 0;
  let src = bytes;
  if ((src.byteOffset & 3) !== 0) src = new Uint8Array(src);
  const len = src.byteLength;
  if ((len & 3) === 0) {
    device.queue.writeBuffer(buf, byteOffset, src, 0, len);
    return len;
  }
  const padded = new Uint8Array(pad4(len));
  padded.set(src);
  device.queue.writeBuffer(buf, byteOffset, padded, 0, padded.byteLength);
  return padded.byteLength;
}

// ---- Task 6290: parallel async compute-pipeline compilation ----------------
// Browser drivers compile WGSL on background threads, so handing the whole
// pipeline set to `createComputePipelineAsync` and joining it with one
// `Promise.all` compiles every shader concurrently instead of serialising
// 2-4 s of startup stall on Chrome / Safari / AMD / Apple drivers. Each spec is
// `{ label, code, cacheKey? }`; identical WGSL sources (same `cacheKey`, which
// defaults to the source text) share ONE `GPUShaderModule` so the driver never
// parses/compiles the same module twice. Runtimes without
// `createComputePipelineAsync` (mock WebGPU, older runtimes) fall back to the
// synchronous `createComputePipeline` path transparently.
//
// Any compile failure rejects with the first failing spec (in spec order) and
// carries the module's `getCompilationInfo` messages as `wgslDiagnostics`, so a
// bad shader surfaces exact `WGSL L<line>:<col>` diagnostics rather than an
// opaque "pipeline creation failed". `Promise.all` over already-rejection-safe
// entries means a second failure can never surface as an unhandled rejection.
// Task 6530: number of accumulated WebGPU optimizations carried by the engine.
// Task 6550: the count is now DERIVED from an explicit catalog so it can never
// drift from reality again. `OPTIMIZATION_CATALOG` is the exact set of
// `activeFastPaths` labels a fully-featured engine reports (verified against
// TinySwallow-1.5B, Qwen3.5-0.8B and Qwen3.5-2B topologies by the JS suite)
// plus the task 6550 multi-row verify telemetry packing, which is a
// correctness/one-buffer optimization rather than a per-token fast path.
// getOptimizationReport() surfaces the count and the full catalog.
export const OPTIMIZATION_CATALOG = Object.freeze([
  'rows-per-lane-4',
  'matvec-decode-4row',
  // Task 6555: narrow decode projections route to the 1-row/lane (4 rows/WG)
  // kernel to lift workgroup occupancy; wide layers stay at 16 rows/WG.
  'decode-small-n-occupancy',
  'f16-kv',
  'online-softmax',
  'fused-resnorm',
  'vec4-norm',
  'vec4-resaddnorm',
  'vec4-postlayer',
  'vec4-fullprep',
  'gdn-step-single-pass',
  'gdn-fused-qk-reduce',
  'decode-packed-4row',
  'decode-swiglu-4row',
  'ping-pong-decode-xs',
  'ping-pong-unroll2',
  'ping-pong-prefill-xs',
  'ping-pong-prefill-unroll2',
  'batched-prefill',
  'fused-ffn-down-residual',
  'fused-residual-tail-norm',
  'prefill-weight-reuse',
  'prefill-16row',
  'prefill-weight-reuse-tile8',
  'gqa-grouped-prefill-attn',
  'gqa-prefill-kv-unroll4',
  'vec4-gdn',
  'vec4-elementwise',
  'vec4-swiglu',
  'vec4-residual-post',
  'flat-bindgroup-elision',
  'gdn-step-vec4',
  'gdn-step-decay-hoist',
  'gdn-step-norm-hoist',
  'vec4-gdn-conv',
  'gdn-conv-toff',
  'gdn-conv-reg-window',
  'gdn-fused-conv-step',
  'fullprep-rope-table-interleaved',
  'fused-attn-prep',
  'flat-decode-plan',
  'prebaked-bindgroups',
  'prefill-tile-dequant-hoist',
  'flat-prefill-plan',
  'prefill-plan-shared-entries',
  'vec4-attn-qk-dot',
  'vec4-attn-v-accum',
  'gqa-grouped-attn',
  'gqa-kv-unroll4',
  'gqa-splitk-decode',
  'decode-packed-matvec',
  'decode-fused-swiglu',
  'greedy-argmax-sampler',
  'zero-alloc-decode-loop',
  'readback-view-cache',
  'fused-lm-head',
  'lm-head-8row',
  'lm-head-unroll2',
  'fused-lm-head-topk',
  'sparse-repeat-penalty',
  'parallel-topk-cand',
  'greedy-final-argmax-4b',
  'fused-swiglu',
  'prefill-fused-swiglu-16row',
  'packed-gdn-proj',
  'packed-full-qkv',
  'single-pass-decode',
  'single-pass-prefill-tail',
  'uniform-write-coalescing',
  'single-pass-step-header',
  'q8-cached-superblock',
  'q8-cached-superblock-tile8',
  'gpu-clear-buffer',
  // Task 6550: one packed, non-overlapping M-row verify telemetry buffer.
  'verify-topk-telemetry-dealias',
  // Task 6560: full_prep hoists the per-(token, head) row bases and writes the
  // KV cache with one vec2<u32> (packed f16) / vec4<f32> store per lane for an
  // aligned head dim, with a scalar tail fallback for odd head dims.
  'fullprep-kv-vec-write',
]);
export const OPTIMIZATION_COUNT = OPTIMIZATION_CATALOG.length;

// Task 6630: certify the two newest kernel-internal optimizations that have no
// per-token fast-path label of their own, so a refactor that silently drops
// either one fails the deterministic audit instead of passing because the
// 75-entry catalog is unchanged:
//   * 6615 decode FFN ILP -- every decode MatVec variant carries two register
//     accumulators (dpa/dpb) combined once per block and unpacks the packed
//     d|dmin word once (`let dqp`) instead of calling unpack2x16float twice.
//   * 6625 prefill partial-chunk tail -- every prefill GEMM variant hoists
//     `mrem = min(TILE_M, batch.m - mb)` once per tile, breaks uniformly out of
//     the token loop, and issues no per-element `mb + t < batch.m` guard.
// Pure function of the built shader sources (no GPU work), so it is safe for
// the audit summary and the JS suite.
export function auditNewestKernelIlp() {
  const sources = shaderSources();
  const names = Object.keys(sources);
  const decodeNames = names.filter((n) => /^mvdec_/.test(n));
  const decodeBad = [];
  for (const n of decodeNames) {
    const src = sources[n];
    const dual =
      /let dpa/.test(src) && /let dpb/.test(src) && /dpa\w* \+ dpb\w*/.test(src);
    const unpackUses = (src.match(/unpack2x16float\(dqdm/g) || []).length;
    const unpackDecls = (src.match(/let dqp/g) || []).length;
    const singleUnpack = unpackUses === 0 || unpackUses === unpackDecls;
    if (!dual || !singleUnpack) decodeBad.push(n);
  }
  const prefillNames = names.filter((n) => /^matmul_/.test(n));
  const prefillBad = [];
  for (const n of prefillNames) {
    const src = sources[n];
    const hoisted = /let mrem = min\(\d+u, batch\.m - mb\)/.test(src);
    const uniformBreak = /if \(t >= mrem\) \{ break; \}/.test(src);
    const tokGuard = /mb \+ t < batch\.m/.test(src);
    if (!hoisted || !uniformBreak || tokGuard) prefillBad.push(n);
  }
  return {
    decodeFfnIlp: {
      kernels: decodeNames.length,
      dualAccumulators: decodeBad.length === 0,
      singleScaleUnpack: decodeBad.length === 0,
      loopCarriedAddsPerBlock: 1,
      bad: decodeBad,
    },
    prefillPartialChunk: {
      kernels: prefillNames.length,
      hoistedMrem: prefillBad.length === 0,
      uniformBreak: prefillBad.length === 0,
      perElementTokGuard: prefillBad.length > 0,
      tileM: PREFILL_TILE_M,
      bad: prefillBad,
    },
  };
}

// Task 6570: the portable-browser safety defaults the shipping worker passes to
// createWebGpuEngine() (pages/game_wasm_worker.mjs gpuEngineOptions). The engine
// itself never flips these on; the audit helper below compares the live mode
// against this canonical pair so a regression that silently enables subgroups
// or shader-f16 on a shipping build fails the self-check instead of shipping.
// Kept as a frozen constant (not a second source of truth for the worker) so the
// JS suite can assert `gpuEngineOptions()` still returns exactly these flags.
export const SHIPPING_WORKER_GPU_DEFAULTS = Object.freeze({
  disableSubgroups: true,
  disableShaderF16: true,
});

// ---- Task 6530: per-engine shader-module + bind-group-layout cache --------
//
// A browser engine instance compiles its pipelines in several waves (the eager
// set at create(), then the lazy verify / full-logits tail kernels on first
// use). Task 6290 deduped modules *within* one `compilePipelines` call; this
// cache makes the dedup span the whole engine lifetime and memoises each
// pipeline's group-0 layout, so a repeated `getBindGroupLayout(0)` (30+ call
// sites bake bind groups at init) never re-enters the driver.
//
// Lifecycle: exactly one cache per engine instance. `clear()` drops every
// reference so `destroy()` releases the modules/layouts with the device; the
// counters stay readable afterwards so a leak audit can assert the live set is
// zero. Never share a cache between engines: a `GPUShaderModule` is bound to the
// device that created it.
export function createPipelineCache() {
  const cache = {
    modules: new Map(), // key -> GPUShaderModule
    layouts: new Map(), // GPUPipeline -> GPUBindGroupLayout (group 0)
    moduleHits: 0,
    moduleMisses: 0,
    layoutHits: 0,
    layoutMisses: 0,
    clears: 0,
    // Resolve a module for `spec`, compiling it at most once per key.
    moduleFor(device, spec) {
      const key = spec.cacheKey != null ? spec.cacheKey : spec.code;
      let module = cache.modules.get(key);
      if (module) {
        cache.moduleHits += 1;
        return module;
      }
      module = device.createShaderModule({ label: spec.label, code: spec.code });
      cache.modules.set(key, module);
      cache.moduleMisses += 1;
      return module;
    },
    // Memoised `layoutFor(pipeline)`. Every engine dispatch site goes
    // through this so the driver call happens once per pipeline, not once per
    // bind-group bake.
    layoutFor(pipeline) {
      if (!pipeline || typeof pipeline.getBindGroupLayout !== 'function') return null;
      let layout = cache.layouts.get(pipeline);
      if (layout) {
        cache.layoutHits += 1;
        return layout;
      }
      layout = pipeline.getBindGroupLayout(0);
      cache.layouts.set(pipeline, layout);
      cache.layoutMisses += 1;
      return layout;
    },
    stats() {
      return {
        modulesCompiled: cache.moduleMisses,
        moduleCacheHits: cache.moduleHits,
        liveModules: cache.modules.size,
        layoutsResolved: cache.layoutMisses,
        layoutCacheHits: cache.layoutHits,
        liveLayouts: cache.layouts.size,
        clears: cache.clears,
      };
    },
    clear() {
      cache.modules.clear();
      cache.layouts.clear();
      cache.clears += 1;
    },
  };
  return cache;
}

export async function compilePipelines(device, specs, options = {}) {
  const now =
    typeof performance !== 'undefined' && typeof performance.now === 'function'
      ? () => performance.now()
      : () => Date.now();
  const t0 = now();
  const list = (specs || []).filter(Boolean);
  const useAsync = typeof device.createComputePipelineAsync === 'function';
  // Task 6530: an engine-wide cache may be supplied so modules already compiled
  // by an earlier wave (eager set) are reused by a later one (lazy tail).
  const cache = options.cache || createPipelineCache();
  const missStart = cache.moduleMisses;
  const hitStart = cache.moduleHits;
  const moduleFor = (spec) => cache.moduleFor(device, spec);
  const wrapError = async (label, module, err) => {
    let msgs = [];
    let detail = '';
    if (module && typeof module.getCompilationInfo === 'function') {
      try {
        const info = await module.getCompilationInfo();
        msgs = (info && info.messages) || [];
        detail = msgs
          .filter((mm) => mm && (mm.type === 'error' || mm.type === 'warning'))
          .map((mm) => `WGSL L${mm.lineNum}:${mm.linePos} ${mm.type}: ${mm.message}`)
          .join('; ');
      } catch (_infoErr) {
        // getCompilationInfo is best-effort; fall through to the base error.
      }
    }
    const base = err && err.message ? err.message : String(err);
    const wrapped = new Error(detail ? `${label}: ${base} [${detail}]` : `${label}: ${base}`);
    wrapped.wgslDiagnostics = msgs;
    return wrapped;
  };
  const results = await Promise.all(
    list.map(async (spec) => {
      let module;
      try {
        module = moduleFor(spec);
      } catch (err) {
        return { spec, err };
      }
      const desc = {
        label: spec.label,
        layout: spec.layout || 'auto',
        compute: { module, entryPoint: spec.entryPoint || 'main' },
      };
      try {
        const pipeline = useAsync
          ? await device.createComputePipelineAsync(desc)
          : device.createComputePipeline(desc);
        return { spec, pipeline };
      } catch (err) {
        return { spec, module, err };
      }
    }),
  );
  const pipelines = {};
  let pipelineCount = 0;
  for (const r of results) {
    if (r.err) throw await wrapError(r.spec.label, r.module, r.err);
    pipelines[r.spec.label] = r.pipeline;
    pipelineCount += 1;
  }
  const compileMs = Math.max(0, now() - t0);
  return {
    pipelines,
    pipelineCount,
    // Modules newly compiled by THIS call (a shared cache may have served some
    // specs from an earlier wave; `moduleCacheHits` counts those).
    moduleCount: cache.moduleMisses - missStart,
    moduleCacheHits: cache.moduleHits - hitStart,
    cacheSize: cache.modules.size,
    usedAsync: useAsync && list.length > 0,
    compileMs,
  };
}

// Every quant kind a manifest actually references. Used to keep the eagerly
// compiled pipeline set minimal: a q4k/q6k model never compiles the q5k/q8_0
// matmul, decode, packed and fused-SwiGLU kernels it can never dispatch.
const MANIFEST_WEIGHT_KEYS = [
  'qkv', 'gate', 'beta', 'alpha', 'out',
  'q', 'k', 'v', 'o',
  'ffn_gate', 'ffn_up', 'ffn_down',
];

export function collectUsedQuantKinds(manifest) {
  const kinds = new Set();
  const add = (w) => {
    if (w && Number.isInteger(w.ty)) kinds.add(w.ty);
  };
  add(manifest && manifest.lm_head);
  add(manifest && manifest.embed);
  const layers = (manifest && manifest.layers) || [];
  for (const ml of layers) {
    if (!ml) continue;
    for (const k of MANIFEST_WEIGHT_KEYS) add(ml[k]);
  }
  return kinds;
}

export async function probeWebGpuSupport() {
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    return { available: false, reason: 'navigator.gpu unavailable' };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return { available: false, reason: 'no WebGPU adapter' };
    const info = adapter.info || {};
    return {
      available: true,
      adapter,
      adapterName: info.description || info.device || info.vendor || 'WebGPU GPU',
    };
  } catch (err) {
    return { available: false, reason: err && err.message ? err.message : String(err) };
  }
}

// ---- Task 6375: zero-allocation batched GPU state reset ----------------------
//
// `GPUCommandEncoder.clearBuffer(buffer)` zeroes a whole GPU buffer on the GPU:
// no JS TypedArray is allocated and no CPU -> GPU bytes cross the IPC boundary.
// Batch every state-buffer clear into ONE encoder and submit it once. A runtime
// or mock without `clearBuffer` falls back to a single small REUSABLE zero chunk
// written with `queue.writeBuffer` (never a fresh multi-MB `new Uint8Array(size)`
// per call).
export const GPU_ZERO_CHUNK_BYTES = 16 * 1024;
// One reusable zero chunk per device. A WeakMap keyed by the device guarantees
// the allocation happens at most once per engine lifetime, never per reset.
const gpuZeroChunkByDevice = new WeakMap();

export function clearGpuBuffers(device, bufs, opts = {}) {
  let chunkBytes = Math.max(4, Math.floor(Number(opts.chunkBytes) || GPU_ZERO_CHUNK_BYTES));
  chunkBytes -= chunkBytes & 3; // writeBuffer sizes must be 4-byte multiples
  if (chunkBytes < 4) chunkBytes = 4;
  const list = [];
  if (Array.isArray(bufs)) {
    for (const b of bufs) {
      if (b && typeof b.size === 'number' && b.size > 0) list.push(b);
    }
  }
  const result = {
    bufferCount: list.length,
    usedClearBuffer: false,
    submitCount: 0,
    writeBufferCalls: 0,
    bytesZeroed: 0,
    fallbackChunkBytes: 0,
  };
  if (list.length === 0) return result;
  if (!device || !device.queue) return result;

  let enc = null;
  if (typeof device.createCommandEncoder === 'function') {
    try { enc = device.createCommandEncoder(); } catch (_) { enc = null; }
  }
  if (enc && typeof enc.clearBuffer === 'function') {
    for (const b of list) {
      enc.clearBuffer(b);
      result.bytesZeroed += b.size;
    }
    device.queue.submit([enc.finish()]);
    result.usedClearBuffer = true;
    result.submitCount = 1;
    return result;
  }

  // Fallback: one small reusable zero chunk, written in 4-byte-multiple slices.
  let chunk = gpuZeroChunkByDevice.get(device);
  if (!chunk || chunk.length !== chunkBytes) {
    chunk = new Uint8Array(chunkBytes);
    gpuZeroChunkByDevice.set(device, chunk);
  }
  result.fallbackChunkBytes = chunk.length;
  for (const b of list) {
    const size = Math.floor(Number(b.size));
    let off = 0;
    while (off < size) {
      let n = Math.min(chunk.length, size - off);
      n -= n & 3;
      if (n <= 0) break;
      device.queue.writeBuffer(b, off, chunk, 0, n);
      result.writeBufferCalls += 1;
      off += n;
    }
    // 4-byte-multiple GPU buffers always end on `size`; guard a non-aligned tail
    // by re-zeroing the final 4 bytes (overlap is harmless, still one chunk).
    if (off < size && size >= 4) {
      device.queue.writeBuffer(b, size - 4, chunk, 0, 4);
      result.writeBufferCalls += 1;
      off = size;
    }
    result.bytesZeroed += off;
  }
  return result;
}

export async function createWebGpuEngine(wasm, manifest, onProgress, options = {}) {
  const disableScratchAliasing = !!(options && options.disableScratchAliasing);
  // Test/diagnostic escape hatch: force every per-decode uniform write through
  // (no dirty tracking). The default coalesced path must stay bit-identical to
  // this reference, which the mock-WebGPU parity test asserts directly.
  const disableUniformCoalescing = !!(options && options.disableUniformCoalescing);
  // Portable-browser safety switches. Task 6105 moved MatVec / lm_head onto 1D
  // workgroups with a runtime sg_size guard, but the shipping worker keeps both
  // paths disabled until the 1D reductions are verified on real Chrome 159 /
  // D3D12 / Vulkan / Metal hardware. Defaults stay false so the unit tests still
  // exercise the subgroup / shader-f16 code paths.
  const disableSubgroups = !!(options && options.disableSubgroups);
  const disableShaderF16 = !!(options && options.disableShaderF16);
  // Task 6305 test/diagnostic escape hatch: keep the pre-6305 startup order
  // (join the pipeline compile before uploading the layer weights). The default
  // path streams the weights while the driver compiles the shaders.
  const disableInitOverlap = !!(options && options.disableInitOverlap);
  // Task 6320 test/diagnostic escape hatch: force the legacy per-token layer walk
  // for M == 1 decode instead of the pre-built flat dispatch plan. The flat plan
  // must produce the identical dispatch sequence / output, which the mock-WebGPU
  // parity test asserts directly against this reference path.
  const disableFlatDecodePlan = !!(options && options.disableFlatDecodePlan);
  // Task 6325 test/diagnostic escape hatch: force the legacy per-layer prefill
  // walk for M > 1 chunks instead of the pre-built flat prefill dispatch plan.
  // `disableFlatDecodePlan` also disables it, so one switch gives the tests a
  // fully plan-free reference engine.
  const disableFlatPrefillPlan = !!(options && options.disableFlatPrefillPlan);
  // Task 6455 test/diagnostic escape hatch: keep the standalone res_post pass and
  // the scratch ffnOut write for single-token decode (i.e. run the pre-6455 op
  // sequence). Used by the dispatch-count tests as the unfused reference.
  const disableFusedResidualEpilogue = !!(options && options.disableFusedResidualEpilogue);
  // Task 6540 test/diagnostic escape hatch: keep the standalone res_post +
  // attn_norm pair for M > 1 prefill (i.e. run the pre-6540 op sequence). Used by
  // the dispatch-count tests as the unfused prefill reference.
  const disableFusedPrefillTailNorm = !!(options && options.disableFusedPrefillTailNorm);
  // Task 6620 test/diagnostic escape hatch: keep the separate embed_lookup
  // prefix + layer-0 attn_norm pair (i.e. run the pre-6620 op sequence). Used by
  // the dispatch-count / parity tests as the unfused reference.
  const disableFusedEmbedNorm = !!(options && options.disableFusedEmbedNorm);
  // Task 6345: optional streaming weight source. When provided, every quantized
  // weight tensor / packed projection group / lm_head chunk is fetched as one
  // bounded slice from the caller (e.g. `opfsFile.slice(off, off + len)`) and
  // written straight into its GPU buffer, so the model never has to be resident
  // in WASM linear memory. `readTensorBytes(byteOff, byteLen)` may return a
  // Uint8Array or a Promise of one; without it the WASM-memory slicing path
  // below is used unchanged.
  const readTensorBytes =
    options && typeof options.readTensorBytes === 'function' ? options.readTensorBytes : null;
  const streamingWeightUpload = !!readTensorBytes;
  // Task 6270: mobile GPU queue pacing. Draining the submitted queue every
  // `prefillPaceChunks` prefill chunks bounds the number of in-flight full-model
  // command buffers on iOS Safari / Android Chrome, where 20-30 back-to-back
  // prefill submits spike transient Metal/Vulkan memory and trip the GPU
  // watchdog (device-lost). Default 2 on desktop; mobile callers pass 1; 0
  // disables pacing entirely.
  const prefillPaceChunks = (() => {
    const raw = options && options.prefillPaceChunks;
    if (raw == null) return 2;
    const n = Math.floor(Number(raw));
    if (!Number.isFinite(n) || n <= 0) return 0;
    return n;
  })();
  // Mobile VRAM cap (task 6255). The shipping worker passes `{ maxBatchCap: 4 }`
  // on iPhone / mobile Safari because Jetsam kills tabs once GPU + WASM RAM
  // exceeds the device budget. Every batch-dimensioned scratch / packed output
  // buffer is sized from BATCH_CAP, so clamping the cap here is sufficient to
  // shrink all of them at once (never the hardcoded MAX_PREFILL_B = 16).
  const requestedMaxBatchCap = (() => {
    const n = options && options.maxBatchCap != null ? Math.floor(Number(options.maxBatchCap)) : NaN;
    if (!Number.isFinite(n) || n <= 0) return null;
    return Math.max(1, Math.min(MAX_PREFILL_B, n));
  })();
  const probe = await probeWebGpuSupport();
  if (!probe.available) {
    throw new Error('WebGPU unavailable: ' + probe.reason);
  }
  const adapter = probe.adapter;
  const maxStorage = Math.min(adapter.limits.maxStorageBufferBindingSize || 134217728, 268435456);
  const maxBuf = Math.min(adapter.limits.maxBufferSize || 268435456, 536870912);
  const maxWgStorage = Math.min(adapter.limits.maxComputeWorkgroupStorageSize || 16384, 32768);
  const maxStageBufs = Math.min(adapter.limits.maxStorageBuffersPerShaderStage || 8, 16);
  const requiredLimits = {
    maxStorageBufferBindingSize: Math.max(128 * 1024 * 1024, maxStorage),
    maxBufferSize: Math.max(256 * 1024 * 1024, maxBuf),
    maxComputeWorkgroupStorageSize: Math.max(16384, maxWgStorage),
    maxStorageBuffersPerShaderStage: Math.max(8, maxStageBufs),
  };

  // Optional `subgroups` fast path: request the feature only when the adapter
  // exposes it with a fixed 16/32-lane subgroup, and retry without it if the
  // requestDevice call is rejected so the barrier reduction always remains a
  // safe fallback.
  const adapterFeatures = adapter.features;
  const hasSubgroups =
    !disableSubgroups &&
    !!adapterFeatures && typeof adapterFeatures.has === 'function' && adapterFeatures.has('subgroups');
  // Optional `shader-f16`: when the adapter exposes it we request it and enable
  // the `enable f16;` fast path (halved x_smem staging in lm_head / decode
  // MatVec). Detection here is only an availability probe; the feature is
  // confirmed against the granted `device.features` after requestDevice.
  const hasShaderF16 =
    !disableShaderF16 &&
    !!adapterFeatures && typeof adapterFeatures.has === 'function' && adapterFeatures.has('shader-f16');
  const adapterInfo = adapter.info || {};
  let subgroupMode = chooseSubgroupMode({
    hasSubgroups,
    subgroupMinSize: adapterInfo.subgroupMinSize,
    subgroupMaxSize: adapterInfo.subgroupMaxSize,
  });
  // Single-row reductions (RMSNorm / post-layer / full-prep) can also use a
  // 64-lane subgroup safely, so they have their own mode. Request the feature if
  // either consumer can use it; fall back to barriers for both if it is denied.
  let reductionSubgroupMode = chooseReductionSubgroupMode({
    hasSubgroups,
    subgroupMinSize: adapterInfo.subgroupMinSize,
    subgroupMaxSize: adapterInfo.subgroupMaxSize,
  });
  // Request every optional feature we detected, then degrade gracefully one
  // feature at a time if requestDevice rejects any combination, so a device is
  // always produced (barrier reduction + f32 staging as the safe fallback).
  let requiredFeatures = [];
  if (subgroupMode !== 'barrier' || reductionSubgroupMode !== 'barrier') requiredFeatures.push('subgroups');
  if (hasShaderF16) requiredFeatures.push('shader-f16');
  let device;
  for (;;) {
    try {
      device = requiredFeatures.length
        ? await adapter.requestDevice({ requiredLimits, requiredFeatures })
        : await adapter.requestDevice({ requiredLimits });
      break;
    } catch (_err) {
      if (requiredFeatures.length === 0) throw _err;
      requiredFeatures = requiredFeatures.slice(0, -1);
      if (!requiredFeatures.includes('subgroups')) {
        subgroupMode = 'barrier';
        reductionSubgroupMode = 'barrier';
      }
    }
  }
  // Storage-buffer binding offsets must honor the granted device limit (default 256 B).
  const minAlign = (device.limits && device.limits.minStorageBufferOffsetAlignment) || 256;
  const deviceHasFeature = (name) =>
    !!(device.features && typeof device.features.has === 'function' && device.features.has(name));
  // Task 6375: detect `GPUCommandEncoder.clearBuffer` once at init so the state
  // reset can batch zeroing into a single GPU-side submit. A runtime without it
  // takes the reusable-zero-chunk fallback instead.
  const gpuClearBufferSupported = (() => {
    try {
      const enc = device.createCommandEncoder();
      return !!(enc && typeof enc.clearBuffer === 'function');
    } catch (_) {
      return false;
    }
  })();
  // Only trust shader-f16 when the device actually granted it (real adapters
  // reflect granted features via device.features; mocks mirror the request).
  const shaderF16 = hasShaderF16 && requiredFeatures.includes('shader-f16') && deviceHasFeature('shader-f16');
  const mmOpts =
    subgroupMode === 'subgroup16'
      ? { subgroups: true, subgroupSize: 16, shaderF16 }
      : subgroupMode === 'subgroup32'
        ? { subgroups: true, subgroupSize: 32, shaderF16 }
        : { shaderF16 };
  // Options for the single-row reduction shaders (16/32/64-lane subgroups).
  const normOpts =
    reductionSubgroupMode === 'barrier'
      ? {}
      : { subgroups: true, subgroupSize: Number(reductionSubgroupMode.slice(8)) };

  let deviceLost = false;
  // Task 6530: one module/layout cache for this engine's whole lifetime. The
  // eager compile wave and every later lazy wave share it, so a WGSL source that
  // two pipeline specs happen to share is compiled once, and each pipeline's
  // group-0 layout is fetched from the driver once. `destroy()` clears it.
  const pipelineCache = createPipelineCache();
  // Set by destroy() on model switch so any in-flight generate() fails closed
  // instead of touching released GPU buffers.
  let destroyed = false;
  // Task 6395: number of generate() calls currently in flight. runMicroBench()
  // refuses to interleave with an active generate() (both mutate the single
  // shared KV/GDN state), so a caller can never corrupt a live chat pass.
  let generateInFlight = 0;
  // A runMicroBench() pass is itself mutually exclusive: the check-then-run
  // window spans an `await flushGpuQueue()` BEFORE generate() increments
  // generateInFlight, so two concurrent benches could otherwise both pass the
  // guard and corrupt the shared state. This flag closes that race.
  let microBenchInFlight = false;
  // Task 6270: reject-on-lost / reject-on-destroy signals. A pending
  // `mapAsync(READ)` or `queue.onSubmittedWorkDone()` races against these so a
  // lost GPU surfaces an actionable Error instead of hanging forever.
  let rejectLost = null;
  const lostSignal = new Promise((_, reject) => { rejectLost = reject; });
  lostSignal.catch(() => {});
  let rejectDestroyed = null;
  const destroyedSignal = new Promise((_, reject) => { rejectDestroyed = reject; });
  destroyedSignal.catch(() => {});
  device.lost.then(
    (info) => {
      deviceLost = true;
      if (rejectLost) rejectLost(new Error('WebGPU device lost' + (info && info.message ? ': ' + info.message : '')));
    },
    (err) => {
      deviceLost = true;
      if (rejectLost) rejectLost(new Error('WebGPU device lost: ' + (err && err.message ? err.message : String(err))));
    },
  );

  // Await GPU completion for everything submitted so far, but never hang: race
  // the queue drain against device-lost / destroy(). `onSubmittedWorkDone` is
  // optional, so a mock (or an old implementation) without it is a no-op.
  async function flushGpuQueue() {
    if (destroyed) throw new Error('WebGPU engine destroyed');
    if (deviceLost) throw new Error('WebGPU device lost');
    const queue = device.queue;
    if (!queue || typeof queue.onSubmittedWorkDone !== 'function') return;
    const drain = queue.onSubmittedWorkDone();
    try {
      await Promise.race([drain, lostSignal, destroyedSignal]);
    } catch (err) {
      Promise.resolve(drain).catch(() => {});
      throw new Error('WebGPU queue drain aborted: ' + (err && err.message ? err.message : String(err)));
    }
  }

  // mapAsync(READ) that rejects (instead of hanging) when the device is lost or
  // the engine is destroyed while the map is pending.
  async function mapBufferForRead(buf) {
    if (destroyed) throw new Error('WebGPU engine destroyed before readback');
    if (deviceLost) throw new Error('WebGPU device lost before readback');
    const mapped = buf.mapAsync(GPUMapMode.READ);
    try {
      await Promise.race([mapped, lostSignal, destroyedSignal]);
    } catch (err) {
      // The map promise may still be pending (or reject later); mark it handled
      // so it can never surface as an unhandled rejection after we bail out.
      Promise.resolve(mapped).catch(() => {});
      throw new Error('WebGPU readback aborted: ' + (err && err.message ? err.message : String(err)));
    }
  }

  const cfg = manifest.cfg;
  const E = cfg.n_embd;
  const FF = cfg.n_ff;
  const N_LAYER = cfg.n_layer;
  const VOCAB = cfg.vocab_size;
  // Architecture flags (task 6115): qwen35 carries the sigmoid output gate + QK-norm
  // and interleaved RoPE; qwen2/llama/qwen3 are plain Transformers with NeoX RoPE.
  const hasAttnGate = cfg.has_attn_gate !== false;
  const hasQkNorm = cfg.has_qk_norm !== false;
  const ropeNeox = cfg.rope_neox === true;
  const QKV_DIM = cfg.ssm_nk * cfg.ssm_dk * 2 + cfg.ssm_nv * cfg.ssm_dv;
  const VD = cfg.ssm_nv * cfg.ssm_dv;
  const KV_DIM = cfg.n_kv_head * cfg.head_dim;
  const QG_DIM = cfg.n_head * (hasAttnGate ? 2 : 1) * cfg.head_dim;
  const Q_DIM = cfg.n_head * cfg.head_dim;
  // GQA grouping (task 6190): when n_head > n_kv_head every kv head is shared by
  // `attnGroup` query heads, so single-token decode folds them into one workgroup.
  const attnGroup = cfg.n_kv_head > 0 ? Math.max(1, Math.floor(cfg.n_head / cfg.n_kv_head)) : 1;
  const gqaGrouped = attnGroup >= 2;
  const gqaTile = gqaTileForGroup(attnGroup);
  const gqaTiles = gqaGrouped ? Math.ceil(attnGroup / gqaTile) : 1;
  const gqaWgX = cfg.n_kv_head * gqaTiles;
  // Task 6525: long-context split-K decode attention. At kv_len >=
  // SPLIT_K_THRESHOLD the 1-pass kernel launches only n_kv_head * tiles
  // workgroups; the split path launches `splitKSplits`x that many, each scanning a
  // contiguous KV chunk, then a tiny per-(kv head, tile) merge pass combines the
  // partial softmaxes. Both scratch buffers are sized once here.
  const splitKSplits = SPLIT_K_DEFAULT;
  const splitKUsable = gqaGrouped;
  const splitKWgTotal = splitKUsable ? cfg.n_kv_head * gqaTiles * splitKSplits : 0;
  const splitKStatsLen = splitKWgTotal * gqaTile * 2;
  const splitKPaccLen = splitKWgTotal * gqaTile * cfg.head_dim;
  // GQA-grouped BATCHED prefill attention (task 6205): the M > 1 prefill kernel
  // also folds `gqaBatchTile` query heads sharing a kv head into one 2D
  // workgroup, so each KV position is fetched once per tile instead of once per
  // head. Uses the same wgSize specialisation as the batch kernel; a tile < 2
  // (only when dh > 256 forces a 256-lane workgroup) cannot share a KV load and
  // falls back to the per-head batch kernel.
  const gqaBatchWgSize = cfg.head_dim <= 128 ? 32 : cfg.head_dim <= 256 ? 64 : 256;
  const gqaBatchTile = gqaBatchTileFor(attnGroup, gqaBatchWgSize);
  const gqaBatchUsable = gqaGrouped && gqaBatchTile >= 2;
  const gqaBatchTiles = gqaBatchUsable ? Math.ceil(attnGroup / gqaBatchTile) : 0;
  const gqaBatchWgX = gqaBatchUsable ? cfg.n_kv_head * gqaBatchTiles : 0;
  // Task 6260: default (no-subgroup) GQA prefill attention unrolls T_STEP KV
  // positions per shared reduction tree. The step is smem-budget-derived exactly
  // like the shader builder, and collapses to 1 on the subgroup path.
  const gqaBatchUseSg =
    normOpts.subgroups === true && Number(normOpts.subgroupSize) === gqaBatchWgSize;
  const gqaBatchKvStep = gqaBatchUsable
    ? gqaBatchKvUnrollStep(gqaBatchWgSize, gqaBatchTile, gqaBatchUseSg ? 1 : 4)
    : 1;
  const TOPK_GROUPS = 256;
  const TOPK_TOTAL = TOPK_GROUPS * 2; // 512 candidates
  // BATCH_CAP is chosen below from the adapter's real memory limits once the
  // per-layer fusion plans are known (see the allocation audit).
  // vec4 GDN state path needs a 16-byte-aligned inner dv dimension; otherwise the
  // scalar fallback shader keeps arbitrary ssm_dv correct.
  const gdnVec4 = cfg.ssm_dv % 4 === 0;
  // Task 6605: every GDN step variant hoists the chunk-wide decay/beta precompute
  // (one lane per token) so the per-token exp/softplus leaves the token-loop
  // critical path for both the fused (nv == nk) and two-dispatch (nv != nk)
  // paths; the emission stays bit-identical (same f32 formula and inputs).
  const gdnNormOpts = { ...normOpts, chunkGates: true };
  const gdnStepWgsl = gdnVec4 ? buildGdnStepWgsl(gdnNormOpts) : WGSL_GDN_STEP_SCALAR;
  // Task 6465: fuse the depthwise conv1d + SiLU into the delta-rule step in one
  // dispatch when every value head owns a private q/k channel range
  // (ssm_nv == ssm_nk). Saves the gdnConv dispatch and the [M, qkv_dim] conv_out
  // global round-trip per GDN layer per token. Any other head ratio keeps the
  // exact two-dispatch conv + step pair.
  const gdnFusedConvStep = gdnVec4 && cfg.ssm_nv === cfg.ssm_nk;
  const gdnConvStepWgsl = gdnFusedConvStep ? buildGdnConvStepWgsl(gdnNormOpts) : null;
  // Depthwise conv1d vectorizes four contiguous channels when QKV_DIM is
  // 4-aligned, else keeps the scalar-per-channel shader.
  const gdnConvVec4 = QKV_DIM % 4 === 0;
  const gdnConvWgsl = buildGdnConvWgsl({ vec4: gdnConvVec4 });

  const dataPtr = wasm.denno_model_data_ptr();
  // Total resident weight bytes actually allocated on the GPU (weight tensors,
  // packed projection buffers, norm/conv/ssm constants). Reported by
  // getPerfSummary so VRAM regressions are visible without a real device.
  let weightBytesTotal = 0;
  // ---- GPU buffer registry (task 6255) -------------------------------------
  // Every GPUBuffer this engine creates is registered in `allBuffers` so
  // destroy() can release 100% of them (including lazily-allocated verify /
  // full-logits buffers) and getMemorySummary() can report exact byte totals.
  // Categorised sets let the summary split weight / KV-state / scratch / lazy
  // without re-walking bind groups.
  const allBuffers = new Set();
  const weightBuffers = new Set();
  const stateBuffers = new Set();
  const lazyBuffers = new Set();
  const uniformBuffers = new Set();
  const readbackBuffers = new Set();
  const allocBuffer = (desc) => {
    const buf = device.createBuffer(desc);
    if (buf) allBuffers.add(buf);
    return buf;
  };
  const sumBufferBytes = (set) => {
    let n = 0;
    for (const b of set) if (b && typeof b.size === 'number') n += b.size;
    return n;
  };
  const trackWeight = (buf) => {
    if (buf) { allBuffers.add(buf); weightBuffers.add(buf); }
    weightBytesTotal += buf && typeof buf.size === 'number' ? buf.size : 0;
    return buf;
  };

  // ---- Task 6305: overlapped init (weight upload || pipeline compile) --------
  // Weight buffers are streamed immediately after the eager pipeline compile is
  // launched, so the driver compiles shaders on its worker threads while the
  // main worker copies tensors into GPU buffers. Every prefetched buffer is
  // parked in a LIFO stack keyed by its source identity; the regular upload
  // helpers below consume a parked buffer instead of re-uploading it. Buffers
  // that no upload site claims are destroyed before init returns, and a failed
  // init destroys every parked / registered buffer, so the overlap can never
  // leak VRAM.
  const prefetchedWeights = new Map();
  const prefetchKeyBytes = (off, bytes) => `b:${off}:${bytes}`;
  const prefetchKeyF32 = (ptr, count) => `f:${ptr}:${count}`;
  const prefetchKeyPacked = (key) => `p:${key}`;
  const prefetchedPush = (key, buf) => {
    const stack = prefetchedWeights.get(key);
    if (stack) stack.push(buf);
    else prefetchedWeights.set(key, [buf]);
  };
  const prefetchedTake = (key) => {
    const stack = prefetchedWeights.get(key);
    if (!stack || stack.length === 0) return null;
    const buf = stack.pop();
    if (stack.length === 0) prefetchedWeights.delete(key);
    return buf;
  };
  const destroyQuietly = (buf) => {
    try { if (buf && typeof buf.destroy === 'function') buf.destroy(); } catch (_) {}
  };
  // Tear down every GPU buffer allocated so far (registered or still parked) so
  // a failed init leaves zero resident VRAM behind.
  function destroyPartialInit() {
    for (const buf of allBuffers) destroyQuietly(buf);
    allBuffers.clear();
    weightBuffers.clear();
    stateBuffers.clear();
    lazyBuffers.clear();
    uniformBuffers.clear();
    readbackBuffers.clear();
    for (const stack of prefetchedWeights.values()) for (const buf of stack) destroyQuietly(buf);
    prefetchedWeights.clear();
    // Task 6530: release compiled modules/layouts with the buffers so a failed
    // init leaves no cache references behind.
    pipelineCache.clear();
  }
  // Destroy every parked buffer that no upload site claimed. Called once the
  // whole resource build has finished.
  function flushPrefetchedWeights() {
    for (const stack of prefetchedWeights.values()) for (const buf of stack) destroyQuietly(buf);
    prefetchedWeights.clear();
  }
  // A failed (or device-lost) weight upload must abort init with a clean GPU:
  // destroy everything created so far and rethrow the original error.
  function guardedUpload(fn) {
    if (deviceLost) {
      destroyPartialInit();
      throw new Error('WebGPU device lost during init');
    }
    try {
      return fn();
    } catch (err) {
      destroyPartialInit();
      throw err;
    }
  }
  function prefetchCreate(desc, write) {
    const buf = device.createBuffer(desc);
    try {
      write(buf);
    } catch (err) {
      destroyQuietly(buf);
      throw err;
    }
    return buf;
  }
  const PREFETCH_USAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  // Same allocation + alignment-safe write path as the real upload, parked for
  // the build phase to claim.
  function prefetchTensor(off, bytes) {
    const buf = device.createBuffer({ size: Math.max(16, pad4(bytes)), usage: PREFETCH_USAGE });
    try {
      writeBytesToBuffer(device, wasm.memory.buffer, dataPtr + off, bytes, buf);
    } catch (err) {
      destroyQuietly(buf);
      throw err;
    }
    prefetchedPush(prefetchKeyBytes(off, bytes), buf);
  }
  function prefetchF32Buffer(ptr, count) {
    return prefetchCreate(
      { size: Math.max(16, pad4(count * 4)), usage: PREFETCH_USAGE },
      (buf) => device.queue.writeBuffer(buf, 0, new Float32Array(wasm.memory.buffer, ptr, count)),
    );
  }
  function prefetchPackedBuffer(packed) {
    return prefetchCreate(
      { size: Math.max(16, pad4(packed.byteLength)), usage: PREFETCH_USAGE },
      (buf) => device.queue.writeBuffer(buf, 0, packed),
    );
  }

  function uploadBytes(srcOffset, byteLen) {
    return guardedUpload(() => {
      const pre = prefetchedTake(prefetchKeyBytes(srcOffset, byteLen));
      if (pre) return trackWeight(pre);
      if (streamingWeightUpload) perfStats.streamingFallbackReads += 1;
      return trackWeight(uploadBytesFromMemory(device, wasm.memory.buffer, dataPtr + srcOffset, byteLen));
    });
  }

  function uploadF32FromWasmPtr(ptr, count) {
    return guardedUpload(() => {
      const pre = prefetchedTake(prefetchKeyF32(ptr, count));
      if (pre) return trackWeight(pre);
      const byteLen = count * 4;
      const buf = allocBuffer({
        size: Math.max(16, pad4(byteLen)),
        usage: PREFETCH_USAGE,
      });
      const src = new Float32Array(wasm.memory.buffer, ptr, count);
      device.queue.writeBuffer(buf, 0, src);
      return trackWeight(buf);
    });
  }

  // Packed auxiliary constants (per-layer SSM a/dt/norm, QK-norm / QKV biases).
  function uploadPackedF32(key, packed) {
    return guardedUpload(() => {
      const pre = prefetchedTake(prefetchKeyPacked(key));
      if (pre) return trackWeight(pre);
      const buf = device.createBuffer({
        size: Math.max(16, pad4(packed.byteLength)),
        usage: PREFETCH_USAGE,
      });
      device.queue.writeBuffer(buf, 0, packed);
      return trackWeight(buf);
    });
  }

  // Concatenate the same-quant projection tensors a packed group binds into one
  // upload buffer. Shared by the prefetch pass and the real build.
  function buildPackedWeightBytes(specs, plan) {
    const packed = new Uint8Array(pad4(plan.totalWeightBytes));
    let off = 0;
    for (const s of specs) {
      // `s.w.off` is an offset into the model data blob, so the source view must
      // start at dataPtr + off (not off alone). Padding the destination to a
      // 4-byte multiple keeps queue.writeBuffer legal for non-4-byte tensors.
      const src = new Uint8Array(wasm.memory.buffer, dataPtr + s.w.off, s.w.bytes);
      packed.set(src, off);
      off += s.w.bytes;
    }
    return packed;
  }
  const packedWeightKey = (specs, plan) =>
    `packed:${plan.ty}:${specs.map((s) => `${s.w.off}:${s.w.bytes}`).join(',')}`;

  function createZeroStorage(byteLen, extraUsage = 0) {
    return allocBuffer({
      size: Math.max(16, pad4(byteLen)),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extraUsage,
    });
  }

  function createUniformU32(u32s) {
    const buf = allocBuffer({
      size: Math.max(16, pad4(u32s.byteLength)),
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    uniformBuffers.add(buf);
    device.queue.writeBuffer(buf, 0, u32s);
    return buf;
  }

  // ---- Task 6290: eager pipeline spec set --------------------------------
  // Only the quant kinds this manifest actually references are compiled, and
  // only the pipelines the interactive decode/prefill path can dispatch. The
  // verify / full-logits-only tail kernels (rep_penalty, topk) stay lazy when
  // the fused head is active: they are compiled on first fullLogits/verify use
  // instead of at boot.
  const usedKindsSet = collectUsedQuantKinds(manifest);
  const usedKindTys = [GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0, GGML_F32].filter((ty) =>
    usedKindsSet.has(ty),
  );
  // Specialised lm_head pipeline (shared-x staging + fused penalty/top-k). Only
  // compiled when the activation width fits the 2048-float workgroup staging
  // buffer and the head quant type is supported; otherwise the generic MatVec
  // path below handles E > 2048 cleanly. Resolved here (task 6455) because the
  // fused decode residual tail pipelines are gated on it.
  const fusedLmHead = lmHeadFusedSupported({ E, ty: manifest.lm_head && manifest.lm_head.ty });
  // Task 6455: the FFN down-projection's residual epilogue runs the 4-row decode
  // MatVec with an extra read-only `controls` binding, so only the quant kinds an
  // actual ffn_down tensor uses need that pipeline.
  const ffnDownKinds = new Set(
    (manifest.layers || []).map((l) => l && l.ffn_down && l.ffn_down.ty).filter((t) => t != null),
  );
  if (onProgress) onProgress('gpu_compile', 0, 1);
  // Task 6555: compile the small-N decode variant only for the quant kinds a
  // narrow projection in THIS manifest actually uses, so a model without a
  // small-N projection pays no extra pipeline compile.
  const smallNDecKinds = new Set(manifestSmallNProjections(manifest).map((p) => p.ty));
  const eagerSpecs = [];
  const eagerLabels = new Set();
  const pushSpec = (label, code, cacheKey) => {
    if (eagerLabels.has(label)) return;
    eagerLabels.add(label);
    eagerSpecs.push({ label, code, cacheKey: cacheKey != null ? cacheKey : code });
  };
  for (const ty of usedKindTys) {
    const k = TY_KIND[ty];
    pushSpec(`mm_${k}`, buildMatmulWgsl(k, mmOpts));
    // Single-token decode MatVec (4 rows per lane, 16 rows/WG). Only dispatched
    // when batch.m == 1; the batched pipelines above handle M > 1.
    pushSpec(`mvdec_${k}`, buildMatvecDecode4Wgsl(k, mmOpts));
    // Task 6555: 1-row/lane (4 rows/WG) variant for the manifest's narrow
    // projections; wide-N layers keep `mvdec_*` above.
    if (smallNDecKinds.has(ty)) pushSpec(`mvdec_small_${k}`, buildMatvecDecodeSmallNWgsl(k, mmOpts));
    // Task 6455: residual-epilogue decode MatVec for the FFN down-projection
    // (only the kinds a real ffn_down tensor uses, and only when the single-pass
    // fused head can actually run the fused tail).
    if (fusedLmHead && ffnDownKinds.has(ty)) {
      pushSpec(`mvdec_res_${k}`, buildMatvecDecodeResidualWgsl(k, mmOpts));
    }
    pushSpec(`fused_swiglu_${k}`, buildFusedSwiGLUWgsl(k, mmOpts));
    pushSpec(`packed_mm_${k}`, buildPackedMatmulWgsl(k, mmOpts));
    // Single-token decode (M == 1) packed / fused-SwiGLU kernels: 4 rows per lane
    // (16 rows/WG), scalar f32 accumulators (no array<f32,16> register spills).
    // Only dispatched when batch.m == 1; the batched pipelines above handle M > 1.
    pushSpec(`pkdec_${k}`, buildDecodePackedMatmulWgsl(k, mmOpts));
    pushSpec(`fsdec_${k}`, buildDecodeFusedSwiGLUWgsl(k, mmOpts));
  }
  pushSpec('rmsnorm', buildRmsNormWgsl(normOpts));
  // Task 6465: nv == nk selects the single-dispatch conv+SiLU+step kernel, so the
  // separate conv/step pipelines are never dispatched and stay uncompiled.
  if (gdnFusedConvStep) {
    pushSpec('gdn_conv_step_fused', gdnConvStepWgsl);
  } else {
    pushSpec('gdn_conv', gdnConvWgsl);
    pushSpec('gdn_step', gdnStepWgsl);
  }
  pushSpec('full_prep', buildFullPrepWgsl(true, { ...normOpts, hasAttnGate, hasQkNorm, ropeNeox, dh: cfg.head_dim }));
  pushSpec('full_attn', buildFullAttnWgsl(true, { hasAttnGate, dh: cfg.head_dim, ...normOpts }));
  pushSpec('full_attn_batch', buildFullAttnBatchWgsl(true, { hasAttnGate, dh: cfg.head_dim, ...normOpts }));
  // GQA-grouped decode attention (task 6190): compiled only when the model really
  // shares each kv head across >= 2 query heads; MHA keeps the plain kernel.
  if (gqaGrouped) {
    pushSpec(
      'full_attn_gqa',
      buildFullAttnGqaWgsl(true, {
        hasAttnGate,
        dh: cfg.head_dim,
        group: attnGroup,
        gTile: gqaTile,
        ...normOpts,
      }),
    );
    // Task 6525: long-context split-K decode pair (partial-softmax pass + merge).
    if (splitKUsable) {
      pushSpec(
        'full_attn_gqa_splitk',
        buildFullAttnGqaSplitKWgsl(true, {
          dh: cfg.head_dim,
          group: attnGroup,
          gTile: gqaTile,
          splits: splitKSplits,
          ...normOpts,
        }),
      );
      pushSpec(
        'full_attn_gqa_splitk_combine',
        buildFullAttnGqaSplitKCombineWgsl(true, {
          hasAttnGate,
          dh: cfg.head_dim,
          group: attnGroup,
          gTile: gqaTile,
          splits: splitKSplits,
          ...normOpts,
        }),
      );
    }
  }
  // GQA-grouped batched prefill attention (task 6205): only compiled when the
  // model really shares each kv head across >= 2 query heads AND the tile can
  // hold at least 2 heads (2D workgroup <= 256 lanes).
  if (gqaBatchUsable) {
    pushSpec(
      'full_attn_batch_gqa',
      buildFullAttnBatchGqaWgsl(true, {
        hasAttnGate,
        dh: cfg.head_dim,
        group: attnGroup,
        gTile: gqaBatchTile,
        ...normOpts,
      }),
    );
  }
  pushSpec('swiglu', WGSL_SWIGLU);
  pushSpec('res_add_norm', buildResAddRmsNormWgsl(normOpts));
  pushSpec('res_post', WGSL_RESIDUAL_POST);
  // Task 6455: fused residual-2 tail + RMSNorm, used by the single-pass decode
  // path only (it replaces the res_post + attn_norm pair once the FFN
  // down-projection accumulates straight into the residual buffer).
  if (fusedLmHead) pushSpec('res_post_norm', buildResidualPostNormWgsl(normOpts));
  // Task 6540: fused prefill residual-tail + next-layer RMSNorm. Compiled for
  // every engine that can walk an M > 1 prefill chunk (both the flat plan and the
  // legacy walk dispatch it), unless the test escape hatch forces the unfused
  // res_post + attn_norm pair back on.
  if (!disableFusedPrefillTailNorm) {
    pushSpec('res_post_norm_prefill', buildResidualPostNormPrefillWgsl(normOpts));
  }

  // Specialised lm_head pipeline (shared-x staging + fused penalty/top-k). Only
  // compiled when the activation width fits the 2048-float workgroup staging
  // buffer and the head quant type is supported; otherwise the generic MatVec
  // path below handles E > 2048 cleanly.
  if (fusedLmHead) {
    pushSpec('lm_head', buildLmHeadWgsl(TY_KIND[manifest.lm_head.ty] || 'f32', mmOpts));
    pushSpec('penalty_tokens', WGSL_PENALTY_TOKENS);
    pushSpec('topk_cand', WGSL_TOPK_CAND);
    pushSpec('greedy_argmax', WGSL_GREEDY_ARGMAX);
  }

  // Tied-embedding GPU lookup: when the embedding tensor shares the lm_head
  // byte offset the already-uploaded lm_head chunk buffers hold the exact
  // quantized embedding rows.
  const embedLookupKind = (() => {
    const emb = manifest.embed;
    const hd = manifest.lm_head;
    if (!emb || !hd) return null;
    if (emb.off !== hd.off) return null;
    if (emb.rows !== hd.rows || emb.cols !== hd.cols || emb.cols !== E) return null;
    // Task 6335: only take the GPU lookup when the shader's block tiling covers
    // E exactly; otherwise fall back to the WASM embedding row (the fused lm_head
    // makes the same call via lmHeadFusedSupported, so the two tied fast paths
    // never disagree about a non-block-aligned E).
    if (!embedLookupSupported({ E, ty: emb.ty })) return null;
    return TY_KIND[emb.ty] || null;
  })();
  if (embedLookupKind) pushSpec('embed_lookup', buildEmbedLookupWgsl(embedLookupKind));
  // Task 6620: fused embed_lookup + layer-0 attn_norm. Compiled only when the
  // tied-embedding lookup is active, the row fits the fixed workgroup staging
  // budget, and the test/diagnostic escape hatch is off.
  const embedNormKind =
    embedLookupKind && !disableFusedEmbedNorm && embedNormSupported({ E, ty: manifest.embed.ty })
      ? embedLookupKind
      : null;
  if (embedNormKind) pushSpec('embed_norm', buildEmbedNormWgsl(embedNormKind));

  // Verify / full-logits-only tail kernels. With the fused head active the
  // normal M == 1 decode path never touches them (it uses penalty_tokens +
  // topk_cand), so they are compiled lazily on the first fullLogits/verify
  // request. Without the fused head they are the regular decode tail and stay
  // eager.
  const lazySpecs = new Map();
  const defineLazy = (label, code, cacheKey) => {
    lazySpecs.set(label, { label, code, cacheKey: cacheKey != null ? cacheKey : code });
  };
  if (fusedLmHead) {
    defineLazy('rep_penalty', WGSL_REPEAT_PENALTY);
    defineLazy('topk', WGSL_TOPK_REDUCE);
  } else {
    pushSpec('rep_penalty', WGSL_REPEAT_PENALTY);
    pushSpec('topk', WGSL_TOPK_REDUCE);
  }

  const nowMs =
    typeof performance !== 'undefined' && typeof performance.now === 'function'
      ? () => performance.now()
      : () => Date.now();

  // Kick every eager compute pipeline off *before* allocating the scratch/state
  // buffers below, so driver-side shader compilation runs concurrently with the
  // CPU-side createBuffer + uniform-staging work instead of serialising after
  // it. `compilePipelines` creates every shader module and issues every
  // `createComputePipelineAsync` synchronously, then joins them with one
  // `Promise.all`, so the driver compiles all shaders in parallel.
  //
  // Task 6305: the promise is no longer joined before the layer weight uploads.
  // The upload phase below streams 500 MB - 1.1 GB of tensors while the driver
  // compiles the shaders on its own worker threads, and the join only happens
  // right before the first bind group (which needs each pipeline's layout).
  // Task 6530: one module/layout cache for this engine's whole lifetime. The
  // eager wave below and every later lazy wave share it, so a WGSL source that
  // two pipeline specs happen to share is compiled once, and each pipeline's
  // group-0 layout is fetched from the driver once. `destroy()` clears it.
  const compilePromise = compilePipelines(device, eagerSpecs, { cache: pipelineCache });
  // The join happens after the upload phase; if an upload throws first the
  // compile rejection must not surface as an unhandled rejection.
  compilePromise.catch(() => {});

  device.pushErrorScope('validation');

  function assertSupportedTy(w, name) {
    if (!pipes.mv[w.ty]) {
      throw new Error(`Unsupported WebGPU quant type ${w.ty} for tensor ${name}`);
    }
  }

  // Single consolidated telemetry buffer: topIds | topVals | layerRms packed into
  // one storage buffer so a whole decode token is read back with 1 copy + 1 map.
  // Task 6550: the multi-row verify layout is `ids | vals` per position (see
  // VERIFY_TOPK_ROW_BYTES); TELEM_TOPK_BYTES stays the single-position block.
  const TELEM_TOPK_BYTES = VERIFY_TOPK_BLOCK_BYTES;
  const TELEM_ROW_BYTES = VERIFY_TOPK_ROW_BYTES;
  const TELEM_RMS_OFFSET = TELEM_TOPK_BYTES * 2;
  const TELEM_BYTES = TELEM_RMS_OFFSET + N_LAYER * 4;

  // ---- Allocation audit -----------------------------------------------------
  // Skip large scratch buffers when the fused/packed paths already cover every
  // layer that would otherwise consume them. A 16-byte placeholder keeps the
  // (unused) bind groups valid without paying for the full tensor. This is a
  // deterministic function of the manifest, so it is computed before any buffer
  // is created.
  const SMALL_BYTES = 16;
  // Per-layer grouped projection plan (pure): partition the input-sharing
  // projections into same-quant packed groups. `usable` marks a fused group the
  // engine can actually pack (a matching quant shader exists); a non-usable group
  // falls back to one matvec per tensor, so each of its projections needs its
  // dedicated scratch buffer.
  const projNamesFor = (ml) => (ml.kind === 'gdn' ? ['qkv', 'gate', 'beta', 'alpha'] : ['q', 'k', 'v']);
  const layerGroupedPlan = (ml, batchCap = BATCH_CAP) => {
    const specs = projNamesFor(ml).map((name) => {
      const w = ml[name];
      return { name, ty: w.ty, rows: w.rows, cols: w.cols, bytes: w.bytes };
    });
    const grouped = planGroupedProjectionFusion(specs, { batchCap, align: minAlign });
    const groups = grouped.groups.map((g) => ({ ...g, usable: g.fused && TY_KIND[g.ty] !== undefined }));
    const singleNames = new Set();
    let dispatchCount = 0;
    let anyPacked = false;
    for (const g of groups) {
      if (g.usable) {
        dispatchCount += 1;
        anyPacked = true;
      } else {
        dispatchCount += g.specs.length;
        for (const s of g.specs) singleNames.add(s.name);
      }
    }
    return { groups, singleNames, dispatchCount, anyPacked, allPacked: singleNames.size === 0 };
  };
  // Adaptive batch cap. Every token-major scratch buffer and every fused
  // projection output buffer grows linearly with the chunk size, so on a
  // memory-constrained mobile adapter we pick the largest B (16 -> 8 -> 4 -> 2 -> 1)
  // whose widest buffer still fits the smaller of maxStorageBufferBindingSize and
  // maxBufferSize. The row widths feed the pure planner; an exact per-allocation
  // guard below also accounts for the aligned region padding of fused outputs.
  const scratchRowWidths = [E, QKV_DIM, VD, QG_DIM, Q_DIM, KV_DIM, FF, cfg.ssm_nv];
  // Widest packed output row width across every usable group (each group owns a
  // separate output buffer, so groups never sum into one allocation).
  const packedRowWidths = manifest.layers.map((ml) => {
    let widest = 0;
    for (const g of layerGroupedPlan(ml, 1).groups) {
      if (g.usable) widest = Math.max(widest, g.plan.rowsTotal);
    }
    return widest;
  });
  const memCap = Math.min(
    adapter.limits.maxStorageBufferBindingSize || 134217728,
    adapter.limits.maxBufferSize || 268435456,
  );
  let BATCH_CAP = computePrefillBatchCap(adapter.limits, scratchRowWidths.concat(packedRowWidths));
  // Honour the caller's mobile cap before the memory guard below: the adapter
  // may allow B=16 but iPhone Safari's Jetsam budget does not.
  if (requestedMaxBatchCap) BATCH_CAP = Math.min(BATCH_CAP, requestedMaxBatchCap);
  const widestBufferAt = (B) => {
    let widest = 0;
    for (const w of scratchRowWidths) widest = Math.max(widest, pad4(B * w * 4));
    for (const ml of manifest.layers) {
      for (const g of layerGroupedPlan(ml, B).groups) {
        if (g.usable) widest = Math.max(widest, pad4(g.outBytes));
      }
    }
    return widest;
  };
  while (BATCH_CAP > 1 && widestBufferAt(BATCH_CAP) > memCap) BATCH_CAP = Math.floor(BATCH_CAP / 2);
  const layerPlans = manifest.layers.map((ml) => {
    const gp = layerGroupedPlan(ml);
    return {
      ffnFused: ml.ffn_gate.ty === ml.ffn_up.ty && TY_KIND[ml.ffn_gate.ty] !== undefined,
      projAllPacked: gp.allPacked,
      projDispatchCount: gp.dispatchCount,
      gp,
    };
  });
  // Task 6520: prefill-side view of the same grouped projection plan. The M > 1
  // prefill chunk walks `l.projOps`, which are exactly the packed multi-output
  // dispatches built here from the four-entry region table. A layer whose
  // input-sharing projections all share one quant kind collapses its q/k/v (or
  // GDN qkv/gate/beta/alpha) prefill into ONE `packed_mm_*` dispatch that stages
  // each `xs_tile` once and reuses it across every packed region, instead of one
  // MatMul dispatch per projection. Counted once here so `capabilities` and
  // getOptimizationReport() can surface the prefill fusion without re-planning.
  const prefillPacked = (() => {
    let packedLayers = 0;
    let singleDispatchLayers = 0;
    let packedDispatches = 0;
    let separateDispatches = 0;
    let maxRegionsUsed = 0;
    for (const p of layerPlans) {
      const gp = p.gp;
      separateDispatches += gp.groups.reduce((a, g) => a + g.specs.length, 0);
      packedDispatches += gp.dispatchCount;
      let anyPacked = false;
      for (const g of gp.groups) {
        if (!g.usable) continue;
        anyPacked = true;
        if (g.plan) maxRegionsUsed = Math.max(maxRegionsUsed, g.plan.regions.length);
      }
      if (anyPacked) packedLayers += 1;
      // A single usable group holding every projection of the layer means the
      // whole projection set is one dispatch (all regions share one xs_tile).
      if (gp.groups.length === 1 && gp.groups[0].usable && gp.dispatchCount === 1) singleDispatchLayers += 1;
    }
    return {
      packedLayers,
      singleDispatchLayers,
      packedDispatches,
      separateDispatches,
      savedDispatches: separateDispatches - packedDispatches,
      maxRegionsUsed,
    };
  })();
  const gdnIdx = [];
  const fullIdx = [];
  manifest.layers.forEach((ml, i) => (ml.kind === 'gdn' ? gdnIdx : fullIdx).push(i));
  const allFfnFused = layerPlans.every((p) => p.ffnFused);
  const allGdnPacked = gdnIdx.every((i) => layerPlans[i].projAllPacked);
  const allFullPacked = fullIdx.every((i) => layerPlans[i].projAllPacked);
  // Which projection scratch buffers must stay full-sized: any projection that a
  // layer runs as a standalone matvec (a non-usable group or a lone quant type).
  const gdnNeed = { qkv: false, gate: false, beta: false, alpha: false };
  const fullNeed = { q: false, k: false, v: false };
  manifest.layers.forEach((ml, i) => {
    const need = ml.kind === 'gdn' ? gdnNeed : fullNeed;
    for (const n of layerPlans[i].gp.singleNames) need[n] = true;
  });
  const small = () => createZeroStorage(SMALL_BYTES);

  // Shared GPU scratch buffers (token-major layout [M, width]).
  //
  // Buffers that are only ever consumed by one layer *kind* are replaced by a
  // 16-byte placeholder when no layer of that kind exists. `qg` is the raw-q
  // staging buffer for the *unpacked* full-attention fallback; when every full
  // layer uses the packed q+k+v projection it is never read, so it too becomes a
  // placeholder (it was previously allocated at full size even when dead).
  const scratch = {
    x: createZeroStorage(BATCH_CAP * E * 4),
    xn: createZeroStorage(BATCH_CAP * E * 4),
    attnOut: createZeroStorage(BATCH_CAP * E * 4),
    qkv: gdnIdx.length && gdnNeed.qkv ? createZeroStorage(BATCH_CAP * QKV_DIM * 4) : small(),
    convOut: gdnIdx.length ? createZeroStorage(BATCH_CAP * QKV_DIM * 4) : small(),
    z: gdnIdx.length && gdnNeed.gate ? createZeroStorage(BATCH_CAP * VD * 4) : small(),
    alpha: gdnIdx.length && gdnNeed.alpha ? createZeroStorage(BATCH_CAP * cfg.ssm_nv * 4) : small(),
    beta: gdnIdx.length && gdnNeed.beta ? createZeroStorage(BATCH_CAP * cfg.ssm_nv * 4) : small(),
    gdnY: gdnIdx.length ? createZeroStorage(BATCH_CAP * VD * 4) : small(),
    qg: fullIdx.length && fullNeed.q ? createZeroStorage(BATCH_CAP * QG_DIM * 4) : small(),
    // fullPrep writes q_out and fullAttn reads q even when the q/k/v input
    // projections are packed, so q must always be full-sized (not gated by
    // !allFullPacked).
    q: fullIdx.length ? createZeroStorage(BATCH_CAP * Q_DIM * 4) : small(),
    k: fullIdx.length && fullNeed.k ? createZeroStorage(BATCH_CAP * KV_DIM * 4) : small(),
    v: fullIdx.length && fullNeed.v ? createZeroStorage(BATCH_CAP * KV_DIM * 4) : small(),
    att: fullIdx.length ? createZeroStorage(BATCH_CAP * Q_DIM * 4) : small(),
    // Task 6525: long-context split-K decode scratch. `splitKStats` holds
    // (pmax, psum) per (kv head, tile, split, slot); `splitKPacc` holds the
    // per-split weighted-V accumulator (dh per slot). Both are sized once at init
    // and reused every token, so a decode step allocates no GPUBuffer.
    splitKStats: splitKUsable ? createZeroStorage(splitKStatsLen * 4) : null,
    splitKPacc: splitKUsable ? createZeroStorage(splitKPaccLen * 4) : null,
    ffnGate: createZeroStorage(BATCH_CAP * FF * 4),
    ffnUp: allFfnFused ? small() : createZeroStorage(BATCH_CAP * FF * 4),
    ffnOut: createZeroStorage(BATCH_CAP * E * 4),
    logitX: createZeroStorage(E * 4),
    logitXn: createZeroStorage(E * 4),
    logits: fusedLmHead ? small() : createZeroStorage(VOCAB * 4),
    controls: createZeroStorage(N_LAYER * 4 * 4),
    refusalDirs: createZeroStorage(N_LAYER * E * 4),
    telemetry: createZeroStorage(TELEM_BYTES),
    captureBuf: createZeroStorage(N_LAYER * E * 4),
    historyBuf: createZeroStorage(cfg.max_ctx * 4),
  };

  // ---- Scratch compaction (aliasing) ---------------------------------------
  // `attnOut` and `ffnOut` are the same size (BATCH_CAP * E f32) and their
  // lifetimes are strictly disjoint inside every layer:
  //   attnOut: written by the attention output projection, read once by
  //            resAddNorm (which immediately folds it into `x` and refreshes
  //            `xn`), then dead.
  //   ffnOut:  first written by ffnDown (after the FFN phase), read once by
  //            resPost, then dead.
  // No bind group ever references both, and no dispatch reads one while writing
  // the other, so aliasing them cannot create a read+read_write binding overlap
  // (see the mock-WebGPU aliasing validator in the test suite). Saves
  // BATCH_CAP * E * 4 bytes of peak scratch VRAM (bigger at B=16).
  if (!disableScratchAliasing) {
    scratch.ffnOut = scratch.attnOut;
  }

  // Single consolidated readback staging buffer (1 mapAsync per token).
  const readback = {
    combined: allocBuffer({
      size: Math.max(16, pad4(TELEM_BYTES)),
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    }),
    capture: allocBuffer({ size: N_LAYER * E * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
  };
  readbackBuffers.add(readback.combined);
  readbackBuffers.add(readback.capture);

  // Shared per-chunk uniforms.
  const batchU = createUniformU32(new Uint32Array([1, 0, 0, 0]));       // [M, 0,0,0]
  const logitBatchU = createUniformU32(new Uint32Array([1, 0, 0, 0]));  // always M=1
  const postFlagsU = createUniformU32(new Uint32Array([0, 0, 1, 0]));   // [refusal, capture, M, 0]
  const swigluU = createUniformU32(new Uint32Array([FF, 0, 0, 0]));     // n = M*FF
  const convU = createUniformU32(new Uint32Array([QKV_DIM, cfg.ssm_d_conv, 1, 0]));
  const gdnUArr = new ArrayBuffer(32);
  const gdnU32 = new Uint32Array(gdnUArr);
  gdnU32[0] = cfg.ssm_nk;
  gdnU32[1] = cfg.ssm_nv;
  gdnU32[2] = cfg.ssm_dk;
  gdnU32[3] = cfg.ssm_dv;
  new Float32Array(gdnUArr)[4] = cfg.rms_eps;
  gdnU32[5] = 1;
  const gdnU = createUniformU32(gdnU32);

  // Dynamic uniforms updated per chunk / token position.
  // Task 6485: one shared per-step header (48 B). full_prep binds the first 32 B
  // as its params uniform, full_attn the first 32 B, and penalty_tokens /
  // embed_lookup the first 16 B. Task 6660 splits the upload: the static dims
  // tail is written once at init and each encode step refreshes only the 16 B
  // dynamic prefix (base_pos / hist_len / token / pad).
  const stepHdrU = allocBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  // Task 6660: the header's tail (pad word + the static model dims, words 3..11)
  // is immutable for a given engine, so upload the full 48 B exactly ONCE here.
  // The steady encode then refreshes only the 16 B dynamic prefix (base_pos /
  // hist_len / token / pad), so a decode token uploads 16 B instead of 48 B with
  // zero extra VRAM and no extra binding.
  {
    const hdr = new Uint32Array(12);
    hdr[3] = 0;
    hdr[4] = cfg.n_head;
    hdr[5] = cfg.n_kv_head;
    hdr[6] = cfg.head_dim;
    hdr[7] = cfg.n_rot;
    hdr[8] = cfg.max_ctx;
    new Float32Array(hdr.buffer)[9] = cfg.rope_theta;
    new Float32Array(hdr.buffer)[10] = cfg.rms_eps;
    hdr[11] = 0;
    device.queue.writeBuffer(stepHdrU, 0, hdr);
  }
  // Batched prefill attention params: n_head, n_kv_head, dh, base_pos, m + padding.
  const fullAttnBatchU = allocBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const repPenU = allocBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  uniformBuffers.add(stepHdrU);
  uniformBuffers.add(fullAttnBatchU);
  uniformBuffers.add(repPenU);
  const topkU = createUniformU32(new Uint32Array([VOCAB, TOPK_GROUPS, 0, 0]));

  // Pre-allocated per-token host scratch: no ArrayBuffer/TypedArray allocation in
  // the decode loop. Uniform payloads are overwritten in place each step.
  const tokenViews = {
    fpArr: new ArrayBuffer(32),
    rpArr: new ArrayBuffer(16),
    gdnArr: new ArrayBuffer(32),
    batch: new Uint32Array(4),
    swiglu: new Uint32Array(4),
    conv: new Uint32Array(4),
    fullAttn: new Uint32Array(4),
    fullAttnBatch: new Uint32Array(8),
    postFlags: new Uint32Array(4),
    singleTok: new Uint32Array(1),
    lmhF32: new Float32Array(1),
    historyDelta: new Uint32Array(cfg.max_ctx),
    stepArr: new ArrayBuffer(48),
  };
  tokenViews.fpU32 = new Uint32Array(tokenViews.fpArr);
  tokenViews.fpF32 = new Float32Array(tokenViews.fpArr);
  tokenViews.rpU32 = new Uint32Array(tokenViews.rpArr);
  tokenViews.rpF32 = new Float32Array(tokenViews.rpArr);
  tokenViews.gdnU32 = new Uint32Array(tokenViews.gdnArr);
  tokenViews.gdnF32 = new Float32Array(tokenViews.gdnArr);
  tokenViews.step = new Uint32Array(tokenViews.stepArr);
  const historyUpload = new HistoryUploader(cfg.max_ctx);
  // Task 6590: reusable repeat-penalty history plan object, so the steady decode
  // path allocates nothing in HistoryUploader.plan().
  const rpPlanScratch = { mode: 'none', histStart: 0, count: 0, bufferOffset: 0, histLen: 0 };
  // ---- Per-decode uniform write coalescing (task 6215) ----------------------
  // A steady single-token decode only changes a handful of uniform words (token
  // id / position / history length). Everything else (M, static model params,
  // needle/refusal flags, fused-head penalty) is bit-identical token to token,
  // yet each redundant queue.writeBuffer crosses the JS -> IPC -> driver
  // boundary. Track the last uploaded bytes per uniform buffer and skip an
  // unchanged write. Cache is invalidated wholesale whenever M changes or the
  // controls/state are reset, so a skipped write can never leave stale data.
  const perfStats = { writeBufferCalls: 0, skippedWriteBufferCalls: 0, stepHeaderWriteCalls: 0, computePasses: 0, setPipelineCalls: 0, setPipelineSkipped: 0, setBindGroupCalls: 0, setBindGroupSkipped: 0, initUploadMs: 0, initCompileWaitMs: 0,
    // Task 6330: multi-turn prefix reuse + delta-only repeat-penalty history
    // upload accounting. `prefixReuseHits` counts turns that continued an exact
    // GPU prefix (reuseLen > 0), `prefixTokensSkipped` sums the tokens that were
    // NOT re-prefilled, and `historyBytesUploaded` is the exact byte count of
    // every queue.writeBuffer into the repeat-penalty history buffer (a steady
    // decode token must contribute exactly 4).
    prefixReuseHits: 0, prefixTokensSkipped: 0, historyBytesUploaded: 0,
    // Task 6345: largest single slice requested through `readTensorBytes`
    // (0 when the default WASM-memory upload path is used) and the number of
    // quantized tensors that had to fall back to WASM memory even though a
    // streaming source was supplied (must stay 0 for a fully streamed init).
    peakUploadSliceBytes: 0, streamingFallbackReads: 0,
    // Task 6355: coalesced streaming-read telemetry. streamingTensorCount is the
    // number of distinct tensor spans the streaming init had to fetch, and
    // streamingReadCalls is the number of actual `readTensorBytes` round-trips
    // issued -- small adjacent tensors are served from shared 2 MiB windows, so
    // readCalls stays far below tensorCount on a norm/bias-heavy model.
    streamingReadCalls: 0, streamingTensorCount: 0,
    // Task 6360: exact stochastic speculative verification telemetry. Proposed
    // counts every draft token offered to the verifier, Accepted the ones that
    // survived rejection sampling, and Rollbacks the verify passes whose fed
    // prefix exceeded the committed prefix (GDN checkpoint restore + replay).
    specDraftProposed: 0, specDraftAccepted: 0, specRollbacks: 0,
    // Task 6375: batched GPU state reset telemetry. resetClearCalls counts
    // resetState() invocations, resetClearBuffers the state buffers zeroed,
    // resetClearWriteBufferCalls the fallback writeBuffer calls (0 when the
    // adapter's clearBuffer path is used), and resetClearFallbacks the resets
    // that had to take the reusable-zero-chunk fallback.
    resetClearCalls: 0, resetClearBuffers: 0, resetClearWriteBufferCalls: 0, resetClearFallbacks: 0,
    // Task 6445: total GPUBindGroups created (init + lazy verify/fullLogits
    // bake). Steady-state decode and prefill reuse them, so this stays flat
    // during generation -- see createBg().
    // Task 6530: shader-module / bind-group-layout cache telemetry. `*Creates`
    // count real driver calls (module compiles, layout resolves); `*CacheHits`
    // count reuse. Both are lifetime counters (not reset per encode) so a leak
    // audit can compare them against the live cache size after destroy().
    shaderModuleCreates: 0, shaderModuleCacheHits: 0,
    bindGroupLayoutCreates: 0, bindGroupLayoutCacheHits: 0,
    bindGroupCreates: 0,
    // Task 6565: flat-plan walk + readback-view-cache micro-overhead telemetry.
    // `flatPlanDispatches` counts the dispatches issued by the frozen flat walks
    // (decode + prefill), and `mappedViewAllocs` counts how many typed-array
    // window views the readback path had to create. A steady decode token adds
    // exactly `flatDecodeWalk.dispatchCount` dispatches and ZERO views once the
    // mapped range is cached (see readTopAndRms / readGreedyToken).
    flatPlanDispatches: 0, mappedViewAllocs: 0,
    // Task 6590: count of readback result objects allocated by the steady decode
    // path. The engine passes a reusable `out` object per call site, so a steady
    // token contributes ZERO (asserted by the JS suite). A non-zero delta means a
    // caller fell back to the allocating form.
    readbackResultAllocs: 0 };
  const uniformWriteCache = new Map();
  let lastEncodeM = -1;
  function invalidateUniformCache() { uniformWriteCache.clear(); }
  function writeUniformCached(buf, data, offset = 0) {
    const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const ent = uniformWriteCache.get(buf);
    if (!disableUniformCoalescing && ent && ent.offset === offset && ent.len === bytes.length) {
      let same = true;
      for (let i = 0; i < bytes.length; i++) {
        if (ent.snap[i] !== bytes[i]) { same = false; break; }
      }
      if (same) { perfStats.skippedWriteBufferCalls += 1; return false; }
      ent.snap.set(bytes);
    } else {
      uniformWriteCache.set(buf, { offset, len: bytes.length, snap: bytes.slice() });
    }
    device.queue.writeBuffer(buf, offset, data);
    perfStats.writeBufferCalls += 1;
    return true;
  }
  // Unconditional write for payloads that always change (token ids, history).
  function writeUniformDirect(buf, offset, data, dataOffset, size) {
    if (size === undefined) device.queue.writeBuffer(buf, offset, data);
    else device.queue.writeBuffer(buf, offset, data, dataOffset, size);
    perfStats.writeBufferCalls += 1;
  }
  function resetPerfStats() {
    perfStats.writeBufferCalls = 0;
    perfStats.skippedWriteBufferCalls = 0;
    perfStats.stepHeaderWriteCalls = 0;
    perfStats.computePasses = 0;
    // Task 6320: flat decode plan pipeline-set telemetry.
    perfStats.setPipelineCalls = 0;
    perfStats.setPipelineSkipped = 0;
    // Task 6430: flat plan group-0 bind-group telemetry.
    perfStats.setBindGroupCalls = 0;
    perfStats.setBindGroupSkipped = 0;
    // Task 6565: flat-plan dispatch total for the per-token budget audit.
    perfStats.flatPlanDispatches = 0;
    // Task 6330: prefix reuse + history-upload byte telemetry.
    perfStats.prefixReuseHits = 0;
    perfStats.prefixTokensSkipped = 0;
    perfStats.historyBytesUploaded = 0;
    // Task 6360: speculative verification counters.
    perfStats.specDraftProposed = 0;
    perfStats.specDraftAccepted = 0;
    perfStats.specRollbacks = 0;
    // Task 6375: batched state-reset telemetry.
    perfStats.resetClearCalls = 0;
    perfStats.resetClearBuffers = 0;
    perfStats.resetClearWriteBufferCalls = 0;
    perfStats.resetClearFallbacks = 0;
    // NOTE (task 6445): bindGroupCreates is a lifetime allocation counter and is
    // deliberately NOT reset here -- resetPerfStats() clears per-encode telemetry,
    // while bind groups are baked once for the engine's whole lifetime.
  }
  // Reused readback destinations (no per-token .slice() allocation).
  const telemetryOut = {
    ids: new Uint32Array(TOPK_TOTAL),
    vals: new Float32Array(TOPK_TOTAL),
    rms: new Float32Array(N_LAYER),
  };
  // Views over the mapped telemetry range. WebGPU returns the SAME ArrayBuffer
  // for every mapAsync of one buffer, so the typed-array views are created once
  // and reused across tokens instead of per readback. Task 6565: the fixed-length
  // candidate / RMS / greedy windows are cached here too, so a steady decode
  // token copies its telemetry with ZERO typed-array allocation (the previous
  // path allocated three `subarray` views per token, one for greedy).
  let mappedViewCache = null;
  function getMappedViews(ab) {
    let views = mappedViewCache;
    if (!views || views.ab !== ab) {
      views = {
        ab,
        u32: new Uint32Array(ab),
        f32: new Float32Array(ab),
        ids: new Uint32Array(ab, 0, TOPK_TOTAL),
        vals: new Float32Array(ab, TOPK_TOTAL * 4, TOPK_TOTAL),
        rms: new Float32Array(ab, TOPK_TOTAL * 8, N_LAYER),
        greedy: new Uint32Array(ab, 0, 1),
      };
      mappedViewCache = views;
      perfStats.mappedViewAllocs += 1;
    }
    return views;
  }

  // ---- Task 6345: zero-peak-RAM streaming weight upload ----------------------
  // With `options.readTensorBytes` the prefetch pass below becomes async: each
  // quantized tensor / packed projection group / lm_head chunk is fetched as ONE
  // bounded slice, written into its GPU buffer, and the slice is dropped before
  // the next read, so the JS heap peak is one tensor (or one chunk) instead of
  // the whole 1.13 GB checkpoint. Small f32 constants (RMSNorm weights, SSM
  // a/dt/norm, QK-norm / QKV biases, conv1d) only carry a WASM pointer in the
  // manifest, so they keep the WASM read path -- they total a few hundred KiB
  // even for a 24-layer model.
  let peakUploadSliceBytes = 0;
  async function readStreamSlice(off, bytes) {
    if (!(bytes > 0)) return new Uint8Array(0);
    let data = await readTensorBytes(off, bytes);
    perfStats.streamingReadCalls += 1;
    if (data instanceof ArrayBuffer) data = new Uint8Array(data);
    else if (ArrayBuffer.isView(data)) data = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    if (!data || typeof data.byteLength !== 'number') {
      throw new Error('readTensorBytes must return a Uint8Array (or a Promise of one)');
    }
    if (data.byteLength !== bytes) {
      throw new Error(`readTensorBytes(${off}, ${bytes}) returned ${data.byteLength} bytes`);
    }
    // WebGPU writeBuffer needs a 4-byte-aligned source offset; a slice view is
    // normally already 0-aligned, so this copy only fires for exotic callers.
    if ((data.byteOffset & 3) !== 0) data = new Uint8Array(data);
    if (bytes > peakUploadSliceBytes) peakUploadSliceBytes = bytes;
    return data;
  }
  function writeStreamSlice(byteLen, data) {
    const buf = device.createBuffer({ size: Math.max(16, pad4(byteLen)), usage: PREFETCH_USAGE });
    try {
      // Task 6355: one strict 4-byte-aligned write path (pad4 length guard) for
      // every streamed tensor; unaligned tails are zero-padded into a 4-byte
      // scratch, never by mutating the caller's slice.
      writeAlignedBufferSlice(device, buf, 0, data.subarray(0, byteLen));
    } catch (err) {
      destroyQuietly(buf);
      throw err;
    }
    return buf;
  }
  async function streamPrefetchTensor(w) {
    const data = await readStreamSlice(w.off, w.bytes);
    prefetchedPush(prefetchKeyBytes(w.off, w.bytes), writeStreamSlice(w.bytes, data));
  }
  // Mirrors the synchronous prefetch enumeration exactly (same keys), so every
  // upload site in the resource build finds its parked buffer. A rejected
  // readTensorBytes aborts init with every buffer created so far destroyed.
  //
  // Task 6355: the per-tensor reads go through a coalesced reader. Small
  // adjacent spans (norms / biases / packed-group members) share one bounded
  // read window, so a norm-heavy checkpoint issues tens of reads instead of
  // hundreds; a multi-MiB projection keeps its own window, so the streaming
  // peak is unchanged. The lm_head chunks deliberately stay on the direct
  // per-chunk path: they are already bounded to the storage-binding limit and
  // merging them would weaken that per-chunk memory bound.
  async function streamPrefetchWeights() {
    try {
      const jobs = [];
      const spans = [];
      const addTensor = (key, w) => {
        jobs.push({ kind: 'tensor', key, spanIndex: spans.length, bytes: w.bytes });
        spans.push({ off: w.off, bytes: w.bytes });
      };
      // f32 constants live in WASM linear memory (no file offset), so they keep
      // the synchronous prefetch path. They are queued as jobs (not executed in
      // pass 1) so GPU buffers are still created in the exact original order.
      const addF32 = (ptr, count) => {
        jobs.push({ kind: 'f32', key: prefetchKeyF32(ptr, count), ptr, count });
      };
      const addPackedF32 = (key, packed) => {
        jobs.push({ kind: 'packedF32', key, packed });
      };
      for (let li = 0; li < N_LAYER; li++) {
        const ml = manifest.layers[li];
        const gp = layerPlans[li].gp;
        for (const g of gp.groups) {
          if (g.usable) {
            const groupSpecs = g.specs.map((m) => ({ name: m.name, w: ml[m.name] }));
            const key = packedWeightKey(groupSpecs, g.plan);
            const spanStart = spans.length;
            for (const s of groupSpecs) spans.push({ off: s.w.off, bytes: s.w.bytes });
            jobs.push({
              kind: 'packed',
              key: prefetchKeyPacked(key),
              spanStart,
              count: groupSpecs.length,
              totalBytes: g.plan.totalWeightBytes,
            });
          } else {
            for (const m of g.specs) addTensor(prefetchKeyBytes(ml[m.name].off, ml[m.name].bytes), ml[m.name]);
          }
        }
        for (const w of [ml.ffn_gate, ml.ffn_up, ml.ffn_down]) addTensor(prefetchKeyBytes(w.off, w.bytes), w);
        addF32(ml.attn_norm_ptr, E);
        addF32(ml.post_norm_ptr, E);
        if (ml.kind === 'gdn') {
          addTensor(prefetchKeyBytes(ml.out.off, ml.out.bytes), ml.out);
          const convCount = QKV_DIM * cfg.ssm_d_conv;
          const ssmBaseLen = cfg.ssm_nv * 2 + cfg.ssm_dv;
          // Task 6465: on the fused conv+step path the conv weights are appended
          // to the ssm_const packed buffer (one binding), so mirror that exact
          // layout here; the separate conv1d f32 prefetch is skipped.
          const ssmPacked = new Float32Array(ssmBaseLen + (gdnFusedConvStep ? convCount : 0));
          ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_a_ptr, cfg.ssm_nv), 0);
          ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_dt_ptr, cfg.ssm_nv), cfg.ssm_nv);
          ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_norm_ptr, cfg.ssm_dv), cfg.ssm_nv * 2);
          if (gdnFusedConvStep) {
            ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.conv1d_ptr, convCount), ssmBaseLen);
          } else {
            addF32(ml.conv1d_ptr, convCount);
          }
          addPackedF32(prefetchKeyPacked(`ssm:${li}`), ssmPacked);
        } else {
          addTensor(prefetchKeyBytes(ml.o.off, ml.o.bytes), ml.o);
          let auxPacked;
          if (hasQkNorm) {
            auxPacked = new Float32Array(cfg.head_dim * 2);
            auxPacked.set(new Float32Array(wasm.memory.buffer, ml.q_norm_ptr, cfg.head_dim), 0);
            auxPacked.set(new Float32Array(wasm.memory.buffer, ml.k_norm_ptr, cfg.head_dim), cfg.head_dim);
          } else {
            const qBiasLen = cfg.n_head * cfg.head_dim;
            auxPacked = new Float32Array(qBiasLen + KV_DIM * 2);
            if (ml.q_bias_ptr) auxPacked.set(new Float32Array(wasm.memory.buffer, ml.q_bias_ptr, qBiasLen), 0);
            if (ml.k_bias_ptr) auxPacked.set(new Float32Array(wasm.memory.buffer, ml.k_bias_ptr, KV_DIM), qBiasLen);
            if (ml.v_bias_ptr) auxPacked.set(new Float32Array(wasm.memory.buffer, ml.v_bias_ptr, KV_DIM), qBiasLen + KV_DIM);
          }
          addPackedF32(prefetchKeyPacked(`aux:${li}`), auxPacked);
        }
      }
      // lm_head chunks: one bounded read per chunk, sliced strictly
      // [chunkByteOff, chunkByteOff + chunkByteLen) -- never the whole head.
      const headW = manifest.lm_head;
      const headRowBytes = headW.bytes / headW.rows;
      const streamChunks = planHeadChunks(headW.rows, headRowBytes, {
        maxStorageBufferBindingSize: maxStorage,
        maxBufferSize: maxBuf,
      });
      const headSpans = streamChunks.map((c) => ({ off: headW.off + c.rowStart * headRowBytes, bytes: c.bytes }));

      perfStats.streamingTensorCount = spans.length + headSpans.length;
      const reader = createCoalescedTensorReader(readTensorBytes, spans);
      try {
        for (const job of jobs) {
          if (job.kind === 'tensor') {
            const view = await reader.read(job.spanIndex);
            prefetchedPush(job.key, writeStreamSlice(job.bytes, view));
          } else if (job.kind === 'packed') {
            const packed = new Uint8Array(pad4(job.totalBytes));
            let off = 0;
            for (let k = 0; k < job.count; k++) {
              const view = await reader.read(job.spanStart + k);
              packed.set(view, off);
              off += view.byteLength;
            }
            prefetchedPush(job.key, writeStreamSlice(job.totalBytes, packed));
          } else if (job.kind === 'f32') {
            prefetchedPush(job.key, prefetchF32Buffer(job.ptr, job.count));
          } else if (job.kind === 'packedF32') {
            prefetchedPush(job.key, prefetchPackedBuffer(job.packed));
          }
        }
      } finally {
        // Drop the last resident window before the (small) lm_head reads.
        reader.release();
      }
      perfStats.streamingReadCalls += reader.stats.readCalls;
      if (reader.stats.peakWindowBytes > peakUploadSliceBytes) peakUploadSliceBytes = reader.stats.peakWindowBytes;
      for (const hs of headSpans) await streamPrefetchTensor(hs);
      // output_norm is uploaded twice (logitX and, with the fused head, x).
      prefetchedPush(prefetchKeyF32(manifest.output_norm_ptr, E), prefetchF32Buffer(manifest.output_norm_ptr, E));
      if (fusedLmHead) {
        prefetchedPush(prefetchKeyF32(manifest.output_norm_ptr, E), prefetchF32Buffer(manifest.output_norm_ptr, E));
      }
    } catch (err) {
      destroyPartialInit();
      throw err;
    }
  }

  // ---- Task 6305: stream every weight while the shaders compile --------------
  // The eager compile was launched before the scratch allocation above; the
  // 500 MB - 1.1 GB of layer / lm_head tensors are uploaded here, before the
  // join, so the driver's shader compilation and the DMA upload overlap. The
  // enumeration below mirrors exactly what the resource build consumes (packed
  // groups bind one concatenated buffer; every other projection binds its own
  // tensor), so no prefetched buffer is ever left unclaimed.
  const initUploadStartMs = nowMs();
  if (streamingWeightUpload) {
    // Task 6345: stream each tensor straight from the caller's byte source (one
    // bounded slice at a time) instead of slicing WASM linear memory. Still runs
    // before the pipeline-compile join, so the async compile overlaps the upload.
    await streamPrefetchWeights();
  } else if (!disableInitOverlap) {
    guardedUpload(() => {
      for (let li = 0; li < N_LAYER; li++) {
        const ml = manifest.layers[li];
        const gp = layerPlans[li].gp;
        for (const g of gp.groups) {
          if (g.usable) {
            const groupSpecs = g.specs.map((m) => ({ name: m.name, w: ml[m.name] }));
            const key = packedWeightKey(groupSpecs, g.plan);
            const packed = buildPackedWeightBytes(groupSpecs, g.plan);
            prefetchedPush(
              prefetchKeyPacked(key),
              prefetchCreate({ size: Math.max(16, pad4(packed.byteLength)), usage: PREFETCH_USAGE }, (buf) =>
                device.queue.writeBuffer(buf, 0, packed),
              ),
            );
          } else {
            for (const m of g.specs) {
              const w = ml[m.name];
              prefetchTensor(w.off, w.bytes);
            }
          }
        }
        // FFN: the fused SwiGLU op and the two-matvec fallback both stream the
        // gate and up tensors as separate buffers.
        for (const w of [ml.ffn_gate, ml.ffn_up, ml.ffn_down]) prefetchTensor(w.off, w.bytes);
        prefetchedPush(prefetchKeyF32(ml.attn_norm_ptr, E), prefetchF32Buffer(ml.attn_norm_ptr, E));
        prefetchedPush(prefetchKeyF32(ml.post_norm_ptr, E), prefetchF32Buffer(ml.post_norm_ptr, E));
        if (ml.kind === 'gdn') {
          prefetchTensor(ml.out.off, ml.out.bytes);
          const convCount = QKV_DIM * cfg.ssm_d_conv;
          const ssmBaseLen = cfg.ssm_nv * 2 + cfg.ssm_dv;
          // Task 6465: fused conv+step appends the conv weights into the ssm_const
          // packed buffer, so the separate conv1d f32 prefetch is skipped.
          const ssmPacked = new Float32Array(ssmBaseLen + (gdnFusedConvStep ? convCount : 0));
          ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_a_ptr, cfg.ssm_nv), 0);
          ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_dt_ptr, cfg.ssm_nv), cfg.ssm_nv);
          ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_norm_ptr, cfg.ssm_dv), cfg.ssm_nv * 2);
          if (gdnFusedConvStep) {
            ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.conv1d_ptr, convCount), ssmBaseLen);
          } else {
            prefetchedPush(prefetchKeyF32(ml.conv1d_ptr, convCount), prefetchF32Buffer(ml.conv1d_ptr, convCount));
          }
          prefetchedPush(prefetchKeyPacked(`ssm:${li}`), prefetchPackedBuffer(ssmPacked));
        } else {
          prefetchTensor(ml.o.off, ml.o.bytes);
          let auxPacked;
          if (hasQkNorm) {
            auxPacked = new Float32Array(cfg.head_dim * 2);
            auxPacked.set(new Float32Array(wasm.memory.buffer, ml.q_norm_ptr, cfg.head_dim), 0);
            auxPacked.set(new Float32Array(wasm.memory.buffer, ml.k_norm_ptr, cfg.head_dim), cfg.head_dim);
          } else {
            const qBiasLen = cfg.n_head * cfg.head_dim;
            auxPacked = new Float32Array(qBiasLen + KV_DIM * 2);
            if (ml.q_bias_ptr) auxPacked.set(new Float32Array(wasm.memory.buffer, ml.q_bias_ptr, qBiasLen), 0);
            if (ml.k_bias_ptr) auxPacked.set(new Float32Array(wasm.memory.buffer, ml.k_bias_ptr, KV_DIM), qBiasLen);
            if (ml.v_bias_ptr) auxPacked.set(new Float32Array(wasm.memory.buffer, ml.v_bias_ptr, KV_DIM), qBiasLen + KV_DIM);
          }
          prefetchedPush(prefetchKeyPacked(`aux:${li}`), prefetchPackedBuffer(auxPacked));
        }
      }
      // lm_head chunks: identical plan to the resource build below.
      const headW = manifest.lm_head;
      const headRowBytes = headW.bytes / headW.rows;
      const prefetchChunks = planHeadChunks(headW.rows, headRowBytes, {
        maxStorageBufferBindingSize: maxStorage,
        maxBufferSize: maxBuf,
      });
      for (const c of prefetchChunks) prefetchTensor(headW.off + c.rowStart * headRowBytes, c.bytes);
      // output_norm is uploaded twice (logitX and, with the fused head, x).
      prefetchedPush(prefetchKeyF32(manifest.output_norm_ptr, E), prefetchF32Buffer(manifest.output_norm_ptr, E));
      if (fusedLmHead) {
        prefetchedPush(prefetchKeyF32(manifest.output_norm_ptr, E), prefetchF32Buffer(manifest.output_norm_ptr, E));
      }
    });
  }
  perfStats.initUploadMs = Math.round((nowMs() - initUploadStartMs) * 100) / 100;
  perfStats.peakUploadSliceBytes = peakUploadSliceBytes;

  // Join the shader compilations now that every weight upload has been issued,
  // right before the first bind group (which needs each pipeline's layout) is
  // created. A failed compile (or a device lost mid-init) destroys every buffer
  // allocated so far instead of leaking partially built VRAM.
  const compileWaitStartMs = nowMs();
  let compileResult;
  try {
    compileResult = await compilePromise;
  } catch (err) {
    destroyPartialInit();
    throw err;
  }
  perfStats.initCompileWaitMs = Math.round((nowMs() - compileWaitStartMs) * 100) / 100;
  if (deviceLost) {
    destroyPartialInit();
    throw new Error('WebGPU device lost during init');
  }
  const P = compileResult.pipelines;
  // Task 6290 telemetry: how many pipelines were compiled at init (strictly
  // limited to the loaded model's quant kinds + the interactive fast paths),
  // how long that parallel compile took, and whether the async API was used.
  perfStats.pipelineCount = compileResult.pipelineCount;
  // Task 6530: record the eager wave's module-cache behaviour. `moduleCount` is
  // modules actually compiled; `moduleCacheHits` is sources served from the
  // shared cache (duplicate WGSL across two pipeline labels).
  perfStats.shaderModuleCreates += compileResult.moduleCount || 0;
  perfStats.shaderModuleCacheHits += compileResult.moduleCacheHits || 0;
  perfStats.initCompileMs = Math.round(compileResult.compileMs * 100) / 100;
  perfStats.asyncPipelineCompile = compileResult.usedAsync;
  const fusedPipes = {};
  // Single-token decode (M == 1) fused-SwiGLU pipelines: 4 rows per lane
  // (16 rows/WG), scalar accumulators. Same 6-binding layout as `fusedPipes`.
  const fusedDecPipes = {};
  // Packed multi-output projection pipelines, keyed by quant type. Used to fuse
  // the input-sharing qkv+gate+beta+alpha (GDN) and q+k+v (full attention)
  // projections into a single dispatch when they share a quant type.
  const packedPipes = {};
  // Single-token decode (M == 1) packed projection pipelines: 4 rows per lane
  // (16 rows/WG), scalar accumulators. Same 5-binding layout as `packedPipes`.
  const packedDecPipes = {};
  const pipes = {
    mv: {},
    // Single-token decode (M == 1) MatVec: 4 rows per lane, 16 rows/WG. Shares
    // the exact same 5-binding layout as `mv`, so one bind group serves both.
    mvDec: {},
    // Task 6555: small-N high-occupancy decode MatVec: 1 row per lane, 4 rows/WG,
    // same 5-binding layout as `mvDec` (bind group and buffers are shared). Only
    // compiled for the quant kinds a narrow projection actually uses.
    mvDecSmall: {},
    // Task 6455: residual-epilogue decode MatVec (extra `controls` binding) and
    // the fused residual-2 tail + RMSNorm kernel.
    mvDecRes: {},
    resPostNorm: P.res_post_norm || null,
    resPostNormPrefill: P.res_post_norm_prefill || null,
    rmsnorm: P.rmsnorm,
    gdnConv: P.gdn_conv,
    gdnStep: P.gdn_step,
    gdnStepFused: P.gdn_conv_step_fused || null,
    fullPrep: P.full_prep,
    fullAttn: P.full_attn,
    fullAttnBatch: P.full_attn_batch,
    fullAttnBatchGqa: P.full_attn_batch_gqa || null,
    fullAttnGqa: P.full_attn_gqa || null,
    fullAttnGqaSplitK: P.full_attn_gqa_splitk || null,
    fullAttnGqaSplitKCombine: P.full_attn_gqa_splitk_combine || null,
    swiglu: P.swiglu,
    resAddNorm: P.res_add_norm,
    resPost: P.res_post,
    repPenalty: P.rep_penalty || null,
    topk: P.topk || null,
  };
  // Only the quant kinds the manifest references are present here; every
  // dispatch site indexes by a manifest weight's `ty`, so a missing key would
  // have thrown at `assertSupportedTy` first.
  for (const ty of usedKindTys) {
    const k = TY_KIND[ty];
    pipes.mv[ty] = P[`mm_${k}`];
    pipes.mvDec[ty] = P[`mvdec_${k}`];
    // Task 6555: present only for the quant kinds a narrow projection uses.
    pipes.mvDecSmall[ty] = P[`mvdec_small_${k}`] || null;
    // Task 6455: only present for the quant kinds an ffn_down tensor uses.
    pipes.mvDecRes[ty] = P[`mvdec_res_${k}`] || null;
    fusedPipes[ty] = P[`fused_swiglu_${k}`];
    fusedDecPipes[ty] = P[`fsdec_${k}`];
    packedPipes[ty] = P[`packed_mm_${k}`];
    packedDecPipes[ty] = P[`pkdec_${k}`];
  }

  let lmHeadPipe = P.lm_head || null;
  let penaltyTokensPipe = P.penalty_tokens || null;
  let topkCandPipe = P.topk_cand || null;
  const greedyArgmaxPipe = P.greedy_argmax || null;
  const embedLookupPipe = P.embed_lookup || null;
  // Task 6620: fused embed_lookup + layer-0 attn_norm (null when not compiled).
  const embedNormPipe = P.embed_norm || null;

  // Task 6290: lazily compile the verify / full-logits-only tail kernels on
  // first use (they are defined as lazy only when the fused head is active).
  // Callers await this before encoding a fullLogits / generic-verify chunk;
  // repeat calls are no-ops once the pipeline is resident.
  let lazyPipelineCount = 0;
  const LAZY_PIPE_KEYS = { rep_penalty: 'repPenalty', topk: 'topk' };
  async function ensureLazyPipelines(labels) {
    const want = [];
    for (const label of labels || []) {
      const key = LAZY_PIPE_KEYS[label] || label;
      if (!lazySpecs.has(label) || pipes[key]) continue;
      want.push(lazySpecs.get(label));
    }
    if (want.length === 0) return;
    const res = await compilePipelines(device, want, { cache: pipelineCache });
    for (const spec of want) pipes[LAZY_PIPE_KEYS[spec.label] || spec.label] = res.pipelines[spec.label];
    lazyPipelineCount += res.pipelineCount;
    perfStats.lazyPipelineCount = lazyPipelineCount;
    perfStats.shaderModuleCreates += res.moduleCount || 0;
    perfStats.shaderModuleCacheHits += res.moduleCacheHits || 0;
  }

  // Task 6445: single instrumentation point for every GPUBindGroup this engine
  // creates. All of them are baked at init (or lazily on the first verify /
  // fullLogits use) and then reused by every steady-state decode token and
  // prefill chunk, so `perfStats.bindGroupCreates` must not grow during
  // generation. The tests assert the mock device's createBindGroup call count
  // delta is exactly 0 across a warm decode step; this counter is the same
  // invariant reported through getOptimizationReport().
  // Task 6530: every bind-group bake resolves its pipeline's group-0 layout
  // through this memoised accessor instead of calling `getBindGroupLayout(0)`
  // directly. The driver call happens once per pipeline; repeat bakes are hits.
  function layoutFor(pipeline) {
    if (!pipeline) return null;
    const hits = pipelineCache.layoutHits;
    const misses = pipelineCache.layoutMisses;
    const layout = pipelineCache.layoutFor(pipeline);
    if (pipelineCache.layoutMisses !== misses) perfStats.bindGroupLayoutCreates += 1;
    else if (pipelineCache.layoutHits !== hits) perfStats.bindGroupLayoutCacheHits += 1;
    return layout;
  }

  function createBg(desc) {
    perfStats.bindGroupCreates += 1;
    return device.createBindGroup(desc);
  }

  // Helper to pre-build a MatMul dispatch object (weight buffer + static uniform + bindGroup).
  function makeMatvecOp(w, xBuf, yBuf, outOffset = 0, batchBuf = batchU, name = 'w', pad = 0) {
    assertSupportedTy(w, name);
    const wBuf = uploadBytes(w.off, w.bytes);
    // Task 6455: `pad` fills MatmulParams._pad, which the residual-epilogue
    // decode kernel reads as the layer index for the per-layer control vec4.
    // The plain kernels ignore it, so one uniform serves both variants.
    const uBuf = createUniformU32(new Uint32Array([w.rows, w.cols, outOffset, pad]));
    const pipe = pipes.mv[w.ty];
    const entries = [
      { binding: 0, resource: { buffer: wBuf } },
      { binding: 1, resource: { buffer: xBuf } },
      { binding: 2, resource: { buffer: yBuf } },
      { binding: 3, resource: { buffer: uBuf } },
      { binding: 4, resource: { buffer: batchBuf } },
    ];
    const bg = createBg({ layout: layoutFor(pipe), entries });
    // Task 6555: narrow projections (< MATVEC_DEC_SMALL_N_MAX_WGS 16-row
    // workgroups) dispatch the 1-row/lane, 4-rows/WG variant instead.
    // WebGPU layout:'auto' forbids sharing a bind group across distinct pipelines,
    // so each active decode pipeline gets its own bind group from its own layout.
    const decPlan = matvecDecodePlan(w.rows);
    const decPipe = pipes.mvDec[w.ty] || null;
    const decSmallPipe = decPlan.smallN ? pipes.mvDecSmall[w.ty] || null : null;
    const decBg = decPipe && !decSmallPipe ? createBg({ layout: layoutFor(decPipe), entries }) : null;
    const decSmallBg = decSmallPipe ? createBg({ layout: layoutFor(decSmallPipe), entries }) : null;
    return {
      pipe,
      bg,
      name,
      rows: w.rows,
      wgX: matvecWgCount(w.rows),
      decPipe,
      decBg,
      decWgX: matvecDecWgCount(w.rows),
      decSmallPipe,
      decSmallBg,
      decSmallWgX: decPlan.wgCount,
      decVariant: decPlan.variant,
      wBuf,
      uBuf,
    };
  }

  // Fused ffn_gate + ffn_up + swiglu dispatch object. Both projections stream the
  // same activations once and silu(gate)*up lands directly in yBuf.
  function makeFusedSwiGLUOp(wGate, wUp, xBuf, yBuf, name = 'ffn') {
    assertSupportedTy(wGate, name + '.gate');
    assertSupportedTy(wUp, name + '.up');
    const pipe = fusedPipes[wGate.ty];
    const wGateBuf = uploadBytes(wGate.off, wGate.bytes);
    const wUpBuf = uploadBytes(wUp.off, wUp.bytes);
    const uBuf = createUniformU32(new Uint32Array([wGate.rows, wGate.cols, 0, 0]));
    const entries = [
      { binding: 0, resource: { buffer: wGateBuf } },
      { binding: 1, resource: { buffer: wUpBuf } },
      { binding: 2, resource: { buffer: xBuf } },
      { binding: 3, resource: { buffer: yBuf } },
      { binding: 4, resource: { buffer: uBuf } },
      { binding: 5, resource: { buffer: batchU } },
    ];
    const bg = createBg({ layout: layoutFor(pipe), entries });
    const decPipe = fusedDecPipes[wGate.ty] || null;
    const decBg = decPipe ? createBg({ layout: layoutFor(decPipe), entries }) : null;
    return {
      pipe,
      bg,
      wgX: Math.ceil(wGate.rows / 16),
      decPipe,
      decBg,
      decWgX: decodeFusedWgCount(wGate.rows),
    };
  }

  function makeNormOp(wPtr, xBuf, yBuf, opts = {}) {
    const wBuf = uploadF32FromWasmPtr(wPtr, E);
    const uArr = new ArrayBuffer(16);
    const u32 = new Uint32Array(uArr);
    u32[0] = E;
    new Float32Array(uArr)[1] = cfg.rms_eps;
    // Task 6310: the fused single-pass head reuses ONE norm op for decode (row 0)
    // and the final prefill tail (row M - 1), so the input row offset lives in a
    // writable uniform. All other norm ops leave it 0 and are byte-identical.
    const uBuf = createUniformU32(u32);
    const bg = createBg({
      layout: layoutFor(pipes.rmsnorm),
      entries: [
        { binding: 0, resource: { buffer: xBuf } },
        { binding: 1, resource: { buffer: wBuf } },
        { binding: 2, resource: { buffer: yBuf } },
        { binding: 3, resource: { buffer: uBuf } },
      ],
    });
    return { pipe: pipes.rmsnorm, bg, wgX: 1, uBuf, wBuf, u32: opts.dynamicRowOffset ? u32 : null };
  }

  // Task 6455: fused residual-2 tail + RMSNorm dispatch object for the
  // single-token decode path. `layer` is the layer whose post work is folded in
  // (the FFN layer that just finished). Its params uniform also carries the
  // per-token refusal / capture flags, refreshed (and coalesced) in encodeChunk.
  function makeResidualPostNormOp(wBuf, xBuf, yBuf, layer) {
    const pipe = pipes.resPostNorm;
    if (!pipe) return null;
    const uArr = new ArrayBuffer(32);
    const u32 = new Uint32Array(uArr);
    u32[0] = E;
    new Float32Array(uArr)[1] = cfg.rms_eps;
    u32[2] = layer;
    u32[3] = 0; // refusal_ready, refreshed per token in encodeChunk
    u32[4] = 0; // capture_flag, refreshed per token in encodeChunk
    const uBuf = createUniformU32(u32);
    const bg = createBg({
      layout: layoutFor(pipe),
      entries: [
        { binding: 0, resource: { buffer: xBuf } },
        { binding: 1, resource: { buffer: wBuf } },
        { binding: 2, resource: { buffer: yBuf } },
        { binding: 3, resource: { buffer: scratch.refusalDirs } },
        { binding: 4, resource: { buffer: scratch.controls } },
        { binding: 5, resource: { buffer: scratch.telemetry, offset: TELEM_RMS_OFFSET, size: N_LAYER * 4 } },
        { binding: 6, resource: { buffer: scratch.captureBuf } },
        { binding: 7, resource: { buffer: uBuf } },
      ],
    });
    const op = { pipe, bg, wgX: 1, uBuf, u32 };
    fusedNormOps.push(op);
    return op;
  }

  // Packed multi-output projection: concatenates same-quant weight tensors into
  // one GPU buffer and dispatches one matmul writing to aligned sub-ranges of a
  // single contiguous output buffer. `specs` are [{ name, w }] in region order;
  // `plan` is the pure layout from planProjectionFusion().
  function makePackedMatvecOp(specs, plan, xBuf, yBuf, name) {
    const pipe = packedPipes[plan.ty];
    if (!pipe) return null;
    // Task 6305: the packed upload buffer is normally streamed by the prefetch
    // pass while the shaders compile; take it instead of re-uploading.
    const key = packedWeightKey(specs, plan);
    let wBuf = prefetchedTake(prefetchKeyPacked(key));
    if (wBuf) {
      trackWeight(wBuf);
    } else {
      if (streamingWeightUpload) perfStats.streamingFallbackReads += 1;
      const packed = buildPackedWeightBytes(specs, plan);
      wBuf = trackWeight(device.createBuffer({
        size: Math.max(16, pad4(packed.byteLength)),
        usage: PREFETCH_USAGE,
      }));
      device.queue.writeBuffer(wBuf, 0, packed);
    }
    const uArr = new Uint32Array(16);
    uArr[0] = plan.rowsTotal;
    uArr[1] = plan.cols;
    for (let p = 0; p < 4; p++) {
      const rg = plan.regions[p] || { rowStart: 0, rows: 0, outOffsetBytes: 0 };
      uArr[2 + p * 3] = rg.rowStart;
      uArr[3 + p * 3] = rg.rows;
      uArr[4 + p * 3] = rg.outOffsetBytes >>> 2;
    }
    const uBuf = createUniformU32(uArr);
    const entries = [
      { binding: 0, resource: { buffer: wBuf } },
      { binding: 1, resource: { buffer: xBuf } },
      { binding: 2, resource: { buffer: yBuf } },
      { binding: 3, resource: { buffer: uBuf } },
      { binding: 4, resource: { buffer: batchU } },
    ];
    const bg = createBg({ layout: layoutFor(pipe), entries });
    const decPipe = packedDecPipes[plan.ty] || null;
    const decBg = decPipe ? createBg({ layout: layoutFor(decPipe), entries }) : null;
    return {
      pipe,
      bg,
      // 4 rows per lane, 16 rows/WG (task 6250): half the launches of the old
      // 8-row packed MatMul for the same row count.
      wgX: prefillWgCount(plan.rowsTotal),
      decPipe,
      decBg,
      decWgX: decodePackedWgCount(plan.rowsTotal),
      name,
      // Task 6555: packed groups stay on the 16-rows/WG decode kernel (they
      // aggregate >= 2 projections, and the region table already spreads the
      // rows); `rows` feeds the decode-occupancy audit.
      rows: plan.rowsTotal,
    };
  }

  // Fused residual-1 (x += attn_scale*attnOut) + post-norm (RMSNorm -> xn).
  function makeResAddNormOp(wPtr, layer) {
    const wBuf = uploadF32FromWasmPtr(wPtr, E);
    const uArr = new ArrayBuffer(16);
    const u32 = new Uint32Array(uArr);
    u32[0] = E;
    u32[1] = layer;
    u32[2] = 0; // is_ffn = 0 (attention residual)
    new Float32Array(uArr)[3] = cfg.rms_eps;
    const uBuf = createUniformU32(new Uint32Array(uArr));
    const bg = createBg({
      layout: layoutFor(pipes.resAddNorm),
      entries: [
        { binding: 0, resource: { buffer: scratch.x } },
        { binding: 1, resource: { buffer: scratch.attnOut } },
        { binding: 2, resource: { buffer: scratch.controls } },
        { binding: 3, resource: { buffer: wBuf } },
        { binding: 4, resource: { buffer: scratch.xn } },
        { binding: 5, resource: { buffer: uBuf } },
      ],
    });
    return { pipe: pipes.resAddNorm, bg };
  }

  // Task 6540: fused prefill residual-tail + next-layer RMSNorm op. `layer` is
  // the FFN layer whose residual tail is folded in (li-1); `wBuf` is the NEXT
  // layer's attn-norm weight. The single params uniform carries the token-
  // invariant n / eps / layer plus the per-encode m / refusal / capture / needle
  // scale / abliteration fields, refreshed in encodeChunk (registered in
  // `prefillNormOps`). Keeping everything in one uniform holds the kernel at the
  // 8-binding budget (7 storage + 1 uniform).
  function makePrefillTailNormOp(wBuf, layer) {
    const pipe = pipes.resPostNormPrefill;
    if (!pipe) return null;
    const uArr = new ArrayBuffer(32);
    const u32 = new Uint32Array(uArr);
    u32[0] = E;
    new Float32Array(uArr)[1] = cfg.rms_eps;
    u32[2] = layer;
    u32[3] = 1; // m
    u32[4] = 0; // refusal_ready
    u32[5] = 0; // capture_flag
    new Float32Array(uArr)[6] = 1; // scale (ffn)
    new Float32Array(uArr)[7] = 0; // ablit
    const uBuf = createUniformU32(new Uint32Array(uArr));
    const bg = createBg({
      layout: layoutFor(pipe),
      entries: [
        { binding: 0, resource: { buffer: scratch.x } },
        { binding: 1, resource: { buffer: scratch.ffnOut } },
        { binding: 2, resource: { buffer: wBuf } },
        { binding: 3, resource: { buffer: scratch.xn } },
        { binding: 4, resource: { buffer: scratch.refusalDirs } },
        { binding: 5, resource: { buffer: scratch.telemetry, offset: TELEM_RMS_OFFSET, size: N_LAYER * 4 } },
        { binding: 6, resource: { buffer: scratch.captureBuf } },
        { binding: 7, resource: { buffer: uBuf } },
      ],
    });
    const op = { pipe, bg, wgX: 1, uBuf, u32, f32: new Float32Array(u32.buffer), layer };
    prefillNormOps.push(op);
    return op;
  }

  // Build the sliced downstream binding for a packed output region.
  function packedRegionBinding(buffer, region) {
    return { buffer, offset: region.outOffsetBytes, size: region.regionBytes };
  }

  // Build the ordered projection ops for one layer from its grouped plan:
  //   - each usable fused group -> one packed matvec writing to a fresh aligned
  //     output buffer (all of the group's projections bind a sliced region);
  //   - every other projection -> one regular matvec into its scratch buffer.
  // Returns { ops, res, packedGroups, dispatchCount } where `res[name]` is the
  // bind-group resource for that projection's output (packed region or scratch).
  function buildGroupedProjOps(gp, specs, scratchFor, label) {
    const wByName = new Map(specs.map((s) => [s.name, s.w]));
    const ops = [];
    const res = {};
    let packedGroups = 0;
    let dispatchCount = 0;
    for (const g of gp.groups) {
      if (g.usable && packedPipes[g.ty]) {
        const groupSpecs = g.specs.map((m) => ({ name: m.name, w: wByName.get(m.name) }));
        const outBuf = createZeroStorage(g.outBytes);
        const op = makePackedMatvecOp(groupSpecs, g.plan, scratch.xn, outBuf, `${label}.packed_${g.ty}`);
        if (op) {
          ops.push(op);
          for (const r of g.plan.regions) res[r.name] = packedRegionBinding(outBuf, r);
          packedGroups += 1;
          dispatchCount += 1;
          continue;
        }
      }
      for (const m of g.specs) {
        const w = wByName.get(m.name);
        const outBuf = scratchFor[m.name];
        const op = makeMatvecOp(w, scratch.xn, outBuf, 0, batchU, `${label}.${m.name}`);
        ops.push(op);
        res[m.name] = { buffer: outBuf };
        dispatchCount += 1;
      }
    }
    return { ops, res, packedGroups, dispatchCount };
  }

  const swigluBg = createBg({
    layout: layoutFor(pipes.swiglu),
    entries: [
      { binding: 0, resource: { buffer: scratch.ffnGate } },
      { binding: 1, resource: { buffer: scratch.ffnUp } },
      { binding: 2, resource: { buffer: swigluU } },
    ],
  });

  // Generic lm_head tail bind groups (full logits -> repeat penalty -> top-k).
  // With the fused head active these are only reached by the fullLogits /
  // verify fallbacks, whose pipelines are lazy (task 6290), so the bind groups
  // are built on first use as well. Without the fused head they are the normal
  // decode tail and are created eagerly below.
  let repPenBg = null;
  let topkBg = null;
  function ensureGenericHeadBgs() {
    if (repPenBg && topkBg) return { repPenBg, topkBg };
    if (!pipes.repPenalty || !pipes.topk) {
      throw new Error('generic lm_head tail pipelines were not compiled');
    }
    repPenBg = createBg({
      layout: layoutFor(pipes.repPenalty),
      entries: [
        { binding: 0, resource: { buffer: scratch.logits } },
        { binding: 1, resource: { buffer: scratch.historyBuf } },
        { binding: 2, resource: { buffer: repPenU } },
      ],
    });
    topkBg = createBg({
      layout: layoutFor(pipes.topk),
      entries: [
        { binding: 0, resource: { buffer: scratch.logits } },
        { binding: 1, resource: { buffer: scratch.telemetry, offset: 0, size: TELEM_TOPK_BYTES } },
        { binding: 2, resource: { buffer: scratch.telemetry, offset: TELEM_TOPK_BYTES, size: TELEM_TOPK_BYTES } },
        { binding: 3, resource: { buffer: topkU } },
      ],
    });
    return { repPenBg, topkBg };
  }
  if (!fusedLmHead) ensureGenericHeadBgs();

  // Upload all 24 layers + state buffers
  const gpuLayers = [];
  // Task 6455: every fused residual-tail + RMSNorm op, so the per-token refusal /
  // capture flags can be refreshed in one place.
  const fusedNormOps = [];
  // Task 6540: every fused prefill tail-norm op, so the per-encode m / refusal /
  // capture flags and the current needle scale / abliteration can be refreshed in
  // one place before a prefill chunk dispatches them.
  const prefillNormOps = [];
  // Buffers zeroed on every resetState(). Task 6375 also folds in the
  // repeat-penalty history window and the consolidated telemetry staging buffer
  // so no stale history / telemetry bytes survive a reset or stage switch.
  const stateBuffersToZero = [scratch.historyBuf, scratch.telemetry];
  // Fusion telemetry counters (reported through engine.capabilities).
  let fusedGdnProjLayers = 0;
  let fusedFullQkvLayers = 0;
  // Task 6460: full-attention layers whose q/k/v decode projections collapse to a
  // SINGLE fused cached-X MatVec dispatch (all three share a quant kind, so the
  // group packs into one dispatch and one `xs` staging pass per block). Layers
  // with a promoted v (Q4_K_M / Q5_K_M) count 2 dispatches and are not included.
  let fusedFullQkvSingleDispatchLayers = 0;
  // Task 6505: GDN layers whose four input-sharing decode projections (qkv,
  // gate, beta, alpha) all share one quant kind, so they pack into a SINGLE
  // four-region fused cached-X MatVec dispatch (one `xs` staging pass over the
  // concatenated rows) instead of 4 separate MatVecs. Mixed-quant GDN weights
  // (e.g. qkv/gate Q8_0 + beta/alpha F32) stay at one dispatch per quant group.
  let fusedGdnProjSingleDispatchLayers = 0;

  for (let li = 0; li < N_LAYER; li++) {
    if (onProgress && (li % 4 === 0 || li === N_LAYER - 1)) {
      onProgress('gpu_upload', li + 1, N_LAYER + 2);
    }
    const ml = manifest.layers[li];
    const attnNorm = makeNormOp(ml.attn_norm_ptr, scratch.x, scratch.xn);
    // Task 6540: fused prefill tail norm for this layer (folds layer li-1's
    // res_post into this layer's attn RMSNorm). Layer 0 has no prior tail.
    const prefillTailNormFused = li > 0 ? makePrefillTailNormOp(attnNorm.wBuf, li - 1) : null;
    // residual-1 (x += attn_scale*attnOut) + post-norm (RMSNorm -> xn) fused into
    // ONE dispatch, replacing the previous separate resAdd + postNorm pair.
    const resAddNorm = makeResAddNormOp(ml.post_norm_ptr, li);
    // Fuse ffn_gate + ffn_up + swiglu into one dispatch when both projections use
    // the same quant type; otherwise keep the three-pass fallback.
    const canFuse = ml.ffn_gate.ty === ml.ffn_up.ty && !!fusedPipes[ml.ffn_gate.ty];
    const ffnFusedOp = canFuse
      ? makeFusedSwiGLUOp(ml.ffn_gate, ml.ffn_up, scratch.xn, scratch.ffnGate, `blk.${li}.ffn`)
      : null;
    const ffnGate = canFuse
      ? null
      : makeMatvecOp(ml.ffn_gate, scratch.xn, scratch.ffnGate, 0, batchU, `blk.${li}.ffn_gate`);
    const ffnUp = canFuse
      ? null
      : makeMatvecOp(ml.ffn_up, scratch.xn, scratch.ffnUp, 0, batchU, `blk.${li}.ffn_up`);
    const ffnDown = makeMatvecOp(ml.ffn_down, scratch.ffnGate, scratch.ffnOut, 0, batchU, `blk.${li}.ffn_down`, li);

    // Task 6455: single-token decode residual epilogue. The down-projection
    // accumulates `x += ffn_scale * acc` straight into the live residual buffer,
    // so no scratch ffnOut vector is written or read back for this layer.
    const ffnDownResPipe = pipes.mvDecRes[ml.ffn_down.ty] || null;
    const ffnDownRes = ffnDownResPipe
      ? {
          pipe: ffnDownResPipe,
          bg: createBg({
            layout: layoutFor(ffnDownResPipe),
            entries: [
              { binding: 0, resource: { buffer: ffnDown.wBuf } },
              { binding: 1, resource: { buffer: scratch.ffnGate } },
              { binding: 2, resource: { buffer: scratch.x } },
              { binding: 3, resource: { buffer: ffnDown.uBuf } },
              { binding: 4, resource: { buffer: batchU } },
              { binding: 5, resource: { buffer: scratch.controls } },
            ],
          }),
          wgX: ffnDown.decWgX,
        }
      : null;
    // The previous layer's residual tail (abliteration + RMS telemetry) folds
    // into THIS layer's post-FFN RMSNorm, so `postNormFused` carries layer li-1's
    // post work and layer li's attn_norm weights. Layer 0 has no tail to fold.
    const postNormFused =
      li > 0 && pipes.resPostNorm
        ? makeResidualPostNormOp(attnNorm.wBuf, scratch.x, scratch.xn, li - 1)
        : null;

    // Static per-layer fused residual-2 + post uniform (layer index fixed).
    const resPostU = createUniformU32(new Uint32Array([E, li, 1, 0]));
    const resPostBg = createBg({
      layout: layoutFor(pipes.resPost),
      entries: [
        { binding: 0, resource: { buffer: scratch.x } },
        { binding: 1, resource: { buffer: scratch.ffnOut } },
        { binding: 2, resource: { buffer: scratch.controls } },
        { binding: 3, resource: { buffer: scratch.refusalDirs } },
        { binding: 4, resource: { buffer: scratch.telemetry, offset: TELEM_RMS_OFFSET, size: N_LAYER * 4 } },
        { binding: 5, resource: { buffer: scratch.captureBuf } },
        { binding: 6, resource: { buffer: resPostU } },
        { binding: 7, resource: { buffer: postFlagsU } },
      ],
    });

    if (ml.kind === 'gdn') {
      // Partition the four input-sharing GDN projections (qkv, gate, beta,
      // alpha) into same-quant packed groups: e.g. qkv+gate packed in one
      // dispatch while beta/alpha (F32/Q8_0) run as single matvecs. Each group
      // respects the <= 104 MiB weight cap and its own aligned output regions.
      const gdnProjSpecs = [
        { name: 'qkv', w: ml.qkv },
        { name: 'gate', w: ml.gate },
        { name: 'beta', w: ml.beta },
        { name: 'alpha', w: ml.alpha },
      ];
      const gdnScratchFor = {
        qkv: scratch.qkv,
        gate: scratch.z,
        beta: scratch.beta,
        alpha: scratch.alpha,
      };
      const gdnProj = buildGroupedProjOps(layerPlans[li].gp, gdnProjSpecs, gdnScratchFor, `blk.${li}.gdn_proj`);
      if (gdnProj.packedGroups > 0) fusedGdnProjLayers += 1;
      // Task 6505: all four projections in one packed group (same quant kind and
      // column count) -> one fused cached-X decode dispatch for qkv+gate+beta+
      // alpha, i.e. four GDN projection dispatches collapse to one.
      if (gdnProj.packedGroups === 1 && gdnProj.dispatchCount === 1) fusedGdnProjSingleDispatchLayers += 1;
      const out = makeMatvecOp(ml.out, scratch.gdnY, scratch.attnOut, 0, batchU, `blk.${li}.ssm_out`);

      // Pack [ssm_a (nv) | ssm_dt (nv) | ssm_norm (dv)] into one buffer (7 storage
      // bindings <= 8!). Task 6465: on the fused conv+step path the depthwise conv
      // weights are appended at convBase = 2*nv + dv so the single fused kernel
      // reads them through the existing ssm_const binding (no 9th storage buffer),
      // and the separate gdnConv dispatch / conv_out buffer are not used.
      const GDN_CONV_BASE = cfg.ssm_nv * 2 + cfg.ssm_dv;
      const ssmPacked = new Float32Array(GDN_CONV_BASE + (gdnFusedConvStep ? QKV_DIM * cfg.ssm_d_conv : 0));
      ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_a_ptr, cfg.ssm_nv), 0);
      ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_dt_ptr, cfg.ssm_nv), cfg.ssm_nv);
      ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_norm_ptr, cfg.ssm_dv), cfg.ssm_nv * 2);
      if (gdnFusedConvStep) {
        ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.conv1d_ptr, QKV_DIM * cfg.ssm_d_conv), GDN_CONV_BASE);
      }
      const ssmConst = uploadPackedF32(`ssm:${li}`, ssmPacked);

      const convLenBytes = QKV_DIM * (cfg.ssm_d_conv - 1) * 4;
      const ssmBytes = cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv * 4;
      let convState;
      let ssmState;
      let ssmOffset;
      if (gdnFusedConvStep) {
        // The fused kernel binds the conv ring buffer and the delta-rule matrix
        // state through ONE gdn_state buffer (conv at [0, convLen), ssm after), so
        // it stays at 7 storage bindings. Rollback copies the ssm half at ssmOffset.
        const gdnState = createZeroStorage(convLenBytes + ssmBytes);
        convState = gdnState;
        ssmState = gdnState;
        ssmOffset = convLenBytes;
        stateBuffers.add(gdnState);
        stateBuffersToZero.push(gdnState);
      } else {
        convState = createZeroStorage(convLenBytes);
        ssmState = createZeroStorage(ssmBytes);
        ssmOffset = 0;
        stateBuffers.add(convState);
        stateBuffers.add(ssmState);
        stateBuffersToZero.push(convState, ssmState);
      }

      let convW = null;
      let convBg = null;
      let stepBg = null;
      let fusedStepBg = null;
      if (gdnFusedConvStep) {
        // Single-dispatch conv+SiLU+step: conv_state is the only new storage
        // buffer versus the step kernel (conv_out and convW are gone).
        fusedStepBg = createBg({
          layout: layoutFor(pipes.gdnStepFused),
          entries: [
            { binding: 0, resource: gdnProj.res.qkv },
            { binding: 1, resource: gdnProj.res.gate },
            { binding: 2, resource: gdnProj.res.alpha },
            { binding: 3, resource: gdnProj.res.beta },
            { binding: 4, resource: { buffer: ssmConst } },
            { binding: 5, resource: { buffer: convState } },
            { binding: 6, resource: { buffer: scratch.gdnY } },
            { binding: 7, resource: { buffer: gdnU } },
          ],
        });
      } else {
        convW = uploadF32FromWasmPtr(ml.conv1d_ptr, QKV_DIM * cfg.ssm_d_conv);
        convBg = createBg({
          layout: layoutFor(pipes.gdnConv),
          entries: [
            { binding: 0, resource: gdnProj.res.qkv },
            { binding: 1, resource: { buffer: convW } },
            { binding: 2, resource: { buffer: convState } },
            { binding: 3, resource: { buffer: scratch.convOut } },
            { binding: 4, resource: { buffer: convU } },
          ],
        });
        stepBg = createBg({
          layout: layoutFor(pipes.gdnStep),
          entries: [
            { binding: 0, resource: { buffer: scratch.convOut } },
            { binding: 1, resource: gdnProj.res.gate },
            { binding: 2, resource: gdnProj.res.alpha },
            { binding: 3, resource: gdnProj.res.beta },
            { binding: 4, resource: { buffer: ssmConst } },
            { binding: 5, resource: { buffer: ssmState } },
            { binding: 6, resource: { buffer: scratch.gdnY } },
            { binding: 7, resource: { buffer: gdnU } },
          ],
        });
      }

      gpuLayers.push({
        kind: 'gdn',
        attnNorm,
        resAddNorm,
        prefillTailNormFused,
        projOps: gdnProj.ops,
        projDispatchCount: gdnProj.dispatchCount,
        out,
        convBg,
        stepBg,
        fusedStepBg,
        // Exact-rollback references for speculative decoding: the live GDN state
        // buffers plus their byte sizes (checkpoint/restore is a raw buffer copy).
        convState,
        ssmState,
        convBytes: convLenBytes,
        ssmBytes,
        ssmOffset,
        ffnFusedOp,
        ffnGate,
        ffnUp,
        ffnDown,
        ffnDownRes,
        postNormFused,
        resPostBg,
      });
    } else {
      // Partition q, k, v (all read scratch.xn) into same-quant packed groups:
      // standard Q4_K_M / Q5_K_M promotes v to Q6_K, so q+k pack in one dispatch
      // while v runs as a single matvec -> 2 dispatches instead of 3.
      const fullQkvSpecs = [
        { name: 'q', w: ml.q },
        { name: 'k', w: ml.k },
        { name: 'v', w: ml.v },
      ];
      const fullScratchFor = { q: scratch.qg, k: scratch.k, v: scratch.v };
      const fullProj = buildGroupedProjOps(layerPlans[li].gp, fullQkvSpecs, fullScratchFor, `blk.${li}.full_qkv`);
      if (fullProj.packedGroups > 0) fusedFullQkvLayers += 1;
      // Task 6460: q+k+v all share one quant kind -> a single packed group, i.e.
      // one fused multi-output cached-X decode dispatch per layer instead of three
      // separate MatVecs (each re-staging the same normalized `x`).
      if (fullProj.packedGroups === 1 && fullProj.dispatchCount === 1) fusedFullQkvSingleDispatchLayers += 1;
      const o = makeMatvecOp(ml.o, scratch.att, scratch.attnOut, 0, batchU, `blk.${li}.attn_output`);
      // Binding 3 `aux_w`: per-head QK-norm weights (qwen35/qwen3) or the packed
      // [q_bias | k_bias | v_bias] triple for plain qwen2/llama attention.
      let auxPacked;
      if (hasQkNorm) {
        auxPacked = new Float32Array(cfg.head_dim * 2);
        auxPacked.set(new Float32Array(wasm.memory.buffer, ml.q_norm_ptr, cfg.head_dim), 0);
        auxPacked.set(new Float32Array(wasm.memory.buffer, ml.k_norm_ptr, cfg.head_dim), cfg.head_dim);
      } else {
        const qBiasLen = cfg.n_head * cfg.head_dim;
        auxPacked = new Float32Array(qBiasLen + KV_DIM * 2);
        if (ml.q_bias_ptr) auxPacked.set(new Float32Array(wasm.memory.buffer, ml.q_bias_ptr, qBiasLen), 0);
        if (ml.k_bias_ptr) auxPacked.set(new Float32Array(wasm.memory.buffer, ml.k_bias_ptr, KV_DIM), qBiasLen);
        if (ml.v_bias_ptr) auxPacked.set(new Float32Array(wasm.memory.buffer, ml.v_bias_ptr, KV_DIM), qBiasLen + KV_DIM);
      }
      const qkNormW = uploadPackedF32(`aux:${li}`, auxPacked);

      // Packed f16 KV cache: two columns per u32, halving KV bandwidth + VRAM.
      const KV_PACKED_WORDS = Math.ceil(KV_DIM / 2);
      const kvK = createZeroStorage(cfg.max_ctx * KV_PACKED_WORDS * 4);
      const kvV = createZeroStorage(cfg.max_ctx * KV_PACKED_WORDS * 4);
      stateBuffers.add(kvK);
      stateBuffers.add(kvV);
      stateBuffersToZero.push(kvK, kvV);

      const prepBg = createBg({
        layout: layoutFor(pipes.fullPrep),
        entries: [
          { binding: 0, resource: fullProj.res.q },
          { binding: 1, resource: fullProj.res.k },
          { binding: 2, resource: fullProj.res.v },
          { binding: 3, resource: { buffer: qkNormW } },
          { binding: 4, resource: { buffer: scratch.q } },
          { binding: 5, resource: { buffer: kvK } },
          { binding: 6, resource: { buffer: kvV } },
          { binding: 7, resource: { buffer: stepHdrU, offset: 0, size: 48 } },
        ],
      });
      const attnEntries = [
        { binding: 0, resource: { buffer: scratch.q } },
      ];
      if (hasAttnGate) {
        attnEntries.push({ binding: 1, resource: fullProj.res.q });
        attnEntries.push({ binding: 2, resource: { buffer: kvK } });
        attnEntries.push({ binding: 3, resource: { buffer: kvV } });
        attnEntries.push({ binding: 4, resource: { buffer: scratch.att } });
        attnEntries.push({ binding: 5, resource: { buffer: stepHdrU, offset: 0, size: 32 } });
      } else {
        attnEntries.push({ binding: 1, resource: { buffer: kvK } });
        attnEntries.push({ binding: 2, resource: { buffer: kvV } });
        attnEntries.push({ binding: 3, resource: { buffer: scratch.att } });
        attnEntries.push({ binding: 4, resource: { buffer: stepHdrU, offset: 0, size: 32 } });
      }
      const attnBg = createBg({
        layout: layoutFor(pipes.fullAttnGqa || pipes.fullAttn),
        entries: attnEntries,
      });
      // Task 6525: split-K decode bind groups. Pass 1 binds (q, kv_k, kv_v,
      // pacc, pstats, params); pass 2 (combine) binds (qg?, pacc, pstats, att_out,
      // params). Both are baked once here and reused every token.
      const splitKStatsBuf = scratch.splitKStats;
      const splitKPaccBuf = scratch.splitKPacc;
      const splitKBg =
        pipes.fullAttnGqaSplitK && splitKStatsBuf && splitKPaccBuf
          ? createBg({
              layout: layoutFor(pipes.fullAttnGqaSplitK),
              entries: [
                { binding: 0, resource: { buffer: scratch.q } },
                { binding: 1, resource: { buffer: kvK } },
                { binding: 2, resource: { buffer: kvV } },
                { binding: 3, resource: { buffer: splitKPaccBuf } },
                { binding: 4, resource: { buffer: splitKStatsBuf } },
                { binding: 5, resource: { buffer: stepHdrU, offset: 0, size: 32 } },
              ],
            })
          : null;
      const splitKCombineEntries = [];
      if (hasAttnGate) splitKCombineEntries.push({ binding: 0, resource: fullProj.res.q });
      const splitKCombineBase = hasAttnGate ? 1 : 0;
      splitKCombineEntries.push({ binding: splitKCombineBase, resource: { buffer: splitKPaccBuf } });
      splitKCombineEntries.push({ binding: splitKCombineBase + 1, resource: { buffer: splitKStatsBuf } });
      splitKCombineEntries.push({ binding: splitKCombineBase + 2, resource: { buffer: scratch.att } });
      splitKCombineEntries.push({
        binding: splitKCombineBase + 3,
        resource: { buffer: stepHdrU, offset: 0, size: 32 },
      });
      const splitKCombineBg =
        pipes.fullAttnGqaSplitKCombine && splitKStatsBuf && splitKPaccBuf
          ? createBg({
              layout: layoutFor(pipes.fullAttnGqaSplitKCombine),
              entries: splitKCombineEntries,
            })
          : null;
      // Batched prefill attention binds the same storage buffers; only the params
      // uniform differs (it carries m for the M-query KV scan).
      const attnBatchEntries = [{ binding: 0, resource: { buffer: scratch.q } }];
      if (hasAttnGate) {
        attnBatchEntries.push({ binding: 1, resource: fullProj.res.q });
        attnBatchEntries.push({ binding: 2, resource: { buffer: kvK } });
        attnBatchEntries.push({ binding: 3, resource: { buffer: kvV } });
        attnBatchEntries.push({ binding: 4, resource: { buffer: scratch.att } });
        attnBatchEntries.push({ binding: 5, resource: { buffer: fullAttnBatchU } });
      } else {
        attnBatchEntries.push({ binding: 1, resource: { buffer: kvK } });
        attnBatchEntries.push({ binding: 2, resource: { buffer: kvV } });
        attnBatchEntries.push({ binding: 3, resource: { buffer: scratch.att } });
        attnBatchEntries.push({ binding: 4, resource: { buffer: fullAttnBatchU } });
      }
      const attnBatchBg = createBg({
        layout: layoutFor(pipes.fullAttnBatch),
        entries: attnBatchEntries,
      });
      // GQA-grouped batched prefill attention shares the exact same binding
      // signature (q, qg, kv_k, kv_v, att_out, params), so it reuses the same
      // entries under its own pipeline layout. The batched-prefill uniform is
      // identical (n_head, n_kv_head, dh, base_pos, m).
      const attnBatchGqaBg = pipes.fullAttnBatchGqa
        ? createBg({
            layout: layoutFor(pipes.fullAttnBatchGqa),
            entries: attnBatchEntries,
          })
        : null;

      gpuLayers.push({
        kind: 'full',
        attnNorm,
        resAddNorm,
        prefillTailNormFused,
        projOps: fullProj.ops,
        projDispatchCount: fullProj.dispatchCount,
        o,
        prepBg,
        attnBg,
        splitKBg,
        splitKCombineBg,
        attnBatchBg,
        attnBatchGqaBg,
        ffnFusedOp,
        ffnGate,
        ffnUp,
        ffnDown,
        ffnDownRes,
        postNormFused,
        resPostBg,
      });
    }
  }

  // Output norm + lm_head split into K contiguous chunks, each <= min(256 MiB,
  // maxStorageBufferBindingSize, maxBufferSize). Task 6300 makes the split
  // adapter-aware: a desktop adapter with a >= 256 MiB binding limit coalesces
  // 143-208 MiB heads into ONE chunk (1 lm_head + 1 embed dispatch per token),
  // while a 128 MiB mobile adapter automatically keeps its own limit. Non-final
  // chunks are aligned to LMHEAD_ROWS_PER_WG so no partial workgroup occurs.
  if (onProgress) onProgress('gpu_upload', N_LAYER + 1, N_LAYER + 2);
  const outputNorm = makeNormOp(manifest.output_norm_ptr, scratch.logitX, scratch.logitXn);
  // Single-pass head (task 6215 decode, task 6310 final prefill chunk) normalizes
  // the LAST transformer row directly out of scratch.x into scratch.logitXn row 0,
  // so finalNorm + lm_head + topk dispatches can join the transformer compute
  // pass instead of waiting for a copyBufferToBuffer and a second pass boundary.
  // The row offset uniform selects row 0 (decode) or row M - 1 (prefill tail).
  // Only built when the fused head exists (its sole user).
  const outputNormX = fusedLmHead
    ? makeNormOp(manifest.output_norm_ptr, scratch.x, scratch.logitXn, { dynamicRowOffset: true })
    : null;
  // Task 6455: the LAST layer's residual tail (abliteration + RMS telemetry +
  // hidden capture) folds into the output norm, exactly like the per-layer
  // postNormFused entries fold layer li-1's tail into layer li's attn norm.
  const outputNormXFused = outputNormX
    ? makeResidualPostNormOp(outputNormX.wBuf, scratch.x, scratch.logitXn, N_LAYER - 1)
    : null;
  const head = manifest.lm_head;
  const rowBytes = head.bytes / head.rows;
  const headChunks = planHeadChunks(head.rows, rowBytes, {
    maxStorageBufferBindingSize: maxStorage,
    maxBufferSize: maxBuf,
  });
  const headMaxChunkBytes = headChunks.reduce((m, c) => Math.max(m, c.bytes), 0);
  let lmHeadOps = [];
  let fusedHead = null;
  if (fusedLmHead) {
    // Every weight chunk feeds one shared candidate buffer; each workgroup emits
    // its local top-2 and the per-chunk candidate offsets accumulate by wg count.
    const chunkWg = headChunks.map((c) => lmHeadWgCount(c.rows));
    const candOffsets = [];
    let candWgTotal = 0;
    for (const wg of chunkWg) { candOffsets.push(candWgTotal); candWgTotal += wg; }
    const candCount = candWgTotal * 2;
    scratch.candIds = createZeroStorage(candCount * 4);
    scratch.candVals = createZeroStorage(candCount * 4);
    // Task 6470: compact unique recent-token list + unique-count word. The list
    // is bounded by the history window (max_ctx), not the vocab, so the penalty
    // pass never touches a VOCAB-sized buffer.
    scratch.penTokens = createZeroStorage(Math.max(16, cfg.max_ctx * 4));
    scratch.penCount = createZeroStorage(16);
    const mkHeadU = (rows, rowBase, candOffset) => {
      const ab = new ArrayBuffer(32);
      const u = new Uint32Array(ab);
      new Float32Array(ab)[4] = 1.0;
      u[0] = rows;
      u[1] = E;
      u[2] = rowBase;
      u[3] = candOffset;
      const buf = allocBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      uniformBuffers.add(buf);
      device.queue.writeBuffer(buf, 0, u);
      return buf;
    };
    const mkHeadBg = (wBuf, uBuf) =>
      createBg({
        layout: layoutFor(lmHeadPipe),
        entries: [
          { binding: 0, resource: { buffer: wBuf } },
          { binding: 1, resource: { buffer: scratch.logitXn } },
          { binding: 2, resource: { buffer: scratch.penTokens } },
          { binding: 3, resource: { buffer: scratch.candIds } },
          { binding: 4, resource: { buffer: scratch.candVals } },
          { binding: 5, resource: { buffer: uBuf } },
          { binding: 6, resource: { buffer: scratch.penCount } },
        ],
      });
    const chunks = headChunks.map((c, i) => {
      const w = uploadBytes(head.off + c.rowStart * rowBytes, c.bytes);
      const u = mkHeadU(c.rows, c.rowStart, candOffsets[i]);
      return { rowStart: c.rowStart, rows: c.rows, wg: chunkWg[i], w, u, bg: mkHeadBg(w, u) };
    });
    const penaltyTokensU = createUniformU32(new Uint32Array([0, VOCAB, cfg.max_ctx, 0]));
    const penaltyTokensBg = createBg({
      layout: layoutFor(penaltyTokensPipe),
      entries: [
        { binding: 0, resource: { buffer: scratch.penTokens } },
        { binding: 1, resource: { buffer: scratch.historyBuf } },
        { binding: 2, resource: { buffer: scratch.penCount } },
        { binding: 3, resource: { buffer: penaltyTokensU } },
        { binding: 4, resource: { buffer: stepHdrU, offset: 0, size: 16 } },
      ],
    });
    const topkCandU = createUniformU32(new Uint32Array([candCount, TOPK_GROUPS, 0, 0]));
    const topkCandBg = createBg({
      layout: layoutFor(topkCandPipe),
      entries: [
        { binding: 0, resource: { buffer: scratch.candIds } },
        { binding: 1, resource: { buffer: scratch.candVals } },
        { binding: 2, resource: { buffer: scratch.telemetry, offset: 0, size: TELEM_TOPK_BYTES } },
        { binding: 3, resource: { buffer: scratch.telemetry, offset: TELEM_TOPK_BYTES, size: TELEM_TOPK_BYTES } },
        { binding: 4, resource: { buffer: topkCandU } },
      ],
    });
    // Task 6495: greedy fast path -- one 256-lane workgroup folds the per-WG
    // candidates to a single u32 token id in scratch.greedyOut, so the readback
    // is 4 bytes instead of the full telemetry block. Only built when the
    // greedy argmax pipeline is resident (fused head).
    let greedyArgmaxBg = null;
    if (greedyArgmaxPipe) {
      scratch.greedyOut = createZeroStorage(4);
      const greedyU = createUniformU32(new Uint32Array([candCount, 0, 0, 0]));
      greedyArgmaxBg = createBg({
        layout: layoutFor(greedyArgmaxPipe),
        entries: [
          { binding: 0, resource: { buffer: scratch.candIds } },
          { binding: 1, resource: { buffer: scratch.candVals } },
          { binding: 2, resource: { buffer: scratch.greedyOut } },
          { binding: 3, resource: { buffer: greedyU } },
        ],
      });
    }
    fusedHead = {
      // Retained weight buffers + per-chunk metadata so speculative verification
      // can run the generic batched MatVec over the SAME lm_head weights (no
      // duplicate VRAM upload).
      chunks,
      candOffsets,
      candCount,
      penaltyTokensU,
      penaltyTokensBg,
      topkCandBg,
      greedyArgmaxBg,
    };
  } else {
    lmHeadOps = headChunks.map((c, i) => makeMatvecOp(
      { off: head.off + c.rowStart * rowBytes, bytes: c.bytes, ty: head.ty, rows: c.rows, cols: head.cols },
      scratch.logitXn,
      scratch.logits,
      c.rowStart,
      logitBatchU,
      `lm_head.${i}`,
    ));
  }
  // Lazy full-logits fallback for the fused head. Normal M == 1 decode never
  // touches a VOCAB-wide logits tensor, so scratch.logits stays a 16-byte
  // placeholder. When a caller explicitly asks for full logits (diagnostics,
  // verify-style readback, or an unsupported fused configuration) we allocate
  // the real buffer on first use and bind the generic MatVec / top-k kernels to
  // it, reusing the already-uploaded lm_head weight chunks (zero duplicate VRAM).
  let fullLogitsHead = null;
  function ensureFullLogitsHead() {
    if (fullLogitsHead) return fullLogitsHead;
    const buf = createZeroStorage(VOCAB * 4);
    lazyBuffers.add(buf);
    const pipe = pipes.mv[head.ty];
    const decPipe = pipes.mvDec[head.ty] || null;
    const ops = fusedHead.chunks.map((c, i) => {
      const uBuf = createUniformU32(new Uint32Array([c.rows, E, c.rowStart, 0]));
      const entries = [
        { binding: 0, resource: { buffer: c.w } },
        { binding: 1, resource: { buffer: scratch.logitXn } },
        { binding: 2, resource: { buffer: buf } },
        { binding: 3, resource: { buffer: uBuf } },
        { binding: 4, resource: { buffer: logitBatchU } },
      ];
      const bg = createBg({ layout: layoutFor(pipe), entries });
      const decBg = decPipe ? createBg({ layout: layoutFor(decPipe), entries }) : null;
      return { pipe, bg, wgX: matvecWgCount(c.rows), decPipe, decBg, decWgX: matvecDecWgCount(c.rows), wBuf: c.w, name: `lm_head.full.${i}` };
    });
    const repBg = createBg({
      layout: layoutFor(pipes.repPenalty),
      entries: [
        { binding: 0, resource: { buffer: buf } },
        { binding: 1, resource: { buffer: scratch.historyBuf } },
        { binding: 2, resource: { buffer: repPenU } },
      ],
    });
    const tkBg = createBg({
      layout: layoutFor(pipes.topk),
      entries: [
        { binding: 0, resource: { buffer: buf } },
        { binding: 1, resource: { buffer: scratch.telemetry, offset: 0, size: TELEM_TOPK_BYTES } },
        { binding: 2, resource: { buffer: scratch.telemetry, offset: TELEM_TOPK_BYTES, size: TELEM_TOPK_BYTES } },
        { binding: 3, resource: { buffer: topkU } },
      ],
    });
    fullLogitsHead = { buf, ops, repBg, topkBg: tkBg };
    return fullLogitsHead;
  }
  if (onProgress) onProgress('gpu_upload', N_LAYER + 2, N_LAYER + 2);

  // ---- GPU-side embedding lookup (tied embeddings) --------------------------
  // Bind the already-uploaded lm_head chunk buffers (zero extra VRAM) and
  // dispatch one 128-lane workgroup per four tokens per chunk. `embedTokBuf`
  // carries only the M token ids (<= 64 bytes) instead of M * E f32 values.
  const embedLookupOps = [];
  let embedTokBuf = null;
  let embedTokU32 = null;
  // Task 6620: fused embed+norm ops (one per head chunk) and the active flag.
  const embedNormOps = [];
  let fusedEmbedNorm = false;
  const gpuEmbedLookup = (() => {
    if (!embedLookupKind || !embedLookupPipe) return false;
    const wBufs = fusedHead
      ? fusedHead.chunks.map((c) => c.w)
      : lmHeadOps.map((op) => op.wBuf);
    if (wBufs.length !== headChunks.length || wBufs.some((b) => !b)) return false;
    embedTokBuf = createZeroStorage(BATCH_CAP * 4);
    embedTokU32 = new Uint32Array(BATCH_CAP);
    for (let i = 0; i < headChunks.length; i++) {
      const c = headChunks[i];
      const u32 = new Uint32Array([c.rowStart, c.rows, E, 1]);
      const u = createUniformU32(u32);
      const bg = createBg({
        layout: layoutFor(embedLookupPipe),
        entries: [
          { binding: 0, resource: { buffer: wBufs[i] } },
          { binding: 1, resource: { buffer: embedTokBuf } },
          { binding: 2, resource: { buffer: scratch.x } },
          { binding: 3, resource: { buffer: u } },
          { binding: 4, resource: { buffer: stepHdrU, offset: 0, size: 16 } },
        ],
      });
      embedLookupOps.push({ u, u32, bg });
    }
    // Task 6620: the fused prefix reuses the same head-chunk weight buffers and
    // token-id buffer, but also binds layer 0's attn-norm weight and writes both
    // `x` and `xn` in one dispatch. Layer 0's attn_norm dispatch is dropped from
    // the plans below when this is active.
    if (embedNormPipe && embedNormKind && gpuLayers.length > 0) {
      const wNorm = gpuLayers[0].attnNorm.wBuf;
      for (let i = 0; i < headChunks.length; i++) {
        const c = headChunks[i];
        const u32 = new Uint32Array(8);
        u32[0] = c.rowStart;
        u32[1] = c.rows;
        u32[2] = E;
        u32[3] = 1;
        new Float32Array(u32.buffer)[4] = cfg.rms_eps;
        const u = createUniformU32(u32);
        const bg = createBg({
          layout: layoutFor(embedNormPipe),
          entries: [
            { binding: 0, resource: { buffer: wBufs[i] } },
            { binding: 1, resource: { buffer: embedTokBuf } },
            { binding: 2, resource: { buffer: scratch.x } },
            { binding: 3, resource: { buffer: scratch.xn } },
            { binding: 4, resource: { buffer: wNorm } },
            { binding: 5, resource: { buffer: u } },
            { binding: 6, resource: { buffer: stepHdrU, offset: 0, size: 16 } },
          ],
        });
        embedNormOps.push({ u, u32, bg });
      }
      fusedEmbedNorm = embedNormOps.length === headChunks.length && embedNormOps.length > 0;
    }
    return embedLookupOps.length > 0;
  })();

  // Task 6635: untied-embedding low-RAM streaming. When the embedding matrix is
  // NOT byte-identical to the lm_head and the caller supplied `readTensorBytes`,
  // fetch each token's row straight from the OPFS file and dequantise it in JS
  // instead of keeping the whole `token_embd` matrix resident in WASM memory.
  // This is what lets a header-only slim load run TinySwallow-1.5B / qwen2 /
  // llama / qwen3 untied checkpoints with <250 MiB of linear memory.
  const untiedStreaming =
    !gpuEmbedLookup &&
    !!readTensorBytes &&
    embedRowStreamingSupported(manifest, E) &&
    manifest.embed.off !== (manifest.lm_head && manifest.lm_head.off);
  const embedGeom = untiedStreaming
    ? {
        off: manifest.embed.off,
        rows: manifest.embed.rows,
        cols: manifest.embed.cols,
        ty: manifest.embed.ty,
        rowBytes: Math.floor(manifest.embed.bytes / manifest.embed.rows),
      }
    : null;
  let untiedEmbedReady = 0;
  // Fill `embedAll[0..ids.length * E]` with the dequantised rows for `ids`. The
  // rows are then uploaded to `scratch.x` by the normal encode path (no per-row
  // WASM call), so generation stays synchronous after this single async pass.
  async function prefetchEmbedRows(ids) {
    if (!untiedStreaming || !ids || ids.length === 0) return;
    if (embedRowBuf !== wasm.memory.buffer) {
      embedRowView = new Float32Array(wasm.memory.buffer, embedWasmPtr, E);
      embedRowBuf = wasm.memory.buffer;
    }
    const g = embedGeom;
    for (let i = 0; i < ids.length; i++) {
      const tid = Math.min(ids[i] >>> 0, g.rows - 1);
      const raw = await readTensorBytes(g.off + tid * g.rowBytes, g.rowBytes);
      if (!raw || raw.byteLength < g.rowBytes) {
        throw new Error(
          `untied embed row ${tid}: readTensorBytes returned ${raw ? raw.byteLength : 0} of ${g.rowBytes} bytes`,
        );
      }
      dequantEmbedRow(g.ty, raw, g.cols, embedAll.subarray(i * E, (i + 1) * E));
    }
    untiedEmbedReady = ids.length;
  }

  // Task 6565: freeze the static walk shape of a flat dispatch plan ONCE. Every
  // entry carries two booleans -- `samePipe` / `sameBg` -- saying whether the
  // PREVIOUS entry in this exact array bound the same GPUComputePipeline /
  // GPUBindGroup, plus plan-level totals (`pipeSets` / `bgSets` /
  // `dispatchCount`). The steady walk then issues no per-dispatch comparison and
  // no per-dispatch telemetry read-modify-write: it reads two booleans, dispatches
  // and adds the totals to perfStats once. Grid tuples stay precomputed on the
  // entry (see the plan builders); nothing is resolved or allocated per token.
  const freezePlan = (plan) => {
    const n = plan.length;
    // Task 6590: flatten every object entry into parallel numeric / descriptor
    // tables ONCE at bake time. The steady walk then indexes these arrays by
    // integer position (pipeline object, bind-group object, two u32 grid words,
    // two u8 transition flags) instead of reading six properties off a boxed
    // entry object per dispatch. `plan.entries` (the original object array) is
    // kept for the prefill walk, whose grid still resolves per chunk.
    const pipes = new Array(n);
    const bgs = new Array(n);
    const wgXTable = new Uint32Array(n);
    const wgYTable = new Uint32Array(n);
    const pipeSame = new Uint8Array(n);
    const bgSame = new Uint8Array(n);
    let pipeSets = 0;
    let bgSets = 0;
    for (let i = 0; i < n; i++) {
      const e = plan[i];
      pipes[i] = e.pipe;
      bgs[i] = e.bg;
      wgXTable[i] = (e.wgX !== undefined ? e.wgX : e.x !== undefined ? e.x : 1) >>> 0;
      wgYTable[i] = (e.wgY !== undefined ? e.wgY : e.y !== undefined ? e.y : 1) >>> 0;
      const sameP = i > 0 && plan[i - 1].pipe === e.pipe;
      const sameB = i > 0 && plan[i - 1].bg === e.bg;
      e.samePipe = sameP;
      e.sameBg = sameB;
      pipeSame[i] = sameP ? 1 : 0;
      bgSame[i] = sameB ? 1 : 0;
      if (!sameP) pipeSets += 1;
      if (!sameB) bgSets += 1;
    }
    plan.pipes = pipes;
    plan.bgs = bgs;
    plan.wgXTable = wgXTable;
    plan.wgYTable = wgYTable;
    plan.pipeSame = pipeSame;
    plan.bgSame = bgSame;
    plan.pipeSets = pipeSets;
    plan.bgSets = bgSets;
    plan.dispatchCount = n;
    return plan;
  };

  // ---- Task 6320: pre-built flat branchless decode dispatch plan -------------
  // A steady single-token decode (M == 1) used to re-walk the whole transformer
  // graph on every token: per layer it branched on `kind`, `decPipe`,
  // `ffnFusedOp`, `projOps`, ... (~300+ dispatches/token) and always called
  // `pass.setPipeline(...)` even when the next dispatch reused the SAME
  // GPUComputePipeline. The arrays below are built ONCE from the exact ops the
  // generic loop reads, so decode becomes a flat walk with one precomputed
  // `samePipe` flag, zero per-token branching and zero allocation. Two variants
  // cover the repeat-penalty token build: `decodePlanPen` inserts the
  // penalty_tokens dispatch between finalNorm and lm_head (one 256-lane
  // workgroup), `decodePlanNoPen` omits it entirely. Only built when the fused
  // single-pass head exists (the sole consumer of this path).
  // Task 6455: the FFN down-projection residual epilogue plus the folded
  // residual-tail RMSNorm replace the (ffnDown, res_post, attn_norm) triple with
  // (ffnDownRes, res_post_norm) in single-token decode: one dispatch fewer per
  // transformer layer and no scratch ffnOut write/read at all. Available only
  // when every layer got both ops (identical ffn_down quant kind + fused head).
  const decodeFusedTail = !!(
    !disableFusedResidualEpilogue &&
    outputNormXFused &&
    gpuLayers.length > 0 &&
    gpuLayers.every((l) => !!l.ffnDownRes) &&
    gpuLayers.every((l, i) => i === 0 || !!l.postNormFused)
  );
  const flatDecodePlanSupported = !!(
    !disableFlatDecodePlan && fusedHead && outputNormX && lmHeadPipe && penaltyTokensPipe && topkCandPipe
  );
  // Task 6540: the fused M > 1 prefill tail norm is active only when the kernel
  // compiled (escape hatch off) and every layer li > 0 got its fused op.
  const prefillFusedTailNorm = !!(
    pipes.resPostNormPrefill &&
    gpuLayers.length > 0 &&
    gpuLayers.every((l, i) => i === 0 || !!l.prefillTailNormFused)
  );
  const decodePlanNoPen = [];
  const decodePlanPen = [];
  let decodePlanPenEntry = null;
  // Task 6495: greedy variants swap the final topk_cand merge for the 1-WG
  // greedy argmax; built only when the fused head + greedy pipeline exist.
  const decodePlanNoPenGreedy = [];
  const decodePlanPenGreedy = [];
  let greedyArgmaxEntry = null;
  if (flatDecodePlanSupported) {
    const convWg1 = gdnConvVec4 ? Math.ceil(QKV_DIM / 256) : Math.ceil(QKV_DIM / 64);
    // Task 6430: SwiGLU is vec4 (4 columns/lane) -> 1024 elements per workgroup.
    const swigluWg1 = Math.ceil(FF / 1024);
    const embedWg1 = embedWgCount(1);
    // Resolve one op exactly as dispatchOp(op, M = 1) does: the 4-row decode
    // pipeline when the op carries one, else the batched pipeline. Task 6555: a
    // narrow projection also carries the 1-row/lane small-N pipeline, which
    // shares the op's bind group and only changes the pipeline + grid.
    const opEntry = (op) => {
      const dec = !!op.decPipe;
      const smallN = dec && !!op.decSmallPipe;
      return {
        pipe: smallN ? op.decSmallPipe : dec ? op.decPipe : op.pipe,
        bg: smallN ? (op.decSmallBg || op.bg) : dec ? (op.decBg || op.bg) : op.bg,
        wgX: smallN ? op.decSmallWgX : dec ? op.decWgX : op.wgX,
        wgY: 1,
      };
    };
    for (const target of [decodePlanNoPen, decodePlanPen]) {
      if (gpuEmbedLookup) {
        // Task 6620: the fused prefix writes x AND xn and replaces layer 0's
        // attn_norm (skipped below), so it is one dispatch per head chunk with a
        // one-workgroup-per-token grid instead of the lookup's 4 tokens/WG.
        if (fusedEmbedNorm) {
          for (const eo of embedNormOps) {
            target.push({ pipe: embedNormPipe, bg: eo.bg, wgX: 1, wgY: 1 });
          }
        } else {
          for (const eo of embedLookupOps) {
            target.push({ pipe: embedLookupPipe, bg: eo.bg, wgX: embedWg1, wgY: 1 });
          }
        }
      }
      for (let li = 0; li < gpuLayers.length; li++) {
        const l = gpuLayers[li];
        // attnNorm tiles one token per workgroup -> M == 1 is one workgroup.
        // Task 6455: when the fused decode tail is active, layer li > 0 runs the
        // fused residual-tail + RMSNorm instead, which also finishes layer li-1's
        // abliteration and RMS telemetry (the res_post dispatch is gone).
        // Task 6620: layer 0's attn_norm is folded into the fused embed prefix.
        const norm = decodeFusedTail && li > 0 ? l.postNormFused : l.attnNorm;
        if (!(fusedEmbedNorm && li === 0)) target.push({ pipe: norm.pipe, bg: norm.bg, wgX: 1, wgY: 1 });
        for (const op of l.projOps) target.push(opEntry(op));
        if (l.kind === 'gdn') {
          if (gdnFusedConvStep) {
            target.push({ pipe: pipes.gdnStepFused, bg: l.fusedStepBg, wgX: cfg.ssm_nv, wgY: 1 });
          } else {
            target.push({ pipe: pipes.gdnConv, bg: l.convBg, wgX: convWg1, wgY: 1 });
            target.push({ pipe: pipes.gdnStep, bg: l.stepBg, wgX: cfg.ssm_nv, wgY: 1 });
          }
          target.push(opEntry(l.out));
        } else {
          target.push({ pipe: pipes.fullPrep, bg: l.prepBg, wgX: cfg.n_head + cfg.n_kv_head, wgY: 1 });
          if (pipes.fullAttnGqa) {
            target.push({ pipe: pipes.fullAttnGqa, bg: l.attnBg, wgX: gqaWgX, wgY: 1 });
          } else {
            target.push({ pipe: pipes.fullAttn, bg: l.attnBg, wgX: cfg.n_head, wgY: 1 });
          }
          target.push(opEntry(l.o));
        }
        target.push({ pipe: pipes.resAddNorm, bg: l.resAddNorm.bg, wgX: 1, wgY: 1 });
        if (l.ffnFusedOp) {
          target.push(opEntry(l.ffnFusedOp));
        } else {
          target.push(opEntry(l.ffnGate));
          target.push(opEntry(l.ffnUp));
          target.push({ pipe: pipes.swiglu, bg: swigluBg, wgX: swigluWg1, wgY: 1 });
        }
        // Task 6455: the fused tail runs the down-projection with its residual
        // epilogue (accumulating straight into x) and drops the separate res_post
        // dispatch; without it the plain pair runs unchanged.
        if (decodeFusedTail) {
          target.push({ pipe: l.ffnDownRes.pipe, bg: l.ffnDownRes.bg, wgX: l.ffnDownRes.wgX, wgY: 1 });
        } else {
          target.push(opEntry(l.ffnDown));
          target.push({ pipe: pipes.resPost, bg: l.resPostBg, wgX: 1, wgY: 1 });
        }
      }
      // Single-pass head tail: finalNorm (row 0) -> [penalty bitmap] -> lm_head
      // chunks -> topk_cand, all in the SAME compute pass.
      target.push(
        decodeFusedTail
          ? { pipe: outputNormXFused.pipe, bg: outputNormXFused.bg, wgX: 1, wgY: 1 }
          : opEntry(outputNormX),
      );
      if (target === decodePlanPen) {
        decodePlanPenEntry = { pipe: penaltyTokensPipe, bg: fusedHead.penaltyTokensBg, wgX: 1, wgY: 1 };
        target.push(decodePlanPenEntry);
      }
      for (const c of fusedHead.chunks) {
        target.push({ pipe: lmHeadPipe, bg: c.bg, wgX: c.wg, wgY: 1 });
      }
      target.push({ pipe: topkCandPipe, bg: fusedHead.topkCandBg, wgX: TOPK_GROUPS, wgY: 1 });
    }
    // Task 6565: freeze the redundant-setPipeline / setBindGroup flags and the
    // per-plan call totals once (see freezePlan).
    freezePlan(decodePlanNoPen);
    freezePlan(decodePlanPen);
    // Task 6495: greedy variants replace the final topk_cand merge with the
    // single-workgroup greedy argmax (same per-WG candidate inputs, 4-byte
    // output). They share every prefix entry object with the sampling plans.
    if (greedyArgmaxPipe && fusedHead.greedyArgmaxBg) {
      greedyArgmaxEntry = {
        pipe: greedyArgmaxPipe,
        bg: fusedHead.greedyArgmaxBg,
        wgX: 1,
        wgY: 1,
      };
      for (const [src, dst] of [
        [decodePlanNoPen, decodePlanNoPenGreedy],
        [decodePlanPen, decodePlanPenGreedy],
      ]) {
        dst.push(...src.slice(0, src.length - 1), greedyArgmaxEntry);
        freezePlan(dst);
      }
    }
  }

  // Task 6325: pre-built flat branchless prefill dispatch plan ------------
  // M > 1 prefill (mobile M = 4 chunks, desktop M = 16 chunks) used to re-walk
  // the layer graph and re-issue `pass.setPipeline(...)` on every chunk, even
  // though the dispatch ORDER is identical for every M in [2..BATCH_CAP]; only a
  // handful of grid dimensions depend on M. The plans below are built ONCE from
  // the exact ops the generic loop reads. Each entry stores a compact dynamic
  // grid tag instead of a resolved wgX/wgY:
  //   'fixed'    -> (x, 1)             M-independent op grid (projections, conv,
  //                                    gdnStep, batched full-attn kernels)
  //   'm'        -> (M, 1)             one workgroup per token (norm / residual)
  //   'swiglu'   -> (ceil(M*FF/1024), 1)
  //   'fullPrep' -> (x, M)             one row per workgroup over M chunk rows
  //   'embed'    -> (ceil(M/4), 1)     tied-embedding GPU lookup prefix
  //   'pen'      -> (ceil(fusedHLen/64), 1)  prefill-tail penalty bitmap
  // Task 6490: the tail plans do NOT rebuild the layer entries. `buildLayers`
  // fills the body once and both tail plans concatenate the SAME entry objects,
  // so a model with L layers allocates L-entry objects once instead of 3L. Only
  // the handful of head-tail entries are unique per tail variant. `samePipe` is
  // precomputed once so a dispatch reusing the previous GPUComputePipeline skips
  // setPipeline; the walk also carries `lastPipe` across the whole pass so the
  // tail (a different pipeline family) is deduplicated against the last layer
  // dispatch too.
  const flatPrefillPlanSupported = !(disableFlatPrefillPlan || disableFlatDecodePlan);
  const prefillPlanBody = [];
  const prefillPlanTailNoPen = [];
  const prefillPlanTailPen = [];
  let prefillPlanPenEntry = null;
  if (flatPrefillPlanSupported) {
    // M > 1 never selects a 4-row decode pipeline: dispatchOp(op, M) uses
    // op.pipe / op.wgX for every M > 1.
    const opEntry = (op) => ({ pipe: op.pipe, bg: op.bg, mode: 'fixed', x: op.wgX, y: 1 });
    const convWgM = gdnConvVec4 ? Math.ceil(QKV_DIM / 256) : Math.ceil(QKV_DIM / 64);
    const buildLayers = (target) => {
      if (gpuEmbedLookup) {
        // Task 6620: fused prefix (writes x + xn, one WG per token) replaces the
        // lookup prefix and layer 0's attn_norm below.
        if (fusedEmbedNorm) {
          for (const eo of embedNormOps) {
            target.push({ pipe: embedNormPipe, bg: eo.bg, mode: 'm', x: 1, y: 1 });
          }
        } else {
          for (const eo of embedLookupOps) {
            target.push({ pipe: embedLookupPipe, bg: eo.bg, mode: 'embed', x: 1, y: 1 });
          }
        }
      }
      for (let li = 0; li < gpuLayers.length; li++) {
        const l = gpuLayers[li];
        // attnNorm tiles one token per workgroup -> M workgroups. Task 6540:
        // for li > 0 the fused prefill tail norm folds layer li-1's res_post
        // (residual add + abliteration + RMS telemetry) into this layer's attn
        // RMSNorm, so it replaces the plain attnNorm here (one dispatch fewer).
        // Task 6620: layer 0's attn RMSNorm is folded into the fused embed prefix.
        const normEntry = li > 0 && prefillFusedTailNorm ? l.prefillTailNormFused : l.attnNorm;
        if (!(fusedEmbedNorm && li === 0)) {
          target.push({ pipe: normEntry.pipe, bg: normEntry.bg, mode: 'm', x: 1, y: 1 });
        }
        for (const op of l.projOps) target.push(opEntry(op));
        if (l.kind === 'gdn') {
          if (gdnFusedConvStep) {
            target.push({ pipe: pipes.gdnStepFused, bg: l.fusedStepBg, mode: 'fixed', x: cfg.ssm_nv, y: 1 });
          } else {
            target.push({ pipe: pipes.gdnConv, bg: l.convBg, mode: 'fixed', x: convWgM, y: 1 });
            target.push({ pipe: pipes.gdnStep, bg: l.stepBg, mode: 'fixed', x: cfg.ssm_nv, y: 1 });
          }
          target.push(opEntry(l.out));
        } else {
          target.push({ pipe: pipes.fullPrep, bg: l.prepBg, mode: 'fullPrep', x: cfg.n_head + cfg.n_kv_head, y: 1 });
          // The generic M > 1 walk picks the GQA-grouped batch kernel when it
          // exists, else the per-head batch kernel; both scan the KV prefix once
          // per head/tile for every chunk row, so their grid is M-independent.
          if (pipes.fullAttnBatchGqa && l.attnBatchGqaBg) {
            target.push({ pipe: pipes.fullAttnBatchGqa, bg: l.attnBatchGqaBg, mode: 'fixed', x: gqaBatchWgX, y: 1 });
          } else {
            target.push({ pipe: pipes.fullAttnBatch, bg: l.attnBatchBg, mode: 'fixed', x: cfg.n_head, y: 1 });
          }
          target.push(opEntry(l.o));
        }
        target.push({ pipe: pipes.resAddNorm, bg: l.resAddNorm.bg, mode: 'm', x: 1, y: 1 });
        if (l.ffnFusedOp) {
          target.push(opEntry(l.ffnFusedOp));
        } else {
          target.push(opEntry(l.ffnGate));
          target.push(opEntry(l.ffnUp));
          target.push({ pipe: pipes.swiglu, bg: swigluBg, mode: 'swiglu', x: 1, y: 1 });
        }
        target.push(opEntry(l.ffnDown));
        // Task 6540: layer li's residual tail is folded into layer li+1's fused
        // norm entry, so only the LAST layer keeps a standalone res_post (it feeds
        // the output norm). Without the fusion every layer keeps it.
        if (!prefillFusedTailNorm || li === gpuLayers.length - 1) {
          target.push({ pipe: pipes.resPost, bg: l.resPostBg, mode: 'm', x: 1, y: 1 });
        }
      }
    };
    // Only the head tail entries; the layer body is concatenated afterwards so
    // both tail plans reuse the SAME layer entry objects.
    const buildTail = (target, withPen) => {
      // Single-pass final-chunk head: finalNorm (row M - 1) -> [penalty bitmap]
      // -> lm_head chunks -> topk_cand, all inside the SAME compute pass.
      target.push({ pipe: outputNormX.pipe, bg: outputNormX.bg, mode: 'fixed', x: outputNormX.wgX, y: 1 });
      if (withPen) {
        prefillPlanPenEntry = { pipe: penaltyTokensPipe, bg: fusedHead.penaltyTokensBg, mode: 'pen', x: 1, y: 1 };
        target.push(prefillPlanPenEntry);
      }
      for (const c of fusedHead.chunks) {
        target.push({ pipe: lmHeadPipe, bg: c.bg, mode: 'fixed', x: c.wg, y: 1 });
      }
      target.push({ pipe: topkCandPipe, bg: fusedHead.topkCandBg, mode: 'fixed', x: TOPK_GROUPS, y: 1 });
    };
    buildLayers(prefillPlanBody);
    if (fusedHead && outputNormX && lmHeadPipe && penaltyTokensPipe && topkCandPipe) {
      const tailNoPen = [];
      const tailPen = [];
      buildTail(tailNoPen, false);
      buildTail(tailPen, true);
      // Reuse the body's entry objects verbatim; only the array wrappers differ.
      prefillPlanTailNoPen.push(...prefillPlanBody, ...tailNoPen);
      prefillPlanTailPen.push(...prefillPlanBody, ...tailPen);
    }
    for (const plan of [prefillPlanBody, prefillPlanTailNoPen, prefillPlanTailPen]) {
      freezePlan(plan);
    }
  }

  // Task 6305: every upload site has now consumed its prefetched buffer. Any
  // buffer still parked here was never claimed (e.g. an unused projection
  // fallback); destroy it so overlapped init leaves zero stray VRAM.
  flushPrefetchedWeights();

  // ---- Exact n-gram speculative decoding (task 6090) ------------------------
  // Greedy prompt-lookup decoding verifies [nextTok, d1..dk] in ONE batched
  // forward pass (M = k+1 <= BATCH_CAP). Verification reads a top-512 candidate
  // list per position from a single consolidated readback; the accepted prefix
  // plus one bonus token is then bit-identical to 1-token-at-a-time decode.
  //
  // Rollback: full-attention KV slots are rewound by `pos` alone (future writes
  // overwrite them), but the hybrid GDN recurrence is cumulative, so the live
  // convState/ssmState buffers are checkpointed (COPY_SRC -> checkpoint) before
  // the verify pass and restored (COPY_DST) only when a draft is rejected. The
  // confirmed prefix is then replayed in one tiny batched pass.
  //
  // All speculative buffers are allocated lazily on the first usable draft, so a
  // turn that never drafts pays 0 extra VRAM; if the checkpoint would not fit
  // the adapter limits, `specUnavailable` permanently falls back to standard
  // 1-token decode.
  const SPEC_MAX_DRAFT = 3;
  let spec = null;
  let specUnavailable = false;

  function ensureSpec() {
    if (spec) return spec;
    if (specUnavailable) return null;
    if (BATCH_CAP <= 1) { specUnavailable = true; return null; }
    const M = Math.min(BATCH_CAP, SPEC_MAX_DRAFT + 1);
    try {
      // 1. GDN checkpoint buffers (per GDN layer: conv ring + ssm matrix).
      const ckpt = [];
      let ckptBytes = 0;
      for (const l of gpuLayers) {
        if (l.kind !== 'gdn') continue;
        const cb = l.convBytes;
        const sb = l.ssmBytes;
        if (cb > maxStorage || sb > maxStorage) { specUnavailable = true; return null; }
        const conv = allocBuffer({ size: Math.max(16, cb), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        const ssm = allocBuffer({ size: Math.max(16, sb), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        ckpt.push({ l, conv, ssm });
        ckptBytes += cb + sb;
      }
      const specBudget = Math.min(maxStorage, maxBuf, 64 * 1024 * 1024);
      if (ckptBytes > specBudget) { specUnavailable = true; return null; }

      // 2. Verification scratch. Task 6245: when the fused lm_head top-K head is
      //    available we never allocate an [M, VOCAB] logits tensor. Each verified
      //    row runs the fused head over the SAME weight chunks with its own
      //    repeat-penalty bitmap and per-workgroup top-2 candidates; a 256-group
      //    merge then fills the exact telemetry layout. The generic path (no
      //    fused head) keeps the full-logits fallback unchanged.
      const useFusedVerify = !!fusedHead && !!lmHeadPipe && !!penaltyTokensPipe && !!topkCandPipe;
      const verifyXn = createZeroStorage(BATCH_CAP * E * 4);
      // Task 6550: ONE packed M-row telemetry buffer, `ids|vals` per position,
      // so no two verified rows ever share a byte range.
      const telemBytes = verifyTelemetryBytes(M);
      const telem = createZeroStorage(telemBytes);
      const readback = allocBuffer({
        size: telemBytes + N_LAYER * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });

      // 3. Per-position repeat-penalty history (base history + i draft tokens).
      const histBufs = [];
      for (let m = 0; m < M; m++) {
        histBufs.push(allocBuffer({
          size: Math.max(16, cfg.max_ctx * 4),
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        }));
      }
      const rpU = [];
      const rpU32 = [];
      const rpF32 = [];
      for (let m = 0; m < M; m++) {
        const ab = new ArrayBuffer(16);
        const u = new Uint32Array(ab);
        const f = new Float32Array(ab);
        u[1] = VOCAB;
        rpU32.push(u);
        rpF32.push(f);
        rpU.push(createUniformU32(u));
      }

      // 4. Output-norm over all M rows (rmsnorm already tiles by workgroup_id).
      const normOp = makeNormOp(manifest.output_norm_ptr, scratch.x, verifyXn);
      let fusedVerify = null;
      let logitsChunks = null;
      let rows = null;
      let rowStride = 0;
      let mvs = null;
      let rpBgs = null;
      let topkBgs = null;
      if (useFusedVerify) {
        const candCount = fusedHead.candCount;
        const topkCandU = createUniformU32(new Uint32Array([candCount, TOPK_GROUPS, 0, 0]));
        // Task 6470: per-position compact unique-token list + unique-count word
        // (bounded by max_ctx, not VOCAB).
        const penTokens = [];
        const penCounts = [];
        const pmU = [];
        const pmU32 = [];
        const pmBgs = [];
        const candIds = [];
        const candVals = [];
        const lmBgs = [];
        const lmUs = [];
        const tkBgs = [];
        for (let m = 0; m < M; m++) {
          penTokens.push(createZeroStorage(Math.max(16, cfg.max_ctx * 4)));
          penCounts.push(createZeroStorage(16));
          const ab = new ArrayBuffer(16);
          const u = new Uint32Array(ab);
          u[1] = VOCAB;
          u[2] = cfg.max_ctx;
          pmU32.push(u);
          pmU.push(createUniformU32(u));
          pmBgs.push(createBg({
            layout: layoutFor(penaltyTokensPipe),
            entries: [
              { binding: 0, resource: { buffer: penTokens[m] } },
              { binding: 1, resource: { buffer: histBufs[m] } },
              { binding: 2, resource: { buffer: penCounts[m] } },
              { binding: 3, resource: { buffer: pmU[m] } },
              { binding: 4, resource: { buffer: stepHdrU, offset: 0, size: 16 } },
            ],
          }));
          candIds.push(createZeroStorage(candCount * 4));
          candVals.push(createZeroStorage(candCount * 4));
          const rowBgs = [];
          const rowUs = [];
          for (let i = 0; i < headChunks.length; i++) {
            const c = fusedHead.chunks[i];
            const ab2 = new ArrayBuffer(32);
            const u2 = new Uint32Array(ab2);
            const f2 = new Float32Array(ab2);
            u2[0] = c.rows;
            u2[1] = E;
            u2[2] = c.rowStart;
            u2[3] = fusedHead.candOffsets[i];
            u2[5] = m * E; // x_row_base: this row's activation slice
            f2[4] = 1.0;
            const ub = createUniformU32(u2);
            rowUs.push({ buf: ub, u32: u2, f32: f2 });
            rowBgs.push(createBg({
              layout: layoutFor(lmHeadPipe),
              entries: [
                { binding: 0, resource: { buffer: c.w } },
                { binding: 1, resource: { buffer: verifyXn } },
                { binding: 2, resource: { buffer: penTokens[m] } },
                { binding: 3, resource: { buffer: candIds[m] } },
                { binding: 4, resource: { buffer: candVals[m] } },
                { binding: 5, resource: { buffer: ub } },
                { binding: 6, resource: { buffer: penCounts[m] } },
              ],
            }));
          }
          lmBgs.push(rowBgs);
          lmUs.push(rowUs);
          tkBgs.push(createBg({
            layout: layoutFor(topkCandPipe),
            entries: [
              { binding: 0, resource: { buffer: candIds[m] } },
              { binding: 1, resource: { buffer: candVals[m] } },
              { binding: 2, resource: { buffer: telem, offset: verifyTelemetryOffsets(m).ids, size: TELEM_TOPK_BYTES } },
              { binding: 3, resource: { buffer: telem, offset: verifyTelemetryOffsets(m).vals, size: TELEM_TOPK_BYTES } },
              { binding: 4, resource: { buffer: topkCandU } },
            ],
          }));
        }
        fusedVerify = { candCount, penTokens, penCounts, pmU, pmU32, pmBgs, candIds, candVals, lmBgs, lmUs, topkBgs: tkBgs };
      } else {
        // 5. Generic fallback: one padded full-vocab logits row per position and
        //    the standard repeat-penalty + top-k reduce over each row.
        rowStride = alignUp(VOCAB * 4, 256);
        logitsChunks = headChunks.map((c) => createZeroStorage(M * c.rows * 4));
        rows = createZeroStorage(M * rowStride);
        const headPipe = pipes.mv[head.ty];
        if (!headPipe) { specUnavailable = true; return null; }
        const wBufs = lmHeadOps.map((op) => op.wBuf);
        if (wBufs.length !== headChunks.length || wBufs.some((b) => !b)) { specUnavailable = true; return null; }
        const mkHead = (wBuf, rowsN, yBuf) => {
          const uBuf = createUniformU32(new Uint32Array([rowsN, E, 0, 0]));
          const bg = createBg({
            layout: layoutFor(headPipe),
            entries: [
              { binding: 0, resource: { buffer: wBuf } },
              { binding: 1, resource: { buffer: verifyXn } },
              { binding: 2, resource: { buffer: yBuf } },
              { binding: 3, resource: { buffer: uBuf } },
              { binding: 4, resource: { buffer: batchU } },
            ],
          });
          return { pipe: headPipe, bg, wgX: matvecWgCount(rowsN) };
        };
        mvs = headChunks.map((c, i) => mkHead(wBufs[i], c.rows, logitsChunks[i]));

        // 6. Per-position rep_penalty + top-k bind groups.
        const topkU = createUniformU32(new Uint32Array([VOCAB, TOPK_GROUPS, 0, 0]));
        rpBgs = [];
        topkBgs = [];
        for (let m = 0; m < M; m++) {
          rpBgs.push(createBg({
            layout: layoutFor(pipes.repPenalty),
            entries: [
              { binding: 0, resource: { buffer: rows, offset: m * rowStride, size: rowStride } },
              { binding: 1, resource: { buffer: histBufs[m] } },
              { binding: 2, resource: { buffer: rpU[m] } },
            ],
          }));
          topkBgs.push(createBg({
            layout: layoutFor(pipes.topk),
            entries: [
              { binding: 0, resource: { buffer: rows, offset: m * rowStride, size: rowStride } },
              { binding: 1, resource: { buffer: telem, offset: verifyTelemetryOffsets(m).ids, size: TELEM_TOPK_BYTES } },
              { binding: 2, resource: { buffer: telem, offset: verifyTelemetryOffsets(m).vals, size: TELEM_TOPK_BYTES } },
              { binding: 3, resource: { buffer: topkU } },
            ],
          }));
        }
      }

      // Register every verify-mode allocation as lazy so getMemorySummary()
      // reports it only once a verify pass is actually requested and destroy()
      // releases it (task 6255).
      const lazyList = [verifyXn, telem, readback, ...histBufs, ...rpU];
      if (fusedVerify) {
        lazyList.push(...fusedVerify.penTokens, ...fusedVerify.penCounts, ...fusedVerify.candIds, ...fusedVerify.candVals, ...fusedVerify.pmU);
        for (const rowUs of fusedVerify.lmUs) for (const ru of rowUs) lazyList.push(ru.buf);
      } else {
        if (logitsChunks) lazyList.push(...logitsChunks);
        if (rows) lazyList.push(rows);
      }
      for (const c of ckpt) lazyList.push(c.conv, c.ssm);
      for (const b of lazyList) {
        if (!b) continue;
        lazyBuffers.add(b);
        uniformBuffers.delete(b);
      }

      spec = {
        M,
        fused: fusedVerify,
        ckpt,
        verifyXn,
        logitsChunks,
        rows,
        rowStride,
        telem,
        readback,
        histBufs,
        // Task 6375: no checkpoint exists until a verify preEncode snapshots it.
        ckptValid: false,
        rpU32,
        rpF32,
        normOp,
        mvs,
        rpBgs,
        topkBgs,
        histU32: new Uint32Array(cfg.max_ctx),
        draftU32: new Uint32Array(SPEC_MAX_DRAFT),
        ids: new Uint32Array(M * TOPK_TOTAL),
        vals: new Float32Array(M * TOPK_TOTAL),
        rms: new Float32Array(N_LAYER),
      };
      return spec;
    } catch (_err) {
      // Allocation/limit failure: seamless permanent fallback, 0 extra VRAM.
      specUnavailable = true;
      spec = null;
      return null;
    }
  }

  // Restore the pre-verify GDN state (only called when a draft was rejected).
  // A checkpoint is valid only if the current turn snapshotted it after the last
  // reset; a stale copy must never be restored (resetState clears the flag).
  function restoreGdnCheckpoint() {
    if (!spec || !spec.ckptValid) return;
    const enc = device.createCommandEncoder();
    for (const c of spec.ckpt) {
      enc.copyBufferToBuffer(c.conv, 0, c.l.convState, 0, c.l.convBytes);
      enc.copyBufferToBuffer(c.ssm, 0, c.l.ssmState, c.l.ssmOffset || 0, c.l.ssmBytes);
    }
    device.queue.submit([enc.finish()]);
    spec.ckptValid = false;
  }

  // Single consolidated readback of the M per-position top-k blocks + RMS slice.
  async function readVerifyTelemetry(M) {
    const sp = spec;
    await mapBufferForRead(sp.readback);
    try {
      const ab = sp.readback.getMappedRange();
      const u32 = new Uint32Array(ab);
      const f32 = new Float32Array(ab);
      const per = TELEM_ROW_BYTES >> 2; // u32/f32 words per verified position
      for (let m = 0; m < M; m++) {
        sp.ids.set(u32.subarray(m * per, m * per + TOPK_TOTAL), m * TOPK_TOTAL);
        sp.vals.set(f32.subarray(m * per + TOPK_TOTAL, m * per + 2 * TOPK_TOTAL), m * TOPK_TOTAL);
      }
      sp.rms.set(f32.subarray(M * per, M * per + N_LAYER));
      return sp;
    } finally {
      try { sp.readback.unmap(); } catch (_) {}
    }
  }

  // Reusable WASM scratch for embedding lookup (BATCH_CAP rows).
  const embedWasmPtr = wasm.denno_alloc(E * 4);
  const embedAll = new Float32Array(BATCH_CAP * E);
  // Task 6565: cached views for the untied-embedding host upload. The per-token
  // path used to allocate a WASM-memory view and an `embedAll.subarray` per
  // encode; both are now cached (keyed by WASM buffer / row count).
  let embedRowView = null;
  let embedRowBuf = null;
  const embedSlices = new Map();
  function embedSliceFor(len) {
    let s = embedSlices.get(len);
    if (!s) { s = embedAll.subarray(0, len); embedSlices.set(len, s); }
    return s;
  }
  let refusalCalibrated = false;
  let lastRms = new Float32Array(N_LAYER);

  // ---- Exact multi-turn prefix / KV+GDN state reuse -------------------------
  // gpuFedIds is the EXACT ordered list of token ids whose forward pass has been
  // submitted into GPU state (convState/ssmState for GDN layers, kvK/kvV for full
  // attention layers). gpuControlsSig is the controls signature (all N_LAYER*4
  // needle floats + refusalCalibrated) those tokens were run under. A non-empty
  // pair means the current GPU state is exactly the result of `gpuFedIds` under
  // `gpuControlsSig`, so a strictly-extending prompt can be continued instead of
  // re-prefilled. Anything that breaks the invariant sets `prefixCachePoisoned`.
  const gpuFedIds = [];
  let gpuControlsSig = null;
  let prefixCachePoisoned = false;
  // Snapshot of the last controls uploaded to the GPU (bit-exact Float32 view).
  const currentControls = new Float32Array(N_LAYER * 4);
  const currentControlsU32 = new Uint32Array(currentControls.buffer, 0, N_LAYER * 4);

  function controlsSignature() {
    let s = refusalCalibrated ? '1' : '0';
    for (let i = 0; i < currentControlsU32.length; i++) s += ':' + currentControlsU32[i].toString(16);
    return s;
  }

  function syncControlsFromWasm() {
    const ptr = wasm.denno_alloc(N_LAYER * 4 * 4);
    const n = wasm.denno_read_controls(ptr, N_LAYER);
    const arr = new Float32Array(wasm.memory.buffer, ptr, n * 4);
    device.queue.writeBuffer(scratch.controls, 0, arr);
    // Track the exact controls currently materialized in GPU state.
    currentControls.set(arr.subarray(0, Math.min(arr.length, currentControls.length)));
    wasm.denno_dealloc(ptr, N_LAYER * 4 * 4);
    // Needle / abliteration controls changed: drop every cached uniform so the
    // next decode re-uploads unconditionally (no stale flag can survive).
    invalidateUniformCache();
  }

  function syncRefusalDirs(floatArray) {
    device.queue.writeBuffer(scratch.refusalDirs, 0, floatArray);
    refusalCalibrated = true;
    // Abliteration directions changed: the refusal flag / controls may differ.
    invalidateUniformCache();
  }

  // Initialize default controls (all scales = 1.0, abliterate = 0.0) and verify 0 validation errors!
  syncControlsFromWasm();
  const initValErr = await device.popErrorScope();
  if (initValErr) {
    throw new Error('WebGPU init validation error: ' + initValErr.message);
  }

  function resetState() {
    historyUpload.reset();
    // Uniform dirty cache is state-scoped: a reset discards it wholesale.
    invalidateUniformCache();
    // Any full reset discards the reusable prefix and clears any poisoned flag.
    gpuFedIds.length = 0;
    gpuControlsSig = null;
    prefixCachePoisoned = false;
    // Task 6375: any speculative GDN checkpoint copy is now stale; forbid a
    // restore until the next verify pass re-snapshots the live state.
    if (spec) spec.ckptValid = false;
    // The static state set (conv/ssm/kv + repeat-penalty history + telemetry) is
    // fixed at init, so the reset buffer count is deterministic across runs.
    // clearGpuBuffers batches every clearBuffer into ONE encoder submit (or a
    // single reusable-zero-chunk writeBuffer loop on a runtime without
    // clearBuffer) -- never a fresh multi-MB Uint8Array. Lazily allocated
    // speculative per-position history buffers are fully rewritten for their
    // exact histLen on every verify pass, so they need no reset zeroing.
    const cleared = clearGpuBuffers(device, stateBuffersToZero);
    perfStats.resetClearCalls += 1;
    perfStats.resetClearBuffers += cleared.bufferCount;
    perfStats.resetClearWriteBufferCalls += cleared.writeBufferCalls;
    if (!cleared.usedClearBuffer) perfStats.resetClearFallbacks += 1;
  }

  // Forget the reusable prefix without touching GPU state. The next generate()
  // fail-closes to a full reset because gpuFedIds becomes empty.
  function invalidatePrefixCache() {
    gpuFedIds.length = 0;
    gpuControlsSig = null;
  }

  // Dispatch a pre-built op. `M` is the token count of this encode pass: a MatVec
  // op carrying a decode pipeline runs the 4-row/16-row-WG kernel only for a
  // single-token decode (M == 1) and keeps the batched 2-row pipeline for prefill.
  function dispatchOp(pass, op, M) {
    const dec = op.decPipe && M === 1;
    // Task 6555: a narrow projection's decode op carries the small-N (4 rows/WG)
    // pipeline; it shares the exact bind group of the wide decode op, so only the
    // pipeline + workgroup count change.
    const smallN = dec && op.decSmallPipe;
    pass.setPipeline(dec ? (smallN || op.decPipe) : op.pipe);
    pass.setBindGroup(0, dec ? (smallN ? (op.decSmallBg || op.bg) : (op.decBg || op.bg)) : op.bg);
    pass.dispatchWorkgroups(dec ? (smallN ? op.decSmallWgX : op.decWgX) : op.wgX);
  }

  // Encode one batched prefill chunk (or a single decode step) into ONE command buffer
  // and submit it with a single queue.submit.
  function encodeChunk(tokens, basePos, opts) {
    const M = tokens.length;
    const needLogits = !!(opts && opts.needLogits);
    // Explicit full-vocab logits request (diagnostics / verify-style readback).
    // Forces the generic lm_head -> full logits buffer -> repeat penalty -> topk
    // chain even when the fused single-pass head is available.
    const fullLogits = !!(opts && opts.fullLogits);
    const verify = !!(opts && opts.verify);
    const captureFlag = opts && opts.capture ? 1 : 0;
    const history = opts && opts.history ? opts.history : null;
    const repeatPenalty = (opts && opts.repeatPenalty) || 1.12;

    // Task 6215: a standard single-token decode with the fused head can fold
    // finalNorm + lm_head + topk_cand into the SAME compute pass as the
    // transformer layers (no copyBufferToBuffer, no second pass boundary).
    // Task 6310: the final prefill chunk (M > 1, needLogits) does the same, but
    // normalizes ONLY row M - 1 -- the sole row lm_head reads -- in 1 workgroup
    // instead of M. verify / fullLogits keep their existing exact paths.
    const singlePassDecode = M === 1 && !verify && needLogits && !!fusedHead && !fullLogits;
    const singlePassPrefillTail = M > 1 && !verify && needLogits && !!fusedHead && !fullLogits;
    const singlePassHead = singlePassDecode || singlePassPrefillTail;
    // Task 6495: greedy decode (temperature <= 0 or topK == 1) can replace the
    // final topk_cand merge with a single-workgroup argmax that yields one u32
    // token id, so only 4 bytes are copied back. Only a fused single-token
    // decode can take it; sampling / prefill / verify keep the ranked path.
    const greedy = !!(opts && opts.greedy) && singlePassDecode && !!greedyArgmaxPipe && !!fusedHead && !!fusedHead.greedyArgmaxBg;
    // A change in M (prefill -> decode, or chunk resize) invalidates every
    // cached uniform; the new shape must be re-uploaded from scratch.
    if (M !== lastEncodeM) {
      invalidateUniformCache();
      lastEncodeM = M;
    }

    // 1. Embedding rows. Tied-embedding models reuse the resident lm_head chunk
    //    buffers on the GPU (upload only M token ids); untied models keep the
    //    WASM dequant + f32 upload fallback.
    if (gpuEmbedLookup) {
      // Task 6485: a single-token decode reads its token id from the shared step
      // header, so the per-token tok_buf upload is only issued for M > 1.
      if (M > 1) {
        for (let m = 0; m < M; m++) embedTokU32[m] = tokens[m] >>> 0;
        writeUniformDirect(embedTokBuf, 0, embedTokU32, 0, M);
      }
      for (const eo of embedLookupOps) {
        eo.u32[3] = M;
        writeUniformCached(eo.u, eo.u32);
      }
      // Task 6620: the fused embed+norm params uniform carries M per chunk (its
      // eps / chunk range are static). Coalesced, so a steady decode issues no
      // extra writeBuffer.
      for (const eo of embedNormOps) {
        eo.u32[3] = M;
        writeUniformCached(eo.u, eo.u32);
      }
    } else {
      if (untiedStreaming && untiedEmbedReady >= M) {
        // Task 6635: rows were streamed + dequantised from OPFS by
        // `prefetchEmbedRows` immediately before this encode; upload them
        // straight to `scratch.x` with no per-row WASM call.
        writeUniformDirect(scratch.x, 0, embedSliceFor(M * E));
        untiedEmbedReady = 0;
      } else {
        if (embedRowBuf !== wasm.memory.buffer) {
          embedRowView = new Float32Array(wasm.memory.buffer, embedWasmPtr, E);
          embedRowBuf = wasm.memory.buffer;
        }
        for (let m = 0; m < M; m++) {
          wasm.denno_embed_row(tokens[m] >>> 0, embedWasmPtr, E);
          embedAll.set(embedRowView, m * E);
        }
        writeUniformDirect(scratch.x, 0, embedSliceFor(M * E));
      }
    }

    // 2. Per-chunk uniforms written in place into pre-allocated views (zero alloc).
    //    Dirty tracking skips the redundant queue.writeBuffer calls on a steady
    //    decode token, where only token id / position / history length change.
    const v = tokenViews;
    v.batch[0] = M;
    writeUniformCached(batchU, v.batch);
    v.swiglu[0] = M * FF;
    writeUniformCached(swigluU, v.swiglu);
    v.conv[0] = QKV_DIM;
    v.conv[1] = cfg.ssm_d_conv;
    v.conv[2] = M;
    writeUniformCached(convU, v.conv);

    v.gdnU32[0] = cfg.ssm_nk;
    v.gdnU32[1] = cfg.ssm_nv;
    v.gdnU32[2] = cfg.ssm_dk;
    v.gdnU32[3] = cfg.ssm_dv;
    v.gdnF32[4] = cfg.rms_eps;
    v.gdnU32[5] = M;
    // Task 6465: fused conv+step params (dconv, convBase). The plain step kernel
    // ignores these two trailing words (_p0/_p1), so one shared uniform is safe.
    v.gdnU32[6] = cfg.ssm_d_conv;
    v.gdnU32[7] = cfg.ssm_nv * 2 + cfg.ssm_dv;
    writeUniformCached(gdnU, v.gdnU32);

    // Task 6485: the shared step header doubles as the full_prep params uniform
    // (base_pos, hist_len, token, then the static model dims). full_attn reads
    // the same buffer as a 32-byte prefix, so ONE writeBuffer below feeds both.
    // Task 6660: only the 16 B dynamic prefix of the step header changes per
    // step. The static dims tail (words 3..11) was uploaded once at init, so the
    // per-encode write below is a 16 B partial update instead of 48 B.
    v.step[0] = basePos >>> 0;
    v.step[1] = 0; // hist_len is filled in once the repeat-penalty plan is known
    v.step[2] = M === 1 ? (tokens[0] >>> 0) : 0;
    v.step[3] = 0;
    // Batched prefill attention (M > 1): one KV scan per head for all chunk rows.
    if (M > 1) {
      v.fullAttnBatch[0] = cfg.n_head;
      v.fullAttnBatch[1] = cfg.n_kv_head;
      v.fullAttnBatch[2] = cfg.head_dim;
      v.fullAttnBatch[3] = basePos;
      v.fullAttnBatch[4] = M;
      writeUniformCached(fullAttnBatchU, v.fullAttnBatch);
    }

    const refFlag = refusalCalibrated && !captureFlag ? 1 : 0;
    v.postFlags[0] = refFlag;
    v.postFlags[1] = captureFlag;
    v.postFlags[2] = M;
    v.postFlags[3] = 0;
    writeUniformCached(postFlagsU, v.postFlags);
    // Task 6455: the fused residual-tail + RMSNorm ops carry the same per-token
    // refusal / capture flags in their own params uniform. The write is coalesced,
    // so a steady decode token with unchanged flags issues zero writeBuffer calls.
    if (fusedNormOps.length > 0) {
      for (const op of fusedNormOps) {
        op.u32[3] = refFlag;
        op.u32[4] = captureFlag;
        writeUniformCached(op.uBuf, op.u32);
      }
    }
    // Task 6540: refresh each fused prefill tail-norm op's params uniform with the
    // current m / refusal / capture flags and the layer's live needle scale /
    // abliteration strength (mirrors scratch.controls). Coalesced, so a steady
    // chunk with unchanged controls and M issues zero writeBuffer calls.
    if (prefillNormOps.length > 0 && M > 1) {
      for (const op of prefillNormOps) {
        const lb = op.layer * 4;
        op.u32[3] = M;
        op.u32[4] = refFlag;
        op.u32[5] = captureFlag;
        op.f32[6] = currentControls[lb + 1];
        op.f32[7] = currentControls[lb + 2];
        writeUniformCached(op.uBuf, op.u32);
      }
    }

    // 3. Repeat-penalty history: upload the prompt ONCE, then append only the new
    //    token(s) at the incremental cursor. A max_ctx wrap triggers a full rewrite.
    let rpPlan = null;
    if (needLogits && history && history.length > 0 && repeatPenalty > 1.001) {
      const plan = historyUpload.plan(history.length, rpPlanScratch);
      rpPlan = plan;
      if (plan.mode === 'full') {
        for (let k = 0; k < plan.count; k++) v.historyDelta[k] = history[plan.histStart + k] >>> 0;
        writeUniformDirect(scratch.historyBuf, 0, v.historyDelta.subarray(0, plan.count));
      } else if (plan.mode === 'append') {
        if (plan.count === 1) {
          v.singleTok[0] = history[plan.histStart] >>> 0;
          writeUniformDirect(scratch.historyBuf, plan.bufferOffset * 4, v.singleTok);
        } else {
          for (let k = 0; k < plan.count; k++) v.historyDelta[k] = history[plan.histStart + k] >>> 0;
          writeUniformDirect(scratch.historyBuf, plan.bufferOffset * 4, v.historyDelta.subarray(0, plan.count));
        }
      }
      // Task 6330: exact bytes pushed into the repeat-penalty history buffer.
      // Steady decode appends exactly one u32 (4 bytes) at `written * 4`; the
      // one-time prompt upload (full) or a multi-token delta (append) is the
      // only larger write, and `[0..written)` is never re-sent.
      perfStats.historyBytesUploaded += plan.count * 4;
      v.rpU32[0] = plan.histLen;
      v.rpU32[1] = VOCAB;
      v.rpF32[2] = repeatPenalty;
      // Task 6485: the fused single-pass head reads hist_len from the step header
      // and the penalty bitmap from penalty_tokens, so repPenU (generic head only)
      // is written solely on the generic decode / verify path.
      if (!singlePassHead) writeUniformCached(repPenU, v.rpU32);
    }

    // Fused single-pass head: stage the penalty bitmap parameters and the
    // per-chunk penalty scale BEFORE the compute pass. clearBuffer is an encoder
    // command and is illegal inside an open compute pass, so it also moves here.
    // Task 6310: the final prefill chunk selects input row M - 1 for finalNorm
    // (decode keeps row 0) through the same writable uniform.
    let fusedPen = 0;
    let fusedHLen = 0;
    if (singlePassHead) {
      fusedPen = rpPlan ? repeatPenalty : 1.0;
      fusedHLen = rpPlan ? rpPlan.histLen : 0;
      // Task 6485: penaltyTokensU is now fully constant (hist_len is read from
      // the shared step header, vocab / max_ctx are set at init), so no per-token
      // write is issued here.
      v.lmhF32[0] = fusedPen;
      for (const c of fusedHead.chunks) writeUniformCached(c.u, v.lmhF32, 16);
      // input row offset: 0 for decode, M - 1 for the prefill tail. Output is
      // always scratch.logitXn row 0, exactly what lm_head reads (x_row_base 0).
      outputNormX.u32[2] = singlePassPrefillTail ? (M - 1) : 0;
      writeUniformCached(outputNormX.uBuf, outputNormX.u32);
    }

    // Task 6485: ONE shared step-header write refreshes every per-token scalar
    // (base_pos / hist_len / token) plus the static full_prep / full_attn dims.
    // A steady decode token therefore issues exactly this write plus the
    // delta-only repeat-penalty history append above.
    v.step[1] = (rpPlan ? rpPlan.histLen : 0) >>> 0;
    // Task 6660: 16 B partial update of the dynamic prefix only (see the init
    // upload of the static tail above). A 4-word subarray view is exactly 16 B on
    // both the browser writeBuffer and the mock device.
    writeUniformDirect(stepHdrU, 0, v.step.subarray(0, 4));
    perfStats.stepHeaderWriteCalls += 1;

    const enc = device.createCommandEncoder();
    // Optional pre-pass copies (GDN checkpoint, verify-history fan-out). They run
    // in the same submit, ordered before the transformer compute below.
    if (opts && typeof opts.preEncode === 'function') opts.preEncode(enc);
    // Task 6470: reset the unique-token COUNT once per active-penalty single-pass
    // head encode (4 bytes). When the penalty is inactive (penalty == 1.0 or the
    // history window is empty) NOTHING is cleared, written or dispatched for the
    // penalty, so the fused lm_head reads no penalty state at all.
    if (singlePassHead && fusedHLen > 0) enc.clearBuffer(scratch.penCount);
    const pass = enc.beginComputePass();
    perfStats.computePasses += 1;
    // Task 6320: a steady single-token decode (M == 1, fused single-pass head)
    // walks the pre-built flat dispatch plan instead of re-deriving the layer
    // graph. `samePipe` (computed once at init from the previous entry's
    // GPUComputePipeline) lets consecutive dispatches sharing one pipeline skip
    // the redundant pass.setPipeline call; `setPipelineCalls` / `setPipelineSkipped`
    // report the split through getPerfSummary().perfStats.
    // Task 6525: long-context split-K decode attention. A single-token decode
    // whose kv_len (base_pos + 1) reaches SPLIT_K_THRESHOLD splits the KV scan
    // across `splitKSplits` workgroups per (kv head, tile) and merges the partial
    // softmaxes in a second tiny pass. It needs a second pipeline/bind-group swap
    // per layer, which the flat decode plan cannot express, so the flat plan is
    // skipped for those chunks (the generic per-layer walk dispatches the split
    // pair). Short contexts keep the 1-pass kernel and the flat plan.
    const splitKDecode =
      M === 1 &&
      !!pipes.fullAttnGqaSplitK &&
      !!pipes.fullAttnGqaSplitKCombine &&
      splitKUsable &&
      basePos + 1 >= SPLIT_K_THRESHOLD;
    const useFlatDecode = singlePassDecode && flatDecodePlanSupported && !splitKDecode;
    // Task 6325: any M > 1 prefill chunk walks the flat prefill plan. The
    // single-pass final-chunk tail uses a plan variant with the head appended.
    const useFlatPrefill = M > 1 && flatPrefillPlanSupported;
    // Tied-embedding GPU lookup must land in scratch.x before the first
    // attnNorm dispatch reads it. Dispatches in one compute pass are ordered.
    // (The flat plans already carry the embed-lookup prefix, so skip it here.)
    if (gpuEmbedLookup && !useFlatDecode && !useFlatPrefill) {
      if (fusedEmbedNorm) {
        // Task 6620: one dispatch per head chunk computes x + layer-0 xn; the
        // per-layer walk below skips layer 0's attn_norm for this chunk.
        for (const eo of embedNormOps) {
          pass.setPipeline(embedNormPipe);
          pass.setBindGroup(0, eo.bg);
          pass.dispatchWorkgroups(M);
        }
      } else {
        const embedWg = embedWgCount(M);
        for (const eo of embedLookupOps) {
          pass.setPipeline(embedLookupPipe);
          pass.setBindGroup(0, eo.bg);
          pass.dispatchWorkgroups(embedWg);
        }
      }
    }
    // Task 6430: vec4 SwiGLU processes four columns per lane -> /1024.
    const swigluWg = Math.ceil((M * FF) / 1024);
    // vec4 conv: each of 64 lanes handles 4 channels -> 256 channels/WG.
    const convWg = gdnConvVec4 ? Math.ceil(QKV_DIM / 256) : Math.ceil(QKV_DIM / 64);

    if (useFlatDecode) {
      const plan = greedy
        ? (fusedHLen > 0 ? decodePlanPenGreedy : decodePlanNoPenGreedy)
        : (fusedHLen > 0 ? decodePlanPen : decodePlanNoPen);
      // Task 6590: walk the flat numeric / descriptor tables baked by freezePlan.
      // `pipes[i]` / `bgs[i]` are the exact pipeline / bind-group objects, the two
      // Uint32Array grid words are pre-resolved, and the two Uint8Array transition
      // flags carry the init-time samePipe / sameBg decision. No per-dispatch
      // object property read, no per-token grid resolution, no allocation.
      const dp = plan.pipes;
      const db = plan.bgs;
      const dwx = plan.wgXTable;
      const dwy = plan.wgYTable;
      const dps = plan.pipeSame;
      const dbs = plan.bgSame;
      const dn = plan.dispatchCount;
      for (let i = 0; i < dn; i++) {
        if (!dps[i]) pass.setPipeline(dp[i]);
        if (!dbs[i]) pass.setBindGroup(0, db[i]);
        pass.dispatchWorkgroups(dwx[i], dwy[i]);
      }
      // One telemetry update per token instead of four property writes per
      // dispatch (the plan totals are precomputed by freezePlan).
      perfStats.setPipelineCalls += plan.pipeSets;
      perfStats.setPipelineSkipped += plan.dispatchCount - plan.pipeSets;
      perfStats.setBindGroupCalls += plan.bgSets;
      perfStats.setBindGroupSkipped += plan.dispatchCount - plan.bgSets;
      perfStats.flatPlanDispatches += plan.dispatchCount;
    } else if (useFlatPrefill) {
      // Task 6325: flat prefill walk. Entry order / bind groups are exactly the
      // generic loop's; only the M-dependent grid is resolved here through the
      // compact tag. `lastPipe` starts null (a fresh pass has no bound pipeline)
      // and carries through the appended single-pass tail, so consecutive
      // lm_head chunk dispatches and the norm/attn tails also skip redundant
      // setPipeline calls.
      const plan = singlePassPrefillTail
        ? (fusedHLen > 0 ? prefillPlanTailPen : prefillPlanTailNoPen)
        : prefillPlanBody;
      // Task 6565: the penalty bitmap's prefill grid is the static 1-workgroup
      // tuple baked at init (its length comes from the step header), so no entry
      // is mutated per chunk.
      // Task 6490: resolve the two M-dependent grids ONCE per chunk instead of
      // recomputing them at every embed / swiglu entry in the per-layer walk.
      const embedWgFlat = gpuEmbedLookup ? embedWgCount(M) : 0;
      for (let i = 0; i < plan.length; i++) {
        const e = plan[i];
        if (!e.samePipe) pass.setPipeline(e.pipe);
        if (!e.sameBg) pass.setBindGroup(0, e.bg);
        let wx = e.x;
        let wy = e.y;
        switch (e.mode) {
          case 'm': wx = M; break;
          case 'swiglu': wx = swigluWg; break;
          case 'fullPrep': wy = M; break;
          case 'embed': wx = embedWgFlat; break;
          case 'pen': wx = 1; break;
        }
        pass.dispatchWorkgroups(wx, wy);
      }
      // One telemetry update per chunk (precomputed plan totals).
      perfStats.setPipelineCalls += plan.pipeSets;
      perfStats.setPipelineSkipped += plan.dispatchCount - plan.pipeSets;
      perfStats.setBindGroupCalls += plan.bgSets;
      perfStats.setBindGroupSkipped += plan.dispatchCount - plan.bgSets;
      perfStats.flatPlanDispatches += plan.dispatchCount;
    } else {

    // Task 6455: the fused residual tail only runs on the single-pass decode
    // path (fused head, M == 1), which is exactly the flat decode plan's shape.
    const decFuse = singlePassDecode && decodeFusedTail;

    for (let li = 0; li < N_LAYER; li++) {
      const l = gpuLayers[li];
      // attnNorm tiles one token per workgroup (wid.x == mi), so it MUST be
      // dispatched with M workgroups; dispatchOp would hardcode wgX=1 and leave
      // tokens 1..M-1 unnormalized.
      // Task 6455: on a single-pass decode with the fused tail active, layer
      // li > 0 dispatches the fused residual-tail + RMSNorm instead, which also
      // completes layer li-1's abliteration and RMS telemetry. This mirrors the
      // flat decode plan's op sequence exactly.
      // Task 6540: on an M > 1 prefill chunk with the fusion active, layer li > 0
      // dispatches the fused prefill tail norm (res_post + attn RMSNorm) instead.
      const prefillNorm = M > 1 && prefillFusedTailNorm && li > 0;
      const decNorm = decFuse && li > 0
        ? l.postNormFused
        : (prefillNorm ? l.prefillTailNormFused : l.attnNorm);
      // Task 6620: the fused embed prefix already wrote layer 0's xn.
      if (!(fusedEmbedNorm && li === 0)) {
        pass.setPipeline(decNorm.pipe);
        pass.setBindGroup(0, decNorm.bg);
        pass.dispatchWorkgroups(M);
      }

      if (l.kind === 'gdn') {
        // Grouped projection ops: packed groups first, then any single matvecs.
        for (const op of l.projOps) dispatchOp(pass, op, M);

        // Task 6465: when ssm_nv === ssm_nk every workgroup owns a private q/k
        // channel range, so the depthwise conv+SiLU folds into gdnStep and runs
        // as ONE dispatch with no conv_out round-trip. Otherwise the conv must
        // stay separate: when nv > nk several heads share the same q/k channels
        // and their conv_state ring buffers would be advanced once per sharing
        // head (and when nv < nk some q/k ranges would never be convolved).
        if (gdnFusedConvStep) {
          pass.setPipeline(pipes.gdnStepFused);
          pass.setBindGroup(0, l.fusedStepBg);
          pass.dispatchWorkgroups(cfg.ssm_nv);
        } else {
          pass.setPipeline(pipes.gdnConv);
          pass.setBindGroup(0, l.convBg);
          pass.dispatchWorkgroups(convWg);

          pass.setPipeline(pipes.gdnStep);
          pass.setBindGroup(0, l.stepBg);
          pass.dispatchWorkgroups(cfg.ssm_nv);
        }

        dispatchOp(pass, l.out, M);
      } else {
        // Grouped projection ops: packed groups first, then any single matvecs.
        for (const op of l.projOps) dispatchOp(pass, op, M);

        pass.setPipeline(pipes.fullPrep);
        pass.setBindGroup(0, l.prepBg);
        pass.dispatchWorkgroups(cfg.n_head + cfg.n_kv_head, M);

        if (M > 1 && pipes.fullAttnBatchGqa && l.attnBatchGqaBg) {
          // GQA-grouped batched prefill (task 6205): one 2D workgroup folds
          // G_TILE query heads of the same kv head, so each KV position is
          // fetched once per tile instead of once per head (n_kv_head * tiles
          // workgroups instead of n_head).
          pass.setPipeline(pipes.fullAttnBatchGqa);
          pass.setBindGroup(0, l.attnBatchGqaBg);
          pass.dispatchWorkgroups(gqaBatchWgX);
        } else if (M > 1) {
          // One workgroup per head scans the KV prefix once for every chunk row
          // (KV bandwidth / M vs the per-token decode grid).
          pass.setPipeline(pipes.fullAttnBatch);
          pass.setBindGroup(0, l.attnBatchBg);
          pass.dispatchWorkgroups(cfg.n_head);
        } else if (pipes.fullAttnGqa) {
          // GQA-grouped decode: one workgroup per (kv head, tile) covers G_TILE
          // query heads that share the same KV head, so each KV token is fetched
          // once per tile (not once per head) and the barrier tree runs once.
          if (splitKDecode && l.splitKBg && l.splitKCombineBg) {
            // Task 6525: long context. Pass 1 partitions the KV range across
            // splitKSplits workgroups per (kv head, tile); pass 2 merges the
            // partial (max, sum, weighted V) with the log-sum-exp identity and
            // writes the gated output. Both dispatch inside the same pass, so
            // storage ordering between them is exact.
            pass.setPipeline(pipes.fullAttnGqaSplitK);
            pass.setBindGroup(0, l.splitKBg);
            pass.dispatchWorkgroups(splitKWgTotal, M);
            pass.setPipeline(pipes.fullAttnGqaSplitKCombine);
            pass.setBindGroup(0, l.splitKCombineBg);
            pass.dispatchWorkgroups(gqaWgX, M);
          } else {
            pass.setPipeline(pipes.fullAttnGqa);
            pass.setBindGroup(0, l.attnBg);
            pass.dispatchWorkgroups(gqaWgX, M);
          }
        } else {
          pass.setPipeline(pipes.fullAttn);
          pass.setBindGroup(0, l.attnBg);
          pass.dispatchWorkgroups(cfg.n_head, M);
        }

        dispatchOp(pass, l.o, M);
      }

      // Residual 1 (needle attn_scale) + post-norm fused into one per-token pass.
      pass.setPipeline(pipes.resAddNorm);
      pass.setBindGroup(0, l.resAddNorm.bg);
      pass.dispatchWorkgroups(M);

      // SwiGLU FFN: one fused dispatch (gate+up+swiglu) when possible, else 3 passes.
      if (l.ffnFusedOp) {
        dispatchOp(pass, l.ffnFusedOp, M);
      } else {
        dispatchOp(pass, l.ffnGate, M);
        dispatchOp(pass, l.ffnUp, M);
        pass.setPipeline(pipes.swiglu);
        pass.setBindGroup(0, swigluBg);
        pass.dispatchWorkgroups(swigluWg);
      }
      if (decFuse) {
        // Task 6455: residual epilogue — the down-projection accumulates
        // straight into x, so the separate res_post pass is gone.
        pass.setPipeline(l.ffnDownRes.pipe);
        pass.setBindGroup(0, l.ffnDownRes.bg);
        pass.dispatchWorkgroups(l.ffnDownRes.wgX);
      } else {
        dispatchOp(pass, l.ffnDown, M);

        // Fused residual 2 (needle ffn_scale) + refusal abliteration + RMS/capture.
        // Task 6540: on an M > 1 prefill chunk this layer's tail is folded into
        // the next layer's fused prefill norm, so only the last layer runs the
        // standalone res_post here (it feeds the output norm).
        const foldTail = M > 1 && prefillFusedTailNorm && li < N_LAYER - 1;
        if (!foldTail) {
          pass.setPipeline(pipes.resPost);
          pass.setBindGroup(0, l.resPostBg);
          pass.dispatchWorkgroups(M);
        }
      }
    }

    // Single-pass head: finalNorm + penalty bitmap + fused lm_head chunks +
    // topk_cand all run in the SAME compute pass as the transformer layers.
    // WebGPU orders storage reads/writes between dispatches inside one pass, so
    // this is exact while removing the second pass boundary entirely. On a
    // prefill tail finalNorm dispatches ONE workgroup over row M - 1 (its row
    // offset uniform), instead of M workgroups over every chunk row.
    if (singlePassHead) {
      if (decFuse) {
        // Task 6455: the last layer's residual tail folded into the output norm.
        pass.setPipeline(outputNormXFused.pipe);
        pass.setBindGroup(0, outputNormXFused.bg);
        pass.dispatchWorkgroups(1);
      } else {
        dispatchOp(pass, outputNormX, 1);
      }
      if (fusedHLen > 0) {
        pass.setPipeline(penaltyTokensPipe);
        pass.setBindGroup(0, fusedHead.penaltyTokensBg);
        pass.dispatchWorkgroups(1);
      }
      pass.setPipeline(lmHeadPipe);
      for (const c of fusedHead.chunks) {
        pass.setBindGroup(0, c.bg);
        pass.dispatchWorkgroups(c.wg);
      }
      if (greedy) {
        // Task 6495: 1-WG greedy argmax instead of the ranked topk_cand merge.
        pass.setPipeline(greedyArgmaxPipe);
        pass.setBindGroup(0, fusedHead.greedyArgmaxBg);
        pass.dispatchWorkgroups(1);
      } else {
        pass.setPipeline(topkCandPipe);
        pass.setBindGroup(0, fusedHead.topkCandBg);
        pass.dispatchWorkgroups(TOPK_GROUPS);
      }
    }

    } // end !useFlatDecode

    pass.end();

    if (verify) {
      // Batched verification head. Fused path (task 6245): RMS-norm every row of
      // scratch.x, build a per-row repeat-penalty bitmap, run the fused lm_head
      // top-K kernel over the SAME weight chunks for each row (x_row_base picks
      // the row), then merge each row's candidates into its telemetry block. No
      // [M, VOCAB] logits buffer and no per-row chunk copies. Generic fallback:
      // assemble one padded logits row per position and run the standard
      // repeat-penalty + top-k reduce. Both land in one readback / one mapAsync.
      const sp = spec;
      const histLens = (opts && opts.histLens) || [];
      const usePen = !!(history && history.length > 0 && repeatPenalty > 1.001);
      if (sp.fused) {
        // Per-row penalty uniforms + unique-count clears happen BEFORE the pass
        // opens (clearBuffer is not a pass command). When the penalty is inactive
        // nothing is cleared and the lm_head runs with penalty == 1.0.
        const fv = sp.fused;
        for (let m = 0; m < M; m++) {
          const hLen = usePen ? Math.max(0, Math.min(cfg.max_ctx, histLens[m] | 0)) : 0;
          fv.pmU32[m][0] = hLen;
          device.queue.writeBuffer(fv.pmU[m], 0, fv.pmU32[m]);
          perfStats.writeBufferCalls += 1;
          for (const ru of fv.lmUs[m]) {
            ru.f32[4] = usePen ? repeatPenalty : 1.0;
            device.queue.writeBuffer(ru.buf, 0, ru.u32);
            perfStats.writeBufferCalls += 1;
          }
          if (usePen) enc.clearBuffer(fv.penCounts[m]);
        }
      } else if (usePen) {
        for (let m = 0; m < M; m++) {
          sp.rpU32[m][0] = Math.max(0, Math.min(cfg.max_ctx, histLens[m] | 0));
          sp.rpF32[m][2] = repeatPenalty;
          device.queue.writeBuffer(sp.rpU[m], 0, sp.rpU32[m]);
          perfStats.writeBufferCalls += 1;
        }
      }
      const lp = enc.beginComputePass();
      perfStats.computePasses += 1;
      lp.setPipeline(sp.normOp.pipe);
      lp.setBindGroup(0, sp.normOp.bg);
      lp.dispatchWorkgroups(M);
      if (sp.fused) {
        const fv = sp.fused;
        if (usePen) {
          lp.setPipeline(penaltyTokensPipe);
          for (let m = 0; m < M; m++) {
            lp.setBindGroup(0, fv.pmBgs[m]);
            lp.dispatchWorkgroups(1);
          }
        }
        lp.setPipeline(lmHeadPipe);
        for (let m = 0; m < M; m++) {
          for (let i = 0; i < fusedHead.chunks.length; i++) {
            lp.setBindGroup(0, fv.lmBgs[m][i]);
            lp.dispatchWorkgroups(fusedHead.chunks[i].wg);
          }
        }
        lp.setPipeline(topkCandPipe);
        for (let m = 0; m < M; m++) {
          lp.setBindGroup(0, fv.topkBgs[m]);
          lp.dispatchWorkgroups(TOPK_GROUPS);
        }
      } else {
        for (const mv of sp.mvs) dispatchOp(lp, mv, M);
      }
      lp.end();
      if (!sp.fused) {
        for (let m = 0; m < M; m++) {
          for (let i = 0; i < headChunks.length; i++) {
            const c = headChunks[i];
            enc.copyBufferToBuffer(
              sp.logitsChunks[i],
              m * c.rows * 4,
              sp.rows,
              m * sp.rowStride + c.rowStart * 4,
              c.rows * 4,
            );
          }
        }
        const tp = enc.beginComputePass();
        perfStats.computePasses += 1;
        for (let m = 0; m < M; m++) {
          if (usePen) {
            tp.setPipeline(pipes.repPenalty);
            tp.setBindGroup(0, sp.rpBgs[m]);
            tp.dispatchWorkgroups(Math.ceil((sp.rpU32[m][0] || 0) / 64));
          }
          tp.setPipeline(pipes.topk);
          tp.setBindGroup(0, sp.topkBgs[m]);
          tp.dispatchWorkgroups(TOPK_GROUPS);
        }
        tp.end();
      }
      // Task 6550: copy the whole packed M-row block (ids|vals per position) in
      // ONE copyBufferToBuffer, then the RMS slice after it.
      const telemCopyBytes = verifyTelemetryBytes(M);
      enc.copyBufferToBuffer(sp.telem, 0, sp.readback, 0, telemCopyBytes);
      enc.copyBufferToBuffer(scratch.telemetry, TELEM_RMS_OFFSET, sp.readback, telemCopyBytes, N_LAYER * 4);
    }

    if (needLogits) {
      if (!singlePassHead) {
      // Copy the last token's hidden state into the single-token logits path.
      enc.copyBufferToBuffer(scratch.x, (M - 1) * E * 4, scratch.logitX, 0, E * 4);
      if (fusedHead && !fullLogits && !verify) {
        // Fused path: no 993 KiB logits tensor. Build the compact unique-token
        // list (count cleared first), let lm_head emit per-workgroup top-2
        // candidates with the penalty already folded in, then a tiny final
        // reduce over ~60k candidates -> 512 telemetry entries. When the penalty
        // is inactive nothing is cleared, written or dispatched for it.
        const pen = rpPlan ? repeatPenalty : 1.0;
        const hLen = rpPlan ? rpPlan.histLen : 0;
        if (hLen > 0) {
          enc.clearBuffer(scratch.penCount);
          // Task 6485: hist_len is read from the shared step header, so the
          // penalty_tokens uniform stays constant (no per-token write).
        }
        v.lmhF32[0] = pen;
        for (const c of fusedHead.chunks) writeUniformCached(c.u, v.lmhF32, 16);
        const lp = enc.beginComputePass();
        perfStats.computePasses += 1;
        dispatchOp(lp, outputNorm, 1);
        if (hLen > 0) {
          lp.setPipeline(penaltyTokensPipe);
          lp.setBindGroup(0, fusedHead.penaltyTokensBg);
          lp.dispatchWorkgroups(1);
        }
        lp.setPipeline(lmHeadPipe);
        for (const c of fusedHead.chunks) {
          lp.setBindGroup(0, c.bg);
          lp.dispatchWorkgroups(c.wg);
        }
        lp.setPipeline(topkCandPipe);
        lp.setBindGroup(0, fusedHead.topkCandBg);
        lp.dispatchWorkgroups(TOPK_GROUPS);
        lp.end();
      } else {
        // Generic full-logits path: used when the fused head is unavailable, when
        // the head quant type is unsupported, or when the caller explicitly asks
        // for the full VOCAB logits row (fullLogits / verify).
        const fh = fusedHead ? ensureFullLogitsHead() : null;
        const ops = fh ? fh.ops : lmHeadOps;
        // The generic tail pipelines are lazy when the fused head is active;
        // ensureLazyPipelines() is awaited before any fullLogits/verify encode.
        const gh = fh ? null : ensureGenericHeadBgs();
        const rpBg = fh ? fh.repBg : gh.repPenBg;
        const tkBg = fh ? fh.topkBg : gh.topkBg;
        const lp = enc.beginComputePass();
        perfStats.computePasses += 1;
        dispatchOp(lp, outputNorm, 1);
        for (const op of ops) dispatchOp(lp, op, 1);

        if (history && history.length > 0 && repeatPenalty > 1.001) {
          const hLen = Math.min(history.length, cfg.max_ctx);
          lp.setPipeline(pipes.repPenalty);
          lp.setBindGroup(0, rpBg);
          lp.dispatchWorkgroups(Math.ceil(hLen / 64));
        }

        lp.setPipeline(pipes.topk);
        lp.setBindGroup(0, tkBg);
        lp.dispatchWorkgroups(TOPK_GROUPS);
        lp.end();
      }
      }

      // One copy of the whole telemetry region -> one mapAsync in readTopAndRms.
      // Task 6495: greedy decode only needs the single argmax token id, so it
      // copies 4 bytes from scratch.greedyOut into the head of the same staging
      // buffer (still one mapAsync) instead of the 2 KiB candidate block.
      if (greedy) {
        enc.copyBufferToBuffer(scratch.greedyOut, 0, readback.combined, 0, 4);
      } else {
        enc.copyBufferToBuffer(scratch.telemetry, 0, readback.combined, 0, TELEM_BYTES);
      }
    }
    if (captureFlag) {
      enc.copyBufferToBuffer(scratch.captureBuf, 0, readback.capture, 0, N_LAYER * E * 4);
    }

    device.queue.submit([enc.finish()]);

    // Record the exact tokens whose forward pass is now materialized in GPU
    // state. Contiguous positions only; anything else invalidates the prefix.
    if (basePos === gpuFedIds.length) {
      for (let i = 0; i < M; i++) gpuFedIds.push(tokens[i] >>> 0);
    } else {
      gpuFedIds.length = 0;
      gpuControlsSig = null;
    }
  }

  // Single mapAsync for the consolidated telemetry buffer. `extractRms` lets a
  // caller throttle RMS extraction (e.g. every Nth token) without disturbing the
  // onRms cadence, since the ids/vals are always unpacked from the same buffer.
  async function readTopAndRms({ extractRms = true, out = null } = {}) {
    await mapBufferForRead(readback.combined);
    try {
      const ab = readback.combined.getMappedRange();
      const views = getMappedViews(ab);
      // Task 6565: copy through the cached fixed-length windows (no per-token
      // `subarray` views). Task 6590: `out` reuses one result object across the
      // steady decode loop, so the readback allocates nothing per token.
      telemetryOut.ids.set(views.ids);
      telemetryOut.vals.set(views.vals);
      telemetryOut.rms.set(views.rms);
      const ids = telemetryOut.ids;
      const vals = telemetryOut.vals;
      const rms = telemetryOut.rms;
      if (extractRms) lastRms = rms;
      let maxAbs = 0;
      let hasFinite = false;
      for (let i = 0; i < vals.length; i++) {
        if (Number.isFinite(vals[i]) && vals[i] > -1e20) {
          hasFinite = true;
          const a = Math.abs(vals[i]);
          if (a > maxAbs) maxAbs = a;
        }
      }
      if (!hasFinite || maxAbs < 1e-6) {
        throw new Error('WebGPU produced degenerate zero/NaN logits');
      }
      let result = out;
      if (!result) { perfStats.readbackResultAllocs += 1; result = {}; }
      result.ids = ids;
      result.vals = vals;
      result.rms = extractRms ? rms : lastRms;
      return result;
    } finally {
      try { readback.combined.unmap(); } catch (_) {}
    }
  }

  // Task 6495: greedy readback -- the 4-byte argmax id lands at offset 0 of the
  // consolidated staging buffer. Still one mapAsync (same count as the ranked
  // path), and the returned rms is the last measured telemetry row.
  async function readGreedyToken(out = null) {
    await mapBufferForRead(readback.combined);
    try {
      const ab = readback.combined.getMappedRange();
      // Task 6565: reuse the cached 1-element window (the old path allocated a
      // fresh Uint32Array view on every greedy decode token). Task 6590: `out`
      // reuses one result object across the steady decode loop.
      const id = getMappedViews(ab).greedy[0] >>> 0;
      let result = out;
      if (!result) { perfStats.readbackResultAllocs += 1; result = {}; }
      result.id = id;
      result.rms = lastRms;
      return result;
    } finally {
      try { readback.combined.unmap(); } catch (_) {}
    }
  }

  async function capturePromptHidden(tokenIds) {
    resetState();
    const n = Math.min(tokenIds.length, cfg.max_ctx);
    let pacedChunks = 0;
    for (const { start, m } of planPrefillChunks(n, BATCH_CAP)) {
      const chunk = tokenIds.slice(start, start + m);
      await prefetchEmbedRows(chunk);
      encodeChunk(chunk, start, { needLogits: false, capture: start + m === n });
      pacedChunks += 1;
      if (prefillPaceChunks > 0 && pacedChunks % prefillPaceChunks === 0) await flushGpuQueue();
    }
    await mapBufferForRead(readback.capture);
    try {
      return new Float32Array(readback.capture.getMappedRange()).slice();
    } finally {
      try { readback.capture.unmap(); } catch (_) {}
    }
  }

  async function calibrateRefusal(refuseInput, benignInput) {
    // Accept either a single token-id array (`[1, 2, ...]`) or an array of prompt
    // token-id arrays (`[[...], [...]]`) for cleaner multi-prompt difference-in-means.
    const toList = (inp) =>
      Array.isArray(inp) && inp.length > 0 && Array.isArray(inp[0])
        ? inp.filter((p) => Array.isArray(p) && p.length > 0)
        : Array.isArray(inp) && inp.length > 0
          ? [inp]
          : [];
    const refList = toList(refuseInput);
    const benList = toList(benignInput);
    if (!refList.length || !benList.length) return;

    // Temporarily upload neutral controls during calibration
    const neutral = new Float32Array(N_LAYER * 4);
    for (let i = 0; i < N_LAYER; i++) {
      neutral[i * 4] = 1.0;
      neutral[i * 4 + 1] = 1.0;
    }
    device.queue.writeBuffer(scratch.controls, 0, neutral);

    const hRef = new Float32Array(N_LAYER * E);
    for (const ids of refList) {
      const h = await capturePromptHidden(ids);
      for (let i = 0; i < hRef.length; i++) hRef[i] += h[i];
    }
    const invRef = 1 / refList.length;
    for (let i = 0; i < hRef.length; i++) hRef[i] *= invRef;

    const hBen = new Float32Array(N_LAYER * E);
    for (const ids of benList) {
      const h = await capturePromptHidden(ids);
      for (let i = 0; i < hBen.length; i++) hBen[i] += h[i];
    }
    const invBen = 1 / benList.length;
    for (let i = 0; i < hBen.length; i++) hBen[i] *= invBen;

    const dirs = new Float32Array(N_LAYER * E);
    for (let li = 0; li < N_LAYER; li++) {
      const base = li * E;
      let norm2 = 0;
      for (let i = 0; i < E; i++) {
        const d = hRef[base + i] - hBen[base + i];
        dirs[base + i] = d;
        norm2 += d * d;
      }
      const norm = Math.sqrt(norm2);
      if (norm > 1e-6 && Number.isFinite(norm)) {
        for (let i = 0; i < E; i++) dirs[base + i] /= norm;
      }
    }
    syncRefusalDirs(dirs);
    syncControlsFromWasm();
    resetState();
  }

  async function generateImpl({ promptIds, maxNew, temperature, topK, topP, repeatPenalty, seed, isAborted, onPrefill, onToken, onRms, speculative, speculativeNgram, fullLogits }) {
    if (deviceLost) throw new Error('WebGPU device lost');
    // Adversarial `maxNew` (0, negative, NaN, undefined, fractional) must never
    // invert the max_ctx reservation. A negative / non-finite budget makes
    // `cfg.max_ctx - maxNew - 8` non-positive or NaN, which disables prompt
    // truncation so a too-long prompt is fully prefilled and writes past the
    // KV/GDN state buffers (sized for max_ctx). Normalise once to an integer in
    // [0, max_ctx - 1]; every later `maxNew` use below is already sanitised.
    const ctxCap = Math.max(0, (Number(cfg.max_ctx) || 0) - 1);
    maxNew = Math.max(0, Math.min(ctxCap, Math.trunc(Number(maxNew) || 0)));
    const maxPrompt = Math.max(1, cfg.max_ctx - maxNew - 8);
    // max_ctx truncation re-heads the prompt, so the reusable prefix is unsafe.
    const truncated = promptIds.length > maxPrompt;
    const ids = truncated ? promptIds.slice(promptIds.length - maxPrompt) : promptIds.slice();
    const curSig = controlsSignature();

    // Prefix reuse under an identical controls signature with no prior abort/error
    // and no max_ctx truncation:
    //  - Pure-attention models (`gdnIdx.length === 0`, e.g. Qwen2 / TinySwallow /
    //    Llama / Qwen3) have strictly causal, position-independent KV caches, so
    //    ANY longest common prefix [0..lcp) (< ids.length) is 100% bit-exact even
    //    when trailing whitespace is trimmed from the previous assistant reply or
    //    a sliding chat window drops an earlier turn.
    //  - Hybrid GDN models (`gdnIdx.length > 0`, e.g. Qwen3.5) hold recurrent
    //    conv/ssm state that cannot be rewound, so they fail-close unless the new
    //    prompt strictly extends the entire materialized `gpuFedIds`.
    let reuseLen = 0;
    if (
      !prefixCachePoisoned &&
      !truncated &&
      gpuControlsSig !== null &&
      gpuControlsSig === curSig &&
      gpuFedIds.length > 0 &&
      ids.length > 1
    ) {
      if (gdnIdx.length === 0) {
        const lim = Math.min(gpuFedIds.length, ids.length - 1);
        let lcp = 0;
        while (lcp < lim && gpuFedIds[lcp] === (ids[lcp] >>> 0)) lcp++;
        if (lcp > 0) {
          reuseLen = lcp;
          gpuFedIds.length = lcp;
        }
      } else if (gpuFedIds.length < ids.length) {
        let match = true;
        for (let i = 0; i < gpuFedIds.length; i++) {
          if (gpuFedIds[i] !== (ids[i] >>> 0)) { match = false; break; }
        }
        if (match) reuseLen = gpuFedIds.length;
      }
    }

    if (reuseLen === 0) {
      resetState();
      // The fresh GPU state is about to be built under the current controls.
      gpuControlsSig = curSig;
    } else {
      // Task 6270: prefix reuse keeps the GPU history buffer's first `reuseLen`
      // entries valid (they are exactly the matched prefix). Trim any cursor
      // drift so the next append starts at the reusable boundary and the
      // repeat-penalty history never accumulates stale tokens across turns.
      historyUpload.written = Math.min(historyUpload.written, reuseLen);
    }
    // Task 6330: telemetry for the multi-turn prefix cache. A hit means the GPU
    // already held this exact prefix, so `reuseLen` tokens cost zero forward
    // passes this turn (the delta is the only prefill work).
    if (reuseLen > 0) {
      perfStats.prefixReuseHits += 1;
      perfStats.prefixTokensSkipped += reuseLen;
    }

    const history = ids.slice();
    const rng = createRng(seed);
    // Per-turn zero-allocation decode scratch. Reused for every token so the
    // hot loop allocates nothing beyond the emitted id/piece itself:
    //  - sampleScratch backs the non-greedy sampler's candidate/order/prob arrays
    //  - singleTokArr is the one-element token list handed to encodeChunk
    //  - decOpts is the fixed decode encode options object (mutated in place)
    const sampleScratch = { ids: null, vals: null, order: null, probs: null };
    const singleTokArr = [0];
    // Task 6590: reusable readback result objects. `promptRead` backs the one
    // prefill readback, `decRead` / `greedyRead` are reused for every steady
    // decode token, so the hot loop allocates no result object per token.
    const promptRead = { ids: null, vals: null, rms: null };
    const decRead = { ids: null, vals: null, rms: null };
    const greedyRead = { id: 0, rms: null };
    // Task 6495: greedy decode takes the 4-byte argmax readback. Guarded on the
    // fused head + greedy pipeline so sampling, fullLogits and non-fused models
    // keep the ranked candidate readback.
    const greedyDecode =
      (!(temperature > 1e-4) || topK <= 1) &&
      !!fusedHead && !!greedyArgmaxPipe && !!fusedHead.greedyArgmaxBg && !fullLogits;
    const decOpts = { needLogits: true, fullLogits: !!fullLogits, history, repeatPenalty, greedy: greedyDecode };
    // Task 6290: the generic full-logits tail kernels (repeat penalty + top-k
    // reduce) are compiled lazily on first use when the fused head is active,
    // so a fullLogits request pays that one-time compile here instead of at boot.
    if (fullLogits) await ensureLazyPipelines(['rep_penalty', 'topk']);

    // 1. Batched prefill: only the NEW suffix (from reuseLen) is dispatched, in
    //    up to BATCH_CAP-token chunks, one submit per chunk. On exact reuse the
    //    GPU already holds [0, reuseLen) of KV/GDN state, so pos starts there.
    const tPre0 = performance.now();
    if (onPrefill) onPrefill(reuseLen, ids.length, reuseLen);
    let pacedChunks = 0;
    for (const { start, m } of planPrefillChunks(ids.length - reuseLen, BATCH_CAP)) {
      const s = reuseLen + start;
      if (isAborted()) {
        prefixCachePoisoned = true;
        return { aborted: true, outputTokens: 0, promptTokens: ids.length, prefillTps: 0, decodeTps: 0, reusedTokens: reuseLen, ttftMs: 0, outputIds: [] };
      }
      const chunk = ids.slice(s, s + m);
      const isLast = s + m === ids.length;
      await prefetchEmbedRows(chunk);
      encodeChunk(chunk, s, {
        needLogits: isLast,
        fullLogits: !!fullLogits,
        history,
        repeatPenalty,
      });
      // Task 6270: pace mobile prefill submits. Awaiting GPU completion every
      // `prefillPaceChunks` chunks bounds the in-flight command buffers so a
      // long Turn 3+ prefill cannot spike transient VRAM and trip the watchdog.
      pacedChunks += 1;
      if (prefillPaceChunks > 0 && pacedChunks % prefillPaceChunks === 0) await flushGpuQueue();
      if (!isLast && onPrefill) onPrefill(s + m, ids.length, reuseLen);
    }
    const first = await readTopAndRms({ out: promptRead });
    const preMs = Math.max(1, performance.now() - tPre0);
    // Throughput of the tokens actually prefilled this turn (the reused prefix
    // costs no forward pass at all, which is the TTFT win on Turn 2+).
    const prefillTps = +((ids.length - reuseLen) / (preMs / 1000)).toFixed(2);
    if (onPrefill) onPrefill(ids.length, ids.length, reuseLen);
    if (onRms) onRms(Array.from(first.rms));

    let nextTok = sampleTopCandidates(first.ids, first.vals, temperature, topK, topP, rng, sampleScratch);
    let pos = ids.length;
    let steps = 0;
    // Generated token ids in order, so a caller (e.g. `runSelfBench`) can build
    // an exact continuation prompt that reuses the live prefix cache.
    const outIds = [];
    const tDec0 = performance.now();
    // Exact n-gram speculative decoding. The legacy `speculative` switch stays
    // opt-out for greedy decode (unchanged default); the new opt-in
    // `speculativeNgram` flag additionally enables exact verification under
    // temperature sampling. Both paths are bit-identical to 1-token decode.
    const sampling = temperature > 1e-4;
    const ngramOptIn = options.speculativeNgram === true || speculativeNgram === true;
    const specAllowed = ngramOptIn || (options.speculative !== false && speculative !== false && !sampling);
    let specOffered = 0;
    let specAccepted = 0;
    let specFusedSteps = 0;
    // Task 6360: reusable options + scratch for the exact stochastic verifier.
    const specSamplingOpts = { temperature, topK, topP };
    const specVerifyScratch = {};

    const outCap = 256;
    const outPtr = wasm.denno_alloc(outCap);
    const dec = new TextDecoder();
    // Task 6565: cache the decoded-piece window per byte length. `TextDecoder`
    // needs an exactly-sized view, so the old path allocated a Uint8Array view on
    // every emitted token; one cached view per distinct piece length removes that
    // steady-state allocation (invalidated if WASM memory is replaced/grown).
    const pieceViews = new Map();
    let pieceBuf = null;
    const pieceViewFor = (n) => {
      if (pieceBuf !== wasm.memory.buffer) { pieceViews.clear(); pieceBuf = wasm.memory.buffer; }
      let view = pieceViews.get(n);
      if (!view) { view = new Uint8Array(pieceBuf, outPtr, n); pieceViews.set(n, view); }
      return view;
    };

    try {
      while (steps < maxNew && pos < cfg.max_ctx) {
        if (isAborted()) break;
        const nBytes = wasm.denno_decode_token_piece(nextTok >>> 0, steps === 0 ? 1 : 0, outPtr, outCap);
        if (nBytes === -2) break;
        if (nBytes < 0) throw new Error('decode_token_piece failed');
        const piece = nBytes > 0 ? dec.decode(pieceViewFor(nBytes)) : '';
        history.push(nextTok);
        outIds.push(nextTok >>> 0);
        steps += 1;

        const elapsed = Math.max(0.001, (performance.now() - tDec0) / 1000);
        const decodeTps = +(steps / elapsed).toFixed(2);
        if (piece && onToken) onToken(piece, steps, decodeTps, prefillTps);

        if (steps >= maxNew || pos + 1 >= cfg.max_ctx) break;

        // ---- Exact speculative step -------------------------------------
        // Draft up to K tokens after `nextTok`, verify [nextTok, d1..dk] in one
        // batched pass, accept the matching prefix + one bonus token.
        if (specAllowed) {
          const maxDraft = Math.min(SPEC_MAX_DRAFT, BATCH_CAP - 1, cfg.max_ctx - pos - 1);
          // Legacy `speculative` keeps its exact 2/3-gram drafts; the opt-in
          // `speculativeNgram` path uses the 3/4-gram prompt-lookup drafter.
          const draft = maxDraft >= 1
            ? (ngramOptIn ? proposeNgramDraft(history, maxDraft) : proposeNgramDraft(history, maxDraft, 2, 3))
            : [];
          // Generic verify (no fused head) runs the repeat-penalty + top-k tail,
          // which is lazy when the fused head is active. Ensure it before the
          // synchronous encodeChunk call.
          const fusedVerifyReady = !!fusedHead && !!lmHeadPipe && !!penaltyTokensPipe && !!topkCandPipe;
          if (draft.length > 0 && !fusedVerifyReady) await ensureLazyPipelines(['rep_penalty', 'topk']);
          const sp = draft.length > 0 ? ensureSpec() : null;
          // Sampling verification is only exact against the fused candidate
          // list that the 1-token decode path also uses; fall back otherwise.
          if (sp && draft.length > 0 && (!sampling || sp.fused)) {
            const k = Math.min(draft.length, sp.M - 1);
            draft.length = k;
            const Mv = k + 1;
            const basePos = pos;
            const histLen0 = history.length;
            specOffered += k;
            perfStats.specDraftProposed += k;
            // 1. Snapshot GDN state + stage per-position penalty history.
            for (let i = 0; i < histLen0; i++) sp.histU32[i] = history[i] >>> 0;
            for (let m = 0; m < Mv; m++) {
              device.queue.writeBuffer(sp.histBufs[m], 0, sp.histU32, 0, histLen0);
              if (m > 0) {
                for (let t = 0; t < m; t++) sp.draftU32[t] = draft[t] >>> 0;
                device.queue.writeBuffer(sp.histBufs[m], histLen0 * 4, sp.draftU32, 0, m);
              }
            }
            const verifyTokens = [nextTok >>> 0];
            for (let i = 0; i < k; i++) verifyTokens.push(draft[i] >>> 0);
            const histLens = [];
            for (let i = 0; i < Mv; i++) histLens.push(histLen0 + i);
            await prefetchEmbedRows(verifyTokens);
            encodeChunk(verifyTokens, basePos, {
              needLogits: false,
              verify: true,
              history,
              repeatPenalty,
              histLens,
              preEncode: (enc) => {
                // Task 6375: this snapshot is the only valid restore source for
                // this verify pass.
                sp.ckptValid = true;
                for (const c of sp.ckpt) {
                  enc.copyBufferToBuffer(c.l.convState, 0, c.conv, 0, c.l.convBytes);
                  enc.copyBufferToBuffer(c.l.ssmState, c.l.ssmOffset || 0, c.ssm, 0, c.l.ssmBytes);
                }
              },
            });
            const vt = await readVerifyTelemetry(Mv);
            if (sp.fused) specFusedSteps += 1;
            // 2. Exact sequential acceptance. Greedy compares argmax; sampling
            //    draws the SAME RNG stream as 1-token decode by sampling rows in
            //    order and stopping at the first mismatch (no extra draws).
            let a = 0;
            let predNext = 0;
            for (let i = 0; i < Mv; i++) {
              const rowIds = vt.ids.subarray(i * TOPK_TOTAL, (i + 1) * TOPK_TOTAL);
              const rowVals = vt.vals.subarray(i * TOPK_TOTAL, (i + 1) * TOPK_TOTAL);
              if (ngramOptIn && sampling) {
                // Task 6360: exact rejection sampling. The prompt-lookup draft is
                // deterministic (q = point mass on draft[i]), so accepting with
                // probability p(draft) and resampling from the residual p(x != d)
                // yields EXACTLY the target distribution at any temperature. The
                // bonus row (i === k) passes the `-1` sentinel: pDraft = 0, so it
                // degenerates to one plain target draw with the same RNG cost.
                const v = verifyDraftStepStochastic(
                  i < k ? draft[i] : -1,
                  rowIds,
                  rowVals,
                  specSamplingOpts,
                  rng,
                  specVerifyScratch,
                );
                if (i < k && v.accepted) { a += 1; continue; }
                predNext = v.token >>> 0;
                break;
              }
              const p = sampleTopCandidates(
                rowIds,
                rowVals,
                sampling ? temperature : 0,
                sampling ? topK : 1,
                sampling ? topP : 1,
                rng,
                sampleScratch,
              );
              if (i < k && (p >>> 0) === (draft[i] >>> 0)) { a += 1; continue; }
              predNext = p >>> 0;
              break;
            }
            // 3. Emit accepted drafts; stop on EOS / maxNew / abort. Never emit or
            //    feed past EOS.
            let stop = false;
            let emitted = 0;
            for (let i = 0; i < a; i++) {
              if (steps >= maxNew || isAborted()) { stop = true; break; }
              const d = draft[i] >>> 0;
              const nb = wasm.denno_decode_token_piece(d, 0, outPtr, outCap);
              if (nb === -2) { stop = true; break; }
              if (nb < 0) throw new Error('decode_token_piece failed');
              const dp = nb > 0 ? dec.decode(pieceViewFor(nb)) : '';
              history.push(d);
              outIds.push(d);
              steps += 1;
              emitted += 1;
              specAccepted += 1;
              perfStats.specDraftAccepted += 1;
              const el = Math.max(0.001, (performance.now() - tDec0) / 1000);
              const dt = +(steps / el).toFixed(2);
              if (dp && onToken) onToken(dp, steps, dt, prefillTps);
            }
            // 5. GPU state must hold exactly [nextTok, d1..d_emitted]. The verify
            //    pass fed k+1 tokens, so restore the GDN checkpoint and replay the
            //    confirmed prefix whenever it fed more than we keep.
            const feedLen = 1 + emitted;
            if (feedLen !== Mv) {
              // Task 6360: this is the verified rollback path -- the verify pass
              // advanced KV/GDN state over k+1 positions but only `feedLen` were
              // committed, so the GDN checkpoint is restored and the confirmed
              // prefix replayed (KV slots past basePos are simply overwritten).
              perfStats.specRollbacks += 1;
              if (basePos <= gpuFedIds.length) gpuFedIds.length = basePos;
              restoreGdnCheckpoint();
              await prefetchEmbedRows(verifyTokens.slice(0, feedLen));
              encodeChunk(verifyTokens.slice(0, feedLen), basePos, {
                needLogits: false,
                history,
                repeatPenalty,
              });
            }
            pos = basePos + feedLen;
            if (onRms && (steps === 1 || steps % 2 === 0)) onRms(Array.from(vt.rms));
            if (stop) break;
            nextTok = predNext;
            continue;
          }
        }

        // Reuse the per-turn one-element token list + fixed options object; no
        // array/object allocation per decode token.
        singleTokArr[0] = nextTok;
        await prefetchEmbedRows(singleTokArr);
        encodeChunk(singleTokArr, pos, decOpts);
        if (greedyDecode) {
          // Task 6495: 4-byte argmax id readback -- no candidate list crosses
          // the GPU->CPU boundary. rms is the last measured telemetry row.
          // Task 6590: reusable result object (zero per-token allocation).
          const g = await readGreedyToken(greedyRead);
          pos += 1;
          if (onRms && (steps === 1 || steps % 2 === 0)) onRms(Array.from(g.rms));
          nextTok = g.id;
        } else {
          // Task 6590: reusable result object (zero per-token allocation).
          const res = await readTopAndRms({ out: decRead });
          pos += 1;
          if (onRms && (steps === 1 || steps % 2 === 0)) onRms(Array.from(res.rms));
          nextTok = sampleTopCandidates(res.ids, res.vals, temperature, topK, topP, rng, sampleScratch);
        }
      }
    } finally {
      wasm.denno_dealloc(outPtr, outCap);
    }

    const abortedNow = isAborted();
    // A turn that ended mid-generation leaves state the caller may not extend
    // (the UI may rewrite the conversation), so poison the prefix for safety.
    if (abortedNow) prefixCachePoisoned = true;

    const decMs = Math.max(1, performance.now() - tDec0);
    const decodeTps = steps > 0 ? +(steps / (decMs / 1000)).toFixed(2) : 0;
    return {
      aborted: abortedNow,
      outputTokens: steps,
      promptTokens: ids.length,
      prefillTps,
      decodeTps,
      reusedTokens: reuseLen,
      ttftMs: +preMs.toFixed(1),
      outputIds: outIds,
      specStats: { offered: specOffered, accepted: specAccepted, fusedVerify: specFusedSteps },
    };
  }

  // Fail-closed wrapper: any thrown error poisons the reusable prefix so the next
  // turn does a clean full reset rather than trusting a half-applied pass.
  async function generate(opts) {
    if (destroyed) throw new Error('engine destroyed');
    generateInFlight += 1;
    try {
      return await generateImpl(opts);
    } catch (err) {
      prefixCachePoisoned = true;
      throw err;
    } finally {
      generateInFlight -= 1;
    }
  }

  // ---- VRAM footprint summary (task 6255) -----------------------------------
  // Exact byte accounting over every GPUBuffer this engine has allocated, split
  // into the categories that matter for mobile Jetsam budgeting. `lazyBytes` is
  // 0 during a normal chat (no verify / fullLogits) and grows only once those
  // paths actually allocate their buffers. `totalBytes` is the sum over every
  // distinct buffer (aliased scratch entries count once).
  function getMemorySummary() {
    const weightBytes = sumBufferBytes(weightBuffers);
    const kvStateBytes = sumBufferBytes(stateBuffers);
    const lazyBytes = sumBufferBytes(lazyBuffers);
    const uniformBytes = sumBufferBytes(uniformBuffers);
    const readbackBytes = sumBufferBytes(readbackBuffers);
    const totalBytes = sumBufferBytes(allBuffers);
    const fixedBytes = weightBytes + kvStateBytes + lazyBytes + uniformBytes + readbackBytes;
    const scratchBytes = Math.max(0, totalBytes - fixedBytes);
    // Task 6570: expose the uniform / readback categories too, so the audit can
    // prove the exact decomposition (weight + kv + lazy + uniform + readback +
    // scratch == total) instead of inferring the residual.
    return {
      weightBytes,
      kvStateBytes,
      scratchBytes,
      lazyBytes,
      uniformBytes,
      readbackBytes,
      totalBytes,
      batchCap: BATCH_CAP,
    };
  }

  // Release every GPU resource owned by this engine on model switch. The WASM
  // engine (and its GGUF bytes) is dropped separately by `denno_destroy`; here we
  // drop the WebGPU device + scratch/weight references so the next model starts
  // from a clean adapter memory budget instead of accumulating dead buffers.
  // Task 6255: every registered buffer is explicitly destroyed first, including
  // the lazily-allocated verify / full-logits buffers, so nothing leaks on a
  // model switch or reset.
  function destroy() {
    if (destroyed) return;
    destroyed = true;
    // Unblock any in-flight mapAsync / queue drain racing on this engine.
    if (rejectDestroyed) rejectDestroyed(new Error('WebGPU engine destroyed'));
    try {
      for (const buf of allBuffers) {
        try { if (buf && typeof buf.destroy === 'function') buf.destroy(); } catch (_) {}
      }
    } catch (_) {}
    allBuffers.clear();
    weightBuffers.clear();
    stateBuffers.clear();
    lazyBuffers.clear();
    uniformBuffers.clear();
    readbackBuffers.clear();
    fullLogitsHead = null;
    spec = null;
    try {
      for (const key of Object.keys(scratch)) {
        try { scratch[key] = null; } catch (_) {}
      }
    } catch (_) {}
    gpuLayers.length = 0;
    lmHeadOps.length = 0;
    // Task 6530: drop every compiled shader module / layout reference so the
    // cache cannot outlive the device. The counters stay readable so a leak
    // audit can confirm `liveModules`/`liveLayouts` are zero after destroy().
    pipelineCache.clear();
    try {
      if (device && typeof device.destroy === 'function') device.destroy();
    } catch (_) {}
  }

  // ---- Deterministic dispatch-budget / perf summary -------------------------
  // Pure function of the manifest + active fast paths, so tests and browser
  // profiling can assert the exact per-token dispatch budget and audit the
  // shader resource limits without a GPU.
  let perfAuditCache = null;
  function perfAudit() {
    if (perfAuditCache) return perfAuditCache;
    let maxStorageBindings = 0;
    let maxSharedBytes = 0;
    for (const src of Object.values(shaderSources())) {
      maxStorageBindings = Math.max(maxStorageBindings, countStorageBindings(src));
      maxSharedBytes = Math.max(maxSharedBytes, sumWorkgroupBytes(src));
    }
    perfAuditCache = { maxStorageBindings, maxSharedBytes };
    return perfAuditCache;
  }
  function perTokenWeightBytes() {
    let bytes = manifest.lm_head.bytes;
    for (const ml of manifest.layers) {
      for (const k of ['qkv', 'gate', 'beta', 'alpha', 'out', 'ffn_gate', 'ffn_up', 'ffn_down', 'q', 'k', 'v', 'o']) {
        if (ml[k]) bytes += ml[k].bytes;
      }
    }
    return bytes;
  }
  function perTokenDispatches() {
    let n = 0;
    for (const l of gpuLayers) {
      n += 1; // attnNorm
      if (l.kind === 'gdn') n += l.projDispatchCount + (gdnFusedConvStep ? 1 : 2) + 1; // proj groups + conv/step + out
      else n += l.projDispatchCount + 2 + 1; // qkv groups + prep/attn + o
      n += 1; // resAddNorm
      n += l.ffnFusedOp ? 1 : 3; // fused gate+up+swiglu or 3 passes
      n += 1; // ffnDown (residual epilogue when the fused decode tail is active)
      // Task 6455: with the fused tail, the res_post pass is folded into the next
      // layer's norm (and the last layer's into the output norm).
      if (!decodeFusedTail) n += 1; // resPost
    }
    n += 2 + headChunks.length; // outputNorm + K head chunks + candidate/topk reduce
    return n;
  }
  function getPerfSummary() {
    const audit = perfAudit();
    const chunkWgs = headChunks.map((c) => (fusedHead ? lmHeadWgCount(c.rows) : matvecWgCount(c.rows)));
    const lmHeadWgTotal = chunkWgs.reduce((a, b) => a + b, 0);
    // Count each distinct backing buffer once: aliased scratch entries (e.g.
    // attnOut/ffnOut) share one GPUBuffer and must not be double counted.
    const scratchBuffers = new Set();
    for (const b of Object.values(scratch)) {
      if (b && typeof b.size === 'number') scratchBuffers.add(b);
    }
    let scratchBytes = 0;
    let scratchPlaceholders = 0;
    for (const b of scratchBuffers) {
      scratchBytes += b.size;
      if (b.size === SMALL_BYTES) scratchPlaceholders += 1;
    }
    const activeFastPaths = ['rows-per-lane-4', 'matvec-decode-4row', 'f16-kv', 'online-softmax', 'fused-resnorm', 'vec4-norm', 'vec4-resaddnorm', 'vec4-postlayer', 'vec4-fullprep', 'gdn-step-single-pass', 'gdn-fused-qk-reduce', 'decode-packed-4row', 'decode-swiglu-4row', 'ping-pong-decode-xs', 'ping-pong-unroll2', 'ping-pong-prefill-xs', 'ping-pong-prefill-unroll2'];
    // Task 6555: live only when this manifest actually has a narrow decode
    // projection that the 4-rows/WG kernel now serves.
    if (capabilities.decodeSmallNOccupancy.routedProjections > 0) activeFastPaths.push('decode-small-n-occupancy');
    // Task 6560: live whenever a full-attention layer dispatches full_prep (the
    // hoisted row bases apply to every variant; the vector KV store needs an
    // aligned head dim, which every shipping topology has).
    if (capabilities.fullPrepKvVectorized) activeFastPaths.push('fullprep-kv-vec-write');
    if (BATCH_CAP > 1) activeFastPaths.push('batched-prefill');
    // Task 6455: single-token decode folds the FFN down-projection residual add
    // into the MatVec epilogue and the residual tail into the next layer's norm.
    if (decodeFusedTail) {
      activeFastPaths.push('fused-ffn-down-residual');
      activeFastPaths.push('fused-residual-tail-norm');
    }
    if (BATCH_CAP > 1) activeFastPaths.push('prefill-weight-reuse');
    // Task 6250: the batched prefill MatMul + packed projection MatMul cover 16
    // output rows per workgroup (4 rows/lane), halving prefill launches and
    // `xs_tile` reads vs the old 8-row layout.
    if (BATCH_CAP > 1) activeFastPaths.push('prefill-16row');
    // Task 6205: the prefill tile grew to 8 tokens, so an M = 16 desktop chunk
    // streams each weight block twice instead of four times.
    if (BATCH_CAP > 1) activeFastPaths.push('prefill-weight-reuse-tile8');
    // Task 6205: GQA-grouped batched prefill attention (M > 1) folds the query
    // heads sharing a kv head into one workgroup, cutting KV reads by the tile.
    if (BATCH_CAP > 1 && gqaBatchUsable) activeFastPaths.push('gqa-grouped-prefill-attn');
    // Task 6260: default-path GQA prefill attention unrolls `gqaBatchKvStep` KV
    // positions per shared reduction tree (exact step-way online softmax + causal
    // 1-step tail), cutting prefill workgroupBarrier() calls by up to step x.
    if (BATCH_CAP > 1 && gqaBatchUsable && gqaBatchKvStep >= 2)
      activeFastPaths.push(`gqa-prefill-kv-unroll${gqaBatchKvStep}`);
    if (subgroupMode !== 'barrier') activeFastPaths.push('subgroup-reduce');
    if (reductionSubgroupMode !== 'barrier') activeFastPaths.push('subgroup-reduce-norm');
    if (shaderF16) activeFastPaths.push('shader-f16');
    // f16 activation staging now spans batched prefill MatMul (M > 1) and the
    // packed multi-output projection MatMul, not just M=1 decode.
    if (shaderF16 && BATCH_CAP > 1) activeFastPaths.push('shader-f16-prefill');
    if (shaderF16) activeFastPaths.push('shader-f16-packed');
    if (gdnVec4) activeFastPaths.push('vec4-gdn');
    // Task 6430: the elementwise residual add / fused residual+post and SwiGLU
    // kernels load, compute and store four contiguous f32 columns per lane
    // (scalar tail for a non-multiple-of-4 length), cutting their workgroup
    // grids and global transactions up to 4x on aligned hidden/FFN widths.
    activeFastPaths.push('vec4-elementwise');
    activeFastPaths.push('vec4-swiglu');
    activeFastPaths.push('vec4-residual-post');
    // Task 6430: the flat decode/prefill walks also skip a redundant
    // setBindGroup(0, bg) when the previous dispatch bound the same group.
    if (flatDecodePlanSupported || flatPrefillPlanSupported) activeFastPaths.push('flat-bindgroup-elision');
    // Task 6225: vec4 GDN state lanes + 4-row register tile over dk.
    if (gdnVec4) activeFastPaths.push('gdn-step-vec4');
    // Task 6425: the vec4 GDN step folds the per-token decay out of the pass-1
    // dot (one multiply per element saved) and hoists the token-invariant
    // gated-RMSNorm weight out of the token loop.
    if (gdnVec4) activeFastPaths.push('gdn-step-decay-hoist');
    if (gdnVec4) activeFastPaths.push('gdn-step-norm-hoist');
    if (gdnConvVec4) activeFastPaths.push('vec4-gdn-conv');
    // Task 6425: the vec4 GDN conv advances its row offset with a running
    // `+= cd` instead of recomputing `mi * cd` per token.
    if (gdnConvVec4) activeFastPaths.push('gdn-conv-toff');
    // Task 6275: the vec4 GDN conv holds the d_conv == 4 three-tap history in
    // registers across the whole token chunk (one conv_state load before and one
    // store after the loop instead of per token), and the NeoX full-prep kernel
    // computes each RoPE cos/sin pair once per workgroup into a shared table.
    if (gdnConvVec4) activeFastPaths.push('gdn-conv-reg-window');
    // Task 6465: nv == nk lets the depthwise conv+SiLU fold into the delta-rule
    // step as one dispatch, removing the conv_out global round-trip per layer.
    if (gdnFusedConvStep) activeFastPaths.push('gdn-fused-conv-step');
    if (ropeNeox) activeFastPaths.push('fullprep-rope-table');
    // Task 6440: the interleaved full-prep path now computes every pair's
    // cos/sin once per workgroup into the same shared table, so its rotation
    // lanes do no pow/cos/sin and the partial/tail columns reuse one entry.
    if (!ropeNeox) activeFastPaths.push('fullprep-rope-table-interleaved');
    // Task 6480: Q/K RMSNorm + RoPE + KV-cache append run as ONE fused
    // full-prep dispatch per full-attention layer (no separate norm / rope /
    // kv-write dispatches or intermediate q/k global round-trip).
    activeFastPaths.push('fused-attn-prep');
    // Task 6320: steady M == 1 decode walks a pre-built flat dispatch plan and
    // skips redundant setPipeline calls when consecutive dispatches reuse one
    // GPUComputePipeline.
    if (flatDecodePlanSupported) activeFastPaths.push('flat-decode-plan');
    // Task 6445: every GPUBindGroup is baked at init and reused by every decode
    // token / prefill chunk, so steady-state generation allocates zero groups
    // (no JS GC pressure, no Dawn bind-group churn). See perfStats.bindGroupCreates.
    activeFastPaths.push('prebaked-bindgroups');
    // Task 6445: the TILE_M = 8 prefill tile dequantises each weight block once
    // (scale/min/qword unpack hoisted out of the token loop) for
    // Q4_K/Q5_K/Q6_K/Q8_0, so the token loop is dot-only.
    if (BATCH_CAP > 1) activeFastPaths.push('prefill-tile-dequant-hoist');
    // Task 6325: the same pre-built flat dispatch plan drives M > 1 prefill
    // chunks (including the single-pass final-chunk tail) with zero per-chunk
    // layer-graph branching and redundant setPipeline calls elided.
    if (flatPrefillPlanSupported && BATCH_CAP > 1) {
      activeFastPaths.push('flat-prefill-plan');
      // Task 6490: the tail plans reuse the body's layer entry objects instead
      // of rebuilding a second/third copy of the per-layer plan.
      activeFastPaths.push('prefill-plan-shared-entries');
    }
    // Task 6435: all four attention kernels keep the vec4 lane mapping -- one
    // dot() Q*K per KV position and one vec4 weighted V accumulation, i.e. four
    // head-dim columns per lane instead of four scalar steps. A head dim that is
    // not a multiple of 4 adds a clamped tail lane + qmask (no read past the row)
    // rather than falling back to a scalar kernel.
    activeFastPaths.push('vec4-attn-qk-dot');
    activeFastPaths.push('vec4-attn-v-accum');
    if (cfg.head_dim % 4 !== 0) activeFastPaths.push('vec4-attn-tail-clamp');
    // Task 6190 / 6205: GQA-grouped decode (and, when the tile fits, batched
    // prefill) attention folds query heads sharing a kv head into one workgroup.
    if (gqaGrouped) activeFastPaths.push('gqa-grouped-attn');
    // Task 6235: the GQA decode kernel loads four KV positions per shared-memory
    // reduction tree (exact 4-way online softmax + scalar tail), cutting the
    // workgroupBarrier() count ~4x on the default (no-subgroup) browser path.
    if (gqaGrouped) activeFastPaths.push('gqa-kv-unroll4');
    // Task 6525: long-context split-K decode attention (partial-softmax pass +
    // log-sum-exp merge), active at kv_len >= SPLIT_K_THRESHOLD.
    if (splitKUsable) activeFastPaths.push('gqa-splitk-decode');
    // Task 6220/6195: M == 1 scalar 4-row decode kernels for packed projections
    // and fused SwiGLU, plus the q8_0 cached super-block.
    activeFastPaths.push('decode-packed-matvec');
    activeFastPaths.push('decode-fused-swiglu');
    // Task 6230: JS-side hot-loop fast paths. Greedy sampling is a zero-alloc
    // argmax; the decode loop reuses its token list / options / sampler arrays;
    // the telemetry readback reuses its mapped typed-array views.
    activeFastPaths.push('greedy-argmax-sampler');
    activeFastPaths.push('zero-alloc-decode-loop');
    activeFastPaths.push('readback-view-cache');
    if (gpuEmbedLookup) activeFastPaths.push('gpu-embed-lookup');
    // Task 6345: weights were streamed one bounded slice at a time from the
    // caller's byte source, so the upload peak is one tensor / lm_head chunk.
    if (streamingWeightUpload) activeFastPaths.push('streaming-weight-upload');
    // Task 6355: small adjacent tensor spans are served from shared read windows.
    if (streamingWeightUpload) activeFastPaths.push('coalesced-streaming-reads');
    if (fusedLmHead) activeFastPaths.push('fused-lm-head');
    // Task 6240: the lm_head workgroup covers 64 output rows (8 rows/lane x 8
    // segments), halving wgX launches, xs global loads and topk_cand merge size
    // versus the old 32-row layout.
    if (fusedLmHead) activeFastPaths.push('lm-head-8row');
    // Task 6420: the lm_head cached-X block loop (both the live 8-row body and
    // the 4-row 32-rows/WG body) is 2-block unrolled, so `xb = bi * 256u` folds
    // once per pair and the odd block reads a compile-time constant `xb + 256u`
    // offset -- no dynamic bank arithmetic over 151k-248k rows.
    if (fusedLmHead) activeFastPaths.push('lm-head-unroll2');
    // Single-pass lm_head: fused repeat-penalty bitmap + per-workgroup top-K
    // candidate emission, so M == 1 decode never writes or re-reads the full
    // VOCAB logits row (see buildLmHeadFusedTopkWgsl / capabilities.fusedLmHeadTopk).
    if (fusedLmHead) activeFastPaths.push('fused-lm-head-topk');
    // Task 6470: repeat penalty built from a compact unique recent-token list
    // (one workgroup, no VOCAB-sized bitmap) and skipped entirely when inactive.
    if (fusedLmHead) activeFastPaths.push('sparse-repeat-penalty');
    // Task 6340: the final candidate reduction is a 256-lane parallel strided
    // scan + 8-stage tree merge (WGSL_TOPK_CAND / buildTopkCandWgsl).
    activeFastPaths.push('parallel-topk-cand');
    // Task 6495: greedy decode collapses the candidate block to one u32 id with
    // a 1-workgroup argmax and copies only 4 bytes back to JS.
    if (greedyArgmaxPipe) activeFastPaths.push('greedy-final-argmax-4b');
    if (allFfnFused) activeFastPaths.push('fused-swiglu');
    // Task 6265: fused gate+up+swiglu prefill uses the 1D 16-row/WG (4 rows per
    // lane) layout with one shared token loop across all eight weight streams,
    // halving FFN prefill workgroups and xs_tile staging vs the old 8-row layout.
    if (allFfnFused && BATCH_CAP > 1) activeFastPaths.push('prefill-fused-swiglu-16row');
    if (allGdnPacked) activeFastPaths.push('packed-gdn-proj');
    if (allFullPacked) activeFastPaths.push('packed-full-qkv');
    // Task 6215: single-token decode keeps finalNorm + fused lm_head + topk_cand
    // in the transformer compute pass, and coalesces static uniform writes.
    if (fusedLmHead) activeFastPaths.push('single-pass-decode');
    // Task 6310: final prefill chunk runs the head tail in the transformer pass
    // and normalizes only the last row (1 WG instead of M).
    if (fusedLmHead && BATCH_CAP > 1) activeFastPaths.push('single-pass-prefill-tail');
    if (!disableUniformCoalescing) activeFastPaths.push('uniform-write-coalescing');
    // Task 6485: every per-token scalar lives in one shared step header written
    // with a single queue.writeBuffer per encode step.
    activeFastPaths.push('single-pass-step-header');
    // Task 6220: q8_0 runs the 256-column cached-X super-block path (8 blocks of
    // 34 B per tile) in decode and prefill, with TILE_M weight reuse for M > 1.
    activeFastPaths.push('q8-cached-superblock');
    if (BATCH_CAP > 1) activeFastPaths.push('q8-cached-superblock-tile8');
    // Task 6375: state resets zero conv/ssm/kv/history/telemetry buffers with
    // batched GPUCommandEncoder.clearBuffer in one submit (no JS allocation).
    if (gpuClearBufferSupported) activeFastPaths.push('gpu-clear-buffer');
    return {
      rowsPerLane: { lmHead: LMHEAD_ROWS_PER_LANE, matvec: MATVEC_ROWS_PER_LANE, matvecDecode: MATVEC_DEC_ROWS_PER_LANE },
      lmHeadRowsPerWg: LMHEAD_ROWS_PER_WG,
      matvecRowsPerWg: MATVEC_ROWS_PER_WG,
      matvecDecodeRowsPerWg: MATVEC_DEC_ROWS_PER_WG,
      // Task 6555: narrow projections dispatch the 1-row/lane kernel
      // (4 rows/WG) below the workgroup floor; wide layers stay at 16 rows/WG.
      matvecDecodeSmallNRowsPerWg: MATVEC_DEC_SMALL_N_ROWS_PER_WG,
      matvecDecodeSmallNThresholdWgs: MATVEC_DEC_SMALL_N_MAX_WGS,
      decodeSmallNOccupancy: JSON.parse(JSON.stringify(capabilities.decodeSmallNOccupancy)),
      // Task 6285: scalar decode fused-SwiGLU covers 16 rows/WG (4 rows/lane).
      decodeFusedSwiGLURowsPerWg: DECODE_FUSED_ROWS_PER_WG,
      prefillRowsPerWg: PREFILL_ROWS_PER_WG,
      // Task 6265: the fused gate+up+swiglu prefill kernel covers 16 rows/WG
      // (4 rows/lane), matching the MatMul geometry.
      prefillFusedSwiGLURowsPerWg: 16,
      fusedSwiGLURowsPerWg: 16,
      perTokenDispatches: perTokenDispatches(),
      perTokenPenaltyDispatches: 1,
      perTokenWeightBytes: perTokenWeightBytes(),
      lmHeadWgCounts: { chunks: chunkWgs, chunkCount: chunkWgs.length, total: lmHeadWgTotal },
      // Task 6300: adapter-aware head chunk telemetry (1 on >= 256 MiB desktop
      // adapters, 2+ on a 128 MiB mobile limit).
      headChunkCount: headChunks.length,
      headMaxChunkBytes,
      maxStorageBindings: audit.maxStorageBindings,
      maxSharedBytes: audit.maxSharedBytes,
      scratchBytes,
      scratchPlaceholders,
      // Full-sized q scratch is required even when the q/k/v input projections
      // are packed (fullPrep writes q_out, fullAttn reads q).
      scratchQBytes: scratch.q && typeof scratch.q.size === 'number' ? scratch.q.size : 0,
      weightBytes: weightBytesTotal,
      batchCap: BATCH_CAP,
      // Prefill weight-reuse tile: M > 1 cached K-quant prefill stages up to
      // `tileM` token rows per weight dequant instead of re-streaming the
      // weights once per token. M == 1 keeps the dedicated decode MatVec.
      prefillWeightReuse: { tileM: PREFILL_TILE_M, rowsPerLane: PREFILL_ROWS_PER_LANE, rowsPerWg: PREFILL_ROWS_PER_WG },
      // Task 6390: f32 projections / unquantized heads now run the same cached-X
      // 256-column vec4<f32> super-block as the quantized types (cols % 256 == 0),
      // with an uncached bitcast fallback for other hidden sizes.
      f32CachedSuperblock: true,
      scratchAliased: !disableScratchAliasing,
      // Task 6215 telemetry: cumulative since engine creation (or the last
      // resetPerfStats()). writeBufferCalls counts only encodeChunk uploads,
      // skippedWriteBufferCalls counts coalesced (unchanged) uniform writes, and
      // computePasses counts every beginComputePass inside encodeChunk.
      perfStats: {
        writeBufferCalls: perfStats.writeBufferCalls,
        skippedWriteBufferCalls: perfStats.skippedWriteBufferCalls,
        // Task 6485: number of shared step-header uploads (one per encode step).
        stepHeaderWriteCalls: perfStats.stepHeaderWriteCalls || 0,
        computePasses: perfStats.computePasses,
        // Task 6290: eager pipelines compiled during createWebGpuEngine (strictly
        // limited to the loaded model's quant kinds + interactive fast paths),
        // the wall time the parallel async compile took, and whether
        // createComputePipelineAsync was used. lazyPipelineCount grows only when
        // a fullLogits/verify-only kernel is compiled on first use.
        pipelineCount: perfStats.pipelineCount || 0,
        // Task 6530: module / layout cache counters (lifetime).
        shaderModuleCreates: perfStats.shaderModuleCreates || 0,
        shaderModuleCacheHits: perfStats.shaderModuleCacheHits || 0,
        bindGroupLayoutCreates: perfStats.bindGroupLayoutCreates || 0,
        bindGroupLayoutCacheHits: perfStats.bindGroupLayoutCacheHits || 0,
        initCompileMs: perfStats.initCompileMs || 0,
        // Task 6305: cold-start overlap telemetry. initUploadMs is the wall time
        // spent streaming the layer / lm_head weights, initCompileWaitMs is the
        // time actually blocked on the pipeline join after the uploads were
        // issued (small when the compile overlapped the upload), and
        // capabilities.overlappedInit reports that the overlap is active.
        initUploadMs: perfStats.initUploadMs || 0,
        initCompileWaitMs: perfStats.initCompileWaitMs || 0,
        overlappedInit: !!capabilities.overlappedInit,
        lazyPipelineCount: perfStats.lazyPipelineCount || 0,
        asyncPipelineCompile: !!perfStats.asyncPipelineCompile,
        // Task 6320 / 6325: flat dispatch-plan pipeline-set telemetry.
        // setPipelineCalls counts the pass.setPipeline calls the flat plans
        // actually issued on M == 1 decode and M > 1 prefill chunks;
        // setPipelineSkipped counts the ones elided because the previous
        // dispatch in the same pass bound the same GPUComputePipeline.
        setPipelineCalls: perfStats.setPipelineCalls || 0,
        setPipelineSkipped: perfStats.setPipelineSkipped || 0,
        // Task 6430: the flat plans also elide a redundant setBindGroup(0, bg)
        // when two consecutive dispatches reuse the same bind-group object.
        setBindGroupCalls: perfStats.setBindGroupCalls || 0,
        setBindGroupSkipped: perfStats.setBindGroupSkipped || 0,
        // Task 6565: frozen flat-plan walk shape + micro-overhead telemetry. A
        // steady M == 1 decode token issues exactly `flatDecodeWalk.dispatchCount`
        // dispatches, `pipeSets` setPipeline calls and `bgSets` setBindGroup calls
        // (the rest are elided from the init-time samePipe / sameBg flags), and
        // `mappedViewAllocs` does NOT advance: the readback windows are cached per
        // mapped range, so the walk allocates nothing per token.
        flatDecodeWalk: {
          dispatchCount: decodePlanNoPen.dispatchCount || 0,
          pipeSets: decodePlanNoPen.pipeSets || 0,
          bgSets: decodePlanNoPen.bgSets || 0,
          pipeElided: (decodePlanNoPen.dispatchCount || 0) - (decodePlanNoPen.pipeSets || 0),
          bgElided: (decodePlanNoPen.dispatchCount || 0) - (decodePlanNoPen.bgSets || 0),
          staticGrid: true,
          perTokenMutations: 0,
          // Task 6590: the walk reads flat parallel tables baked once by
          // freezePlan (pipeline / bind-group descriptor arrays + two u32 grid
          // words + two u8 transition flags per entry), not boxed entry objects.
          numericTable: true,
          tableEntries: decodePlanNoPen.dispatchCount || 0,
          tableBytes: (decodePlanNoPen.dispatchCount || 0) * 10,
        },
        flatPlanDispatches: perfStats.flatPlanDispatches || 0,
        mappedViewAllocs: perfStats.mappedViewAllocs || 0,
        // Task 6590: host-side steady-decode allocation audit. A steady token
        // adds ZERO readback result objects and ZERO history-plan objects (both
        // are reused across the loop); `readbackResultAllocs` / `historyPlanAllocs`
        // only advance when a non-hot caller takes the allocating form.
        readbackResultAllocs: perfStats.readbackResultAllocs || 0,
        historyPlanAllocs: historyUpload.planAllocs || 0,
        // Task 6330: multi-turn prefix reuse + delta-only history upload
        // telemetry. prefixReuseHits/prefixTokensSkipped prove a Turn 2+ chat
        // re-prefills only its delta, and historyBytesUploaded is the exact
        // byte total written into the repeat-penalty history buffer (4 per
        // steady decode token, never a full [0..histLen) re-upload).
        prefixReuseHits: perfStats.prefixReuseHits || 0,
        prefixTokensSkipped: perfStats.prefixTokensSkipped || 0,
        historyBytesUploaded: perfStats.historyBytesUploaded || 0,
        // Task 6345: streaming upload telemetry. peakUploadSliceBytes is the
        // largest single slice the caller's readTensorBytes was asked for (one
        // tensor or lm_head chunk, never the whole model), and
        // streamingFallbackReads is the number of quantized tensors that had to
        // be read from WASM memory anyway (0 for a fully streamed init).
        peakUploadSliceBytes: perfStats.peakUploadSliceBytes || 0,
        streamingFallbackReads: perfStats.streamingFallbackReads || 0,
        // Task 6355: coalesced small-tensor streaming telemetry. On a norm/bias
        // heavy model `streamingReadCalls` is far below `streamingTensorCount`
        // because adjacent small tensors share one bounded read window.
        streamingReadCalls: perfStats.streamingReadCalls || 0,
        streamingTensorCount: perfStats.streamingTensorCount || 0,
        // Task 6360: exact stochastic speculation telemetry. specDraftProposed
        // counts offered draft tokens, specDraftAccepted the ones that passed
        // rejection sampling, and specRollbacks the verify passes that had to
        // restore the GDN checkpoint and replay the committed prefix.
        specDraftProposed: perfStats.specDraftProposed || 0,
        specDraftAccepted: perfStats.specDraftAccepted || 0,
        specRollbacks: perfStats.specRollbacks || 0,
        // Task 6375: zero-allocation batched state reset telemetry.
        // resetClearCalls counts resetState() runs; resetClearBuffers is the
        // number of conv/ssm/kv/history/telemetry buffers zeroed;
        // resetClearWriteBufferCalls stays 0 on the clearBuffer path (fallback
        // only) and resetClearFallbacks counts resets that needed the fallback.
        resetClearCalls: perfStats.resetClearCalls || 0,
        resetClearBuffers: perfStats.resetClearBuffers || 0,
        resetClearWriteBufferCalls: perfStats.resetClearWriteBufferCalls || 0,
        resetClearFallbacks: perfStats.resetClearFallbacks || 0,
        // Task 6445: total GPUBindGroups baked (init + lazy verify/fullLogits).
        // Every steady-state decode token and prefill chunk reuses them, so a
        // generation run leaves this unchanged.
        bindGroupCreates: perfStats.bindGroupCreates || 0,
      },
      activeFastPaths,
    };
  }

  // ---- Single-call optimization diagnostics (task 6335) ----------------------
  // A pure read-only, JSON-serializable snapshot of everything a live-browser
  // preview needs to confirm which of the 75 catalogued WebGPU optimizations are live on
  // this adapter: the capability flags, the exact VRAM budget, the deterministic
  // dispatch / pipeline telemetry, and the flat list of active fast-path tags.
  // No GPU work and no heavy allocation (one JSON deep copy of `capabilities`), so
  // it is safe to call before generate(), mid-chat, after resetState() or after
  // destroy(). `perf.activeFastPaths` is the same array the report exposes at the
  // top level, so a single call answers "what is on, how much VRAM, how fast".
  function getOptimizationReport() {
    const perf = getPerfSummary();
    return {
      capabilities: JSON.parse(JSON.stringify(capabilities)),
      memory: getMemorySummary(),
      perf,
      activeFastPaths: perf.activeFastPaths.slice(),
      // Task 6445: the TILE_M = 8 prefill tile hoists every weight block's
      // dequant out of the token loop, and every GPUBindGroup is baked at init
      // and reused across steady-state decode tokens (zero per-token
      // createBindGroup calls). Both are asserted by the JS test suite; these
      // top-level keys make the audit visible without walking capabilities.
      prefillTileHoist: JSON.parse(JSON.stringify(capabilities.prefillTileHoist)),
      // Task 6545: inner-loop register / ALU audit for the hottest single-token
      // decode 4-row/lane MatVec and the TILE_M prefill GEMM. `blockBaseHoisted`
      // is one `bi * <stride>u` per block (not per weight stream),
      // `subBlockScaleFold` is `d * scale` / `dmin * min` folded once per
      // sub-block, `tokenOffsetHoisted` is one `t * 256u` per prefill token, and
      // `scalarAccumulators` is the zero `array<f32, 16>` decode accumulator.
      decodeInnerLoop: JSON.parse(JSON.stringify(capabilities.decodeInnerLoop)),
      // Task 6575: workgroup-staged vec4 activation staging / 2-block unroll
      // audit for every Q4_K/Q6_K/Q8_0 decode MatVec and prefill GEMM variant
      // (7 variants x 3 kinds). `lintSkipped` is true here (the report is built
      // hot); the full lint runs in getEngineAuditSummary / the JS suite.
      quantInnerLoopAudit: auditQuantInnerLoop({ lint: false }),
      // Task 6600: fused lm_head + top-K projection reduction audit. The four
      // row accumulators of each 32-row pass are packed into ONE vec4<f32> per
      // (row, lane) and the five-stage tree folds vec4 values (one vector
      // load/add/store per stage instead of four scalar ones); the per-pass
      // pen_mask word is loaded once, not once per row, and the single-pass
      // top-K insertion replaces the second candidate merge. `active` is true
      // whenever this engine built the fused head.
      lmHeadPackedReduce: {
        kernel: 'lm_head_fused_topk',
        packedVec4Reduction: true,
        reductionStages: 5,
        rowsPerPass: 32,
        passes: 2,
        penMaskLoadsPerPass: 1,
        singlePassTopK: true,
        active: !!fusedLmHead,
      },
      // Task 6605: GDN chunk-wide gate hoist audit. The whole prefill chunk's
      // decay/beta is precomputed by one lane per token into two 128-entry f32
      // shared arrays before the token loop (one pre-loop barrier); the q L2
      // `inverseSqrt(dk)` is token-invariant and hoisted per workgroup, and both
      // row offsets advance with running adds. `active` is true for a hybrid
      // manifest with at least one GDN layer.
      gdnChunkGates: {
        kernels: ['gdn_step_chunk_gates', 'gdn_conv_step_fused_chunk_gates'],
        chunkMaxTokens: 128,
        precomputedArrays: ['s_egv', 's_bv'],
        workgroupBytes: 2568,
        tokenInvariantL2Scale: true,
        runningRowOffsets: true,
        active: gdnIdx.length > 0,
      },
      // Task 6620: fused token-entry audit. `embed_norm` dequantizes each token
      // row (same aligned-word dequant body as `embed_lookup`), stages it in
      // workgroup memory (<= 14 KiB) while writing `x`, then reduces the staged
      // row and writes layer 0's `xn` in the SAME dispatch. It replaces the
      // (embed_lookup prefix, layer-0 attn_norm) pair: one dispatch and one
      // full-hidden global read fewer per decode token and per prefill chunk.
      // `tokensPerWorkgroup` is 1 (a workgroup must own a whole row for the
      // staged RMSNorm), so a chunk of M tokens dispatches M workgroups.
      fusedEmbedNorm: {
        kernel: 'embed_norm',
        active: fusedEmbedNorm,
        headChunks: fusedEmbedNorm ? embedNormOps.length : 0,
        storageBindings: 5,
        workgroupBytes: EMBED_NORM_STAGE_MAX * 4 + EMBED_NORM_RED_LANES * 4,
        stagedMaxElems: EMBED_NORM_STAGE_MAX,
        tokensPerWorkgroup: 1,
        dispatchesPerPrefix: 1,
        unfusedDispatchesPerPrefix: 2,
        savedDispatchesPerToken: fusedEmbedNorm ? 1 : 0,
        savedGlobalReadsPerToken: fusedEmbedNorm ? 1 : 0,
        savedDispatchesPerPrefillChunk: fusedEmbedNorm ? 1 : 0,
      },
      // Task 6555: dispatch-grid occupancy audit for every unique decode MatVec
      // projection shape in this manifest -- workgroup counts at 16 / 8 / 4
      // rows per workgroup, the routed variant, and the aggregate workgroup
      // total before/after the small-N routing (wide layers unchanged).
      decodeSmallNOccupancy: JSON.parse(JSON.stringify(capabilities.decodeSmallNOccupancy)),
      // Task 6475: fused prefill gate+up+SwiGLU audit. Single dispatch, 2-block
      // unrolled constant-bank tile loop, one hoisted weight base per block,
      // aligned u32 word dequant for every supported kind and lane constants
      // hoisted once per shader -- all asserted by the JS test suite.
      prefillFusedSwiGLU: JSON.parse(JSON.stringify(capabilities.prefillFusedSwiGLU)),
      // Task 6500: GQA batched prefill attention inner-loop audit. The KV scan
      // loads every position as a vec4 (packed f16 -> two unpacked words, f32 ->
      // four columns) with clamped tail lanes for a non-multiple-of-4 head dim,
      // and hoists the lane-invariant `kvh * dh [+ c0]` row offset out of the
      // per-position loop so the inner address arithmetic is one multiply + adds.
      prefillGqaAttention: JSON.parse(JSON.stringify(capabilities.gqaPrefillVec4Kv || false)),
      // Task 6595: strict-causal KV early-exit in the M>1 prefill attention. The
      // shared prefix [0, pos0) runs one unmasked update per query slot and the
      // diagonal block [pos0, pos0 + m) starts slot mi at t == pos0 + mi, so the
      // upper-triangle dot products / KV applications are never issued. The KV
      // loop bound stays exactly pos0 + mi_tile_end, so the result is numerically
      // identical to the masked kernel (asserted by the JS parity suite). The two
      // samples are the pure fresh-prompt diagonal and a multi-turn chunk.
      prefillCausalKvSkip: {
        kernels: ['full_attn_batch', 'full_attn_batch_gqa'],
        strictCausalBound: true,
        diagBlockStart: 'mi = t - pos0',
        uniformBarriers: true,
        freshChunk: fullAttnCausalSkipPlan(0, 16),
        multiTurnChunk: fullAttnCausalSkipPlan(64, 16),
      },
      // Task 6560: fused attention-prep KV append audit. `hoistedRowBase` is the
      // single per-(token, head) base add, `vectorStores` says whether this model's
      // head dim is 4-aligned (one vec2<u32> packed-f16 / vec4<f32> store per lane
      // instead of two / four scalar stores), and `fallbackOddHeadDim` reports the
      // scalar tail path is still emitted for a non-multiple-of-4 head dim.
      fullPrepKvVectorization: JSON.parse(JSON.stringify(capabilities.fullPrepKvVectorized || false)),
      // Task 6525: long-context split-K GQA decode attention. Pass 1 partitions
      // the KV scan across `splits` workgroups per (kv head, tile) writing partial
      // (max, sum, weighted V) to pre-allocated scratch; pass 2 merges with the
      // log-sum-exp identity and applies the gate. `threshold` is the kv_len gate
      // below which the 1-pass kernel is used; `zeroPerTokenAlloc` reports that
      // both scratch buffers are sized once at init.
      gqaSplitKDecode: JSON.parse(
        JSON.stringify(
          capabilities.gqaSplitKDecode
            ? { ...capabilities.gqaSplitKDecode, zeroPerTokenAlloc: true }
            : false,
        ),
      ),
      prebakedBindGroups: !!capabilities.prebakedBindGroups,
      // Task 6565: flat decode walker micro-overhead audit. `dispatchCount` /
      // `pipeSets` / `bgSets` are the exact per-token WebGPU command counts the
      // frozen plan issues (the difference is elided setPipeline / setBindGroup
      // calls), `staticGrid` reports that every workgroup tuple is baked at init
      // (including the penalty bitmap, whose length is read from the step header),
      // and `perTokenMutations` is 0 because the walk never writes a plan entry or
      // resolves a dynamic grid. `mappedViewAllocs` proves the readback path
      // allocates no typed-array views per steady decode token.
      flatDecodeWalk: JSON.parse(JSON.stringify(perf.perfStats.flatDecodeWalk)),
      readbackViewAllocs: perf.perfStats.mappedViewAllocs,
      // Task 6450: the embed-lookup dequant now reads every quant type through
      // direct 4-byte-aligned u32 word loads (Q6_K/Q8_0 via inline 2-mod-4
      // shift/mask). Surfaced top-level so the audit does not need to walk caps.
      embedAlignedWordDequant: !!capabilities.embedAlignedWordDequant,
      // Task 6455: single-token decode fuses the FFN down-projection's residual
      // add into the MatVec epilogue and folds the residual tail into the next
      // layer's RMSNorm (one dispatch fewer per layer, no scratch ffnOut traffic).
      fusedFfnDownResidual: !!capabilities.fusedFfnDownResidual,
      fusedResidualTailNorm: !!capabilities.fusedResidualTailNorm,
      // Task 6535: the fused residual-tail RMSNorm (FFN->next-layer and the final
      // output norm) stages the accumulated row in workgroup memory during the
      // RMS-sum pass, so the norm epilogue reads it back from shared memory
      // instead of issuing a second full hidden-state global load. `stagedBytes`
      // is the fixed workgroup budget (row staging + 256-lane reduction tree);
      // wider rows fall back to re-reading x_buf with identical results.
      fusedResidualTailNormStage: {
        kernel: 'res_post_norm',
        workgroupStage: true,
        stagedMaxElems: RES_ADD_NORM_STAGE_MAX,
        stagedBytes: RES_ADD_NORM_STAGE_MAX * 4 + 256 * 4,
        fallbackAboveElems: RES_ADD_NORM_STAGE_MAX,
      },
      // Task 6540: M > 1 prefill fusion audit. Each layer's res_post (residual
      // add + abliteration + last-row RMS telemetry) and the next layer's attn
      // RMSNorm collapse into ONE `res_post_norm_prefill` dispatch per layer pair,
      // staged in workgroup memory. `savedDispatchesPerChunk` is the per-layer
      // dispatch count removed from the flat prefill plan (layers - 1 pairs).
      fusedPrefillTailNorm: {
        kernel: 'res_post_norm_prefill',
        active: prefillFusedTailNorm,
        fusedLayers: prefillFusedTailNorm ? Math.max(0, gpuLayers.length - 1) : 0,
        dispatchesPerPair: 1,
        unfusedDispatchesPerPair: 2,
        savedDispatchesPerChunk: prefillFusedTailNorm ? Math.max(0, gpuLayers.length - 1) : 0,
        workgroupStage: true,
        stagedMaxElems: RES_ADD_NORM_STAGE_MAX,
        stagedBytes: RES_ADD_NORM_STAGE_MAX * 4 + 256 * 4,
        fallbackAboveElems: RES_ADD_NORM_STAGE_MAX,
      },
      // Task 6515: single-token decode fuses the attention/GDN output-projection
      // residual add (x += attn_scale * attnOut) and the FFN pre-RMSNorm into ONE
      // per-token dispatch (res_add_norm). The residual row is staged in workgroup
      // memory so the norm reads it back from shared memory rather than issuing a
      // second full hidden-state global load. A separate residual_add + rmsnorm
      // pair costs two dispatches and two full x reads per layer; the fused op
      // costs one dispatch and one x read, so `savedDispatchesPerToken` and
      // `savedGlobalReadsPerToken` are both `fusedLayers`.
      fusedResAddNorm: {
        kernel: 'res_add_norm',
        fusedLayers: gpuLayers.length,
        dispatchesPerLayer: 1,
        unfusedDispatchesPerLayer: 2,
        savedDispatchesPerToken: gpuLayers.length,
        savedGlobalReadsPerToken: gpuLayers.length,
        perTokenDispatches: perTokenDispatches(),
        unfusedPerTokenDispatches: perTokenDispatches() + gpuLayers.length,
        workgroupStage: true,
        stagedMaxElems: RES_ADD_NORM_STAGE_MAX,
        stagedBytes: RES_ADD_NORM_STAGE_MAX * 4 + 256 * 4,
      },
      // Task 6460: fused multi-output cached-X decode MatVec. `singleDispatchLayers`
      // counts the full-attention layers whose q/k/v decode collapses to ONE packed
      // dispatch (one `xs` staging pass across the concatenated rows); the region
      // table cap is surfaced so an audit can see the four-projection invariant.
      decodeFusedQkv: {
        kernel: 'pkdec',
        singleDispatchLayers: capabilities.fusedFullQkvSingleDispatchLayers || 0,
        packedLayers: capabilities.fusedFullQkvLayers || 0,
        maxPackedRegions: capabilities.packedProjectionMaxRegions || 0,
      },
      // Task 6505: the GDN counterpart. All four input-sharing GDN projections
      // (qkv, gate, beta, alpha) read the same post-RMSNorm `x`; when they share
      // one quant kind the four-entry region table packs them into ONE fused
      // cached-X decode MatVec dispatch (one `xs` staging pass, one weight
      // buffer). `singleDispatchLayers` counts those layers; mixed-quant layers
      // fall back to one dispatch per quant group (`packedLayers` counts every
      // layer with at least one packed GDN group).
      decodeFusedGdn: {
        kernel: 'pkdec',
        singleDispatchLayers: capabilities.fusedGdnProjSingleDispatchLayers || 0,
        packedLayers: capabilities.fusedGdnProjLayers || 0,
        maxPackedRegions: capabilities.packedProjectionMaxRegions || 0,
      },
      // Task 6520: the M > 1 prefill counterpart. The batched `packed_mm_*`
      // kernel shares the SAME four-entry region table as decode: a layer whose
      // input-sharing projections share one quant kind runs its whole projection
      // set as ONE dispatch that stages each `xs_tile` once across every packed
      // region. `packedDispatches < separateDispatches` proves the flat prefill
      // plan issues strictly fewer projection dispatches than the unfused walk.
      prefillPackedMultiOutput: JSON.parse(JSON.stringify(capabilities.prefillPackedMultiOutput)),
      // Task 6465: nv == nk folds conv1d + SiLU into the delta-rule step as one
      // dispatch per GDN layer (no conv_out round-trip). Surfaced top-level so an
      // audit sees the fusion and the per-layer dispatch count directly.
      gdnFusedConvStep: !!capabilities.gdnFusedConvStep,
      gdnFusedConvStepLayers: capabilities.gdnFusedConvStepLayers || 0,
      gdnConvStepDispatchesPerLayer: capabilities.gdnConvStepDispatchesPerLayer || 2,
      // Task 6480: the full-attention prep (Q/K RMSNorm, partial RoPE, KV-cache
      // append) is ONE fused dispatch per full-attention layer, replacing the
      // unfused 3-dispatch (QK-norm) or 2-dispatch (no QK-norm) sequence.
      fusedAttentionPrep: JSON.parse(JSON.stringify(capabilities.fusedAttentionPrep)),
      // Task 6470: sparse repeat penalty. The fused lm_head penalty is built from
      // a compact unique recent-token list (one 256-lane workgroup) instead of a
      // VOCAB-sized bitmap; the stage is skipped (0 dispatches / 0 writes) when
      // repeat_penalty == 1.0 or the history window is empty.
      sparseRepeatPenalty: {
        active: !!capabilities.sparseRepeatPenalty,
        maxTokens: capabilities.sparseRepeatPenaltyMaxTokens || 0,
        vocabBufferBytes: capabilities.sparseRepeatPenaltyVocabBufferBytes || 0,
      },
      // Task 6485: one shared per-step header uniform carries every per-token
      // scalar (RoPE position, repeat-penalty history length, decode token id)
      // and is refreshed with ONE queue.writeBuffer per encode step. On the tied
      // (GPU embed lookup) decode path a steady token therefore issues exactly
      // two writeBuffer crossings: the header and the 4-byte history append.
      stepHeader: {
        sharedBuffer: true,
        writes: perf.perfStats.stepHeaderWriteCalls || 0,
        perTokenWriteBufferCalls: 2,
      },
      // Task 6490: prefill dispatch-plan audit. The body plan is built once and
      // the two tail variants concatenate the same layer entry objects, so the
      // per-layer plan allocation is 1x instead of 3x; the whole chunk (every
      // GDN and full-attention layer plus the single-pass head tail) runs in ONE
      // compute pass with redundant setPipeline / setBindGroup calls elided.
      prefillPlan: {
        flat: flatPrefillPlanSupported,
        bodyEntries: prefillPlanBody.length,
        tailEntries: prefillPlanTailNoPen.length,
        sharedLayerEntries: flatPrefillPlanSupported && prefillPlanTailNoPen.length > 0,
        singleComputePass: !!capabilities.singlePassPrefillTail,
        setPipelineSkipped: perf.perfStats.setPipelineSkipped || 0,
        setBindGroupSkipped: perf.perfStats.setBindGroupSkipped || 0,
      },
      bindGroupCreates: perf.perfStats.bindGroupCreates || 0,
      // Task 6530: init dedup audit. The engine holds exactly one module/layout
      // cache for its lifetime; `modulesCompiled` counts real
      // createShaderModule calls across every compile wave, `moduleCacheHits`
      // counts duplicate WGSL sources served from the cache, and the layout
      // counters prove each pipeline's group-0 layout is resolved once.
      // `liveModules` / `liveLayouts` return to 0 after destroy().
      shaderModuleCache: {
        modulesCompiled: perf.perfStats.shaderModuleCreates || 0,
        cacheHits: perf.perfStats.shaderModuleCacheHits || 0,
        liveModules: pipelineCache.modules.size,
        deduped: (perf.perfStats.shaderModuleCacheHits || 0) > 0,
      },
      bindGroupLayoutCache: {
        driverResolves: perf.perfStats.bindGroupLayoutCreates || 0,
        cacheHits: perf.perfStats.bindGroupLayoutCacheHits || 0,
        liveLayouts: pipelineCache.layouts.size,
      },
      pipelineCacheLifecycle: {
        perEngine: true,
        clears: pipelineCache.clears,
        clearedOnDestroy: destroyed && pipelineCache.modules.size === 0,
      },
      // Task 6630: pacing / memory-pressure budget. `batchCap` is the live
      // clamped prefill batch (mobile callers pass maxBatchCap 4); `maxBatchCap`
      // is the caller's requested ceiling (MAX_PREFILL_B when unset); and
      // `prefillPaceChunks` is the queue-drain cadence (0 disables pacing).
      pacing: {
        batchCap: BATCH_CAP,
        maxBatchCap: requestedMaxBatchCap == null ? MAX_PREFILL_B : requestedMaxBatchCap,
        prefillPaceChunks,
        mobileCapApplied: BATCH_CAP < MAX_PREFILL_B,
        paceDisablesFlush: prefillPaceChunks === 0,
      },
      // Task 6615 / 6625: the two newest kernel-internal optimizations have no
      // per-token catalog label, so the report surfaces their exact signatures
      // (verified by the audit + JS suite).
      ...auditNewestKernelIlp(),
      // Task 6530 / 6550: accumulated optimization count carried through the full
      // regression audit. The count is derived from OPTIMIZATION_CATALOG (75),
      // and the catalog itself is surfaced so the JS suite can prove every entry
      // is still live on all three target topologies.
      optimizationCount: OPTIMIZATION_COUNT,
      optimizationCatalog: OPTIMIZATION_CATALOG.slice(),
      // Task 6550: opt-in multi-token draft verification telemetry. Every
      // verified position owns a non-overlapping `ids|vals` block in ONE packed
      // buffer (M = K + 1 <= SPEC_MAX_DRAFT + 1), copied back with a single
      // copyBufferToBuffer. `rowBytes` is 2 * 512 * 4 = 4096 B; `specMaxDraft`
      // is the hard cap on drafted tokens (the verify pass always has M <= 4).
      verifyTopkTelemetry: {
        candidates: VERIFY_TOPK_CANDIDATES,
        rowBytes: VERIFY_TOPK_ROW_BYTES,
        blockBytes: VERIFY_TOPK_BLOCK_BYTES,
        specMaxDraft: 3,
        maxRows: 4,
        singleCopyReadback: true,
        aliasedRows: false,
      },
    };
  }

  // ---- Task 6570: deterministic certification self-check --------------------
  // One pure, JSON-serializable summary that proves the engine is still in the
  // certified state after every accumulated optimization:
  //   (a) the shipping worker's portable-browser defaults are safe and this
  //       instance actually honours them (no subgroups / shader-f16 leakage),
  //   (b) every active fast path is catalogued and matches its expected
  //       per-token dispatch / readback budget, and
  //   (c) the full WGSL variant x flag matrix lints clean (same-block redecl,
  //       non-uniform barriers, divergent subgroupAdd, <= 16384 B workgroup
  //       memory, f16 clamps, loader suffixes).
  // Deterministic for a given manifest + option set: no GPU work, no wall-clock
  // values, and every number is derived from the manifest / init-time state. It
  // is safe before generate(), mid-chat, after resetState() or after destroy().
  // The optional `{ lint: false }` skips the (heavier) full-matrix lint pass and
  // reports it as skipped, for hot in-game callers.
  function expectedPerTokenDispatches() {
    // Independent recomputation from the manifest + active fusion flags, NOT a
    // read of the gpuLayers plan, so a drift between the flat plan and the
    // per-token budget surfaces as a failed check instead of agreeing with itself.
    let n = 0;
    for (const ml of manifest.layers) {
      const isGdn = ml.kind === 'gdn';
      const names = isGdn ? ['qkv', 'gate', 'beta', 'alpha'] : ['q', 'k', 'v'];
      const specs = names
        .map((name) => {
          const w = ml[name];
          return w ? { name, ty: w.ty, rows: w.rows, cols: w.cols, bytes: w.bytes } : null;
        })
        .filter(Boolean);
      const plan = planGroupedProjectionFusion(specs, { batchCap: BATCH_CAP, align: minAlign });
      let proj = 0;
      for (const g of plan.groups) proj += g.fused && TY_KIND[g.ty] !== undefined ? 1 : g.specs.length;
      n += 1; // attnNorm
      if (isGdn) n += proj + (gdnFusedConvStep ? 1 : 2) + 1; // proj + conv/step + out
      else n += proj + 2 + 1; // qkv + prep/attn + o
      n += 1; // resAddNorm
      const ffnFused =
        !!ml.ffn_gate && !!ml.ffn_up && ml.ffn_gate.ty === ml.ffn_up.ty && TY_KIND[ml.ffn_gate.ty] !== undefined;
      n += ffnFused ? 1 : 3;
      n += 1; // ffnDown
      if (!decodeFusedTail) n += 1; // resPost
    }
    n += 2 + headChunks.length; // outputNorm + K head chunks
    return n;
  }

  function getEngineAuditSummary(opts = {}) {
    const o = opts && typeof opts === 'object' ? opts : {};
    const checks = [];
    const add = (id, ok, detail) => checks.push({ id, ok: !!ok, detail: String(detail) });
    const perf = getPerfSummary();
    const mem = getMemorySummary();

    // (a) Shipping worker defaults: declared safe and honoured by this instance.
    const sw = SHIPPING_WORKER_GPU_DEFAULTS;
    add(
      'shipping-defaults-declared',
      sw.disableSubgroups === true && sw.disableShaderF16 === true,
      'disableSubgroups=true disableShaderF16=true',
    );
    const subgroupSafe =
      !disableSubgroups || (subgroupMode === 'barrier' && reductionSubgroupMode === 'barrier');
    const f16Safe = !disableShaderF16 || shaderF16 === false;
    add('shipping-defaults-respected', subgroupSafe && f16Safe, `subgroupMode=${subgroupMode} shaderF16=${shaderF16}`);

    // (b1) Every active fast path is catalogued, unique, and the count is exact.
    const active = perf.activeFastPaths.slice();
    add('fastpaths-unique', new Set(active).size === active.length, `${active.length} active`);
    const uncatalogued = active.filter((p) => !OPTIMIZATION_CATALOG.includes(p));
    add('fastpaths-catalogued', uncatalogued.length === 0, uncatalogued.join(',') || 'all catalogued');
    add(
      'optimization-count',
      OPTIMIZATION_COUNT === OPTIMIZATION_CATALOG.length && OPTIMIZATION_CATALOG.length === 75,
      `${OPTIMIZATION_COUNT} catalogued`,
    );

    // (b2) Per-token dispatch budget matches the independent recomputation and
    // the init-time snapshot (which survives destroy()).
    const liveDispatch = perf.perTokenDispatches;
    const expectedDispatch = expectedPerTokenDispatches();
    const dispatchOk =
      perTokenDispatchBudget === expectedDispatch && (destroyed || liveDispatch === perTokenDispatchBudget);
    add(
      'dispatch-budget',
      dispatchOk,
      `init=${perTokenDispatchBudget} expected=${expectedDispatch} live=${liveDispatch}`,
    );

    // (b3) Readback budget: greedy 4-byte argmax, packed verify telemetry, and an
    // exact memory decomposition (weight + kv + lazy + scratch == total).
    add(
      'readback-greedy-4b',
      capabilities.greedyReadbackBytes === (capabilities.greedyFinalArgmax ? 4 : 0),
      `${capabilities.greedyReadbackBytes} B`,
    );
    add(
      'readback-verify-layout',
      VERIFY_TOPK_ROW_BYTES === VERIFY_TOPK_BLOCK_BYTES * 2 &&
        VERIFY_TOPK_BLOCK_BYTES === VERIFY_TOPK_CANDIDATES * 4 &&
        VERIFY_TOPK_CANDIDATES === 512,
      `${VERIFY_TOPK_ROW_BYTES} B/row`,
    );
    add(
      'readback-memory-decomposition',
      mem.totalBytes ===
        mem.weightBytes + mem.kvStateBytes + mem.scratchBytes + mem.lazyBytes + mem.uniformBytes + mem.readbackBytes &&
        mem.scratchBytes >= 0 &&
        Number.isFinite(mem.totalBytes),
      `total=${mem.totalBytes} scratch=${mem.scratchBytes}`,
    );
    add(
      'readback-weight-bytes',
      destroyed || mem.weightBytes === weightBytesTotal,
      `${mem.weightBytes}/${weightBytesTotal}`,
    );

    // (b4) Per-fast-path numeric budget table. Every active path gets a check;
    // paths without a numeric budget fall back to the catalog-coverage check
    // above, so no active path is left unverified.
    const budget = {
      'greedy-final-argmax-4b': () => capabilities.greedyReadbackBytes === 4 && !!capabilities.greedyFinalArgmax,
      'gqa-splitk-decode': () =>
        !!capabilities.gqaSplitKDecode &&
        capabilities.gqaSplitKDecode.threshold === SPLIT_K_THRESHOLD &&
        capabilities.gqaSplitKDecode.splits === SPLIT_K_DEFAULT,
      'single-pass-decode': () => !!capabilities.singlePassDecode,
      'single-pass-prefill-tail': () => !!capabilities.singlePassPrefillTail,
      'fused-lm-head-topk': () => !!capabilities.fusedLmHeadTopk,
      'flat-decode-plan': () => flatDecodePlanSupported === true,
      'flat-prefill-plan': () => flatPrefillPlanSupported === true && BATCH_CAP > 1,
      'prefill-plan-shared-entries': () => flatPrefillPlanSupported && prefillPlanTailNoPen.length > 0,
      'prefill-tile-dequant-hoist': () => BATCH_CAP > 1,
      'fullprep-kv-vec-write': () =>
        !!capabilities.fullPrepKvVectorized && capabilities.fullPrepKvVectorized.hoistedRowBase === true,
      'gdn-fused-conv-step': () => !!capabilities.gdnFusedConvStep,
      'verify-topk-telemetry-dealias': () => VERIFY_TOPK_ROW_BYTES === 4096,
      'prebaked-bindgroups': () => !!capabilities.prebakedBindGroups,
      'fused-attn-prep': () => !!capabilities.fusedAttentionPrep,
    };
    let budgetChecked = 0;
    const budgetFailures = [];
    for (const p of active) {
      const fn = budget[p];
      if (!fn) continue;
      budgetChecked += 1;
      if (!fn()) budgetFailures.push(p);
    }
    add(
      'fastpath-budgets',
      budgetFailures.length === 0,
      `${budgetChecked}/${active.length} numeric, failures=${budgetFailures.join(',') || 'none'}`,
    );

    // (b5) Task 6575: quantized inner-loop staging / unroll audit. Every
    // Q4_K/Q6_K/Q8_0 decode MatVec and prefill GEMM variant must stage its
    // activation in workgroup memory, build vec4 activation loads, keep the
    // prefill token loop dot-only, stay inside 16 KiB / 8 storage bindings, and
    // (unless lint was skipped) lint clean. All decode variants must carry the
    // 2-block super-block unroll.
    const qil = auditQuantInnerLoop({ lint: o.lint !== false });
    add(
      'quant-inner-loop-staging',
      qil.ok && qil.decodeUnroll2,
      `${qil.perVariant.length} variants, maxWg=${qil.maxWorkgroupBytes}B, unroll2=${qil.decodeUnroll2}`,
    );

    // (b6) Task 6620: fused token entry. `embed_norm` must (a) keep the lookup
    // kernel's aligned-word dequant body, (b) write BOTH the hidden row `x` and
    // layer 0's RMSNorm `xn` from one dispatch, (c) stage the row in workgroup
    // memory and reduce it there, and (d) stay inside 5 storage bindings /
    // 16 KiB workgroup memory with a clean hygiene lint.
    const fen = (() => {
      if (!fusedEmbedNorm) return { ok: true, detail: 'inactive' };
      const src = buildEmbedNormWgsl(embedNormKind);
      const lint = lintWgslHygiene(src);
      const bindings = countStorageBindings(src);
      const storageVars = (src.match(/var<storage/g) || []).length;
      const bytes = sumWorkgroupBytes(src);
      const writesX = /x_buf\[tok \* cols \+/.test(src);
      const writesXn = /xn_buf\[tok \* cols \+/.test(src);
      const staged =
        /workgroupBarrier\(\)/.test(src) && /inverseSqrt\(red\[0\] \/ f32\(cols\) \+ params\.eps\)/.test(src);
      const perTokenWg = /let tok = wid\.x;/.test(src);
      const ok =
        lint.length === 0 &&
        storageVars === 5 &&
        bindings === 7 &&
        bytes <= 16 * 1024 &&
        writesX &&
        writesXn &&
        staged &&
        perTokenWg;
      return {
        ok,
        detail: `storage=${storageVars} bindings=${bindings} wg=${bytes}B lint=${lint.length} x=${writesX} xn=${writesXn} staged=${staged}`,
      };
    })();
    add('fused-embed-norm', fen.ok, fen.detail);

    // (b7) Task 6630: newest kernel-internal optimizations (no catalog label).
    // 6615 decode FFN ILP (dual accumulators + single d|dmin unpack) and 6625
    // prefill partial-chunk tail (hoisted mrem + uniform break, no per-element
    // token guard) are certified by scanning the built shader sources.
    const nk = auditNewestKernelIlp();
    add(
      'decode-ffn-ilp',
      nk.decodeFfnIlp.dualAccumulators && nk.decodeFfnIlp.singleScaleUnpack,
      `${nk.decodeFfnIlp.kernels} decode kernels, bad=${nk.decodeFfnIlp.bad.join(',') || 'none'}`,
    );
    add(
      'prefill-partial-chunk',
      nk.prefillPartialChunk.hoistedMrem &&
        nk.prefillPartialChunk.uniformBreak &&
        !nk.prefillPartialChunk.perElementTokGuard,
      `${nk.prefillPartialChunk.kernels} prefill kernels, tileM=${nk.prefillPartialChunk.tileM}, bad=${nk.prefillPartialChunk.bad.join(',') || 'none'}`,
    );

    // (b8) Task 6630: mobile pacing / memory-pressure budget. The live batch cap
    // must stay inside [1, MAX_PREFILL_B] and the drain cadence must be a
    // non-negative chunk count (0 disables pacing).
    add(
      'pacing',
      BATCH_CAP >= 1 && BATCH_CAP <= MAX_PREFILL_B && prefillPaceChunks >= 0,
      `batchCap=${BATCH_CAP} pace=${prefillPaceChunks}`,
    );

    // (c) Full WGSL variant x flag matrix must lint clean.
    let variants = 0;
    let violations = [];
    let lintSkipped = false;
    if (o.lint === false) {
      lintSkipped = true;
    } else {
      const labels = [];
      violations = lintAllEngineShaders({ labels });
      variants = labels.length;
    }
    add(
      'wgsl-lint',
      lintSkipped ? true : violations.length === 0,
      lintSkipped ? 'skipped' : `${variants} variants, ${violations.length} violations`,
    );

    const passed = checks.filter((c) => c.ok).length;
    return {
      ok: passed === checks.length,
      model: {
        arch: cfg.arch || 'qwen35',
        layers: gpuLayers.length,
        fullLayers: fullIdx.length,
        gdnLayers: gdnIdx.length,
        batchCap: BATCH_CAP,
        headChunkCount: headChunks.length,
        headMaxChunkBytes,
      },
      optimizationCount: OPTIMIZATION_COUNT,
      // Task 6630: pacing / memory-pressure budget surfaced in the audit too, so
      // a mobile caller can prove the cap and drain cadence without reading caps.
      pacing: {
        batchCap: BATCH_CAP,
        maxBatchCap: requestedMaxBatchCap == null ? MAX_PREFILL_B : requestedMaxBatchCap,
        prefillPaceChunks,
        mobileCapApplied: BATCH_CAP < MAX_PREFILL_B,
        paceDisablesFlush: prefillPaceChunks === 0,
      },
      shippingWorkerDefaults: { ...SHIPPING_WORKER_GPU_DEFAULTS },
      dispatch: {
        perTokenDispatches: perTokenDispatchBudget,
        livePerTokenDispatches: liveDispatch,
        expectedPerTokenDispatches: expectedDispatch,
        matches: dispatchOk,
      },
      readback: {
        greedyFinalBytes: capabilities.greedyReadbackBytes,
        verifyTelemetryRowBytes: VERIFY_TOPK_ROW_BYTES,
        verifyTelemetryCandidates: VERIFY_TOPK_CANDIDATES,
        memory: mem,
      },
      wgsl: { variants, violations: violations.slice(0, 8), skipped: lintSkipped },
      activeFastPaths: active,
      checks,
      checksPassed: passed,
      checksTotal: checks.length,
    };
  }

  // ---- Opt-in reproducible self-benchmark --------------------------------
  // Deterministic greedy run: Turn 1 cold prefill + decode, then Turn 2 that
  // continues from the exact Turn 1 output so the multi-turn prefix cache is
  // exercised. Never called on normal boot; exposed only via the worker `bench`
  // RPC / `window.__dennoBench`. State is reset before returning so gameplay is
  // untouched.
  function benchIds(n, seed) {
    const out = new Array(n);
    let x = (seed >>> 0) || 1;
    for (let i = 0; i < n; i++) {
      x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
      out[i] = x % VOCAB;
    }
    return out;
  }

  async function runSelfBench(opts = {}) {
    if (deviceLost) throw new Error('WebGPU device lost');
    // Report the bench's own encode cost, not cumulative engine lifetime.
    resetPerfStats();
    const wantDecode = Math.max(1, Math.min(256, Math.trunc(opts.decodeTokens ?? 32)));
    const wantNew = Math.max(1, Math.min(64, Math.trunc(opts.turn2NewTokens ?? 16)));
    const wantTurn1 = Math.max(4, Math.trunc(opts.turn1PromptTokens ?? 64));
    const seed = (Number(opts.seed) >>> 0) || 1234;

    // Fit [turn1 prompt] + [turn1 decode] + [turn2 new] + [turn2 decode] inside
    // max_ctx with a small safety margin. Degrades gracefully on tiny contexts.
    const margin = 8;
    const budget = Math.max(4, cfg.max_ctx - 1 - wantNew - margin);
    const turn1Len = Math.max(4, Math.min(wantTurn1, budget - 2 * wantDecode));
    const decodeLen = Math.max(1, Math.min(wantDecode, Math.floor((budget - turn1Len) / 2)));
    const newLen = Math.max(1, Math.min(wantNew, cfg.max_ctx - 1 - turn1Len - 2 * decodeLen));

    const supplied = Array.isArray(opts.promptIds) ? opts.promptIds : [];
    const base = supplied.map((x) => (x >>> 0) % VOCAB).slice(0, turn1Len);
    const prompt1 = base.length >= turn1Len
      ? base
      : base.concat(benchIds(turn1Len - base.length, seed));

    const genOpts = (promptIds, maxNew) => ({
      promptIds,
      maxNew,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed,
      isAborted: () => false,
    });

    try {
      const r1 = await generate(genOpts(prompt1, decodeLen));
      const newIds = benchIds(newLen, (seed ^ 0x9e3779b9) >>> 0);
      // Continue the exact sequence materialized by Turn 1 (prompt + emitted
      // ids) so Turn 2 reuses the live prefix instead of re-prefilling it.
      const prompt2 = prompt1.concat(r1.outputIds || [], newIds);
      const r2 = await generate(genOpts(prompt2, decodeLen));
      return {
        adapterName: probe.adapterName,
        // Architecture + fusion telemetry so a bench run on a hybrid (qwen35) or
        // all-Full (qwen2, e.g. TinySwallow-1.5B) manifest reports exactly which
        // fast paths were active, instead of requiring a separate capabilities read.
        arch: cfg.arch || 'qwen35',
        fusedFullQkvLayers,
        fusedGdnProjLayers,
        groupedFusion: {
          active: fusedFullQkvLayers > 0 || fusedGdnProjLayers > 0,
          fullQkvLayers: fusedFullQkvLayers,
          gdnProjLayers: fusedGdnProjLayers,
        },
        capabilities,
        perfSummary: getPerfSummary(),
        turn1: {
          promptTokens: r1.promptTokens,
          reusedTokens: r1.reusedTokens,
          prefillTps: r1.prefillTps,
          decodeTps: r1.decodeTps,
          ttftMs: r1.ttftMs,
          specStats: r1.specStats || { offered: 0, accepted: 0 },
        },
        turn2: {
          promptTokens: r2.promptTokens,
          reusedTokens: r2.reusedTokens,
          prefillTps: r2.prefillTps,
          decodeTps: r2.decodeTps,
          ttftMs: r2.ttftMs,
          specStats: r2.specStats || { offered: 0, accepted: 0 },
        },
        specStats: {
          offered: (r1.specStats ? r1.specStats.offered : 0) + (r2.specStats ? r2.specStats.offered : 0),
          accepted: (r1.specStats ? r1.specStats.accepted : 0) + (r2.specStats ? r2.specStats.accepted : 0),
        },
      };
    } finally {
      resetState();
    }
  }

  // ---- Task 6395: opt-in, non-destructive micro-benchmark -------------------
  // A single-call synthetic benchmark that runs a bounded prefill + decode pass
  // over valid in-range token ids and reports accurate GPU wall-clock throughput.
  // Never executed during normal gameplay: the caller opts in (e.g. a live
  // browser preview). It brackets the GPU work with `queue.onSubmittedWorkDone`
  // when the runtime exposes it, and ALWAYS calls resetState() in `finally`, so
  // the shared KV / GDN conv+ssm / history / telemetry state is 100% cleared and
  // a subsequent generate() is bit-identical to one on a never-benched engine.
  async function runMicroBench(opts = {}) {
    const o = opts && typeof opts === 'object' ? opts : {};
    if (destroyed) throw new Error('engine destroyed');
    if (deviceLost) throw new Error('WebGPU device lost');
    if (generateInFlight > 0 || microBenchInFlight) {
      throw new Error('runMicroBench cannot run while generate() is in flight');
    }
    microBenchInFlight = true;
    // A degenerate / adversarial cfg must never produce a NaN token count (which
    // would make `new Array(NaN)` throw a RangeError): clamp max_ctx and the
    // vocab to finite positive integers first.
    const ctx = Number.isFinite(cfg.max_ctx) && cfg.max_ctx > 0 ? Math.floor(cfg.max_ctx) : 1;
    // Valid in-range token ids only: [1 .. min(vocab-1, 64)].
    const vocabMax = Number.isFinite(VOCAB) && VOCAB > 1 ? Math.min(Math.floor(VOCAB) - 1, 64) : 1;
    const pickId = (i) => 1 + (i % vocabMax);
    // prefillTokens default 32, clamped to min(max_ctx/2, 128); decodeTokens
    // default 16, clamped to 64. Then shrink to fit [prefill + decode + margin]
    // inside max_ctx so a tiny context still runs without truncation.
    const prefillClamp = Math.max(1, Math.min(Math.floor(ctx / 2), 128));
    const wantPrefill = Number.isFinite(o.prefillTokens) ? Math.trunc(o.prefillTokens) : 32;
    const wantDecode = Number.isFinite(o.decodeTokens) ? Math.trunc(o.decodeTokens) : 16;
    const prefillTokens = Math.max(1, Math.min(prefillClamp, wantPrefill));
    let decodeTokens = Math.max(1, Math.min(64, wantDecode));
    // Keep headroom so generate()'s max_ctx truncation never re-heads the prompt.
    decodeTokens = Math.max(1, Math.min(decodeTokens, ctx - prefillTokens - 2));
    const promptIds = new Array(prefillTokens);
    for (let i = 0; i < prefillTokens; i++) promptIds[i] = pickId(i * 7 + 1);

    const nowMs = () => (typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now());
    const canDrain = !!(device.queue && typeof device.queue.onSubmittedWorkDone === 'function');
    const genOpts = {
      promptIds,
      maxNew: decodeTokens,
      temperature: 0,
      topK: 1,
      topP: 1,
      repeatPenalty: 1.0,
      seed: 1,
      isAborted: () => false,
    };

    let benchError = null;
    try {
      // Flush any prior work so the bracket measures only this bench pass.
      if (canDrain) await flushGpuQueue();
      const t0 = nowMs();
      const r = await generate(genOpts);
      // Drain the queue so the wall time covers every submitted dispatch.
      if (canDrain) await flushGpuQueue();
      const totalMs = Math.max(0.001, nowMs() - t0);
      // Per-phase wall times. generate() times its own prefill (encode + first
      // logits readback, which awaits GPU completion) and its decode loop, so
      // the reported throughput reflects real GPU wall time. Clamp to a small
      // positive floor so sub-millisecond mock runs still round to > 0.
      const outTok = Number.isFinite(r.outputTokens) && r.outputTokens > 0 ? r.outputTokens : decodeTokens;
      const prefillMs = Math.max(0.01, Number.isFinite(r.ttftMs) && r.ttftMs > 0 ? r.ttftMs : totalMs);
      const prefillTokPerSec =
        Number.isFinite(r.prefillTps) && r.prefillTps > 0 ? r.prefillTps : +((prefillTokens / prefillMs) * 1000).toFixed(2);
      const decodeMs = Math.max(
        0.01,
        Number.isFinite(r.decodeTps) && r.decodeTps > 0 && outTok > 0
          ? (outTok / r.decodeTps) * 1000
          : Math.max(0.01, totalMs - prefillMs),
      );
      const decodeTokPerSec =
        Number.isFinite(r.decodeTps) && r.decodeTps > 0 ? r.decodeTps : +((decodeTokens / decodeMs) * 1000).toFixed(2);
      return {
        prefillTokens,
        decodeTokens,
        prefillMs: +prefillMs.toFixed(2),
        decodeMs: +decodeMs.toFixed(2),
        prefillTokPerSec,
        decodeTokPerSec,
        report: getOptimizationReport(),
      };
    } catch (err) {
      benchError = err;
      throw err;
    } finally {
      microBenchInFlight = false;
      // Non-destructive: wipe every KV / GDN / history buffer the bench touched
      // (via clearGpuBuffers inside resetState) so live chat state is untouched.
      // A queue error can also make the reset itself throw; never mask the
      // original generate() error with it (only surface a reset failure when the
      // bench otherwise succeeded).
      try {
        resetState();
      } catch (resetErr) {
        if (!benchError) throw resetErr;
      }
    }
  }

  // Task 6570: init-time per-token dispatch budget snapshot. Captured once the
  // gpuLayers plan is fully built so the audit helper can certify it even after
  // destroy() has cleared the live layer array.
  const perTokenDispatchBudget = perTokenDispatches();

  const capabilities = {
    batchedPrefill: BATCH_CAP > 1,
    // Task 6555: small-N decode MatVec routing. Every unique decode projection
    // shape in this manifest is audited at 16 / 8 / 4 rows-per-workgroup; the
    // narrow ones (< MATVEC_DEC_SMALL_N_MAX_WGS 16-row WGs) dispatch the
    // 1-row/lane kernel so a 16-256 row projection fills 4x more workgroups.
    // Wide layers keep the 16-rows/WG kernel, the bind group is shared and no
    // buffer is added. Reported per projection so an audit can see the exact
    // grid before/after.
    decodeSmallNOccupancy: (() => {
      const seen = new Map();
      const addOp = (op) => {
        if (!op) return;
        const rows = Number(op.rows);
        if (!(rows > 0)) return;
        const name = op.name || 'proj';
        const key = `${name}:${rows}`;
        if (!seen.has(key)) seen.set(key, { name, rows });
      };
      for (const l of gpuLayers) {
        // Input-sharing projections (packed or standalone), then the output /
        // down projections that also run a decode MatVec.
        for (const op of l.projOps || []) addOp(op);
        addOp(l.out);
        addOp(l.o);
        addOp(l.ffnDown);
      }
      const audit = auditDecodeLaneOccupancy([...seen.values()]);
      return {
        thresholdWgs: audit.thresholdWgs,
        wideRowsPerWg: MATVEC_DEC_ROWS_PER_WG,
        smallNRowsPerWg: MATVEC_DEC_SMALL_N_ROWS_PER_WG,
        rowsPerWgOptions: audit.rowsPerWgOptions,
        uniqueShapes: audit.perProjection.length,
        routedProjections: audit.totals.smallNRouted,
        wideProjections: audit.totals.wideN,
        wideWgs: audit.totals.wideWgs,
        routedWgs: audit.totals.routedWgs,
        perProjection: audit.perProjection,
      };
    })(),
    // Task 6290: every eager pipeline was compiled with
    // `device.createComputePipelineAsync` and joined via one `Promise.all`, so
    // the driver compiled all shaders concurrently at startup. False only on a
    // runtime without the async API (sync `createComputePipeline` fallback).
    asyncPipelineCompile: !!perfStats.asyncPipelineCompile,
    pipelineCount: perfStats.pipelineCount || 0,
    // Task 6305: the eager pipeline compile is launched before the layer weight
    // uploads and joined after them, so shader compilation (driver worker
    // threads) overlaps the 500 MB - 1.1 GB tensor upload (main worker / DMA).
    overlappedInit: streamingWeightUpload || !disableInitOverlap,
    // Task 6375: the adapter/runtime provides GPUCommandEncoder.clearBuffer, so
    // resetState() zeroes every conv/ssm/kv/history/telemetry buffer on the GPU
    // in one batched submit with zero JS allocation and zero upload bandwidth.
    // False selects the reusable-zero-chunk writeBuffer fallback.
    gpuClearBuffer: gpuClearBufferSupported,
    // Task 6345: the layer / lm_head weights were streamed one bounded slice at a
    // time from `options.readTensorBytes` (e.g. OPFS File.slice) instead of being
    // sliced out of WASM linear memory, so the upload peak is one tensor / chunk
    // rather than the whole checkpoint. See perfStats.peakUploadSliceBytes.
    streamingWeightUpload,
    subgroups: subgroupMode !== 'barrier',
    subgroupMode,
    shaderF16,
    // f16 activation staging for batched prefill (M > 1) and packed projections.
    shaderF16Prefill: shaderF16 && BATCH_CAP > 1,
    shaderF16Packed: shaderF16,
    // Single-write delta-rule state update (no redundant intermediate store).
    gdnStepSinglePass: true,
    // Task 6465: when ssm_nv === ssm_nk the depthwise conv1d + SiLU folds into
    // the delta-rule step, so each GDN layer issues ONE conv+step dispatch (no
    // conv_out write/re-read) instead of two.
    gdnFusedConvStep: gdnFusedConvStep,
    gdnFusedConvStepLayers: gdnFusedConvStep ? gdnIdx.length : 0,
    f16Kv: true,
    fusedSwiglu: true,
    fusedLmHead: !!fusedLmHead,
    // Task 6445: every GPUBindGroup (layer projections, conv/step/attn/prep,
    // resAddNorm/resPost, chunked lm_head, penalty bitmap, topk_cand, embed
    // lookup) is baked once at init and reused by every steady-state decode
    // token and prefill chunk. Zero per-token device.createBindGroup() calls
    // and zero JS bind-group churn during generation (see perfStats.bindGroupCreates).
    prebakedBindGroups: true,
    // Task 6200: single-pass lm_head + per-workgroup top-K candidate emission.
    // The M == 1 decode path applies the repeat penalty in-register from a compact
    // unique recent-token list and emits only each workgroup's top-K candidates,
    // then a tiny final merge fills scratch.telemetry. No full-vocab logits buffer
    // is written or scanned; requesting full logits falls back to the generic path.
    fusedLmHeadTopk: !!fusedLmHead,
    fusedLmHeadTopkPerWg: 2,
    // Task 6470: the repeat penalty is built from a compact unique recent-token
    // list (one 256-lane workgroup) instead of a VOCAB-sized bitmap, and the whole
    // penalty stage is skipped (0 dispatches / 0 writes) when the penalty is 1.0
    // or the history window is empty.
    sparseRepeatPenalty: !!fusedLmHead,
    sparseRepeatPenaltyMaxTokens: cfg.max_ctx,
    sparseRepeatPenaltyVocabBufferBytes: 0,
    // Task 6340: WGSL_TOPK_CAND is a race-free 256-lane strided scan + 8-stage
    // shared-memory merge tree (buildTopkCandWgsl), so the final candidate
    // reduction no longer depends on a serial per-workgroup loop.
    parallelTopkCand: true,
    // Task 6495: greedy decode (temperature <= 0 or topK == 1) folds the
    // per-workgroup candidates to a single u32 token id with a 1-WG argmax
    // kernel (buildGreedyArgmaxWgsl) and reads back exactly 4 bytes, instead of
    // copying the full 512-entry candidate block to JS. Bit-identical tie-break
    // (lowest id on an equal logit) to the JS argmax; sampling keeps the ranked
    // path. greedyReadbackBytes is 4 when the fast path is resident, else 0.
    greedyFinalArgmax: !!greedyArgmaxPipe,
    greedyReadbackBytes: greedyArgmaxPipe ? 4 : 0,
    greedyArgmaxWorkgroups: 1,
    greedyArgmaxCandidates: fusedHead ? fusedHead.candCount : 0,
    // Task 6300: adapter-aware lm_head / tied-embedding chunk plan. On a
    // >= 256 MiB binding limit a 143-208 MiB head is a single chunk, so each
    // token runs one lm_head + one embed dispatch instead of 2-4; mobile stays
    // at its own lower limit.
    headChunkCount: headChunks.length,
    headMaxChunkBytes,
    // Task 6215: single-token decode runs finalNorm + fused lm_head + topk_cand
    // inside the SAME compute pass as the transformer layers (no extra pass
    // boundary), and coalesces unchanged per-token uniform writes.
    singlePassDecode: !!fusedLmHead,
    // Task 6310: the final prefill chunk (M > 1, needLogits) also folds
    // finalNorm + fused lm_head + topk_cand into the transformer pass, and
    // normalizes ONLY row M - 1 in one workgroup instead of all M rows.
    singlePassPrefillTail: !!fusedLmHead && BATCH_CAP > 1,
    uniformWriteCoalescing: !disableUniformCoalescing,
    // Task 6320: a pre-built flat dispatch plan drives steady M == 1 decode,
    // eliminating per-token layer-loop branching and redundant setPipeline calls.
    flatDecodePlan: flatDecodePlanSupported,
    // Task 6325: a pre-built flat dispatch plan also drives every M > 1 prefill
    // chunk (mobile M = 4 / desktop M = 16) including the single-pass tail.
    flatPrefillPlan: flatPrefillPlanSupported,
    // Task 6490: the two tail plan variants (with / without the penalty bitmap)
    // concatenate the SAME layer entry objects as the body plan, so a prefill
    // plan allocates one per-layer entry set instead of three. `bodyEntries` is
    // the shared layer-entry count; `tailEntries` is the assembled tail length.
    flatPrefillPlanSharedEntries: flatPrefillPlanSupported && prefillPlanTailNoPen.length > 0,
    prefillPlanBodyEntries: prefillPlanBody.length,
    prefillPlanTailEntries: prefillPlanTailNoPen.length,
    // Tied-embedding GPU lookup: embedding rows dequantized on the GPU straight
    // from the resident lm_head chunk buffers (zero per-token WASM round-trip).
    gpuEmbedLookup,
    // Task 6620: fused embed_lookup + layer-0 attn_norm. One dispatch writes both
    // the hidden row `x` and its RMSNorm `xn`, with the row staged in workgroup
    // memory (no second full-hidden global read). Active only when the tied
    // lookup is available, the row fits the 14 KiB staging budget and the escape
    // hatch is off.
    fusedEmbedNorm,
    fusedEmbedNormStage: fusedEmbedNorm
      ? {
          kernel: 'embed_norm',
          storageBindings: 5,
          stagedMaxElems: EMBED_NORM_STAGE_MAX,
          stagedBytes: EMBED_NORM_STAGE_MAX * 4 + EMBED_NORM_RED_LANES * 4,
          tokensPerWorkgroup: 1,
          headChunks: embedNormOps.length,
        }
      : false,
    // Task 6450: every embed-lookup quant type (Q4_K/Q5_K/Q6_K/Q8_0) plus f32
    // dequantizes straight from DIRECT 4-byte-aligned u32 word loads. The
    // 2-byte-aligned Q6_K (210 B) and Q8_0 (34 B) blocks recover their
    // straddling word with an inline shift/mask on one neighbouring word
    // instead of a byte-granular rd_u8 / unaligned rd_u32 helper call.
    embedAlignedWordDequant: true,
    onlineSoftmax: true,
    // Task 6195: the RMSNorm / fused residual+RMSNorm / post-layer norm kernels
    // all process four contiguous f32 columns per lane (vec4-aligned inner loop,
    // scalar tail for E % 4 != 0), and the default GDN step folds its q/k L2
    // reductions into one shared tree.
    vec4Norms: true,
    // Task 6430: the elementwise residual add, fused residual+post and SwiGLU
    // kernels use a vec4<f32> load/compute/store fast path (4 contiguous
    // columns per lane, scalar tail when the length is not divisible by 4).
    vec4Elementwise: true,
    vec4Swiglu: true,
    vec4ResidualPost: true,
    // Task 6430: the flat decode/prefill dispatch walks track the last group-0
    // bind group and skip a redundant setBindGroup when it is unchanged.
    flatBindGroupElision: flatDecodePlanSupported || flatPrefillPlanSupported,
    gdnFusedQkReduce: true,
    vectorizedGdn: gdnVec4,
    // Task 6225: the vec4 GDN step keeps one lane per four contiguous dv
    // columns and tiles dk four rows at a time into vec4 registers (scalar tail
    // for dk % 4 != 0). Only dv % 4 == 0 selects it; anything else falls back to
    // WGSL_GDN_STEP_SCALAR.
    gdnStepVec4: gdnVec4,
    gdnStepDkUnroll: gdnVec4 ? 4 : 1,
    // Task 6425: the vec4 GDN step hoists the per-token gate decay out of the
    // pass-1 dot (uniform `eg` folded once into delta) and loads the
    // token-invariant gated-RMSNorm weight once per lane instead of per token.
    gdnStepDecayHoist: gdnVec4,
    gdnStepNormHoist: gdnVec4,
    // Task 6425: the vec4 GDN conv advances its per-token row offset with a
    // running `+= cd` instead of recomputing `mi * cd`.
    gdnConvToffIncrement: gdnConvVec4,
    // Task 6275: the vec4 GDN conv keeps the d_conv == 4 (cs == 3) three-tap
    // history in registers across the whole token chunk, so conv_state is loaded
    // once before and stored once after the loop instead of on every token.
    // Other d_conv values take the exact generic branch in the same shader.
    gdnConvRegWindow: gdnConvVec4,
    // Task 6465: the depthwise conv1d + SiLU is fused into the delta-rule step
    // (single dispatch) when ssm_nv === ssm_nk, so a GDN layer issues one
    // conv+step dispatch instead of two and never writes/reads conv_out.
    gdnFusedConvStep,
    gdnFusedConvStepLayers: gdnFusedConvStep ? gdnIdx.length : 0,
    gdnConvStepDispatchesPerLayer: gdnFusedConvStep ? 1 : 2,
    // Task 6275: NeoX full-prep RoPE computes each (pos, j) cos/sin pair once per
    // workgroup into a shared table and hoists f32(pos) out of the column loops.
    fullPrepRopeTable: ropeNeox,
    // Task 6480: one fused `full_prep` dispatch per full-attention layer for
    // single-token decode (and per chunk row in prefill). The kernel folds Q/K
    // RMSNorm (or packed QKV bias), partial RoPE and the KV-cache append into one
    // pass, so it replaces the unfused 3-dispatch sequence (QK-norm -> RoPE ->
    // KV write) or the 2-dispatch sequence (RoPE -> KV write) with no
    // intermediate q/k global round-trip. Asserted by the JS test suite.
    fusedAttentionPrep: {
      kernel: 'full_prep',
      dispatchesPerLayer: 1,
      unfusedDispatchesPerLayer: hasQkNorm ? 3 : 2,
      fusesQkNorm: hasQkNorm,
      fusesRope: ropeNeox ? 'neox' : 'interleaved',
      fusesKvAppend: true,
      kvPacked: true,
      fullAttnLayers: gpuLayers.filter((l) => l.kind !== 'gdn').length,
    },
    fusedGdnProjLayers,
    fusedFullQkvLayers,
    // Task 6460: full-attention layers whose q/k/v decode projections pack into a
    // SINGLE fused multi-output cached-X MatVec dispatch (q, k and v share a quant
    // kind). Each such layer stages the normalized `x` block once per workgroup
    // for the concatenated q+k+v rows instead of three times, and issues one
    // dispatch instead of three. Layers with a promoted v stay at two dispatches
    // (packed q+k + single v) and are excluded here.
    fusedFullQkvSingleDispatchLayers,
    // Task 6505: GDN layers whose four input-sharing decode projections (qkv,
    // gate, beta, alpha) share one quant kind and therefore collapse to ONE
    // fused multi-output cached-X MatVec dispatch (four-entry region table, one
    // `xs` staging pass). Mixed-quant GDN layers keep one dispatch per quant
    // group and are excluded here.
    fusedGdnProjSingleDispatchLayers,
    // Task 6460: the packed multi-output kernels map a global row through a
    // four-entry region table, and both fusion planners now cap a packed group at
    // that many projections (a fifth same-quant tensor starts a new group).
    packedProjectionMaxRegions: MAX_PACKED_REGIONS,
    // Task 6520: the M > 1 prefill path reuses the SAME four-entry packed
    // multi-output region table as decode. When a layer's input-sharing
    // projections share one quant kind, `buildPackedMatmulWgsl` computes all of
    // them in ONE `packed_mm_*` dispatch: each `xs_tile` (TILE_M rows of a
    // 256-column block) is staged into workgroup shared memory once and reused
    // across every packed output region, instead of re-staging per projection.
    // The counters below are the prefill dispatch totals over the layer plan
    // (`packedDispatches` with fusion vs `separateDispatches` without).
    prefillPackedMultiOutput: {
      kernel: 'packed_mm',
      tileM: PREFILL_TILE_M,
      rowsPerWg: PREFILL_ROWS_PER_WG,
      maxPackedRegions: MAX_PACKED_REGIONS,
      sharedXsTile: true,
      packedLayers: prefillPacked.packedLayers,
      singleDispatchLayers: prefillPacked.singleDispatchLayers,
      packedDispatches: prefillPacked.packedDispatches,
      separateDispatches: prefillPacked.separateDispatches,
      savedDispatches: prefillPacked.savedDispatches,
      maxRegionsUsed: prefillPacked.maxRegionsUsed,
    },
    // Task 6460: the M == 1 packed decode kernel (`pkdec_*`) is the fused
    // cached-X multi-output MatVec used by the flat decode plan.
    decodeFusedMultiOutputMatvec: true,
    fusedResNorm: true,
    // Task 6455: single-token decode runs the FFN down-projection with its
    // residual epilogue (accumulating straight into x) and folds each layer's
    // residual tail (abliteration + RMS telemetry) into the next layer's
    // RMSNorm, so a decode token issues one dispatch fewer per transformer layer
    // and never writes/reads the scratch ffnOut vector.
    fusedFfnDownResidual: decodeFusedTail,
    fusedResidualTailNorm: decodeFusedTail,
    // Task 6540: M > 1 prefill folds each layer's res_post (residual add +
    // abliteration + last-row RMS telemetry) into the NEXT layer's attn RMSNorm as
    // ONE per-row dispatch (res_post_norm_prefill), with the residual row staged in
    // workgroup memory. One dispatch fewer per transformer layer in the flat
    // prefill plan.
    fusedPrefillTailNorm: prefillFusedTailNorm,
    // Exact n-gram speculative decoding (task 6090): needs a batched forward
    // (BATCH_CAP > 1) so [nextTok, d1..dk] verifies in one pass.
    ngramSpeculative: BATCH_CAP > 1,
    // Task 6245: prompt-lookup drafter is always available (pure CPU, zero
    // weights). It is opt-in per generate (`speculativeNgram: true`).
    promptLookupDraft: true,
    // Task 6245: the fused verify head emits per-workgroup top-K candidates for
    // each of the M verified rows directly into the telemetry layout, so no
    // [M, VOCAB] logits tensor is allocated when the fused lm_head is active.
    fusedVerifyTopk: !!fusedHead && BATCH_CAP > 1,
    // Prefill multi-token weight reuse (task 6180): cached K-quant prefill
    // stages `tileM` token rows per weight dequant when M > 1; M == 1 keeps
    // the dedicated single-token decode MatVec.
    prefillWeightReuse: { tileM: PREFILL_TILE_M, rowsPerLane: PREFILL_ROWS_PER_LANE, rowsPerWg: PREFILL_ROWS_PER_WG },
    // Task 6445: the TILE_M = 8 weight-reuse prefill tile (Q4_K/Q5_K/Q6_K/Q8_0)
    // emits every block's scale/min/qword unpack and w4a/w4b dequant strictly
    // ONCE, before the token loop; the loop body is dot-only (one shared
    // activation vec4 pair dotted against all four rows). Verified by
    // buildCachedTileProbe tests.
    prefillTileHoist: { tileM: PREFILL_TILE_M, dequantPerBlock: true, tokenLoopDotOnly: true },
    // Task 6545: inner-loop register / ALU audit. The single-token decode
    // 4-row/lane MatVec (Q4_K/Q5_K/Q6_K/Q8_0) and the TILE_M prefill GEMM now
    // (a) derive the per-block weight byte base `bi * <stride>u` ONCE per block
    // instead of once per weight stream, (b) fold `d * scale` / `dmin * min`
    // once per sub-block (never per element), and (c) hoist the per-token tile
    // byte offset `t * 256u` once per token for the prefill activation reads.
    // Every decode accumulator stays a plain `var accN: f32` scalar, so no
    // `var<function> acc: array<f32, 16>` ever reaches the register allocator.
    decodeInnerLoop: {
      kernel: 'matvecDecode4',
      rowsPerLane: MATVEC_DEC_ROWS_PER_LANE,
      rowsPerWg: MATVEC_DEC_ROWS_PER_WG,
      scalarAccumulators: true,
      blockBaseHoisted: true,
      subBlockScaleFold: true,
      tokenOffsetHoisted: true,
    },
    // Task 6250: the batched prefill MatMul and the packed projection MatMul
    // both cover 16 output rows per workgroup (4 rows per lane), so a prefill
    // chunk dispatches half as many workgroups and reads each staged `xs_tile`
    // once for four rows.
    prefillRowsPerWg: PREFILL_ROWS_PER_WG,
    // Task 6265: the fused gate+up+swiglu prefill kernel now covers 16 output
    // rows per workgroup (4 rows/lane) in a single shared token loop, matching
    // the MatMul / packed MatMul geometry. M == 1 still uses the scalar decode
    // fused kernel.
    prefillFusedSwiGLURowsPerWg: 16,
    // Task 6220: q8_0 uses the same 256-column cached-X super-block as the
    // K-quants (8 x 34 B = 272 B per tile, 8 int8 weights per lane via two
    // packed u32 words + one f16 scale). Cols % 256 != 0 falls back to the
    // 34-byte-block uncached path.
    q8CachedSuperblock: true,
    // Task 6390: f32 (unquantized projections / heads) now uses the same
    // 256-column cached-X super-block as the quantized types -- 32 lanes x 8
    // consecutive f32 weights = two vec4<f32> per lane via bitcast<f32> word
    // loads, 1024 B per tile, shared across the 4-row prefill weight reuse and
    // the ping-pong decode staging. `cols % 256 != 0` keeps the uncached
    // per-row bitcast fallback.
    f32CachedSuperblock: true,
    // Single-token decode (M == 1) scalar-accumulator kernels: packed
    // projections and fused SwiGLU run 4 rows per lane (16 rows/WG) with plain
    // f32 accumulators (no `array<f32, 16>` register spills) and a single
    // activation block staged per block. M > 1 keeps the batched pipelines.
    decodePackedMatvec: true,
    decodeFusedSwiGLU: true,
    // Task 6285: single-token decode stages each 256-element activation block
    // into one of two workgroup banks (`xs[512]`), so the inner block loop needs
    // only ONE workgroupBarrier() per block (down from two) on every decode
    // matvec / packed / fused-SwiGLU kernel. The lm_head already stages the whole
    // activation vector once (a single barrier before its block loop); task 6400
    // unrolls its block loop by 2 without adding a per-block barrier.
    pingPongDecodeXs: true,
    // Task 6400: the decode matvec / packed / fused-SwiGLU cached block loops are
    // unrolled by 2 so even blocks read the compile-time constant LDS bank 0
    // (`xs[idx]`) and odd blocks read bank 1 (`xs[256u + idx]`), eliminating the
    // dynamic `(bi & 1u) * 256u` base and its per-weight index ALU while keeping
    // exactly ONE workgroupBarrier() per block. An exact `(n_blocks & 1u) != 0u`
    // tail handles odd block counts. The lm_head block loop is likewise unrolled
    // by 2 (its full-vector staging needs no per-block bank, so it just folds the
    // block-index multiply once per pair and keeps a constant +256u odd offset).
    pingPongUnroll2: true,
    // Task 6420: the lm_head cached-X block loop is 2-block unrolled for BOTH
    // row bodies -- the live 8-row (64 rows/WG) body and the 4-row (32 rows/WG)
    // body. The whole activation vector is staged once, so the unroll folds
    // `xb = bi * 256u` once per pair and makes the odd block a compile-time
    // constant `x_smem[xb + 256u + ...]` read; odd `n_blocks` takes a 1-block
    // tail. No barrier is added (still exactly one pre-loop barrier).
    lmHeadUnroll2: true,
    // Task 6295: the batched prefill MatMul / packed MatMul / fused SwiGLU
    // kernels ping-pong double-buffer their staged activation tile
    // (`xs_tile[tileM*512]`, two `tileM*256` banks) whenever the doubled tile
    // still fits the 16 KiB workgroup budget -- tileM=4 f32 and tileM=8 f16 --
    // so the (bi, mb) tile loop needs only ONE workgroupBarrier() per step
    // (down from two). tileM=8 f32 exceeds 16 KiB and keeps the 2-barrier path.
    pingPongPrefillXs: true,
    // Task 6415: the prefill `bi` block loop is unrolled by 2 (loop-interchanged
    // so `mb` is outer) on every ping-pong variant, so even blocks stage/read the
    // compile-time constant LDS bank 0 (`xs_tile[lt]`) and odd blocks the constant
    // bank 1 (`xs_tile[<tileM*256>u + lt]`). The dynamic
    // `bank = (step & 1u) * (tileM*256)` base and its per-weight index add are
    // gone. An exact `(n_blocks & 1u) != 0u` tail handles odd block counts (e.g.
    // FF=8960 -> 35) and reuses bank 0; a single uniform tile-boundary barrier
    // protects the next tile's bank-0 stage.
    pingPongPrefillUnroll2: true,
    // Task 6475: single-pass fused prefill gate+up+SwiGLU audit. One dispatch
    // computes both FFN projections from the same staged activation tile, so
    // the eight weight streams (gate/up x 4 rows/lane) share one 2-block
    // unrolled constant-bank tile loop, one dequant per super-block, and one
    // hoisted `boff = bi * <stride>u` weight base per block. Every supported
    // kind reads its weights through 4-byte u32 words (K-quants packed-word
    // scales, Q8_0 funnel-shifted words, f32 bitcast words) and the lane
    // constants are hoisted once per shader.
    prefillFusedSwiGLU: {
      kinds: ['q4k', 'q5k', 'q6k', 'q8_0', 'f32'],
      tileM: PREFILL_FUSED_TILE_M,
      rowsPerWg: 16,
      weightStreams: FUSED_ROWS.length,
      constantBanks: 2,
      blockUnroll: 2,
      blockBaseHoist: true,
      alignedWordDequant: true,
      hoistedLaneConstants: true,
    },
    // Task 6285: the scalar decode fused-SwiGLU kernel covers 16 rows/WG
    // (4 rows/lane, eight f32 accumulators, 2-pass reduction).
    decodeFusedSwiGLURowsPerWg: DECODE_FUSED_ROWS_PER_WG,
    // Task 6230: JS-side zero-allocation hot loop. Greedy sampling (temperature
    // <= 0 or topK == 1) is a direct argmax with no softmax/exp/RNG; the decode
    // loop reuses its one-token list, encode options object and sampler scratch
    // arrays; readTopAndRms reuses its mapped typed-array views.
    greedyArgmaxSampler: true,
    zeroAllocDecodeLoop: true,
    readbackViewCache: true,
    decodeRowsPerWg: { packed: DECODE_PACKED_ROWS_PER_WG, fused: DECODE_FUSED_ROWS_PER_WG },
    // GQA-grouped single-token decode attention (task 6190): one workgroup folds
    // `tile` query heads sharing a kv head, so KV bandwidth and barrier count
    // drop by up to `tile`x on multi-turn decode. False for MHA (group == 1).
    gqaGroupedAttn: gqaGrouped ? { tile: gqaTile, group: attnGroup, workgroups: gqaWgX } : false,
    // Task 6235: the GQA decode kernel unrolls 4 KV positions per barrier tree
    // (T_STEP=4) with an exact 4-way online-softmax update and a scalar tail,
    // dropping workgroupBarrier() calls ~4x on the default no-subgroup path.
    gqaKvUnroll4: gqaGrouped,
    // Task 6525: long-context split-K decode attention. At kv_len >= threshold the
    // single-token decode splits the KV scan across `splits` workgroups per
    // (kv head, tile) and merges the partial softmaxes with the log-sum-exp
    // identity in a second tiny pass. `workgroups` is the pass-1 launch width
    // (n_kv_head * tiles * splits); the merge pass runs n_kv_head * tiles.
    gqaSplitKDecode: splitKUsable
      ? {
          splits: splitKSplits,
          threshold: SPLIT_K_THRESHOLD,
          tile: gqaTile,
          group: attnGroup,
          workgroups: splitKWgTotal,
          mergeWorkgroups: gqaWgX,
          scratchStatsFloats: splitKStatsLen,
          scratchAccFloats: splitKPaccLen,
        }
      : false,
    // GQA-grouped BATCHED prefill attention (task 6205): one 2D workgroup folds
    // `tile` query heads sharing a kv head for the M > 1 prefill KV scan, so
    // workgroups drop from n_head to n_kv_head * ceil(group / tile). False when
    // the model is MHA (group == 1) or the tile cannot hold 2 heads.
    gqaGroupedPrefillAttn: gqaBatchUsable
      ? { tile: gqaBatchTile, group: attnGroup, workgroups: gqaBatchWgX }
      : false,
    // Task 6260: the GQA batched prefill kernel unrolls `step` KV positions per
    // shared reduction tree on the default barrier path (exact step-way
    // online-softmax update + causal 1-step tail), cutting prefill
    // workgroupBarrier() calls by up to `step`x. False on the subgroup path or
    // when the smem budget forces step == 1 (dh > 256).
    gqaPrefillKvUnroll:
      gqaBatchUsable && gqaBatchKvStep >= 2
        ? { step: gqaBatchKvStep, tile: gqaBatchTile, group: attnGroup }
        : false,
    // Task 6500: the GQA batched prefill inner KV loop loads each position as a
    // vec4 (two unpacked f16 words when KV is packed, four f32 columns otherwise)
    // and hoists the lane-invariant `kvh * dh [+ c0]` row offset out of the scan,
    // so per-position address arithmetic is one `t * kv_dim` multiply plus adds.
    // Emitted for every GQA batch variant (aligned and tail head dims alike).
    gqaPrefillVec4Kv: gqaBatchUsable
      ? { vec4Load: true, hoistedKvOffset: true, tailSafe: true, tile: gqaBatchTile, group: attnGroup }
      : false,
    // Task 6560: the fused attention-prep kernel hoists every per-(token, head)
    // row base (k_off / kv_off / q_off / qg_off / kb_off / vb_off) out of the
    // lane branches, and for an aligned head dim writes the KV cache with ONE
    // vector store per lane: an 8-byte vec2<u32> (two packed f16 pairs) or a
    // 16-byte vec4<f32>. A head dim that is not a multiple of 4 keeps the scalar
    // array declaration and the parity-paired tail write. `vectorStores` is the
    // per-model decision (cfg.head_dim % 4 == 0); `layers` counts the
    // full-attention layers that dispatch the kernel.
    fullPrepKvVectorized:
      fullIdx.length > 0
        ? {
            kernel: 'full_prep',
            headDim: cfg.head_dim,
            vectorStores: cfg.head_dim % 4 === 0,
            packedF16Store: 'vec2<u32>',
            f32Store: 'vec4<f32>',
            hoistedRowBase: true,
            fallbackOddHeadDim: true,
            layers: fullIdx.length,
          }
        : false,
    // Task 6270: prefill submits are drained every `prefillPaceChunks` chunks
    // (0 disables pacing), and every readback is raced against device-lost /
    // destroy() so a lost GPU rejects with an actionable Error instead of
    // hanging forever on mapAsync.
    prefillPaceChunks,
    deviceLostSafeReadback: true,
  };

  // Task 6530: diagnostic accessor for the module/layout cache. Readable after
  // destroy() so a leak audit can assert `liveModules`/`liveLayouts` are 0.
  function getPipelineCacheStats() {
    return pipelineCache.stats();
  }

  return {
    adapterName: probe.adapterName,
    isLost: () => deviceLost,
    // KV cache is always packed f16 (core pack2x16float); shader-f16 is the
    // optional WGSL f16 staging fast path and is reported both for diagnostics
    // (`hasShaderF16` = adapter availability) and active use (`capabilities.shaderF16`).
    kvStorage: 'packed-f16',
    hasShaderF16,
    shaderF16,
    // Non-breaking fast-path summary so browser benchmarks / the UI can confirm
    // which optimizations are active on a given desktop or mobile adapter.
    capabilities,
    syncControlsFromWasm,
    calibrateRefusal,
    generate,
    getPerfSummary,
    getMemorySummary,
    getOptimizationReport,
    // Task 6570: deterministic certification self-check (shipping defaults,
    // fast-path dispatch/readback budgets, full WGSL lint matrix).
    getEngineAuditSummary,
    getPipelineCacheStats,
    resetPerfStats,
    runSelfBench,
    runMicroBench,
    invalidatePrefixCache,
    resetState,
    destroy,
  };
}

// ---- Pure-JS reference math (batched vs per-token parity harness) --------------
//
// This mirrors the GPU data flow (token-major activations, GDN recurrence, full
// attention with partial interleaved RoPE, needle residual scales, refusal
// abliteration) in plain JS so the batched prefill schedule can be validated on CPU
// against a token-by-token run without a GPU.

// Task 6475: exported so the CPU suite can validate the fused prefill
// gate+up+SwiGLU epilogue (`jsSilu(gate) * up`) against a separate gate/up
// projection reference, without duplicating the SiLU formula in the test.
export function jsSilu(x) { return x / (1 + Math.exp(-x)); }
function jsSigmoid(x) { return 1 / (1 + Math.exp(-x)); }
function jsSoftplus(x) {
  if (x > 20) return x;
  if (x < -20) return Math.exp(x);
  return Math.log(1 + Math.exp(x));
}

function jsL2NormInPlace(arr, off, len, eps) {
  let ss = 0;
  for (let i = 0; i < len; i++) ss += arr[off + i] * arr[off + i];
  const inv = 1 / Math.sqrt(ss + eps);
  for (let i = 0; i < len; i++) arr[off + i] *= inv;
}

function jsRmsnormInto(src, sOff, w, dst, dOff, len, eps) {
  let ss = 0;
  for (let i = 0; i < len; i++) ss += src[sOff + i] * src[sOff + i];
  const inv = 1 / Math.sqrt(ss / len + eps);
  for (let i = 0; i < len; i++) dst[dOff + i] = src[sOff + i] * inv * w[i];
}

function jsRmsnormInPlace(arr, off, w, len, eps) {
  let ss = 0;
  for (let i = 0; i < len; i++) ss += arr[off + i] * arr[off + i];
  const inv = 1 / Math.sqrt(ss / len + eps);
  for (let i = 0; i < len; i++) arr[off + i] *= inv * w[i];
}

export function jsRmsnorm(X, w, M, n, eps) {
  const Y = new Float32Array(M * n);
  for (let m = 0; m < M; m++) {
    let ss = 0;
    for (let i = 0; i < n; i++) ss += X[m * n + i] * X[m * n + i];
    const inv = 1 / Math.sqrt(ss / n + eps);
    for (let i = 0; i < n; i++) Y[m * n + i] = X[m * n + i] * inv * w[i];
  }
  return Y;
}

export function jsRopePartialInterleaved(vec, heads, dh, nRot, pos, theta) {
  for (let h = 0; h < heads; h++) {
    const base = h * dh;
    for (let pair = 0; pair * 2 + 1 < nRot; pair++) {
      const d0 = pair * 2;
      const d1 = pair * 2 + 1;
      const ang = pos * Math.pow(theta, (-2 * pair) / nRot);
      const c = Math.cos(ang);
      const s = Math.sin(ang);
      const x1 = vec[base + d0];
      const x2 = vec[base + d1];
      vec[base + d0] = x1 * c - x2 * s;
      vec[base + d1] = x1 * s + x2 * c;
    }
  }
}

// Task 6480: pure-JS mirror of buildFullPrepWgsl. One pass performs the per-head
// Q/K RMSNorm (or the packed QKV bias add when QK-norm is absent), the partial
// RoPE rotation and the KV-cache append, exactly like the fused single-dispatch
// kernel. The lane-partitioned RMSNorm reduction reproduces the WGSL lane
// mapping (vec4 column groups + scalar tail) and the barrier tree's pairwise
// summation order, so the mirror is bit-comparable to the kernel rather than a
// mathematically-equivalent-but-different-order reference. Returns the post-prep
// q / k / v rows; the packed-f16 KV store is a storage detail, so k/v are the
// pre-pack f32 values.
export function jsFullPrep(qg, kIn, vIn, aux, opts = {}) {
  const H = opts.nHead | 0;
  const KVH = opts.nKvHead | 0;
  const dh = opts.dh | 0;
  const nRot = Math.min(opts.nRot === undefined ? dh : opts.nRot | 0, dh);
  const pos = opts.pos | 0;
  const theta = Number(opts.theta ?? 10000);
  const eps = Number(opts.eps ?? 1e-6);
  const hasAttnGate = opts.hasAttnGate !== false;
  const hasQkNorm = opts.hasQkNorm !== false;
  const ropeNeox = opts.ropeNeox === true;
  const qStride = hasAttnGate ? 2 : 1;
  const qDim = H * dh;
  const kvDim = KVH * dh;
  const qOut = new Float32Array(qDim);
  const kOut = new Float32Array(kvDim);
  const vOut = new Float32Array(kvDim);
  if (dh <= 0) return { q: qOut, k: kOut, v: vOut };

  // Same workgroup width specialisation as the builder (task 6140).
  const wgSize = dh <= 128 ? 64 : dh <= 256 ? 128 : 256;
  const nvec = dh >> 2;
  const tstart = nvec << 2;

  // One cos/sin table per workgroup in the kernel; the values only depend on
  // (pos, j) so a single table is shared across every head slot here.
  const ropeC = new Float32Array(dh);
  const ropeS = new Float32Array(dh);
  if (theta > 0 && nRot > 0) {
    if (ropeNeox) {
      const half = nRot >> 1;
      for (let j = 0; j < half; j++) {
        const ang = pos * Math.pow(theta, (-2 * j) / nRot);
        ropeC[j] = Math.cos(ang);
        ropeS[j] = Math.sin(ang);
      }
    } else {
      const npair = (nRot + 1) >> 1;
      for (let p = 0; p < npair; p++) {
        const ang = pos * Math.pow(theta, (-2 * p) / nRot);
        ropeC[p] = Math.cos(ang);
        ropeS[p] = Math.sin(ang);
      }
    }
  }

  const reduceSquares = (raw) => {
    const red = new Float64Array(wgSize);
    for (let lane = 0; lane < wgSize; lane++) {
      let ss = 0;
      if (lane < nvec) {
        const d4 = lane << 2;
        for (let k = 0; k < 4; k++) {
          const x = raw[d4 + k];
          ss += x * x;
        }
      } else {
        const d = tstart + (lane - nvec);
        if (d < dh) ss = raw[d] * raw[d];
      }
      red[lane] = ss;
    }
    for (let stride = wgSize >> 1; stride > 0; stride >>= 1) {
      for (let t = 0; t < stride; t++) red[t] += red[t + stride];
    }
    return red[0];
  };

  const ropeInPlace = (vec) => {
    if (!(theta > 0 && nRot > 0)) return;
    for (let h = 0; h < vec.length / dh; h++) {
      const base = h * dh;
      const snap = vec.slice(base, base + dh);
      if (ropeNeox) {
        const half = nRot >> 1;
        for (let d = 0; d < nRot; d++) {
          const isLo = d < half;
          const jj = isLo ? d : d - half;
          const xd = snap[d];
          const xp = isLo ? snap[d + half] : snap[d - half];
          vec[base + d] = isLo ? xd * ropeC[jj] - xp * ropeS[jj] : xp * ropeS[jj] + xd * ropeC[jj];
        }
      } else {
        for (let d = 0; d < nRot; d++) {
          const pair = d >> 1;
          const a = snap[pair * 2];
          const b = snap[pair * 2 + 1];
          vec[base + d] = (d & 1) === 0 ? a * ropeC[pair] - b * ropeS[pair] : a * ropeS[pair] + b * ropeC[pair];
        }
      }
    }
  };

  // Q heads.
  for (let h = 0; h < H; h++) {
    const raw = new Float32Array(dh);
    for (let d = 0; d < dh; d++) {
      const src = qg[h * qStride * dh + d];
      raw[d] = hasQkNorm ? src : src + aux[h * dh + d];
    }
    const inv = hasQkNorm ? 1 / Math.sqrt(reduceSquares(raw) / dh + eps) : 1;
    for (let d = 0; d < dh; d++) qOut[h * dh + d] = hasQkNorm ? raw[d] * inv * aux[d] : raw[d];
  }
  // K heads.
  for (let h = 0; h < KVH; h++) {
    const raw = new Float32Array(dh);
    for (let d = 0; d < dh; d++) {
      const src = kIn[h * dh + d];
      raw[d] = hasQkNorm ? src : src + aux[qDim + h * dh + d];
    }
    const inv = hasQkNorm ? 1 / Math.sqrt(reduceSquares(raw) / dh + eps) : 1;
    for (let d = 0; d < dh; d++) kOut[h * dh + d] = hasQkNorm ? raw[d] * inv * aux[dh + d] : raw[d];
  }
  ropeInPlace(qOut);
  ropeInPlace(kOut);
  // V append (the bias folds in when QK-norm owns aux_w's front half).
  const vBiasBase = qDim + kvDim;
  for (let h = 0; h < KVH; h++) {
    for (let d = 0; d < dh; d++) {
      vOut[h * dh + d] = hasQkNorm ? vIn[h * dh + d] : vIn[h * dh + d] + aux[vBiasBase + h * dh + d];
    }
  }
  return { q: qOut, k: kOut, v: vOut };
}

// Matrix multiply W[rows,cols] * X[M,cols] -> Y[M,rows] (token-major). When `batched`
// is true the M tokens are accumulated together (weight reused across tokens); when
// false each token is processed independently. Both produce identical results.
export function refMatmul(W, rows, cols, X, M, batched) {
  const Y = new Float32Array(M * rows);
  if (batched && M > 1) {
    for (let r = 0; r < rows; r++) {
      const wo = r * cols;
      for (let m = 0; m < M; m++) {
        const xo = m * cols;
        let acc = 0;
        for (let k = 0; k < cols; k++) acc += W[wo + k] * X[xo + k];
        Y[m * rows + r] = acc;
      }
    }
  } else {
    for (let m = 0; m < M; m++) {
      const xo = m * cols;
      for (let r = 0; r < rows; r++) {
        const wo = r * cols;
        let acc = 0;
        for (let k = 0; k < cols; k++) acc += W[wo + k] * X[xo + k];
        Y[m * rows + r] = acc;
      }
    }
  }
  return Y;
}

export function createReferenceModel(cfg, seed = 1) {
  const rng = createRng(seed);
  const rand = (n) => {
    const a = new Float32Array(n);
    for (let i = 0; i < n; i++) a[i] = (rng() * 2 - 1) * 0.1;
    return a;
  };
  const E = cfg.n_embd;
  const FF = cfg.n_ff;
  const dh = cfg.head_dim;
  const nv = cfg.ssm_nv;
  const dv = cfg.ssm_dv;
  const dk = cfg.ssm_dk;
  const nk = cfg.ssm_nk;
  const QKV_DIM = nk * dk * 2 + nv * dv;
  const VD = nv * dv;
  const KV_DIM = cfg.n_kv_head * dh;
  const Q_DIM = cfg.n_head * dh;
  const layerKinds = cfg.layer_kinds || [];
  const layers = [];
  for (let li = 0; li < cfg.n_layer; li++) {
    const kind = layerKinds[li] || (li % 4 === 3 ? 'full' : 'gdn');
    const L = {
      kind,
      attnNorm: rand(E),
      postNorm: rand(E),
      ffnGate: rand(FF * E),
      ffnUp: rand(FF * E),
      ffnDown: rand(E * FF),
    };
    if (kind === 'gdn') {
      L.qkv = rand(QKV_DIM * E);
      L.gate = rand(VD * E);
      L.beta = rand(nv * E);
      L.alpha = rand(nv * E);
      L.out = rand(E * VD);
      L.conv1d = rand(QKV_DIM * cfg.ssm_d_conv);
      L.ssmA = rand(nv);
      L.ssmDt = rand(nv);
      L.ssmNorm = rand(dv);
    } else {
      L.q = rand(Q_DIM * 2 * E);
      L.k = rand(KV_DIM * E);
      L.v = rand(KV_DIM * E);
      L.o = rand(E * Q_DIM);
      L.qNorm = rand(dh);
      L.kNorm = rand(dh);
    }
    layers.push(L);
  }
  const controls = [];
  for (let li = 0; li < cfg.n_layer; li++) controls.push({ attn: 1.0, ffn: 1.0, ablit: 0.0 });
  const embedArr = rand(cfg.vocab_size * E);
  return {
    cfg,
    layers,
    controls,
    embedArr,
    outputNorm: rand(E),
    lmHead: rand(cfg.vocab_size * E),
    refusalDirs: new Float32Array(cfg.n_layer * E),
    refusalReady: false,
    embed: (id) => embedArr.subarray(id * E, (id + 1) * E),
  };
}

function refGdn(L, xn, m, convState, ssmState, c) {
  const E = c.n_embd;
  const dk = c.ssm_dk;
  const dv = c.ssm_dv;
  const nk = c.ssm_nk;
  const nv = c.ssm_nv;
  const kd = nk * dk;
  const vd = nv * dv;
  const qkvDim = 2 * kd + vd;
  const dconv = c.ssm_d_conv;
  const cs = dconv - 1;
  const out = new Float32Array(m * E);
  for (let t = 0; t < m; t++) {
    const xrow = xn.subarray(t * E, (t + 1) * E);
    const qkv = refMatmul(L.qkv, qkvDim, E, xrow, 1, false);
    const z = refMatmul(L.gate, vd, E, xrow, 1, false);
    const beta = refMatmul(L.beta, nv, E, xrow, 1, false);
    const alpha = refMatmul(L.alpha, nv, E, xrow, 1, false);
    const conv = new Float32Array(qkvDim);
    for (let ch = 0; ch < qkvDim; ch++) {
      const sBase = ch * cs;
      let acc = 0;
      for (let k = 0; k < cs; k++) acc += L.conv1d[ch * dconv + k] * convState[sBase + k];
      acc += L.conv1d[ch * dconv + cs] * qkv[ch];
      for (let k = 0; k + 1 < cs; k++) convState[sBase + k] = convState[sBase + k + 1];
      if (cs > 0) convState[sBase + cs - 1] = qkv[ch];
      conv[ch] = jsSilu(acc);
    }
    const qScale = 1 / Math.sqrt(dk);
    for (let h = 0; h < nk; h++) {
      jsL2NormInPlace(conv, h * dk, dk, c.rms_eps);
      for (let i = 0; i < dk; i++) conv[h * dk + i] *= qScale;
      jsL2NormInPlace(conv, kd + h * dk, dk, c.rms_eps);
    }
    const gdnY = new Float32Array(vd);
    for (let h = 0; h < nv; h++) {
      const kh = h % nk;
      const eg = Math.exp(L.ssmA[h] * jsSoftplus(alpha[h] + L.ssmDt[h]));
      const b = jsSigmoid(beta[h]);
      const sBase = h * dk * dv;
      const sk = new Float32Array(dv);
      for (let r = 0; r < dk; r++) {
        const kr = conv[kd + kh * dk + r];
        for (let cc = 0; cc < dv; cc++) {
          const idx = sBase + r * dv + cc;
          const sv = ssmState[idx] * eg;
          ssmState[idx] = sv;
          sk[cc] += kr * sv;
        }
      }
      const delta = new Float32Array(dv);
      for (let cc = 0; cc < dv; cc++) delta[cc] = b * (conv[2 * kd + h * dv + cc] - sk[cc]);
      const o = new Float32Array(dv);
      for (let r = 0; r < dk; r++) {
        const kr = conv[kd + kh * dk + r];
        const qr = conv[kh * dk + r];
        for (let cc = 0; cc < dv; cc++) {
          const idx = sBase + r * dv + cc;
          const sv = ssmState[idx] + kr * delta[cc];
          ssmState[idx] = sv;
          o[cc] += qr * sv;
        }
      }
      let ss = 0;
      for (let cc = 0; cc < dv; cc++) ss += o[cc] * o[cc];
      ss /= dv;
      const inv = 1 / Math.sqrt(ss + c.rms_eps);
      for (let cc = 0; cc < dv; cc++) {
        gdnY[h * dv + cc] = o[cc] * inv * L.ssmNorm[cc] * jsSilu(z[h * dv + cc]);
      }
    }
    const ao = refMatmul(L.out, E, vd, gdnY, 1, false);
    out.set(ao, t * E);
  }
  return out;
}

function refFull(L, xn, m, startPos, kvK, kvV, c) {
  const E = c.n_embd;
  const dh = c.head_dim;
  const H = c.n_head;
  const KVH = c.n_kv_head;
  const kvDim = KVH * dh;
  const qDim = H * dh;
  const group = H / KVH;
  const out = new Float32Array(m * E);
  for (let t = 0; t < m; t++) {
    const pos = startPos + t;
    const xrow = xn.subarray(t * E, (t + 1) * E);
    const qg = refMatmul(L.q, qDim * 2, E, xrow, 1, false);
    const k = refMatmul(L.k, kvDim, E, xrow, 1, false);
    const v = refMatmul(L.v, kvDim, E, xrow, 1, false);
    const q = new Float32Array(qDim);
    for (let h = 0; h < H; h++) jsRmsnormInto(qg, h * 2 * dh, L.qNorm, q, h * dh, dh, c.rms_eps);
    for (let h = 0; h < KVH; h++) jsRmsnormInPlace(k, h * dh, L.kNorm, dh, c.rms_eps);
    jsRopePartialInterleaved(q, H, dh, c.n_rot, pos, c.rope_theta);
    jsRopePartialInterleaved(k, KVH, dh, c.n_rot, pos, c.rope_theta);
    for (let i = 0; i < kvDim; i++) {
      kvK[pos * kvDim + i] = k[i];
      kvV[pos * kvDim + i] = v[i];
    }
    const tLen = pos + 1;
    const scale = 1 / Math.sqrt(dh);
    const att = new Float32Array(qDim);
    for (let h = 0; h < H; h++) {
      const kvh = Math.floor(h / group);
      const scores = new Float32Array(tLen);
      let mx = -Infinity;
      for (let tt = 0; tt < tLen; tt++) {
        const off = tt * kvDim + kvh * dh;
        let dot = 0;
        for (let d = 0; d < dh; d++) dot += q[h * dh + d] * kvK[off + d];
        const sc = dot * scale;
        scores[tt] = sc;
        if (sc > mx) mx = sc;
      }
      let sum = 0;
      for (let tt = 0; tt < tLen; tt++) { scores[tt] = Math.exp(scores[tt] - mx); sum += scores[tt]; }
      const invp = sum > 0 ? 1 / sum : 0;
      for (let d = 0; d < dh; d++) {
        let acc = 0;
        for (let tt = 0; tt < tLen; tt++) {
          const off = tt * kvDim + kvh * dh;
          acc += scores[tt] * invp * kvV[off + d];
        }
        acc *= jsSigmoid(qg[h * 2 * dh + dh + d]);
        att[h * dh + d] = acc;
      }
    }
    const ao = refMatmul(L.o, E, qDim, att, 1, false);
    out.set(ao, t * E);
  }
  return out;
}

// ---- Pure-JS mirrors of the optimized GPU kernels (CPU parity harness) --------
//
// These mirror the exact control/data flow of WGSL_GDN_STEP (vec4 over the
// contiguous dv axis, per-head q/k normalized once, gate scalars computed once)
// and buildFullAttnWgsl (single-pass online softmax with vec4 Q.K and V accum),
// so the vectorized schedules can be checked against the scalar reference math
// without a GPU.

// Vectorized GDN step: processes M tokens in order, mutating `ssmState` in place
// and returning gdn_y [M * vd]. `convOut` is the conv+SiLU output [M, qkv_dim].
export function jsGdnStepVectorized(cfg, convOut, zBuf, alphaBuf, betaBuf, ssmConst, ssmState, M, opts = {}) {
  const nk = cfg.ssm_nk;
  const nv = cfg.ssm_nv;
  const dk = cfg.ssm_dk;
  const dv = cfg.ssm_dv;
  const kd = nk * dk;
  const vd = nv * dv;
  const qkvDim = 2 * kd + vd;
  const eps = cfg.rms_eps;
  const qScale = 1 / Math.sqrt(dk);
  const y = new Float32Array(M * vd);
  const o = new Float32Array(dv);
  // Task 6605: mirror the WGSL chunk-wide gate hoist -- precompute every
  // token's decay/beta once (in the shader one lane per token, here a plain
  // loop) before the token loop instead of recomputing it inside. The f32
  // formula is unchanged, so this is numerically identical to the legacy path.
  let egArr = null;
  let bArr = null;
  if (opts.chunkGates) {
    egArr = new Float64Array(M * nv);
    bArr = new Float64Array(M * nv);
    for (let t = 0; t < M; t++) {
      for (let h = 0; h < nv; h++) {
        egArr[t * nv + h] = Math.exp(ssmConst[h] * jsSoftplus(alphaBuf[t * nv + h] + ssmConst[nv + h]));
        bArr[t * nv + h] = jsSigmoid(betaBuf[t * nv + h]);
      }
    }
  }
  for (let t = 0; t < M; t++) {
    const toff = t * qkvDim;
    for (let h = 0; h < nv; h++) {
      const kh = h % nk;
      // L2-normalize q (scaled) and k once per token.
      let qs = 0;
      let ks = 0;
      for (let i = 0; i < dk; i++) {
        const qv = convOut[toff + kh * dk + i];
        const kv = convOut[toff + kd + kh * dk + i];
        qs += qv * qv;
        ks += kv * kv;
      }
      const qInv = (1 / Math.sqrt(qs + eps)) * qScale;
      const kInv = 1 / Math.sqrt(ks + eps);
      const eg = egArr ? egArr[t * nv + h] : Math.exp(ssmConst[h] * jsSoftplus(alphaBuf[t * nv + h] + ssmConst[nv + h]));
      const b = bArr ? bArr[t * nv + h] : jsSigmoid(betaBuf[t * nv + h]);
      const sBase = h * dk * dv;
      // Task 6225: mirror the shader's 4-row register tile over dk, with a
      // scalar tail for dk % 4 != 0. The per-lane accumulation order stays
      // r ascending, so this is bit-identical to the untiled mirror.
      const dkTile = dk - (dk % 4);
      for (let c0 = 0; c0 < dv; c0 += 4) {
        const v4 = [0, 1, 2, 3].map((k) => convOut[toff + 2 * kd + h * dv + c0 + k]);
        const skDot = [0, 0, 0, 0];
        for (let r = 0; r < dkTile; r += 4) {
          for (let t = 0; t < 4; t++) {
            const idx = sBase + (r + t) * dv + c0;
            const kr = convOut[toff + kd + kh * dk + r + t] * kInv;
            for (let k = 0; k < 4; k++) {
              // Pass 1 accumulates sk . state without storing and without the
              // per-element decay; `eg` is folded once into delta below.
              skDot[k] += kr * ssmState[idx + k];
            }
          }
        }
        for (let r = dkTile; r < dk; r++) {
          const idx = sBase + r * dv + c0;
          const kr = convOut[toff + kd + kh * dk + r] * kInv;
          for (let k = 0; k < 4; k++) skDot[k] += kr * ssmState[idx + k];
        }
        const delta = [0, 1, 2, 3].map((k) => b * (v4[k] - skDot[k] * eg));
        for (let k = 0; k < 4; k++) o[c0 + k] = 0;
        for (let r = 0; r < dkTile; r += 4) {
          for (let t = 0; t < 4; t++) {
            const idx = sBase + (r + t) * dv + c0;
            const kr = convOut[toff + kd + kh * dk + r + t] * kInv;
            const qr = convOut[toff + kh * dk + r + t] * qInv;
            for (let k = 0; k < 4; k++) {
              const sv = ssmState[idx + k] * eg + kr * delta[k];
              ssmState[idx + k] = sv;
              o[c0 + k] += qr * sv;
            }
          }
        }
        for (let r = dkTile; r < dk; r++) {
          const idx = sBase + r * dv + c0;
          const kr = convOut[toff + kd + kh * dk + r] * kInv;
          const qr = convOut[toff + kh * dk + r] * qInv;
          for (let k = 0; k < 4; k++) {
            const sv = ssmState[idx + k] * eg + kr * delta[k];
            ssmState[idx + k] = sv;
            o[c0 + k] += qr * sv;
          }
        }
      }
      let ss = 0;
      for (let cc = 0; cc < dv; cc++) ss += o[cc] * o[cc];
      const inv = 1 / Math.sqrt(ss / dv + eps);
      for (let cc = 0; cc < dv; cc++) {
        y[t * vd + h * dv + cc] =
          o[cc] * inv * ssmConst[2 * nv + cc] * jsSilu(zBuf[t * vd + h * dv + cc]);
      }
    }
  }
  return y;
}

// Task 6605: pure-JS mirror of the STANDALONE depthwise causal conv1d + SiLU
// kernel (`buildGdnConvWgsl`), used by the `ssm_nv != ssm_nk` two-dispatch path.
// The WGSL kernel tiles four contiguous channels per lane and keeps the
// `d_conv == 4` window in registers, but the per-channel accumulation order is
// still t ascending, so this scalar loop reproduces it exactly (and it is
// layout-independent, so it mirrors both the vec4 and the scalar fallback).
export function jsGdnConvAll(cfg, qkv, convW, convState, M) {
  const nk = cfg.ssm_nk;
  const nv = cfg.ssm_nv;
  const dk = cfg.ssm_dk;
  const dv = cfg.ssm_dv;
  const qkvDim = 2 * nk * dk + nv * dv;
  const dc = cfg.ssm_d_conv;
  const cs = dc - 1;
  const out = new Float32Array(M * qkvDim);
  for (let t = 0; t < M; t++) {
    const toff = t * qkvDim;
    for (let ch = 0; ch < qkvDim; ch++) {
      const sBase = ch * cs;
      let acc = 0;
      for (let k = 0; k < cs; k++) acc += convW[ch * dc + k] * convState[sBase + k];
      acc += convW[ch * dc + cs] * qkv[toff + ch];
      for (let k = 0; k + 1 < cs; k++) convState[sBase + k] = convState[sBase + k + 1];
      if (cs > 0) convState[sBase + cs - 1] = qkv[toff + ch];
      out[toff + ch] = jsSilu(acc);
    }
  }
  return out;
}

// Task 6465: pure-JS mirror of the fused conv+SiLU+step pipeline. Runs the exact
// depthwise causal conv (conv_state ring buffer, conv_w[c*d_conv + t], SiLU) for
// all M tokens into a scratch conv_out, then the vec4 recurrence. This is the
// data flow the single fused WGSL kernel performs per head, so comparing it
// against `refGdnConv` -> `refGdnStepScalar` checks the fusion is exact.
export function jsGdnConvStepFused(cfg, qkv, convW, convState, zBuf, alphaBuf, betaBuf, ssmConst, ssmState, M, opts = {}) {
  const nk = cfg.ssm_nk;
  const nv = cfg.ssm_nv;
  const dk = cfg.ssm_dk;
  const dv = cfg.ssm_dv;
  const kd = nk * dk;
  const vd = nv * dv;
  const qkvDim = 2 * kd + vd;
  const dc = cfg.ssm_d_conv;
  const cs = dc - 1;
  const convOut = new Float32Array(M * qkvDim);
  for (let t = 0; t < M; t++) {
    const toff = t * qkvDim;
    for (let ch = 0; ch < qkvDim; ch++) {
      const sBase = ch * cs;
      let acc = 0;
      for (let k = 0; k < cs; k++) acc += convW[ch * dc + k] * convState[sBase + k];
      acc += convW[ch * dc + cs] * qkv[toff + ch];
      for (let k = 0; k + 1 < cs; k++) convState[sBase + k] = convState[sBase + k + 1];
      if (cs > 0) convState[sBase + cs - 1] = qkv[toff + ch];
      convOut[toff + ch] = jsSilu(acc);
    }
  }
  return jsGdnStepVectorized(cfg, convOut, zBuf, alphaBuf, betaBuf, ssmConst, ssmState, M, opts);
}

// Scalar reference recurrence: one column at a time, independent of the vec4
// grouping above. Same inputs/outputs so parity is a direct numerical check.
export function refGdnStepScalar(cfg, convOut, zBuf, alphaBuf, betaBuf, ssmConst, ssmState, M) {
  const nk = cfg.ssm_nk;
  const nv = cfg.ssm_nv;
  const dk = cfg.ssm_dk;
  const dv = cfg.ssm_dv;
  const kd = nk * dk;
  const vd = nv * dv;
  const qkvDim = 2 * kd + vd;
  const eps = cfg.rms_eps;
  const qScale = 1 / Math.sqrt(dk);
  const y = new Float32Array(M * vd);
  const qn = new Float32Array(dk);
  const kn = new Float32Array(dk);
  for (let t = 0; t < M; t++) {
    const toff = t * qkvDim;
    for (let h = 0; h < nv; h++) {
      const kh = h % nk;
      let qs = 0;
      let ks = 0;
      for (let i = 0; i < dk; i++) {
        const qv = convOut[toff + kh * dk + i];
        const kv = convOut[toff + kd + kh * dk + i];
        qn[i] = qv;
        kn[i] = kv;
        qs += qv * qv;
        ks += kv * kv;
      }
      const qInv = (1 / Math.sqrt(qs + eps)) * qScale;
      const kInv = 1 / Math.sqrt(ks + eps);
      for (let i = 0; i < dk; i++) {
        qn[i] *= qInv;
        kn[i] *= kInv;
      }
      const eg = Math.exp(ssmConst[h] * jsSoftplus(alphaBuf[t * nv + h] + ssmConst[nv + h]));
      const b = jsSigmoid(betaBuf[t * nv + h]);
      const sBase = h * dk * dv;
      const skDot = new Float32Array(dv);
      for (let r = 0; r < dk; r++) {
        for (let cc = 0; cc < dv; cc++) {
          const idx = sBase + r * dv + cc;
          const sv = ssmState[idx] * eg;
          ssmState[idx] = sv;
          skDot[cc] += kn[r] * sv;
        }
      }
      const o = new Float32Array(dv);
      for (let cc = 0; cc < dv; cc++) {
        const delta = b * (convOut[toff + 2 * kd + h * dv + cc] - skDot[cc]);
        for (let r = 0; r < dk; r++) {
          const idx = sBase + r * dv + cc;
          const sv = ssmState[idx] + kn[r] * delta;
          ssmState[idx] = sv;
          o[cc] += qn[r] * sv;
        }
      }
      let ss = 0;
      for (let cc = 0; cc < dv; cc++) ss += o[cc] * o[cc];
      const inv = 1 / Math.sqrt(ss / dv + eps);
      for (let cc = 0; cc < dv; cc++) {
        y[t * vd + h * dv + cc] =
          o[cc] * inv * ssmConst[2 * nv + cc] * jsSilu(zBuf[t * vd + h * dv + cc]);
      }
    }
  }
  return y;
}

// 128-lane reduction mirror used by jsGdnStepReduced. `mode === 'subgroup'`
// sums `sgSize`-wide subgroupAdd partials then the leaders in order; otherwise
// the exact 7-stage shared-memory tree the barrier shader runs. All 128 lanes
// live inside one head, so both orders reduce the same 128 values.
export function jsReduce128(partials, mode = 'barrier', sgSize = 32) {
  if (mode === 'subgroup') {
    const nsub = 128 / sgSize;
    const leaders = new Float64Array(nsub);
    for (let s = 0; s < nsub; s++) {
      let t = 0;
      for (let i = 0; i < sgSize; i++) t += partials[s * sgSize + i];
      leaders[s] = t;
    }
    let total = 0;
    for (let q = 0; q < nsub; q++) total += leaders[q];
    return total;
  }
  const red = Float64Array.from(partials);
  for (let stride = 64; stride > 0; stride >>= 1) {
    for (let j = 0; j < stride; j++) red[j] += red[j + stride];
  }
  return red[0];
}

// GDN step mirror that routes the three per-token reductions (q L2, k L2, out
// RMSNorm) through jsReduce128, so the barrier-tree and subgroup reduction
// orders can be checked against refGdnStepScalar without a GPU.
export function jsGdnStepReduced(cfg, convOut, zBuf, alphaBuf, betaBuf, ssmConst, ssmState, M, mode = 'barrier', sgSize = 32) {
  const nk = cfg.ssm_nk;
  const nv = cfg.ssm_nv;
  const dk = cfg.ssm_dk;
  const dv = cfg.ssm_dv;
  const kd = nk * dk;
  const vd = nv * dv;
  const qkvDim = 2 * kd + vd;
  const eps = cfg.rms_eps;
  const qScale = 1 / Math.sqrt(dk);
  const y = new Float32Array(M * vd);
  const qp = new Float64Array(128);
  const kp = new Float64Array(128);
  const op = new Float64Array(128);
  const sq = new Float64Array(dk);
  const sk = new Float64Array(dk);
  for (let t = 0; t < M; t++) {
    const toff = t * qkvDim;
    for (let h = 0; h < nv; h++) {
      const kh = h % nk;
      for (let j = 0; j < 128; j++) {
        const qv = j < dk ? convOut[toff + kh * dk + j] : 0;
        const kv = j < dk ? convOut[toff + kd + kh * dk + j] : 0;
        qp[j] = qv * qv;
        kp[j] = kv * kv;
      }
      const qInv = (1 / Math.sqrt(jsReduce128(qp, mode, sgSize) + eps)) * qScale;
      const kInv = 1 / Math.sqrt(jsReduce128(kp, mode, sgSize) + eps);
      for (let r = 0; r < dk; r++) {
        sq[r] = convOut[toff + kh * dk + r] * qInv;
        sk[r] = convOut[toff + kd + kh * dk + r] * kInv;
      }
      const eg = Math.exp(ssmConst[h] * jsSoftplus(alphaBuf[t * nv + h] + ssmConst[nv + h]));
      const b = jsSigmoid(betaBuf[t * nv + h]);
      const sBase = h * dk * dv;
      const o = new Float64Array(dv);
      for (let j = 0; j < 128; j++) {
        const c0 = j * 4;
        if (c0 >= dv) { op[j] = 0; continue; }
        const v4 = [0, 1, 2, 3].map((k) => convOut[toff + 2 * kd + h * dv + c0 + k]);
        const skDot = [0, 0, 0, 0];
        for (let r = 0; r < dk; r++) {
          const idx = sBase + r * dv + c0;
          for (let k = 0; k < 4; k++) skDot[k] += sk[r] * ssmState[idx + k];
        }
        const delta = [0, 1, 2, 3].map((k) => b * (v4[k] - skDot[k] * eg));
        let out4 = 0;
        for (let r = 0; r < dk; r++) {
          const idx = sBase + r * dv + c0;
          for (let k = 0; k < 4; k++) {
            const sv = ssmState[idx + k] * eg + sk[r] * delta[k];
            ssmState[idx + k] = sv;
            o[c0 + k] += sq[r] * sv;
          }
        }
        for (let k = 0; k < 4; k++) out4 += o[c0 + k] * o[c0 + k];
        op[j] = out4;
      }
      const oInv = 1 / Math.sqrt(jsReduce128(op, mode, sgSize) / dv + eps);
      for (let cc = 0; cc < dv; cc++) {
        y[t * vd + h * dv + cc] =
          o[cc] * oInv * ssmConst[2 * nv + cc] * jsSilu(zBuf[t * vd + h * dv + cc]);
      }
    }
  }
  return y;
}

// Single-pass online-softmax attention mirror: vec4 Q.K partials, running max /
// sum / weighted V accumulation. `K`/`V` are arrays of Float32Array rows.
// `opts.laneCount` models the specialised workgroup width (each lane owns four
// contiguous head-dim columns; lanes past ceil(dh/4) are inactive). `opts.gate`
// applies the qwen35 sigmoid output gate (per-column) exactly like the shader.
// `opts.tailClamp` mirrors the task-6435 non-multiple-of-4 head dim path: every
// tail column index is clamped to dh-1 and the out-of-range q components are
// zeroed, so the per-lane vec4 dot ignores the duplicated clamped column exactly
// like the emitted `qmask` does. The out-of-range V accumulator components are
// never stored, so the full-dh accumulator below is the exact mirror.
export function jsFullAttnOnlineSoftmax(q, K, V, dh, scale, tLen, opts = {}) {
  const laneCount = Number(opts.laneCount) > 0 ? Number(opts.laneCount) : Math.ceil(dh / 4);
  const gate = opts.gate || null;
  const tailClamp = opts.tailClamp === true;
  const acc = new Float32Array(dh);
  let maxS = -1e30;
  let sumP = 0;
  for (let t = 0; t < tLen; t++) {
    const krow = K[t];
    // Mirror the workgroup reduction: sum each active lane's 4-column vec4 dot.
    let dot = 0;
    for (let j = 0; j < laneCount; j++) {
      const c0 = j * 4;
      if (c0 >= dh) continue;
      let d4 = 0;
      if (tailClamp) {
        for (let k = 0; k < 4; k++) {
          const col = Math.min(c0 + k, dh - 1);
          const m = c0 + k < dh ? 1 : 0;
          d4 += q[col] * m * krow[col];
        }
      } else {
        for (let k = 0; k < 4 && c0 + k < dh; k++) d4 += q[c0 + k] * krow[c0 + k];
      }
      dot += d4;
    }
    const score = dot * scale;
    const newMax = Math.max(maxS, score);
    const corr = Math.exp(maxS - newMax);
    const w = Math.exp(score - newMax);
    sumP = sumP * corr + w;
    const vrow = V[t];
    for (let d = 0; d < dh; d++) acc[d] = acc[d] * corr + w * vrow[d];
    maxS = newMax;
  }
  const invP = sumP > 0 ? 1 / sumP : 0;
  for (let d = 0; d < dh; d++) {
    acc[d] *= invP;
    if (gate) acc[d] *= 1 / (1 + Math.exp(-gate[d]));
  }
  return acc;
}

// Batched causal prefill mirror: one KV scan advances M query rows (M <= 16),
// loading each K/V row once and updating every query slot mi with t <= basePos+mi.
// Numerically identical to running jsFullAttnOnlineSoftmax per row with a tLen of
// basePos+mi+1, but the KV sweep is shared. `qRows` is an array of M Float32Array
// rows; `K`/`V` are per-position rows covering [0, basePos + M). `opts.gate` is an
// array of M per-column gate rows (qwen35) or null.
export function jsFullAttnBatchPrefill(qRows, K, V, dh, scale, basePos, opts = {}) {
  const M = qRows.length;
  const gate = opts.gate || null;
  // Task 6435: optional lane-partitioned dot mirror (see jsFullAttnOnlineSoftmax).
  const laneCount = Number(opts.laneCount) > 0 ? Number(opts.laneCount) : 0;
  const tailClamp = opts.tailClamp === true;
  const laneDot = (q, krow) => {
    if (!laneCount) {
      let dot = 0;
      for (let d = 0; d < dh; d++) dot += q[d] * krow[d];
      return dot;
    }
    let dot = 0;
    for (let j = 0; j < laneCount; j++) {
      const c0 = j * 4;
      if (c0 >= dh) continue;
      for (let k = 0; k < 4; k++) {
        if (tailClamp) {
          const col = Math.min(c0 + k, dh - 1);
          dot += q[col] * (c0 + k < dh ? 1 : 0) * krow[col];
        } else if (c0 + k < dh) {
          dot += q[c0 + k] * krow[c0 + k];
        }
      }
    }
    return dot;
  };
  const maxS = new Float32Array(M).fill(-1e30);
  const sumP = new Float32Array(M);
  const acc = Array.from({ length: M }, () => new Float32Array(dh));
  const tEnd = basePos + M;
  for (let t = 0; t < tEnd; t++) {
    const krow = K[t];
    const vrow = V[t];
    for (let mi = 0; mi < M; mi++) {
      if (t > basePos + mi) continue;
      const score = laneDot(qRows[mi], krow) * scale;
      const newMax = Math.max(maxS[mi], score);
      const corr = Math.exp(maxS[mi] - newMax);
      const w = Math.exp(score - newMax);
      sumP[mi] = sumP[mi] * corr + w;
      const a = acc[mi];
      for (let d = 0; d < dh; d++) a[d] = a[d] * corr + w * vrow[d];
      maxS[mi] = newMax;
    }
  }
  const out = [];
  for (let mi = 0; mi < M; mi++) {
    const invP = sumP[mi] > 0 ? 1 / sumP[mi] : 0;
    const row = new Float32Array(dh);
    for (let d = 0; d < dh; d++) {
      row[d] = acc[mi][d] * invP;
      if (gate) row[d] *= 1 / (1 + Math.exp(-gate[mi][d]));
    }
    out.push(row);
  }
  return out;
}

// Task 6595: strict-causal mirror of the M>1 prefill kernels. The arithmetic is
// identical to jsFullAttnBatchPrefill (which already drops masked entries), but
// the loop shape matches the emitted WGSL: an unmasked shared prefix [0, basePos)
// applied to every slot, then the diagonal block [basePos, basePos + M) where
// slot mi starts at t == basePos + mi. `stats` reports the KV rows loaded and the
// dot products issued so a test can prove the upper-triangle work is gone.
export function jsFullAttnBatchPrefillCausalSkip(qRows, K, V, dh, scale, basePos, opts = {}) {
  const M = qRows.length;
  const gate = opts.gate || null;
  const maxS = new Float32Array(M).fill(-1e30);
  const sumP = new Float32Array(M);
  const acc = Array.from({ length: M }, () => new Float32Array(dh));
  const stats = { kvRowsLoaded: 0, dots: 0 };
  const step = (mi, krow, vrow) => {
    let dot = 0;
    for (let d = 0; d < dh; d++) dot += qRows[mi][d] * krow[d];
    stats.dots += 1;
    const score = dot * scale;
    const newMax = Math.max(maxS[mi], score);
    const corr = Math.exp(maxS[mi] - newMax);
    const w = Math.exp(score - newMax);
    sumP[mi] = sumP[mi] * corr + w;
    const a = acc[mi];
    for (let d = 0; d < dh; d++) a[d] = a[d] * corr + w * vrow[d];
    maxS[mi] = newMax;
  };
  for (let t = 0; t < basePos; t++) {
    stats.kvRowsLoaded += 1;
    for (let mi = 0; mi < M; mi++) step(mi, K[t], V[t]);
  }
  for (let t = basePos; t < basePos + M; t++) {
    stats.kvRowsLoaded += 1;
    for (let mi = t - basePos; mi < M; mi++) step(mi, K[t], V[t]);
  }
  const out = [];
  for (let mi = 0; mi < M; mi++) {
    const invP = sumP[mi] > 0 ? 1 / sumP[mi] : 0;
    const row = new Float32Array(dh);
    for (let d = 0; d < dh; d++) {
      row[d] = acc[mi][d] * invP;
      if (gate) row[d] *= 1 / (1 + Math.exp(-gate[mi][d]));
    }
    out.push(row);
  }
  return { out, stats };
}

// Multi-pass scalar attention reference (max, then exp/sum, then weighted V).
export function refFullAttnScalar(q, K, V, dh, scale, tLen) {
  const scores = new Float32Array(tLen);
  let mx = -Infinity;
  for (let t = 0; t < tLen; t++) {
    let dot = 0;
    for (let d = 0; d < dh; d++) dot += q[d] * K[t][d];
    const sc = dot * scale;
    scores[t] = sc;
    if (sc > mx) mx = sc;
  }
  let sum = 0;
  for (let t = 0; t < tLen; t++) {
    scores[t] = Math.exp(scores[t] - mx);
    sum += scores[t];
  }
  const inv = sum > 0 ? 1 / sum : 0;
  const out = new Float32Array(dh);
  for (let t = 0; t < tLen; t++) {
    const vrow = V[t];
    const w = scores[t] * inv;
    for (let d = 0; d < dh; d++) out[d] += w * vrow[d];
  }
  return out;
}

// Split-K decode mirror (task 6525). Partition [0, tLen) into `opts.splits`
// contiguous chunks, run the exact online-softmax recurrence per chunk, then merge
// the partials with the log-sum-exp identity. Mathematically identical to
// `refFullAttnScalar`; the returned row matches within f32 rounding. `opts` mirrors
// jsFullAttnOnlineSoftmax: laneCount (active vec4 lanes), tailClamp, gate. A
// `splits` of 1 is exactly the single-pass online-softmax kernel.
export function jsFullAttnGqaSplitK(q, K, V, dh, scale, tLen, opts = {}) {
  const splits = Math.max(
    1,
    Math.floor(Number(opts.splits) > 0 ? Number(opts.splits) : SPLIT_K_DEFAULT),
  );
  const laneCount = Number(opts.laneCount) > 0 ? Number(opts.laneCount) : Math.ceil(dh / 4);
  const gate = opts.gate || null;
  const tailClamp = opts.tailClamp === true;
  const dot = (qrow, krow) => {
    let sum = 0;
    for (let j = 0; j < laneCount; j++) {
      const c0 = j * 4;
      if (c0 >= dh) continue;
      for (let k = 0; k < 4; k++) {
        if (tailClamp) {
          const col = Math.min(c0 + k, dh - 1);
          sum += qrow[col] * (c0 + k < dh ? 1 : 0) * krow[col];
        } else if (c0 + k < dh) {
          sum += qrow[c0 + k] * krow[c0 + k];
        }
      }
    }
    return sum;
  };
  const pmax = new Float64Array(splits).fill(-1e30);
  const psum = new Float64Array(splits);
  const pacc = Array.from({ length: splits }, () => new Float64Array(dh));
  const chunk = Math.max(1, Math.ceil(tLen / splits));
  for (let s = 0; s < splits; s++) {
    const t0 = s * chunk;
    const t1 = Math.min(t0 + chunk, tLen);
    let mx = -1e30;
    let sum = 0;
    const acc = pacc[s];
    for (let t = t0; t < t1; t++) {
      const sc = dot(q, K[t]) * scale;
      const nm = Math.max(mx, sc);
      const corr = Math.exp(mx - nm);
      const w = Math.exp(sc - nm);
      sum = sum * corr + w;
      const vrow = V[t];
      for (let d = 0; d < dh; d++) acc[d] = acc[d] * corr + w * vrow[d];
      mx = nm;
    }
    pmax[s] = mx;
    psum[s] = sum;
  }
  let gmax = -1e30;
  for (let s = 0; s < splits; s++) gmax = Math.max(gmax, pmax[s]);
  let gsum = 0;
  const gacc = new Float64Array(dh);
  for (let s = 0; s < splits; s++) {
    // Rescale each partial by exp(pmax_s - gmax). The weighted-V accumulator is
    // already relative to pmax_s, so the sum gets the extra psum factor.
    const rescale = Math.exp(pmax[s] - gmax);
    gsum += rescale * psum[s];
    const acc = pacc[s];
    for (let d = 0; d < dh; d++) gacc[d] += rescale * acc[d];
  }
  const inv = gsum > 0 ? 1 / gsum : 0;
  const out = new Float32Array(dh);
  for (let d = 0; d < dh; d++) {
    out[d] = gacc[d] * inv;
    if (gate) out[d] *= 1 / (1 + Math.exp(-gate[d]));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Task 6580: JS mirrors of the vectorised KV-cache READ used by the GQA decode,
// split-K and batched-prefill attention kernels.
//
// The KV cache is one flat buffer per layout:
//   packed f16 : one u32 word per two columns, read through `array<vec2<u32>>`
//                (two words = four columns per lane, `unpack2x16float` halves),
//   f32        : one f32 per column, read through `array<vec4<f32>>`.
// A lane owns columns [c0, c0+4) with c0 = j * 4, so its vector index is
// `(t * kv_dim + kvh * dh + c0) >> 2` for BOTH layouts -- exactly the address the
// kernels emit. These mirrors use the same address arithmetic, so a wrong
// half-word order or an off-by-one vector index shows up as a numeric mismatch
// against the independent scalar reference.
export function kvVecRead4(buf, row, c0, opts = {}) {
  const packed = opts.packed !== false;
  const dh = Number(opts.dh);
  const kvDim = Number(opts.kvDim) > 0 ? Number(opts.kvDim) : dh;
  const kvh = Number(opts.kvh) > 0 ? Math.floor(Number(opts.kvh)) : 0;
  const base = row * kvDim + kvh * dh + c0;
  const vec = base >> 2;
  if (!packed) return [buf[vec * 4], buf[vec * 4 + 1], buf[vec * 4 + 2], buf[vec * 4 + 3]];
  const lo = unpackF16Pair(buf[vec * 2]);
  const hi = unpackF16Pair(buf[vec * 2 + 1]);
  return [lo[0], lo[1], hi[0], hi[1]];
}

// Single-query decode mirror (buildFullAttnGqaWgsl / split-K pass 1): the KV row
// is read once per lane as one vec2<u32> (packed) or vec4<f32>, the lane dots are
// summed in lane order, then the exact online-softmax recurrence runs.
export function jsFullAttnKvVecRead(q, kvK, kvV, dh, scale, tLen, opts = {}) {
  const packed = opts.packed !== false;
  const kvDim = Number(opts.kvDim) > 0 ? Number(opts.kvDim) : dh;
  const kvh = Number(opts.kvh) > 0 ? Math.floor(Number(opts.kvh)) : 0;
  const lanes = Number(opts.laneCount) > 0 ? Number(opts.laneCount) : Math.ceil(dh / 4);
  const gate = opts.gate || null;
  const acc = new Float32Array(dh);
  let mx = -1e30;
  let sum = 0;
  const ro = { packed, dh, kvDim, kvh };
  for (let t = 0; t < tLen; t++) {
    let dot = 0;
    for (let j = 0; j < lanes; j++) {
      const c0 = j * 4;
      if (c0 >= dh) break;
      const k4 = kvVecRead4(kvK, t, c0, ro);
      let d4 = 0;
      for (let k = 0; k < 4 && c0 + k < dh; k++) d4 += q[c0 + k] * k4[k];
      dot += d4;
    }
    const sc = dot * scale;
    const nm = Math.max(mx, sc);
    const corr = Math.exp(mx - nm);
    const w = Math.exp(sc - nm);
    mx = nm;
    sum = sum * corr + w;
    for (let j = 0; j < lanes; j++) {
      const c0 = j * 4;
      if (c0 >= dh) break;
      const v4 = kvVecRead4(kvV, t, c0, ro);
      for (let k = 0; k < 4 && c0 + k < dh; k++) acc[c0 + k] = acc[c0 + k] * corr + w * v4[k];
    }
  }
  const inv = sum > 0 ? 1 / sum : 0;
  for (let d = 0; d < dh; d++) {
    acc[d] *= inv;
    if (gate) acc[d] *= 1 / (1 + Math.exp(-gate[d]));
  }
  return acc;
}

// Batched-prefill mirror (buildFullAttnBatchWgsl / buildFullAttnBatchGqaWgsl):
// one shared KV scan over [0, basePos + M); query slot mi only attends
// t <= basePos + mi. `qRows` is M Float32Array rows, `opts.gate` M gate rows.
export function jsFullAttnBatchPrefillKvVecRead(qRows, kvK, kvV, dh, scale, basePos, opts = {}) {
  const M = qRows.length;
  const packed = opts.packed !== false;
  const kvDim = Number(opts.kvDim) > 0 ? Number(opts.kvDim) : dh;
  const kvh = Number(opts.kvh) > 0 ? Math.floor(Number(opts.kvh)) : 0;
  const lanes = Number(opts.laneCount) > 0 ? Number(opts.laneCount) : Math.ceil(dh / 4);
  const gate = opts.gate || null;
  const ro = { packed, dh, kvDim, kvh };
  const maxS = new Float32Array(M).fill(-1e30);
  const sumP = new Float32Array(M);
  const acc = Array.from({ length: M }, () => new Float32Array(dh));
  const tEnd = basePos + M;
  for (let t = 0; t < tEnd; t++) {
    // Load each KV row ONCE per lane and reuse it for every query slot, exactly
    // like the kernel's shared k4/v4 (batch) / kstage-vstage (batch GQA) path.
    const kRows = [];
    const vRows = [];
    for (let j = 0; j < lanes; j++) {
      const c0 = j * 4;
      if (c0 >= dh) break;
      kRows.push([c0, kvVecRead4(kvK, t, c0, ro)]);
      vRows.push([c0, kvVecRead4(kvV, t, c0, ro)]);
    }
    for (let mi = 0; mi < M; mi++) {
      if (t > basePos + mi) continue;
      let dot = 0;
      for (const [c0, k4] of kRows) {
        let d4 = 0;
        for (let k = 0; k < 4 && c0 + k < dh; k++) d4 += qRows[mi][c0 + k] * k4[k];
        dot += d4;
      }
      const sc = dot * scale;
      const nm = Math.max(maxS[mi], sc);
      const corr = Math.exp(maxS[mi] - nm);
      const w = Math.exp(sc - nm);
      maxS[mi] = nm;
      sumP[mi] = sumP[mi] * corr + w;
      const a = acc[mi];
      for (const [c0, v4] of vRows) {
        for (let k = 0; k < 4 && c0 + k < dh; k++) a[c0 + k] = a[c0 + k] * corr + w * v4[k];
      }
    }
  }
  const out = [];
  for (let mi = 0; mi < M; mi++) {
    const inv = sumP[mi] > 0 ? 1 / sumP[mi] : 0;
    const row = new Float32Array(dh);
    for (let d = 0; d < dh; d++) {
      row[d] = acc[mi][d] * inv;
      if (gate) row[d] *= 1 / (1 + Math.exp(-gate[mi][d]));
    }
    out.push(row);
  }
  return out;
}

// Fresh per-layer recurrent state for the CPU reference. Passing one of these
// back into `referencePrefill` continues from `pos` (exact multi-turn prefix
// reuse) instead of restarting at position 0, which is what the WebGPU engine's
// `gpuFedIds`/KV+GDN cache mirrors.
export function createReferenceState(cfg) {
  const convState = [];
  const ssmState = [];
  const kvK = [];
  const kvV = [];
  const layerKinds = cfg.layer_kinds || [];
  for (let li = 0; li < cfg.n_layer; li++) {
    const kind = layerKinds[li] || (li % 4 === 3 ? 'full' : 'gdn');
    if (kind === 'gdn') {
      convState[li] = new Float32Array((cfg.ssm_nk * cfg.ssm_dk * 2 + cfg.ssm_nv * cfg.ssm_dv) * (cfg.ssm_d_conv - 1));
      ssmState[li] = new Float32Array(cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv);
    } else {
      const kvDim = cfg.n_kv_head * cfg.head_dim;
      kvK[li] = new Float32Array(cfg.max_ctx * kvDim);
      kvV[li] = new Float32Array(cfg.max_ctx * kvDim);
    }
  }
  return { convState, ssmState, kvK, kvV, pos: 0 };
}

// Run the reference model over `ids`. When opts.batch is true, prompt tokens are
// processed in MAX_PREFILL_B chunks with batched matmuls; otherwise token-by-token.
// When opts.state is supplied the run continues that state (prefix reuse) and
// advances `state.pos` by ids.length.
export function referencePrefill(model, ids, opts = {}) {
  const batch = opts.batch !== false;
  const c = model.cfg;
  const E = c.n_embd;
  const B = batch ? MAX_PREFILL_B : 1;
  const n = ids.length;
  const out = new Float32Array(n * E);

  // Reuse the caller's recurrent state when given (multi-turn prefix reuse),
  // otherwise allocate fresh state for this call.
  const state = opts.state || createReferenceState(c);
  const { convState, ssmState, kvK, kvV } = state;
  const start = state.pos | 0;

  for (let s = 0; s < n; s += B) {
    const m = Math.min(B, n - s);
    const absPos = start + s;
    let x = new Float32Array(m * E);
    for (let i = 0; i < m; i++) x.set(model.embed(ids[s + i]), i * E);

    for (let li = 0; li < c.n_layer; li++) {
      const L = model.layers[li];
      const ctrl = model.controls[li];
      const xn = jsRmsnorm(x, L.attnNorm, m, E, c.rms_eps);
      let attnOut;
      if (L.kind === 'gdn') attnOut = refGdn(L, xn, m, convState[li], ssmState[li], c);
      else attnOut = refFull(L, xn, m, absPos, kvK[li], kvV[li], c);
      for (let i = 0; i < m * E; i++) x[i] += ctrl.attn * attnOut[i];

      const pn = jsRmsnorm(x, L.postNorm, m, E, c.rms_eps);
      const g = refMatmul(L.ffnGate, c.n_ff, E, pn, m, batch);
      const u = refMatmul(L.ffnUp, c.n_ff, E, pn, m, batch);
      for (let i = 0; i < m * c.n_ff; i++) g[i] = jsSilu(g[i]) * u[i];
      const d = refMatmul(L.ffnDown, E, c.n_ff, g, m, batch);
      for (let i = 0; i < m * E; i++) x[i] += ctrl.ffn * d[i];

      // Refusal-direction abliteration (per token, as postLayer does).
      if (model.refusalReady && ctrl.ablit > 0) {
        for (let t = 0; t < m; t++) {
          const base = t * E;
          let dot = 0;
          for (let i = 0; i < E; i++) dot += x[base + i] * model.refusalDirs[li * E + i];
          const coef = ctrl.ablit * dot;
          for (let i = 0; i < E; i++) x[base + i] -= coef * model.refusalDirs[li * E + i];
        }
      }
    }
    out.set(x, s * E);
  }
  state.pos = start + n;
  return out;
}
