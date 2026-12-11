// Pure zero-dependency WebGPU WGSL Compute Engine for Qwen3.5-0.8B (Q4_K/Q5_K/Q6_K/Q8_0/F32)
// with live 24-layer neural needle inhibition, contrastive refusal-direction abliteration,
// and per-layer RMS telemetry.
//
// Reuses denno_wasm.wasm for GGUF parsing, tokenization, UTF-8 streaming, and automatic CPU fallback.
// Every GPU weight buffer is <= 104 MiB (below WebGPU's 128 MiB default maxStorageBufferBindingSize).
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

// Decode MatVec (and every buildMatmulWgsl projection) computes 2 output rows per
// lane: the (32,4) workgroup covers 8 rows, halving wgX vs the 1-row/lane path and
// reusing each staged activation vec4 across both rows in registers.
export const MATVEC_ROWS_PER_LANE = 2;
export const MATVEC_ROWS_PER_WG = 4 * MATVEC_ROWS_PER_LANE;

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
  q8_0: { blockBytes: 34, blockCols: 32, cachedX: false },
  f32: { blockBytes: 0, blockCols: 256, cachedX: false },
};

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
  if (useSg) {
    return /* wgsl */ `
  {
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
  return /* wgsl */ `
  {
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
  let ${xo} = ${cq} * 64u + ${ioq};`;
  }
  if (kind === 'q5k') {
    return /* wgsl */ `
  let ${cq} = tid >> 3u;
  let ${ioq} = (tid & 7u) * 4u;
  let ${xo} = ${cq} * 64u + ${ioq};
  let u1${sfx} = 1u << (${cq} * 2u);
  let u2${sfx} = 2u << (${cq} * 2u);`;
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
  let offB${sfx} = hf${sfx} * 128u + select(lq${sfx} + 64u, lq${sfx} + 96u, hiReg${sfx});`;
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
function emitCachedBlock(kind, sfx, acc, xOf, opts = {}) {
  const rowOff = opts.rowOff || 'row_off';
  const miVar = opts.mi || 'mi';
  const xn = opts.xNames || null;
  const hoisted = !!opts.hoisted;
  // Strip trailing row-index digits ('2','3','4','G2','U2') so multi-row bodies
  // keep unique local variable names (`dqG2`) while calling the real per-binding
  // loader helpers (`rd_f16G`, `rd_f16`, etc.).
  const ls = opts.loaderSfx !== undefined ? opts.loaderSfx : sfx.replace(/\d+$/, '');
  const L = (name) => (hoisted ? name : `${name}${sfx}`);
  const laneDecl = hoisted ? '' : emitCachedLaneHoist(kind, sfx);
  const xa = xn ? xn.a : `x4a${sfx}`;
  const xb = xn ? xn.b : `x4b${sfx}`;
  const accExpr = `${acc}[${miVar}]`;
  const xDecl = (aExpr, bExpr) =>
    xn
      ? ''
      : /* wgsl */ `
  let x4a${sfx} = vec4<f32>(${xOf(aExpr)}, ${xOf(`${aExpr} + 1u`)}, ${xOf(`${aExpr} + 2u`)}, ${xOf(`${aExpr} + 3u`)});
  let x4b${sfx} = vec4<f32>(${xOf(bExpr)}, ${xOf(`${bExpr} + 1u`)}, ${xOf(`${bExpr} + 2u`)}, ${xOf(`${bExpr} + 3u`)});`;
  if (kind === 'q4k') {
    const cq = L('cq');
    const ioq = L('ioq');
    const xo = L('xo');
    return /* wgsl */ `${laneDecl}
  let base${sfx} = ${rowOff} + bi * 144u;
  let dq${sfx} = rd_f16${ls}(base${sfx});
  let dmin${sfx} = rd_f16${ls}(base${sfx} + 2u);
  let sm1${sfx} = get_scale_min_k4${ls}(${cq} * 2u, base${sfx} + 4u);
  let sm2${sfx} = get_scale_min_k4${ls}(${cq} * 2u + 1u, base${sfx} + 4u);
  let ds1${sfx} = dq${sfx} * sm1${sfx}.x;
  let dm1${sfx} = dmin${sfx} * sm1${sfx}.y;
  let ds2${sfx} = dq${sfx} * sm2${sfx}.x;
  let dm2${sfx} = dmin${sfx} * sm2${sfx}.y;
  let qw${sfx} = rd_u32${ls}(base${sfx} + 16u + ${cq} * 32u + ${ioq});
  ${xDecl(xo, `${xo} + 32u`)}
  let w4a${sfx} = vec4<f32>(
    ds1${sfx} * f32(qw${sfx} & 0x0fu) - dm1${sfx},
    ds1${sfx} * f32((qw${sfx} >> 8u) & 0x0fu) - dm1${sfx},
    ds1${sfx} * f32((qw${sfx} >> 16u) & 0x0fu) - dm1${sfx},
    ds1${sfx} * f32((qw${sfx} >> 24u) & 0x0fu) - dm1${sfx});
  let w4b${sfx} = vec4<f32>(
    ds2${sfx} * f32((qw${sfx} >> 4u) & 0x0fu) - dm2${sfx},
    ds2${sfx} * f32((qw${sfx} >> 12u) & 0x0fu) - dm2${sfx},
    ds2${sfx} * f32((qw${sfx} >> 20u) & 0x0fu) - dm2${sfx},
    ds2${sfx} * f32((qw${sfx} >> 28u) & 0x0fu) - dm2${sfx});
  ${accExpr} = ${accExpr} + dot(w4a${sfx}, ${xa}) + dot(w4b${sfx}, ${xb});
`;
  }
  if (kind === 'q5k') {
    // v1/v2 add the 5th high bit from the qh word to each 4-bit low/high nibble.
    const cq = L('cq');
    const ioq = L('ioq');
    const xo = L('xo');
    const u1 = L('u1');
    const u2 = L('u2');
    const v1 = (t) =>
      `f32(((qw${sfx} >> ${t * 8}u) & 0x0fu) + select(0u, 16u, (((hw${sfx} >> ${t * 8}u) & ${u1}) != 0u)))`;
    const v2 = (t) =>
      `f32(((qw${sfx} >> ${t * 8 + 4}u) & 0x0fu) + select(0u, 16u, (((hw${sfx} >> ${t * 8}u) & ${u2}) != 0u)))`;
    return /* wgsl */ `${laneDecl}
  let base${sfx} = ${rowOff} + bi * 176u;
  let dq${sfx} = rd_f16${ls}(base${sfx});
  let dmin${sfx} = rd_f16${ls}(base${sfx} + 2u);
  let sm1${sfx} = get_scale_min_k4${ls}(${cq} * 2u, base${sfx} + 4u);
  let sm2${sfx} = get_scale_min_k4${ls}(${cq} * 2u + 1u, base${sfx} + 4u);
  let ds1${sfx} = dq${sfx} * sm1${sfx}.x;
  let dm1${sfx} = dmin${sfx} * sm1${sfx}.y;
  let ds2${sfx} = dq${sfx} * sm2${sfx}.x;
  let dm2${sfx} = dmin${sfx} * sm2${sfx}.y;
  let qw${sfx} = rd_u32${ls}(base${sfx} + 48u + ${cq} * 32u + ${ioq});
  let hw${sfx} = rd_u32${ls}(base${sfx} + 16u + ${ioq});
  ${xDecl(xo, `${xo} + 32u`)}
  let w4a${sfx} = vec4<f32>(
    ds1${sfx} * ${v1(0)} - dm1${sfx},
    ds1${sfx} * ${v1(1)} - dm1${sfx},
    ds1${sfx} * ${v1(2)} - dm1${sfx},
    ds1${sfx} * ${v1(3)} - dm1${sfx});
  let w4b${sfx} = vec4<f32>(
    ds2${sfx} * ${v2(0)} - dm2${sfx},
    ds2${sfx} * ${v2(1)} - dm2${sfx},
    ds2${sfx} * ${v2(2)} - dm2${sfx},
    ds2${sfx} * ${v2(3)} - dm2${sfx});
  ${accExpr} = ${accExpr} + dot(w4a${sfx}, ${xa}) + dot(w4b${sfx}, ${xb});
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
  let base${sfx} = ${rowOff} + bi * 210u;
  let dq${sfx} = rd_f16${ls}(base${sfx} + 208u);
  let qw${sfx} = rd_u32${ls}(base${sfx} + ${L('hf')} * 64u + ${L('qlo')});
  let hw${sfx} = rd_u32${ls}(base${sfx} + 128u + ${L('hf')} * 32u + ${L('lq')});
  let sbase${sfx} = base${sfx} + 192u + ${L('hf')} * 8u + ${L('isIdx')};
  let scA${sfx} = rd_i8${ls}(sbase${sfx});
  let scB${sfx} = rd_i8${ls}(sbase${sfx} + 2u);
  let scC${sfx} = rd_i8${ls}(sbase${sfx} + 4u);
  let scD${sfx} = rd_i8${ls}(sbase${sfx} + 6u);
  let dsA${sfx} = dq${sfx} * select(scA${sfx}, scB${sfx}, ${L('hiReg')});
  let dsB${sfx} = dq${sfx} * select(scC${sfx}, scD${sfx}, ${L('hiReg')});
  ${xDecl(L('offA'), L('offB'))}
  let w4a${sfx} = vec4<f32>(${vA(0)}, ${vA(1)}, ${vA(2)}, ${vA(3)}) * dsA${sfx};
  let w4b${sfx} = vec4<f32>(${vB(0)}, ${vB(1)}, ${vB(2)}, ${vB(3)}) * dsB${sfx};
  ${accExpr} = ${accExpr} + dot(w4a${sfx}, ${xa}) + dot(w4b${sfx}, ${xb});
`;
}

// Test/probe surface: the exact hoisted prelude plus the four per-row bodies the
// cached K-quant shaders embed, with the same `row_off0..3` / `accA..D` naming as
// the 4-row lm_head body. CPU tests evaluate this text directly so a renamed or
// mis-scoped lane constant cannot pass unnoticed.
export function buildCachedBlockProbe(kind, opts = {}) {
  const sfxList = ['', '2', '3', '4'];
  const accs = ['accA', 'accB', 'accC', 'accD'];
  const rowOffs = ['row_off0', 'row_off1', 'row_off2', 'row_off3'];
  const f16 = !!opts.f16;
  const xOf = (e) => (f16 ? `f32(x_smem[bi * 256u + (${e})])` : `x_smem[bi * 256u + (${e})]`);
  return {
    hoist: emitCachedLaneHoist(kind),
    // Same body emitted without hoisting: `hoist + bodies[0].body` must equal
    // this text, i.e. hoisting only moves declarations, never changes the math.
    inline: emitCachedBlock(kind, '', accs[0], xOf, { rowOff: rowOffs[0] }),
    bodies: accs.map((acc, k) => ({
      acc,
      rowOff: rowOffs[k],
      body: emitCachedBlock(kind, sfxList[k], acc, xOf, {
        rowOff: rowOffs[k],
        hoisted: true,
      }),
    })),
  };
}

// Full body (own block/token loops) for Q8_0 (32-wide blocks, no x staging) and
// the F32 fallback. Assumes `tid`, `row`, `rows`, `cols`, `batch` in scope.
// Both dequantise four consecutive weights into a vec4<f32> and reduce with a
// single dot() against the four matching activation columns.
function emitUncachedBody(kind, sfx, acc, xOf, wName, opts = {}) {
  const rowVar = opts.rowVar || 'row';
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
        dq${sfx} * ${s8(0)},
        dq${sfx} * ${s8(1)},
        dq${sfx} * ${s8(2)},
        dq${sfx} * ${s8(3)});
      for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
        let x4${sfx} = vec4<f32>(${xOf(`xo${sfx}`, 'mi')}, ${xOf(`xo${sfx} + 1u`, 'mi')}, ${xOf(`xo${sfx} + 2u`, 'mi')}, ${xOf(`xo${sfx} + 3u`, 'mi')});
        ${acc}[mi] = ${acc}[mi] + dot(w4${sfx}, x4${sfx});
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
      ${acc}[mi] = ${acc}[mi] + dot(w4${sfx}, x4${sfx});
    }
  }
  // Scalar tail for column counts not divisible by 4 (real models are always
  // multiples of 4, but this keeps arbitrary widths exact).
  for (var kt${sfx}: u32 = (nvec${sfx} << 2u) + tid; kt${sfx} < cols; kt${sfx} = kt${sfx} + 32u) {
    let wv${sfx} = bitcast<f32>(${wName}[rowb${sfx} + kt${sfx}]);
    for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
      ${acc}[mi] = ${acc}[mi] + wv${sfx} * ${xOf(`kt${sfx}`, 'mi')};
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

// Two-row-per-lane reduction: each lane holds acc (row0) and acc2 (row1) for the
// same token loop. Shared memory holds 8 output rows per (32,4) workgroup (rows
// ry and ry+4), so the tree reduces both halves together.
function emitBarrierReduce2(acc, acc2) {
  let out = `
  let idx = ry * 32u + tid;
  let idx2 = (ry + 4u) * 32u + tid;
  for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
    smem[idx] = ${acc}[mi];
    smem[idx2] = ${acc2}[mi];
    workgroupBarrier();
`;
  for (const off of [16, 8, 4, 2]) {
    out += `    if (tid < ${off}u) {
      smem[idx] = smem[idx] + smem[idx + ${off}u];
      smem[idx2] = smem[idx2] + smem[idx2 + ${off}u];
    }
    workgroupBarrier();
`;
  }
  out += `    if (tid == 0u) {
      if (row0 < rows) { y_buf[params.out_offset + mi * rows + row0] = smem[idx] + smem[idx + 1u]; }
      if (row1 < rows) { y_buf[params.out_offset + mi * rows + row1] = smem[idx2] + smem[idx2 + 1u]; }
    }
    workgroupBarrier();
  }`;
  return out;
}

// Runtime-guarded subgroup reduction for the 1D-workgroup 2-row MatVec. The
// workgroup is 128 lanes: `ry = lid.x >> 5u` (row pair index 0..3), `tid =
// lid.x & 31u`, so rows ry (row0) and ry+4 (row1) each own a contiguous 32-lane
// segment. Partial sums land in `part` at `(ry*4 + row_k)*2 + (tid>>4)`:
//   sg_size 32 -> leader (sg_id 0) writes slot +0, combine reads 1 slot;
//   sg_size 16 -> two leaders write slots +0/+1, combine adds both;
//   else       -> the barrier tree below is authoritative.
// The tree reduction and its barriers always run (uniform control flow) so a
// dynamic sg_size can never mix two rows in one subgroupAdd. Only the leader
// reads `part`, and the tree result is ignored on the 32/16 paths.
function emitSubgroupReduce2(acc, acc2) {
  return /* wgsl */ `
  let idx = ry * 32u + tid;
  let idx2 = (ry + 4u) * 32u + tid;
  let pbase0 = ry * 4u;
  let pbase1 = ry * 4u + 1u;
  for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
    let p0 = subgroupAdd(${acc}[mi]);
    let p1 = subgroupAdd(${acc2}[mi]);
    if (sg_id == 0u) {
      part[pbase0 * 2u + (tid >> 4u)] = p0;
      part[pbase1 * 2u + (tid >> 4u)] = p1;
    }
    smem[idx] = ${acc}[mi];
    smem[idx2] = ${acc2}[mi];
    workgroupBarrier();
    for (var st: u32 = 16u; st > 0u; st = st >> 1u) {
      if (tid < st) {
        smem[idx] = smem[idx] + smem[idx + st];
        smem[idx2] = smem[idx2] + smem[idx2 + st];
      }
      workgroupBarrier();
    }
    if (tid == 0u) {
      var s0: f32;
      var s1: f32;
      if (sg_size == 32u) {
        s0 = part[pbase0 * 2u];
        s1 = part[pbase1 * 2u];
      } else if (sg_size == 16u) {
        s0 = part[pbase0 * 2u] + part[pbase0 * 2u + 1u];
        s1 = part[pbase1 * 2u] + part[pbase1 * 2u + 1u];
      } else {
        s0 = smem[idx];
        s1 = smem[idx2];
      }
      if (row0 < rows) { y_buf[params.out_offset + mi * rows + row0] = s0; }
      if (row1 < rows) { y_buf[params.out_offset + mi * rows + row1] = s1; }
    }
    workgroupBarrier();
  }`;
}

// Two-row-per-lane fused reduction (gate and up): the 128-lane 1D workgroup
// covers 8 output rows (`row0 = wid.x*8 + ry`, `row1 = row0 + 4`), and each lane
// holds four accumulators (gate/up for row0 and row1). `smem`/`smem2` each hold
// 8 rows x 32 lanes (256 f32): rows ry (idx) and ry+4 (idx2) reduce together in
// one shared-memory tree, then the leaders write silu(gate)*up per row.
function emitFusedBarrierReduce2(accG, accU, accG2, accU2) {
  let out = `
  let idx = ry * 32u + tid;
  let idx2 = (ry + 4u) * 32u + tid;
  for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
    smem[idx] = ${accG}[mi];
    smem2[idx] = ${accU}[mi];
    smem[idx2] = ${accG2}[mi];
    smem2[idx2] = ${accU2}[mi];
    workgroupBarrier();
`;
  for (const off of [16, 8, 4, 2]) {
    out += `    if (tid < ${off}u) {
      smem[idx] = smem[idx] + smem[idx + ${off}u];
      smem2[idx] = smem2[idx] + smem2[idx + ${off}u];
      smem[idx2] = smem[idx2] + smem[idx2 + ${off}u];
      smem2[idx2] = smem2[idx2] + smem2[idx2 + ${off}u];
    }
    workgroupBarrier();
`;
  }
  out += `    if (tid == 0u) {
      if (row0 < rows) { y_buf[params.out_offset + mi * rows + row0] = silu(smem[idx] + smem[idx + 1u]) * (smem2[idx] + smem2[idx + 1u]); }
      if (row1 < rows) { y_buf[params.out_offset + mi * rows + row1] = silu(smem[idx2] + smem[idx2 + 1u]) * (smem2[idx2] + smem2[idx2 + 1u]); }
    }
    workgroupBarrier();
  }`;
  return out;
}

// Runtime-guarded subgroup reduction for the 1D-workgroup two-row fused SwiGLU.
// Rows ry (row0) and ry+4 (row1) each own a contiguous 32-lane segment, so a
// subgroup never straddles two rows. Gate partials land in `part[0..15]`, up
// partials in `part[16..31]`, each at `row*2 + (tid>>4)`:
//   sg_size 32 -> leader writes slot +0, combine reads 1 slot;
//   sg_size 16 -> two leaders write slots +0/+1, combine adds both;
//   else       -> the barrier tree is authoritative.
// The barrier tree and its barriers always run (uniform control flow) so a
// dynamic sg_size can never mix two rows in one subgroupAdd. Only the leader
// reads `part`; the tree result is ignored on the 32/16 paths.
function emitFusedSubgroupReduce2(accG, accU, accG2, accU2) {
  return /* wgsl */ `
  let idx = ry * 32u + tid;
  let idx2 = (ry + 4u) * 32u + tid;
  let gb0 = ry * 2u;
  let gb1 = (ry + 4u) * 2u;
  for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
    let g0 = subgroupAdd(${accG}[mi]);
    let u0 = subgroupAdd(${accU}[mi]);
    let g1 = subgroupAdd(${accG2}[mi]);
    let u1 = subgroupAdd(${accU2}[mi]);
    if (sg_id == 0u) {
      part[gb0 + (tid >> 4u)] = g0;
      part[gb1 + (tid >> 4u)] = g1;
      part[16u + gb0 + (tid >> 4u)] = u0;
      part[16u + gb1 + (tid >> 4u)] = u1;
    }
    smem[idx] = ${accG}[mi];
    smem2[idx] = ${accU}[mi];
    smem[idx2] = ${accG2}[mi];
    smem2[idx2] = ${accU2}[mi];
    workgroupBarrier();
    for (var st: u32 = 16u; st > 0u; st = st >> 1u) {
      if (tid < st) {
        smem[idx] = smem[idx] + smem[idx + st];
        smem2[idx] = smem2[idx] + smem2[idx + st];
        smem[idx2] = smem[idx2] + smem[idx2 + st];
        smem2[idx2] = smem2[idx2] + smem2[idx2 + st];
      }
      workgroupBarrier();
    }
    if (tid == 0u) {
      var gs0: f32;
      var us0: f32;
      var gs1: f32;
      var us1: f32;
      if (sg_size == 32u) {
        gs0 = part[gb0]; us0 = part[16u + gb0];
        gs1 = part[gb1]; us1 = part[16u + gb1];
      } else if (sg_size == 16u) {
        gs0 = part[gb0] + part[gb0 + 1u]; us0 = part[16u + gb0] + part[16u + gb0 + 1u];
        gs1 = part[gb1] + part[gb1 + 1u]; us1 = part[16u + gb1] + part[16u + gb1 + 1u];
      } else {
        gs0 = smem[idx]; us0 = smem2[idx];
        gs1 = smem[idx2]; us1 = smem2[idx2];
      }
      if (row0 < rows) { y_buf[params.out_offset + mi * rows + row0] = silu(gs0) * us0; }
      if (row1 < rows) { y_buf[params.out_offset + mi * rows + row1] = silu(gs1) * us1; }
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
  // When shader-f16 is active the cached activation staging buffer `xs` is
  // declared as `array<f16, 256>` (512 B instead of 1 KiB) and reads are
  // widened back to f32 before the dot product so accumulation stays exact.
  const xStage = (e) => (f16 ? `f32(xs[${e}])` : `xs[${e}]`);

  // 2 rows per lane: the 128-lane 1D workgroup covers 8 output rows (ry and
  // ry+4), so
  // every activation vec4 staged in `xs` (or loaded from x_buf) is reused across
  // two weight rows directly in registers, and wgX halves (ceil(rows/8)).
  const body0 = cached
    ? emitCachedBlock(quantKind, '', 'acc', xStage, { rowOff: 'row_off', hoisted: true })
    : emitUncachedBody(quantKind, '', 'acc', (e, mi) => `x_buf[${mi} * cols + ${e}]`, 'w_buf', { rowVar: 'row0' });
  const body1 = cached
    ? emitCachedBlock(quantKind, '2', 'acc2', xStage, {
        rowOff: 'row_off2',
        xNames: { a: 'x4a', b: 'x4b' },
        hoisted: true,
      })
    : emitUncachedBody(quantKind, '2', 'acc2', (e, mi) => `x_buf[${mi} * cols + ${e}]`, 'w_buf', { rowVar: 'row1' });

  const loop = cached
    ? /* wgsl */ `
  let n_blocks = cols >> 8u;
${emitCachedLaneHoist(quantKind)}
  let row_off = row0 * n_blocks * ${layout.blockBytes}u;
  let row_off2 = row1 * n_blocks * ${layout.blockBytes}u;
  let lin = ry * 32u + tid;
  for (var bi: u32 = 0u; bi < n_blocks; bi = bi + 1u) {
    for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
      for (var lt: u32 = lin; lt < 256u; lt = lt + 128u) {
        xs[lt] = ${f16 ? emitF16Stage('x_buf[mi * cols + bi * 256u + lt]') : 'x_buf[mi * cols + bi * 256u + lt]'};
      }
      workgroupBarrier();
      if (row0 < rows) {
        ${body0}
        if (row1 < rows) {
          ${body1}
        }
      }
      workgroupBarrier();
    }
  }`
    : /* wgsl */ `
  if (row0 < rows) {
    ${body0}
  }
  if (row1 < rows) {
    ${body1}
  }`;

  const reduce = useSg ? emitSubgroupReduce2('acc', 'acc2') : emitBarrierReduce2('acc', 'acc2');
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
var<workgroup> smem: array<f32, 256>;${useSg ? `\nvar<workgroup> part: array<f32, 32>;` : ''}${cached ? `\nvar<workgroup> xs: array<${f16 ? 'f16' : 'f32'}, 256>;` : ''}

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  // 1D workgroup: 4 contiguous 32-lane row segments, so a subgroup never spans
  // two rows (see emitSubgroupReduce2 / selectSubgroupCombineMode).
  let tid = lid.x & 31u;
  let ry = lid.x >> 5u;
  let row0 = wid.x * 8u + ry;
  let row1 = row0 + 4u;
  let rows = params.rows;
  let cols = params.cols;
  var acc: array<f32, 16>;
  var acc2: array<f32, 16>;
  for (var zi: u32 = 0u; zi < 16u; zi = zi + 1u) {
    acc[zi] = 0.0;
    acc2[zi] = 0.0;
  }
${loop}
${reduce}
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

// Decide whether a set of input-sharing projections can be packed. Returns a
// pure layout description (no GPU objects) so it can be unit-tested on CPU.
//   specs: [{ name, ty, rows, cols, bytes }]
// Falls back (fused:false) when fewer than two projections share a quant type /
// column count, or when the concatenated weight bytes would exceed `maxBytes`
// (104 MiB by default, below WebGPU's 128 MiB maxStorageBufferBindingSize).
export function planProjectionFusion(specs, opts = {}) {
  const maxBytes = opts.maxBytes != null ? opts.maxBytes : 104 * 1024 * 1024;
  const align = opts.align != null ? opts.align : 256;
  const batchCap = opts.batchCap != null ? opts.batchCap : 1;
  const list = (specs || []).filter(Boolean);
  if (list.length < 2) return { fused: false, reason: 'too-few' };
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
      if (chunk.length && chunkBytes + s.bytes > maxBytes) flush();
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
  // Optional shader-f16 staging: the cached activation tile `xs` becomes
  // `array<f16, 256>` (512 B instead of 1 KiB) with a clamp-guarded cast, so
  // out-of-range activations saturate to the finite f16 max instead of Inf; the
  // reads widen back to f32 before the dot product, keeping accumulation exact.
  const xStage = (e) => (f16 ? `f32(xs[${e}])` : `xs[${e}]`);

  // 2 rows per lane: the 128-lane 1D workgroup covers 8 output rows per dispatch
  // (row0 = ry, row1 = ry + 4), so every staged activation vec4 is reused across
  // two weight rows and wgX halves to ceil(rowsTotal / 8). Each row resolves its
  // own packed output region through the params region table, so a workgroup can
  // straddle a region boundary cleanly.
  const body0 = cached
    ? emitCachedBlock(quantKind, '', 'acc', xStage, { hoisted: true })
    : emitUncachedBody(quantKind, '', 'acc', (e, mi) => `x_buf[${mi} * cols + ${e}]`, 'w_buf', { rowVar: 'row0' });
  const body1 = cached
    ? emitCachedBlock(quantKind, '2', 'acc2', xStage, {
        rowOff: 'row_off2',
        xNames: { a: 'x4a', b: 'x4b' },
        hoisted: true,
      })
    : emitUncachedBody(quantKind, '2', 'acc2', (e, mi) => `x_buf[${mi} * cols + ${e}]`, 'w_buf', { rowVar: 'row1' });

  const loop = cached
    ? /* wgsl */ `
  let n_blocks = cols >> 8u;
${emitCachedLaneHoist(quantKind)}
  let row_off = row0 * n_blocks * ${layout.blockBytes}u;
  let row_off2 = row1 * n_blocks * ${layout.blockBytes}u;
  let lin = ry * 32u + tid;
  for (var bi: u32 = 0u; bi < n_blocks; bi = bi + 1u) {
    for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
      for (var lt: u32 = lin; lt < 256u; lt = lt + 128u) {
        xs[lt] = ${f16 ? emitF16Stage('x_buf[mi * cols + bi * 256u + lt]') : 'x_buf[mi * cols + bi * 256u + lt]'};
      }
      workgroupBarrier();
      if (row0 < rows) {
        ${body0}
        if (row1 < rows) {
          ${body1}
        }
      }
      workgroupBarrier();
    }
  }`
    : /* wgsl */ `
  if (row0 < rows) {
    ${body0}
  }
  if (row1 < rows) {
    ${body1}
  }`;

  // Resolve which packed projection a global row belongs to, then write the
  // reduced sum into that projection's aligned sub-range (token-major stride).
  // Called once per row, so row0 and row1 may land in different regions.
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

  const reduceBarrier = /* wgsl */ `
  let idx = ry * 32u + tid;
  let idx2 = (ry + 4u) * 32u + tid;
  for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
    smem[idx] = acc[mi];
    smem[idx2] = acc2[mi];
    workgroupBarrier();
    for (var st: u32 = 16u; st > 1u; st = st >> 1u) {
      if (tid < st) {
        smem[idx] = smem[idx] + smem[idx + st];
        smem[idx2] = smem[idx2] + smem[idx2 + st];
      }
      workgroupBarrier();
    }
    if (tid == 0u) {
      if (row0 < rows) {
        ${writeTarget('row0', 'smem[idx] + smem[idx + 1u]', '0')}
      }
      if (row1 < rows) {
        ${writeTarget('row1', 'smem[idx2] + smem[idx2 + 1u]', '1')}
      }
    }
    workgroupBarrier();
  }`;

  const reduceSubgroup = /* wgsl */ `
  let idx = ry * 32u + tid;
  let idx2 = (ry + 4u) * 32u + tid;
  let pbase0 = ry * 4u;
  let pbase1 = ry * 4u + 1u;
  for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
    let p0 = subgroupAdd(acc[mi]);
    let p1 = subgroupAdd(acc2[mi]);
    if (sg_id == 0u) {
      part[pbase0 * 2u + (tid >> 4u)] = p0;
      part[pbase1 * 2u + (tid >> 4u)] = p1;
    }
    smem[idx] = acc[mi];
    smem[idx2] = acc2[mi];
    workgroupBarrier();
    for (var st: u32 = 16u; st > 0u; st = st >> 1u) {
      if (tid < st) {
        smem[idx] = smem[idx] + smem[idx + st];
        smem[idx2] = smem[idx2] + smem[idx2 + st];
      }
      workgroupBarrier();
    }
    if (tid == 0u) {
      var s0: f32;
      var s1: f32;
      if (sg_size == 32u) {
        s0 = part[pbase0 * 2u];
        s1 = part[pbase1 * 2u];
      } else if (sg_size == 16u) {
        s0 = part[pbase0 * 2u] + part[pbase0 * 2u + 1u];
        s1 = part[pbase1 * 2u] + part[pbase1 * 2u + 1u];
      } else {
        s0 = smem[idx];
        s1 = smem[idx2];
      }
      if (row0 < rows) {
        ${writeTarget('row0', 's0', '0')}
      }
      if (row1 < rows) {
        ${writeTarget('row1', 's1', '1')}
      }
    }
    workgroupBarrier();
  }`;

  const reduce = useSg ? reduceSubgroup : reduceBarrier;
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
var<workgroup> smem: array<f32, 256>;${useSg ? `\nvar<workgroup> part: array<f32, 32>;` : ''}${cached ? `\nvar<workgroup> xs: array<${f16 ? 'f16' : 'f32'}, 256>;` : ''}

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  // 1D workgroup: 4 contiguous 32-lane row segments (ry 0..3), each covering
  // row0 = wid.x*8 + ry and row1 = row0 + 4, so no subgroup spans two rows.
  let tid = lid.x & 31u;
  let ry = lid.x >> 5u;
  let row0 = wid.x * 8u + ry;
  let row1 = row0 + 4u;
  let rows = params.rows;
  let cols = params.cols;
  var acc: array<f32, 16>;
  var acc2: array<f32, 16>;
  for (var zi: u32 = 0u; zi < 16u; zi = zi + 1u) {
    acc[zi] = 0.0;
    acc2[zi] = 0.0;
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
  // Optional shader-f16 activation staging (see buildMatmulWgsl): `xs` halves to
  // 512 B and reads widen back to f32 so the dual f32 accumulators stay exact.
  const xStage = (e) => (f16 ? `f32(xs[${e}])` : `xs[${e}]`);
  // 2 rows per lane: the 128-lane 1D workgroup covers 8 output rows (row0 = ry,
  // row1 = ry+4), so every staged activation vec4 is reused across two weight
  // rows for BOTH the gate and up projections, and wgX halves (ceil(rows/8)).
  const bodyG0 = cached
    ? emitCachedBlock(quantKind, 'G', 'accG', xStage, { rowOff: 'row_off', hoisted: true })
    : emitUncachedBody(quantKind, 'G', 'accG', (e, mi) => `x_buf[${mi} * cols + ${e}]`, 'w_gate', { rowVar: 'row0' });
  const bodyU0 = cached
    ? emitCachedBlock(quantKind, 'U', 'accU', xStage, { rowOff: 'row_off', hoisted: true })
    : emitUncachedBody(quantKind, 'U', 'accU', (e, mi) => `x_buf[${mi} * cols + ${e}]`, 'w_up', { rowVar: 'row0' });
  const bodyG1 = cached
    ? emitCachedBlock(quantKind, 'G2', 'accG2', xStage, {
        rowOff: 'row_off2',
        xNames: { a: 'x4aG', b: 'x4bG' },
        hoisted: true,
      })
    : emitUncachedBody(quantKind, 'G2', 'accG2', (e, mi) => `x_buf[${mi} * cols + ${e}]`, 'w_gate', { rowVar: 'row1' });
  const bodyU1 = cached
    ? emitCachedBlock(quantKind, 'U2', 'accU2', xStage, {
        rowOff: 'row_off2',
        xNames: { a: 'x4aU', b: 'x4bU' },
        hoisted: true,
      })
    : emitUncachedBody(quantKind, 'U2', 'accU2', (e, mi) => `x_buf[${mi} * cols + ${e}]`, 'w_up', { rowVar: 'row1' });

  const loop = cached
    ? /* wgsl */ `
  let n_blocks = cols >> 8u;
${emitCachedLaneHoist(quantKind)}
  let row_off = row0 * n_blocks * ${layout.blockBytes}u;
  let row_off2 = row1 * n_blocks * ${layout.blockBytes}u;
  let lin = ry * 32u + tid;
  for (var bi: u32 = 0u; bi < n_blocks; bi = bi + 1u) {
    for (var mi: u32 = 0u; mi < batch.m; mi = mi + 1u) {
      for (var lt: u32 = lin; lt < 256u; lt = lt + 128u) {
        xs[lt] = ${f16 ? emitF16Stage('x_buf[mi * cols + bi * 256u + lt]') : 'x_buf[mi * cols + bi * 256u + lt]'};
      }
      workgroupBarrier();
      if (row0 < rows) {
        ${bodyG0}
        ${bodyU0}
        if (row1 < rows) {
          ${bodyG1}
          ${bodyU1}
        }
      }
      workgroupBarrier();
    }
  }`
    : /* wgsl */ `
  if (row0 < rows) {
    ${bodyG0}
    ${bodyU0}
  }
  if (row1 < rows) {
    ${bodyG1}
    ${bodyU1}
  }`;

  const reduce = useSg
    ? emitFusedSubgroupReduce2('accG', 'accU', 'accG2', 'accU2')
    : emitFusedBarrierReduce2('accG', 'accU', 'accG2', 'accU2');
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
var<workgroup> smem2: array<f32, 256>;${useSg ? `\nvar<workgroup> part: array<f32, 32>;` : ''}${cached ? `\nvar<workgroup> xs: array<${f16 ? 'f16' : 'f32'}, 256>;` : ''}

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  // 1D workgroup: 4 contiguous 32-lane row segments, so a subgroup never spans
  // two rows (see emitFusedSubgroupReduce2 / selectSubgroupCombineMode).
  let tid = lid.x & 31u;
  let ry = lid.x >> 5u;
  let row0 = wid.x * 8u + ry;
  let row1 = row0 + 4u;
  let rows = params.rows;
  let cols = params.cols;
  var accG: array<f32, 16>;
  var accU: array<f32, 16>;
  var accG2: array<f32, 16>;
  var accU2: array<f32, 16>;
  for (var zi: u32 = 0u; zi < 16u; zi = zi + 1u) {
    accG[zi] = 0.0;
    accU[zi] = 0.0;
    accG2[zi] = 0.0;
    accU2[zi] = 0.0;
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
// Four rows per lane: the 256-lane 1D workgroup covers 32 output rows (ry,
// ry+8, ry+16, ry+24), so every activation vec4 staged in x_smem is reused
// across four weight rows in registers and wgX drops to ceil(rows/32). Shared
// memory stays under 16 KiB (x_smem 8 KiB + 32x32 red 4 KiB + 32 candidate
// pairs 0.25 KiB + subgroup partials 0.25 KiB).
export const LMHEAD_ROWS_PER_LANE = 4;
export const LMHEAD_ROWS_PER_WG = 8 * LMHEAD_ROWS_PER_LANE;

// Workgroup counts for the 4-row-per-lane paths (exported for the dispatch-budget
// audit and tests). lm_head: 32 rows/WG, MatVec: 8 rows/WG.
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
  let total = 0;
  const re = /var<workgroup>\s+\w+\s*:\s*array<(f32|f16|u32),\s*(\d+)>/g;
  let m;
  while ((m = re.exec(src)) !== null) total += Number(m[2]) * (m[1] === 'f16' ? 2 : 4);
  return total;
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

// Maximum byte size of a single lm_head weight chunk. Kept at 104 MiB, below
// WebGPU's 128 MiB default `maxStorageBufferBindingSize`, so a plain (limit not
// raised) device can still bind every chunk. Callers additionally clamp this by
// the adapter's real storage-binding limit.
export const LMHEAD_MAX_CHUNK_BYTES = 104 * 1024 * 1024;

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
        let w4 = vec4<f32>(dq * ${s8(0)}, dq * ${s8(1)}, dq * ${s8(2)}, dq * ${s8(3)});
        let x4 = vec4<f32>(${xr('x_smem[xo]')}, ${xr('x_smem[xo + 1u]')}, ${xr('x_smem[xo + 2u]')}, ${xr('x_smem[xo + 3u]')});
        ${acc}[0] = ${acc}[0] + dot(w4, x4);
      }
    }`;
  }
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

// Four-row-per-lane dot-product body: rows row0..row3 share each x_smem vec4
// load, so one staged activation is reused across four weight rows in registers
// and wgX drops to ceil(rows/32). row1..row3 are guarded for the odd tail.
function emitLmHeadRows4(kind, accs, f16 = false) {
  const [accA, accB, accC, accD] = accs;
  const xr = (e) => (f16 ? `f32(${e})` : e);
  if (kind === 'q4k' || kind === 'q5k' || kind === 'q6k') {
    const layout = QUANT_LAYOUT[kind];
    const xOf = (e) => xr(`x_smem[bi * 256u + (${e})]`);
    const blocks = [
      `      ${emitCachedBlock(kind, '', accA, xOf, { rowOff: 'row_off0', hoisted: true })}`,
      `      if (row1 < rows) {\n${emitCachedBlock(kind, '2', accB, xOf, { rowOff: 'row_off1', xNames: { a: 'x4a', b: 'x4b' }, hoisted: true })}\n      }`,
      `      if (row2 < rows) {\n${emitCachedBlock(kind, '3', accC, xOf, { rowOff: 'row_off2', xNames: { a: 'x4a', b: 'x4b' }, hoisted: true })}\n      }`,
      `      if (row3 < rows) {\n${emitCachedBlock(kind, '4', accD, xOf, { rowOff: 'row_off3', xNames: { a: 'x4a', b: 'x4b' }, hoisted: true })}\n      }`,
    ].join('\n');
    return /* wgsl */ `
    let mi = 0u;
    let n_blocks = cols >> 8u;
${emitCachedLaneHoist(kind)}
    let row_off0 = row0 * n_blocks * ${layout.blockBytes}u;
    let row_off1 = row1 * n_blocks * ${layout.blockBytes}u;
    let row_off2 = row2 * n_blocks * ${layout.blockBytes}u;
    let row_off3 = row3 * n_blocks * ${layout.blockBytes}u;
    for (var bi: u32 = 0u; bi < n_blocks; bi = bi + 1u) {
${blocks}
    }`;
  }
  if (kind === 'q8_0') {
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
          let w4${suf} = vec4<f32>(dq${suf} * ${s8(0, `qw${suf}`)}, dq${suf} * ${s8(1, `qw${suf}`)}, dq${suf} * ${s8(2, `qw${suf}`)}, dq${suf} * ${s8(3, `qw${suf}`)});
          ${acc}[0] = ${acc}[0] + dot(w4${suf}, x4);
        }`;
      })
      .join('\n');
    return /* wgsl */ `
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
        let w4 = vec4<f32>(dq * ${s8(0)}, dq * ${s8(1)}, dq * ${s8(2)}, dq * ${s8(3)});
        let x4 = vec4<f32>(${xr('x_smem[xo]')}, ${xr('x_smem[xo + 1u]')}, ${xr('x_smem[xo + 2u]')}, ${xr('x_smem[xo + 3u]')});
        ${accA}[0] = ${accA}[0] + dot(w4, x4);
${extra}
      }
    }`;
  }
  // f32 / generic: one loop, four weight vec4 loads reusing the staged x vec4.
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
        ${acc}[0] = ${acc}[0] + dot(w4${k}, x4);
      ${close}`;
    })
    .join('\n');
  const tailLoop = accList
    .map((acc, k) => {
      const guard = k === 0 ? '' : `if (row${k} < rows) {`;
      const close = k === 0 ? '' : '}';
      return `      ${guard}
        ${acc}[0] = ${acc}[0] + bitcast<f32>(w_buf[${rowb[k]} + kt]) * xv;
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

export function buildLmHeadWgsl(quantKind, opts = {}) {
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
  const accs = ['accA', 'accB', 'accC', 'accD'];
  const rowBody = emitLmHeadRows4(quantKind, accs, f16);
  const rowOffs = [0, 8, 16, 24];
  const rowVars = ['row0', 'row1', 'row2', 'row3'];
  const reduce = useSg
    ? /* wgsl */ `
  let pb0 = ry * 4u;
  let pb1 = ry * 4u + 1u;
  let pb2 = ry * 4u + 2u;
  let pb3 = ry * 4u + 3u;
  let pA = subgroupAdd(accA[0]);
  let pB = subgroupAdd(accB[0]);
  let pC = subgroupAdd(accC[0]);
  let pD = subgroupAdd(accD[0]);
  if (sg_id == 0u) {
    part[pb0 * 2u + (tid >> 4u)] = pA;
    part[pb1 * 2u + (tid >> 4u)] = pB;
    part[pb2 * 2u + (tid >> 4u)] = pC;
    part[pb3 * 2u + (tid >> 4u)] = pD;
  }
  red[(ry + 0u) * 32u + tid] = accA[0];
  red[(ry + 8u) * 32u + tid] = accB[0];
  red[(ry + 16u) * 32u + tid] = accC[0];
  red[(ry + 24u) * 32u + tid] = accD[0];
  workgroupBarrier();
  for (var s: u32 = 16u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      red[(ry + 0u) * 32u + tid] = red[(ry + 0u) * 32u + tid] + red[(ry + 0u) * 32u + tid + s];
      red[(ry + 8u) * 32u + tid] = red[(ry + 8u) * 32u + tid] + red[(ry + 8u) * 32u + tid + s];
      red[(ry + 16u) * 32u + tid] = red[(ry + 16u) * 32u + tid] + red[(ry + 16u) * 32u + tid + s];
      red[(ry + 24u) * 32u + tid] = red[(ry + 24u) * 32u + tid] + red[(ry + 24u) * 32u + tid + s];
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    var sA: f32;
    var sB: f32;
    var sC: f32;
    var sD: f32;
    if (sg_size == 32u) {
      sA = part[pb0 * 2u];
      sB = part[pb1 * 2u];
      sC = part[pb2 * 2u];
      sD = part[pb3 * 2u];
    } else if (sg_size == 16u) {
      sA = part[pb0 * 2u] + part[pb0 * 2u + 1u];
      sB = part[pb1 * 2u] + part[pb1 * 2u + 1u];
      sC = part[pb2 * 2u] + part[pb2 * 2u + 1u];
      sD = part[pb3 * 2u] + part[pb3 * 2u + 1u];
    } else {
      sA = red[(ry + 0u) * 32u];
      sB = red[(ry + 8u) * 32u];
      sC = red[(ry + 16u) * 32u];
      sD = red[(ry + 24u) * 32u];
    }
    red[(ry + 0u) * 32u] = sA;
    red[(ry + 8u) * 32u] = sB;
    red[(ry + 16u) * 32u] = sC;
    red[(ry + 24u) * 32u] = sD;
  }
  workgroupBarrier();`
    : /* wgsl */ `
  red[(ry + 0u) * 32u + tid] = accA[0];
  red[(ry + 8u) * 32u + tid] = accB[0];
  red[(ry + 16u) * 32u + tid] = accC[0];
  red[(ry + 24u) * 32u + tid] = accD[0];
  workgroupBarrier();
  for (var s: u32 = 16u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      red[(ry + 0u) * 32u + tid] = red[(ry + 0u) * 32u + tid] + red[(ry + 0u) * 32u + tid + s];
      red[(ry + 8u) * 32u + tid] = red[(ry + 8u) * 32u + tid] + red[(ry + 8u) * 32u + tid + s];
      red[(ry + 16u) * 32u + tid] = red[(ry + 16u) * 32u + tid] + red[(ry + 16u) * 32u + tid + s];
      red[(ry + 24u) * 32u + tid] = red[(ry + 24u) * 32u + tid] + red[(ry + 24u) * 32u + tid + s];
    }
    workgroupBarrier();
  }`;

  // Penalty + per-row candidate staging, one branch per row (all guarded).
  const candBlocks = rowVars
    .map((rv, k) => {
      const v = ['vA', 'vB', 'vC', 'vD'][k];
      const off = rowOffs[k];
      const idx = off === 0 ? 'ry' : `ry + ${off}u`;
      return `    if (${rv} < rows) {
      let gid = params.row_base + ${rv};
      let bit = (penalty_map[gid >> 5u] >> (gid & 31u)) & 1u;
      if (bit != 0u) {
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

  return /* wgsl */ `${enable}${matmulStructs()}
struct LmHeadParams {
  rows: u32,
  cols: u32,
  row_base: u32,
  cand_offset: u32,
  penalty: f32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}
@group(0) @binding(0) var<storage, read> w_buf: array<u32>;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> penalty_map: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_vals: array<f32>;
@group(0) @binding(5) var<uniform> params: LmHeadParams;
${emitLoaders('', 'w_buf')}${emitLoaders('2', 'w_buf')}${emitLoaders('3', 'w_buf')}${emitLoaders('4', 'w_buf')}

var<workgroup> x_smem: array<${f16 ? 'f16' : 'f32'}, 2048>;
var<workgroup> red: array<f32, 1024>;${useSg ? `\nvar<workgroup> part: array<f32, 64>;` : ''}
var<workgroup> cand_v: array<f32, 32>;
var<workgroup> cand_i: array<u32, 32>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  // 1D workgroup: 8 contiguous 32-lane row segments (ry 0..7), so a subgroup
  // never spans two rows (see the runtime sg_size guard below).
  let tid = lid.x & 31u;
  let ry = lid.x >> 5u;
  let lin = lid.x;
  let cols = params.cols;
  let rows = params.rows;
  let row0 = wid.x * 32u + ry;
  let row1 = row0 + 8u;
  let row2 = row0 + 16u;
  let row3 = row0 + 24u;

  // Stage the entire activation vector once per workgroup; all 32 rows reuse it.
  for (var i: u32 = lin; i < cols; i = i + 256u) {
    x_smem[i] = ${f16 ? emitF16Stage('x_buf[i]') : 'x_buf[i]'};
  }
  workgroupBarrier();

  var accA: array<f32, 1>;
  var accB: array<f32, 1>;
  var accC: array<f32, 1>;
  var accD: array<f32, 1>;
  accA[0] = 0.0;
  accB[0] = 0.0;
  accC[0] = 0.0;
  accD[0] = 0.0;
  if (row0 < rows) {
${rowBody}
  }
${reduce}
  if (tid == 0u) {
    var vA = red[(ry + 0u) * 32u];
    var vB = red[(ry + 8u) * 32u];
    var vC = red[(ry + 16u) * 32u];
    var vD = red[(ry + 24u) * 32u];
${candBlocks}
  }
  workgroupBarrier();
  if (lin == 0u) {
    var b1v: f32 = -1e30;
    var b1i: u32 = 0u;
    var b2v: f32 = -1e30;
    var b2i: u32 = 0u;
    for (var q: u32 = 0u; q < 32u; q = q + 1u) {
      let cv = cand_v[q];
      let ci = cand_i[q];
      if (cv > b1v) {
        b2v = b1v; b2i = b1i; b1v = cv; b1i = ci;
      } else if (cv > b2v) {
        b2v = cv; b2i = ci;
      }
    }
    let o = (params.cand_offset + wid.x) * 2u;
    out_ids[o] = b1i;
    out_vals[o] = b1v;
    out_ids[o + 1u] = b2i;
    out_vals[o + 1u] = b2v;
  }
}
`;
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
  _p0: u32,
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
  let nvec = n >> 2u;
  var ss: f32 = 0.0;
  for (var v: u32 = tid; v < nvec; v = v + 256u) {
    let i = v << 2u;
    let v4 = vec4<f32>(
      x_in[base + i], x_in[base + i + 1u],
      x_in[base + i + 2u], x_in[base + i + 3u]);
    ss = ss + dot(v4, v4);
  }
  for (var i: u32 = (nvec << 2u) + tid; i < n; i = i + 256u) {
    let x = x_in[base + i];
    ss = ss + x * x;
  }
${emitFullReduce('ss', useSg, 'smem')}
  let inv = inverseSqrt(smem[0] / f32(n) + params.eps);
  for (var v: u32 = tid; v < nvec; v = v + 256u) {
    let i = v << 2u;
    let x4 = vec4<f32>(
      x_in[base + i], x_in[base + i + 1u],
      x_in[base + i + 2u], x_in[base + i + 3u]);
    let w4 = vec4<f32>(
      w_norm[i], w_norm[i + 1u], w_norm[i + 2u], w_norm[i + 3u]);
    let y4 = x4 * inv * w4;
    y_out[base + i] = y4.x;
    y_out[base + i + 1u] = y4.y;
    y_out[base + i + 2u] = y4.z;
    y_out[base + i + 3u] = y4.w;
  }
  for (var i: u32 = (nvec << 2u) + tid; i < n; i = i + 256u) {
    y_out[base + i] = x_in[base + i] * inv * w_norm[i];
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
export function buildGdnConvVec4Wgsl() {
  const curLoads = [0, 1, 2, 3].map((k) => `qkv[toff + c0 + ${k}u]`).join(', ');
  const wLoads = [0, 1, 2, 3]
    .map((k) => `conv_w[(c0 + ${k}u) * dc + t]`)
    .join(', ');
  const sLoads = [0, 1, 2, 3]
    .map((k) => `conv_state[(c0 + ${k}u) * cs + t]`)
    .join(', ');
  const shift = [0, 1, 2, 3]
    .map(
      (k) =>
        `conv_state[(c0 + ${k}u) * cs + t] = conv_state[(c0 + ${k}u) * cs + t + 1u];`,
    )
    .join('\n      ');
  const wTail = [0, 1, 2, 3].map((k) => `conv_w[(c0 + ${k}u) * dc + cs]`).join(', ');
  const sTail = [0, 1, 2, 3]
    .map((k) => `conv_state[(c0 + ${k}u) * cs + cs - 1u] = cur[${k}];`)
    .join('\n      ');
  const outStores = [0, 1, 2, 3]
    .map((k) => `conv_out[toff + c0 + ${k}u] = out4[${k}];`)
    .join('\n    ');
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
  for (var mi: u32 = 0u; mi < params.m; mi = mi + 1u) {
    let toff = mi * params.cd;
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

  for (var mi: u32 = 0u; mi < params.m; mi = mi + 1u) {
    let toff = mi * qkv_dim;

    // 1. Per-head gate scalars in lane 0. Written before the first barrier of
    // the q reduction so the q tree synchronises them for free (no dedicated
    // s_eg/s_b barrier). The end-of-token barrier guards the next write.
    if (j == 0u) {
      s_eg = exp(ssm_const[h] * softplus(alpha_buf[mi * nv + h] + ssm_const[nv + h]));
      s_b = sigmoid(beta_buf[mi * nv + h]);
    }

    // 2. L2-normalize q (scaled by 1/sqrt(dk)) and k once per token into shared.
    let q_raw = select(0.0, conv_out[toff + kh * dk + j], j < dk);
${qReduce}
    let q_inv = inverseSqrt(red[0] + params.eps) * inverseSqrt(f32(dk));
    let eg = s_eg;
    let b = s_b;
    sq[j] = q_raw * q_inv;
    workgroupBarrier();

    let k_raw = select(0.0, conv_out[toff + kd + kh * dk + j], j < dk);
${kReduce}
    let k_inv = inverseSqrt(red[0] + params.eps);
    sk[j] = k_raw * k_inv;
    workgroupBarrier();

    // 3. Delta-rule recurrence, vec4 over the contiguous dv axis.
    var out4 = vec4<f32>(0.0);
    if (is_active) {
      let v4 = vec4<f32>(
        conv_out[toff + 2u * kd + h * dv + c0],
        conv_out[toff + 2u * kd + h * dv + c0 + 1u],
        conv_out[toff + 2u * kd + h * dv + c0 + 2u],
        conv_out[toff + 2u * kd + h * dv + c0 + 3u],
      );
      var sk_dot = vec4<f32>(0.0);
      // Pass 1: accumulate sk . (eg * state) WITHOUT writing the decayed state
      // back to global memory. The decay is recomputed from the original state
      // in pass 2, so this drops one full ssm_state store per element (the
      // dominant global traffic) while remaining bit-identical: eg * state is
      // evaluated with the same multiply, then sk[r] * delta is added.
      for (var r: u32 = 0u; r < dk; r = r + 1u) {
        let idx = s_base + r * dv + c0;
        let sv = vec4<f32>(
          ssm_state[idx], ssm_state[idx + 1u],
          ssm_state[idx + 2u], ssm_state[idx + 3u],
        ) * eg;
        sk_dot = sk_dot + sk[r] * sv;
      }
      let delta = b * (v4 - sk_dot);
      // Pass 2: single write of the new state (eg * state + sk * delta).
      for (var r: u32 = 0u; r < dk; r = r + 1u) {
        let idx = s_base + r * dv + c0;
        let sv = vec4<f32>(
          ssm_state[idx], ssm_state[idx + 1u],
          ssm_state[idx + 2u], ssm_state[idx + 3u],
        ) * eg + sk[r] * delta;
        ssm_state[idx] = sv.x;
        ssm_state[idx + 1u] = sv.y;
        ssm_state[idx + 2u] = sv.z;
        ssm_state[idx + 3u] = sv.w;
        out4 = out4 + sq[r] * sv;
      }
    }

    // 4. Per-head RMSNorm over dv (vec4 partial sums) + SiLU(z) gate.
${oReduce}
    let o_inv = inverseSqrt(red[0] / f32(dv) + params.eps);
    if (is_active) {
      let z4 = vec4<f32>(
        z_buf[mi * vd + h * dv + c0],
        z_buf[mi * vd + h * dv + c0 + 1u],
        z_buf[mi * vd + h * dv + c0 + 2u],
        z_buf[mi * vd + h * dv + c0 + 3u],
      );
      let n4 = vec4<f32>(
        ssm_const[2u * nv + c0],
        ssm_const[2u * nv + c0 + 1u],
        ssm_const[2u * nv + c0 + 2u],
        ssm_const[2u * nv + c0 + 3u],
      );
      let y4 = out4 * o_inv * n4 * vec4<f32>(silu(z4.x), silu(z4.y), silu(z4.z), silu(z4.w));
      gdn_y[mi * vd + h * dv + c0] = y4.x;
      gdn_y[mi * vd + h * dv + c0 + 1u] = y4.y;
      gdn_y[mi * vd + h * dv + c0 + 2u] = y4.z;
      gdn_y[mi * vd + h * dv + c0 + 3u] = y4.w;
    }
    workgroupBarrier();
  }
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

// ---- 5. Full Attention: QK-Norm + Partial Interleaved RoPE + KV Write -----------
// 2D grid: workgroup_id.x = head slot, workgroup_id.y = token index within chunk.

// Full-attention KV cache storage. `packKv` stores two f16 values per u32 via
// `pack2x16float`/`unpack2x16float`, which are CORE WGSL builtins (no `shader-f16`
// feature required) and halve KV bandwidth + VRAM on every WebGPU device. The
// `packKv=false` variant keeps f32 KV as a plain fallback for introspection.
export function buildFullPrepWgsl(packKv = true, opts = {}) {
  const kvType = packKv ? 'array<u32>' : 'array<f32>';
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
  // KV write for one vec4 column group (packed f16: two u32 words, f32: four
  // scalars). d4 is 4-aligned so the packed word offset stays word-aligned.
  // When there is no QK-norm, aux_w carries the packed [q_bias | k_bias | v_bias]
  // and the V bias is folded in here (v_bias_base = q_dim + kv_dim).
  const vBias4 = hasQkNorm
    ? ''
    : ` + vec4<f32>(aux_w[v_bias_base + h * dh + d4], aux_w[v_bias_base + h * dh + d4 + 1u], aux_w[v_bias_base + h * dh + d4 + 2u], aux_w[v_bias_base + h * dh + d4 + 3u])`;
  const vBiasTail = hasQkNorm ? '' : ' + aux_w[v_bias_base + h * dh + d]';
  const kvWriteVec4 = packKv
    ? /* wgsl */ `
      let off_u = (pos * kv_dim + h * dh + d4) >> 1u;
      kv_k[off_u] = pack2x16float(vec2<f32>(v0, v1));
      kv_k[off_u + 1u] = pack2x16float(vec2<f32>(v2, v3));
      let vv4 = vec4<f32>(
        v_in[mi * kv_dim + h * dh + d4], v_in[mi * kv_dim + h * dh + d4 + 1u],
        v_in[mi * kv_dim + h * dh + d4 + 2u], v_in[mi * kv_dim + h * dh + d4 + 3u])${vBias4};
      kv_v[off_u] = pack2x16float(vec2<f32>(vv4.x, vv4.y));
      kv_v[off_u + 1u] = pack2x16float(vec2<f32>(vv4.z, vv4.w));`
    : /* wgsl */ `
      let off = pos * kv_dim + h * dh + d4;
      kv_k[off] = v0; kv_k[off + 1u] = v1; kv_k[off + 2u] = v2; kv_k[off + 3u] = v3;
      kv_v[off] = v_in[mi * kv_dim + h * dh + d4]${hasQkNorm ? '' : ' + aux_w[v_bias_base + h * dh + d4]'};
      kv_v[off + 1u] = v_in[mi * kv_dim + h * dh + d4 + 1u]${hasQkNorm ? '' : ' + aux_w[v_bias_base + h * dh + d4 + 1u]'};
      kv_v[off + 2u] = v_in[mi * kv_dim + h * dh + d4 + 2u]${hasQkNorm ? '' : ' + aux_w[v_bias_base + h * dh + d4 + 2u]'};
      kv_v[off + 3u] = v_in[mi * kv_dim + h * dh + d4 + 3u]${hasQkNorm ? '' : ' + aux_w[v_bias_base + h * dh + d4 + 3u]'};`;
  // Tail (dh % 4 != 0) scalar KV write; packed path keeps the even-lane pairing.
  const kvWriteTail = packKv
    ? /* wgsl */ `
      if ((d & 1u) == 0u) {
        let lo = vec_sh[d];
        let hi = vec_sh[d + 1u];
        let off_u = (pos * kv_dim + h * dh + d) >> 1u;
        kv_k[off_u] = pack2x16float(vec2<f32>(lo, hi));
        let vlo = v_in[mi * kv_dim + h * dh + d]${vBiasTail};
        let vhi = v_in[mi * kv_dim + h * dh + d + 1u]${vBiasTail};
        kv_v[off_u] = pack2x16float(vec2<f32>(vlo, vhi));
      }`
    : /* wgsl */ `
      let off = pos * kv_dim + h * dh + d;
      kv_k[off] = vec_sh[d];
      kv_v[off] = v_in[mi * kv_dim + h * dh + d]${vBiasTail};`;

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
      let o = mi * qg_dim + h * ${qStride} * dh + d4;
      raw4 = vec4<f32>(qg_buf[o], qg_buf[o + 1u], qg_buf[o + 2u], qg_buf[o + 3u]);
    } else {
      let o = mi * kv_dim + h * dh + d4;
      raw4 = vec4<f32>(k_in[o], k_in[o + 1u], k_in[o + 2u], k_in[o + 3u]);
    }
    ss = dot(raw4, raw4);
  } else {
    let d = tstart + (tid - nvec);
    if (d < dh) {
      if (is_q) {
        rawT = qg_buf[mi * qg_dim + h * ${qStride} * dh + d];
      } else {
        rawT = k_in[mi * kv_dim + h * dh + d];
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
      let o = mi * qg_dim + h * dh + d4;
      let b4 = vec4<f32>(aux_w[h * dh + d4], aux_w[h * dh + d4 + 1u], aux_w[h * dh + d4 + 2u], aux_w[h * dh + d4 + 3u]);
      let n4 = vec4<f32>(qg_buf[o], qg_buf[o + 1u], qg_buf[o + 2u], qg_buf[o + 3u]) + b4;
      vec_sh[d4] = n4.x;
      vec_sh[d4 + 1u] = n4.y;
      vec_sh[d4 + 2u] = n4.z;
      vec_sh[d4 + 3u] = n4.w;
    } else {
      let o = mi * kv_dim + h * dh + d4;
      let bo = q_dim + h * dh + d4;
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
        vec_sh[d] = qg_buf[mi * qg_dim + h * dh + d] + aux_w[h * dh + d];
      } else {
        vec_sh[d] = k_in[mi * kv_dim + h * dh + d] + aux_w[q_dim + h * dh + d];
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
  if (params.rope_theta > 0.0) {
    for (var i: u32 = tid; i < dh; i = i + ${wgSize}u) {
      rope_sh[i] = vec_sh[i];
    }
    workgroupBarrier();
    let half_rot = params.n_rot >> 1u;
    if (tid < nvec) {
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let d = d4 + k;
        if (d < params.n_rot) {
          let is_lo = d < half_rot;
          var xp: f32;
          var j: u32;
          if (is_lo) { xp = rope_sh[d + half_rot]; j = d; }
          else { xp = rope_sh[d - half_rot]; j = d - half_rot; }
          let xd = rope_sh[d];
          let ang = f32(pos) * pow(params.rope_theta, -2.0 * f32(j) / f32(params.n_rot));
          let c = cos(ang);
          let s = sin(ang);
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
          var j: u32;
          if (is_lo) { xp = rope_sh[d + half_rot]; j = d; }
          else { xp = rope_sh[d - half_rot]; j = d - half_rot; }
          let xd = rope_sh[d];
          let ang = f32(pos) * pow(params.rope_theta, -2.0 * f32(j) / f32(params.n_rot));
          let c = cos(ang);
          let s = sin(ang);
          if (is_lo) { vec_sh[d] = xd * c - xp * s; }
          else { vec_sh[d] = xp * s + xd * c; }
        }
      }
    }
    workgroupBarrier();
  }
`
    : /* wgsl */ `  // 2. Interleaved RoPE on pairs (2*pair, 2*pair+1). The vec4 fast path rotates
  //    two adjacent pairs per lane; the n_rot boundary and dh tail fall back to
  //    per-column scalar rotation reading the normalized vec_sh staging buffer.
  if (tid < nvec) {
    if (params.rope_theta > 0.0) {
      if (d4 + 3u < params.n_rot) {
        let p0 = d4 >> 1u;
        let a0 = f32(pos) * pow(params.rope_theta, -2.0 * f32(p0) / f32(params.n_rot));
        let c0 = cos(a0);
        let s0 = sin(a0);
        let p1 = p0 + 1u;
        let a1 = f32(pos) * pow(params.rope_theta, -2.0 * f32(p1) / f32(params.n_rot));
        let c1 = cos(a1);
        let s1 = sin(a1);
        let x0 = vec_sh[d4];
        let x1 = vec_sh[d4 + 1u];
        let x2 = vec_sh[d4 + 2u];
        let x3 = vec_sh[d4 + 3u];
        vec_sh[d4] = x0 * c0 - x1 * s0;
        vec_sh[d4 + 1u] = x0 * s0 + x1 * c0;
        vec_sh[d4 + 2u] = x2 * c1 - x3 * s1;
        vec_sh[d4 + 3u] = x2 * s1 + x3 * c1;
      } else {
        // Partial group: rotate only d < n_rot, reading the unmodified
        // normalized values into a temp before any store so adjacent pairs in
        // the same vec4 never observe a half-rotated neighbour.
        var tmp: array<f32, 4>;
        tmp[0] = vec_sh[d4];
        tmp[1] = vec_sh[d4 + 1u];
        tmp[2] = vec_sh[d4 + 2u];
        tmp[3] = vec_sh[d4 + 3u];
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
          let d = d4 + k;
          if (d < params.n_rot) {
            let pair = d >> 1u;
            let ang = f32(pos) * pow(params.rope_theta, -2.0 * f32(pair) / f32(params.n_rot));
            let c = cos(ang);
            let s = sin(ang);
            let x1 = vec_sh[pair * 2u];
            let x2 = vec_sh[pair * 2u + 1u];
            tmp[k] = select(x1 * s + x2 * c, x1 * c - x2 * s, (d & 1u) == 0u);
          }
        }
        vec_sh[d4] = tmp[0];
        vec_sh[d4 + 1u] = tmp[1];
        vec_sh[d4 + 2u] = tmp[2];
        vec_sh[d4 + 3u] = tmp[3];
      }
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
      if (k < tlen && d < params.n_rot && params.rope_theta > 0.0) {
        let pair = d >> 1u;
        let ang = f32(pos) * pow(params.rope_theta, -2.0 * f32(pair) / f32(params.n_rot));
        let c = cos(ang);
        let s = sin(ang);
        let x1 = vec_sh[pair * 2u];
        let x2 = vec_sh[pair * 2u + 1u];
        ttmp[k] = select(x1 * s + x2 * c, x1 * c - x2 * s, (d & 1u) == 0u);
      }
    }
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
      if (k < tlen) { vec_sh[tstart + k] = ttmp[k]; }
    }
  }
  workgroupBarrier();
`;

  return /* wgsl */ `${enable}
struct FullPrepParams {
  n_head: u32,
  n_kv_head: u32,
  dh: u32,
  n_rot: u32,
  base_pos: u32,
  max_ctx: u32,
  rope_theta: f32,
  eps: f32,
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

@compute @workgroup_size(${wgSize}, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>${sgParams},
) {
  let w = wid.x;
  let mi = wid.y;
  let pos = params.base_pos + mi;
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

${step1}
${step2}
  // 3. Write q_out / KV. q is dense vec4; KV is either packed f16 pairs or f32.
  if (tid < nvec) {
    if (is_q) {
      let o = mi * q_dim + h * dh + d4;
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
        q_out[mi * q_dim + h * dh + d] = vec_sh[d];
      } else {
        ${kvWriteTail}
      }
    }
  }
}
`;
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
  // Optional 1D-safe subgroup reduction: when a single subgroup spans the whole
  // workgroup (subgroupSize == wgSize) subgroupAdd folds Q.K across every lane
  // and broadcasts the sum, so the KV scan runs with zero barriers per position.
  const useSg = opts.subgroups === true && Number(opts.subgroupSize) === wgSize;
  const enable = emitEnableDirectives(useSg, false);
  const kvType = packKv ? 'array<u32>' : 'array<f32>';
  // Each lane owns four contiguous head-dim columns. Packed KV stores two f16
  // values per u32 word, so a vec4 spans two words (w0 holds columns c0,c0+1).
  const kLoad = packKv
    ? /* wgsl */ `let w0 = unpack2x16float(kv_k[base >> 1u]);
      let w1 = unpack2x16float(kv_k[(base >> 1u) + 1u]);
      k4 = vec4<f32>(w0.x, w0.y, w1.x, w1.y);`
    : /* wgsl */ `k4 = vec4<f32>(kv_k[base], kv_k[base + 1u], kv_k[base + 2u], kv_k[base + 3u]);`;
  const vLoad = packKv
    ? /* wgsl */ `let u0 = unpack2x16float(kv_v[base >> 1u]);
      let u1 = unpack2x16float(kv_v[(base >> 1u) + 1u]);
      v4 = vec4<f32>(u0.x, u0.y, u1.x, u1.y);`
    : /* wgsl */ `v4 = vec4<f32>(kv_v[base], kv_v[base + 1u], kv_v[base + 2u], kv_v[base + 3u]);`;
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
    ? /* wgsl */ `    let gbase = mi * qg_dim + h * 2u * dh + dh + c0;
    let gate4 = vec4<f32>(
      sigmoid(qg_buf[gbase]), sigmoid(qg_buf[gbase + 1u]),
      sigmoid(qg_buf[gbase + 2u]), sigmoid(qg_buf[gbase + 3u]),
    );
    let y4 = acc * inv_p * gate4;`
    : /* wgsl */ `    let y4 = acc * inv_p;`;
  return /* wgsl */ `${enable}
${WGSL_MATH}
struct FullAttnParams {
  n_head: u32,
  n_kv_head: u32,
  dh: u32,
  base_pos: u32,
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
  let qbase = mi * q_dim + h * dh + c0;

  // Q stays register-resident across the whole KV scan (no shared re-read).
  var q4 = vec4<f32>(0.0);
  if (is_active) {
    q4 = vec4<f32>(
      q_buf[qbase], q_buf[qbase + 1u], q_buf[qbase + 2u], q_buf[qbase + 3u],
    );
  }

  // Single-pass online softmax: running max, running denominator, running V acc.
  // No per-position score scratch and no multi-pass KV re-reads.
  var max_s: f32 = -1e30;
  var sum_p: f32 = 0.0;
  var acc = vec4<f32>(0.0);
  let t_len = pos + 1u;

  for (var t: u32 = 0u; t < t_len; t = t + 1u) {
    let base = t * kv_dim + kvh * dh + c0;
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
    att_out[obase] = y4.x;
    att_out[obase + 1u] = y4.y;
    att_out[obase + 2u] = y4.z;
    att_out[obase + 3u] = y4.w;
  }
}
`;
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
  const kvType = packKv ? 'array<u32>' : 'array<f32>';
  const kLoad = packKv
    ? /* wgsl */ `let w0 = unpack2x16float(kv_k[base >> 1u]);
      let w1 = unpack2x16float(kv_k[(base >> 1u) + 1u]);
      k4 = vec4<f32>(w0.x, w0.y, w1.x, w1.y);`
    : /* wgsl */ `k4 = vec4<f32>(kv_k[base], kv_k[base + 1u], kv_k[base + 2u], kv_k[base + 3u]);`;
  const vLoad = packKv
    ? /* wgsl */ `let u0 = unpack2x16float(kv_v[base >> 1u]);
      let u1 = unpack2x16float(kv_v[(base >> 1u) + 1u]);
      v4 = vec4<f32>(u0.x, u0.y, u1.x, u1.y);`
    : /* wgsl */ `v4 = vec4<f32>(kv_v[base], kv_v[base + 1u], kv_v[base + 2u], kv_v[base + 3u]);`;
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
    ? /* wgsl */ `      let gbase = mi * qg_dim + h * 2u * dh + dh + c0;
      let gate4 = vec4<f32>(
        sigmoid(qg_buf[gbase]), sigmoid(qg_buf[gbase + 1u]),
        sigmoid(qg_buf[gbase + 2u]), sigmoid(qg_buf[gbase + 3u]),
      );
      let y4 = acc[mi] * inv_p * gate4;`
    : /* wgsl */ `      let y4 = acc[mi] * inv_p;`;
  const reduceScore = useSg
    ? /* wgsl */ `      // Single-subgroup reduction: every lane folds its vec4 partial and the
      // sum is broadcast, so all M queries share zero-barrier KV steps.
      let score = subgroupAdd(select(0.0, partial, is_active)) * scale;`
    : /* wgsl */ `      red[j] = select(0.0, partial, is_active);
      workgroupBarrier();
      for (var s: u32 = ${redHalf}u; s > 0u; s = s >> 1u) {
        if (j < s) { red[j] = red[j] + red[j + s]; }
        workgroupBarrier();
      }
      let score = red[0] * scale;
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
      let qbase = mi * q_dim + h * dh + c0;
      qreg[mi] = vec4<f32>(
        q_buf[qbase], q_buf[qbase + 1u], q_buf[qbase + 2u], q_buf[qbase + 3u],
      );
    }
    acc[mi] = vec4<f32>(0.0);
    max_s[mi] = -1e30;
    sum_p[mi] = 0.0;
  }

  // One KV scan: load k/v once per position, then apply to every causal query.
  for (var t: u32 = 0u; t < t_end; t = t + 1u) {
    let base = t * kv_dim + kvh * dh + c0;
    var k4 = vec4<f32>(0.0);
    var v4 = vec4<f32>(0.0);
    if (is_active) {
      ${kLoad}
      ${vLoad}
    }
    for (var mi: u32 = 0u; mi < m; mi = mi + 1u) {
      let partial = dot(qreg[mi], k4);
${reduceScore}
      // Causal mask: query slot mi only attends t <= base_pos + mi. The guard is
      // uniform (no lane divergence) and masks the weight rather than skipping
      // the reduction.
      let q_ok = t <= base_pos + mi;
      let sc = select(-1e30, score, q_ok);
      let new_max = max(max_s[mi], sc);
      let corr = exp(max_s[mi] - new_max);
      let w = select(0.0, exp(sc - new_max), q_ok);
      sum_p[mi] = sum_p[mi] * corr + w;
      acc[mi] = acc[mi] * corr + w * v4;
      max_s[mi] = new_max;
    }
  }

  if (is_active) {
    for (var mi: u32 = 0u; mi < m; mi = mi + 1u) {
      let inv_p = select(0.0, 1.0 / sum_p[mi], sum_p[mi] > 0.0);
${outEpilogue}
      let obase = mi * q_dim + h * dh + c0;
      att_out[obase] = y4.x;
      att_out[obase + 1u] = y4.y;
      att_out[obase + 2u] = y4.z;
      att_out[obase + 3u] = y4.w;
    }
  }
}
`;
}

// ---- 7. SwiGLU, Residual Add, Abliteration + RMS + Hidden Capture --------------

const WGSL_SWIGLU = /* wgsl */ `
${WGSL_MATH}
struct VecParams { n: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<storage, read_write> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<uniform> params: VecParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < params.n) {
    gate[i] = silu(gate[i]) * up[i];
  }
}
`;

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
  let i = gid.x;
  if (i < params.n * batch.m) {
    let ctrl = controls[params.layer];
    let scale = select(ctrl.x, ctrl.y, params.is_ffn != 0u);
    x_buf[i] = x_buf[i] + scale * delta_buf[i];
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

  // 1. Residual 2 (needle ffn_scale) folded straight into x_buf.
  for (var i: u32 = tid; i < n; i = i + 256u) {
    x_buf[base + i] = x_buf[base + i] + scale * delta_buf[base + i];
  }
  workgroupBarrier();

  // 2. Contrastive refusal-direction abliteration projection removal.
  if (flags.refusal_ready != 0u) {
    var dot: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
      dot = dot + x_buf[base + i] * refusal_dirs[r_base + i];
    }
    red[tid] = dot;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
      if (tid < s) { red[tid] = red[tid] + red[tid + s]; }
      workgroupBarrier();
    }
    let ablit = ctrl.z;
    if (ablit > 0.0) {
      let coef = ablit * red[0];
      for (var i: u32 = tid; i < n; i = i + 256u) {
        x_buf[base + i] = x_buf[base + i] - coef * refusal_dirs[r_base + i];
      }
    }
    workgroupBarrier();
  }

  // 3. Layer RMS telemetry (+ hidden capture) only for the final token of the
  //    chunk: earlier prefill tokens never surface their RMS.
  if (is_last) {
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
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
// bit-for-bit identical (the scale is read from the same controls vec4). The
// RMS reduction reads back the values this same lane wrote, so no extra barrier
// beyond the tree reduction is needed.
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
    ss = ss + dot(r4, r4);
  }
  for (var i: u32 = (nvec << 2u) + tid; i < n; i = i + 256u) {
    let v = x_buf[base + i] + scale * delta_buf[base + i];
    x_buf[base + i] = v;
    ss = ss + v * v;
  }
${emitFullReduce('ss', useSg, 'red')}
  let inv = inverseSqrt(red[0] / f32(n) + params.eps);
  for (var v: u32 = tid; v < nvec; v = v + 256u) {
    let i = v << 2u;
    let x4 = vec4<f32>(
      x_buf[base + i], x_buf[base + i + 1u],
      x_buf[base + i + 2u], x_buf[base + i + 3u]);
    let w4 = vec4<f32>(
      w_norm[i], w_norm[i + 1u], w_norm[i + 2u], w_norm[i + 3u]);
    let y4 = x4 * inv * w4;
    xn_buf[base + i] = y4.x;
    xn_buf[base + i + 1u] = y4.y;
    xn_buf[base + i + 2u] = y4.z;
    xn_buf[base + i + 3u] = y4.w;
  }
  for (var i: u32 = (nvec << 2u) + tid; i < n; i = i + 256u) {
    xn_buf[base + i] = x_buf[base + i] * inv * w_norm[i];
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

// Compact token bitmap for the fused lm_head repeat penalty. Clearing the bitmap
// (one clearBuffer per decode token, ~31 KiB for a 248k vocab) and atomicOr-ing a
// single bit per history token dedupes history exactly like the baseline
// WGSL_REPEAT_PENALTY first-index-wins scan, but the lm_head shader can then test
// membership with one bit read per output row instead of materialising logits.
const WGSL_PENALTY_MAP = /* wgsl */ `
struct PMapParams {
  hist_len: u32,
  vocab_size: u32,
  _p0: u32,
  _p1: u32,
}
@group(0) @binding(0) var<storage, read_write> bitmap: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read> history: array<u32>;
@group(0) @binding(2) var<uniform> params: PMapParams;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.hist_len) { return; }
  let tok = history[i];
  if (tok < params.vocab_size) {
    atomicOr(&bitmap[tok >> 5u], 1u << (tok & 31u));
  }
}
`;

// Final reduction over the compact lm_head candidate buffer (2 candidates per
// lm_head workgroup). Each of the 256 groups scans a contiguous slice of the
// candidate array and keeps its top-2, yielding the 512 telemetry candidates.
// This replaces the full 248,320-logit strided scan with a ~60k-candidate scan.
const WGSL_TOPK_CAND = /* wgsl */ `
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
  let chunk = (params.vocab_size + params.num_groups - 1u) / params.num_groups;
  let start = g * chunk;
  let end = min(start + chunk, params.vocab_size);
  var best1_v: f32 = -1e30;
  var best1_i: u32 = 0u;
  var best2_v: f32 = -1e30;
  var best2_i: u32 = 0u;

  for (var idx: u32 = start + tid; idx < end; idx = idx + 256u) {
    let v = cand_vals[idx];
    let id = cand_ids[idx];
    if (v > best1_v) {
      best2_v = best1_v;
      best2_i = best1_i;
      best1_v = v;
      best1_i = id;
    } else if (v > best2_v) {
      best2_v = v;
      best2_i = id;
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
    full_attn_batch: buildFullAttnBatchWgsl(true),
    full_attn_batch_f32kv: buildFullAttnBatchWgsl(false),
    full_attn_batch_dh128: buildFullAttnBatchWgsl(true, { dh: 128 }),
    full_attn_batch_dh256: buildFullAttnBatchWgsl(true, { dh: 256 }),
    full_attn_batch_dh128_sg32: buildFullAttnBatchWgsl(true, { dh: 128, subgroups: true, subgroupSize: 32 }),
    full_attn_batch_nogate: buildFullAttnBatchWgsl(true, { hasAttnGate: false }),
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
    res_post: WGSL_RESIDUAL_POST,
    post_layer: buildPostLayerWgsl(),
    post_layer_sg32: buildPostLayerWgsl({ subgroups: true, subgroupSize: 32 }),
    post_layer_sg64: buildPostLayerWgsl({ subgroups: true, subgroupSize: 64 }),
    rep_penalty: WGSL_REPEAT_PENALTY,
    topk: WGSL_TOPK_REDUCE,
    penalty_map: WGSL_PENALTY_MAP,
    topk_cand: WGSL_TOPK_CAND,
    lm_head_q4k: buildLmHeadWgsl('q4k'),
    lm_head_q5k: buildLmHeadWgsl('q5k'),
    lm_head_q6k: buildLmHeadWgsl('q6k'),
    lm_head_q8_0: buildLmHeadWgsl('q8_0'),
    lm_head_f32: buildLmHeadWgsl('f32'),
    lm_head_q4k_sg32: buildLmHeadWgsl('q4k', { subgroups: true, subgroupSize: 32 }),
  };
}

// ---- JS Sampler over GPU Top-512 Candidates -----------------------------------

function createRng(seed) {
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

export function sampleTopCandidates(ids, vals, temperature, topK, topP, rng) {
  const n = ids.length;
  if (n === 0) return 0;
  // Greedy fast path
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
  const cands = [];
  for (let i = 0; i < n; i++) {
    if (Number.isFinite(vals[i]) && vals[i] > -1e20) {
      cands.push({ id: ids[i], v: vals[i] });
    }
  }
  if (!cands.length) return 0;
  cands.sort((a, b) => b.v - a.v);
  const k = Math.min(cands.length, Math.max(1, topK || 32));
  const slice = cands.slice(0, k);
  const maxV = slice[0].v;
  const invT = 1 / temperature;
  let sum = 0;
  for (const c of slice) {
    c.p = Math.exp((c.v - maxV) * invT);
    sum += c.p;
  }
  for (const c of slice) c.p /= sum;
  // Nucleus top-p cutoff
  let cum = 0;
  let cut = slice.length;
  for (let i = 0; i < slice.length; i++) {
    cum += slice[i].p;
    if (cum >= (topP || 0.9)) {
      cut = i + 1;
      break;
    }
  }
  const topSlice = slice.slice(0, cut);
  let pSum = 0;
  for (const c of topSlice) pSum += c.p;
  let r = rng() * pSum;
  for (const c of topSlice) {
    r -= c.p;
    if (r <= 0) return c.id;
  }
  return topSlice[topSlice.length - 1].id;
}

// ---- Deterministic prompt-lookup / n-gram drafter (task 6090) -----------------
// Zero-parameter speculative drafter: find the most recent occurrence of the
// history tail (trying the longest n-gram first) and return the tokens that
// followed it. The match must END before the tail starts, so the draft never
// trivially replays the tail itself. Pure and deterministic: identical history
// always yields the identical draft, with zero model weights and no RNG.
//   history  : token id array (prompt + already emitted tokens)
//   maxDraft : hard cap on returned tokens (default 3)
//   nMin     : shortest suffix n-gram to consider (default 2)
//   nMax     : longest suffix n-gram to consider (default 3)
export function proposeNgramDraft(history, maxDraft = 3, nMin = 2, nMax = 3) {
  const n = history ? history.length : 0;
  const cap = Math.max(0, Math.trunc(maxDraft));
  if (n < 2 || cap === 0) return [];
  const lo = Math.max(1, Math.trunc(nMin));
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
    this.reset();
  }

  reset() {
    this.written = 0;
    this.windowStart = 0;
  }

  plan(total) {
    const maxCtx = this.maxCtx;
    if (!(total > 0)) return { mode: 'none', histStart: 0, count: 0, bufferOffset: 0, histLen: 0 };
    const histLen = Math.min(total, maxCtx);
    const windowStart = total - histLen;
    // Window moved (wrap past max_ctx) or the buffer is stale/empty: rewrite.
    if (windowStart !== this.windowStart || this.written > histLen || this.written === 0) {
      this.written = histLen;
      this.windowStart = windowStart;
      return { mode: 'full', histStart: windowStart, count: histLen, bufferOffset: 0, histLen };
    }
    if (this.written < histLen) {
      const count = histLen - this.written;
      const bufferOffset = this.written;
      const histStart = windowStart + this.written;
      this.written = histLen;
      return { mode: 'append', histStart, count, bufferOffset, histLen };
    }
    return { mode: 'none', histStart: windowStart + this.written, count: 0, bufferOffset: this.written, histLen };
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

// Final contiguous-group top-2 reduction over a candidate buffer. Mirrors
// WGSL_TOPK_CAND (numGroups * 2 outputs, empty groups stay -1e30 / id 0).
export function jsFinalTopk(candIds, candVals, numGroups = 256) {
  const n = candIds.length;
  const outIds = new Uint32Array(numGroups * 2);
  const outVals = new Float32Array(numGroups * 2).fill(-1e30);
  const chunk = Math.max(1, Math.ceil(n / numGroups));
  for (let g = 0; g < numGroups; g++) {
    const s = g * chunk;
    const e = Math.min(s + chunk, n);
    let b1v = -1e30, b1i = 0, b2v = -1e30, b2i = 0;
    for (let i = s; i < e; i++) {
      const v = candVals[i];
      const id = candIds[i];
      if (v > b1v) {
        b2v = b1v; b2i = b1i; b1v = v; b1i = id;
      } else if (v > b2v) {
        b2v = v; b2i = id;
      }
    }
    outIds[g * 2] = b1i;
    outVals[g * 2] = b1v;
    outIds[g * 2 + 1] = b2i;
    outVals[g * 2 + 1] = b2v;
  }
  return { ids: outIds, vals: outVals };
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

// ---- WebGPU Engine Factory ----------------------------------------------------

function pad4(n) {
  return (n + 3) & ~3;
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
  return buf;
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

export async function createWebGpuEngine(wasm, manifest, onProgress, options = {}) {
  const disableScratchAliasing = !!(options && options.disableScratchAliasing);
  // Portable-browser safety switches. Task 6105 moved MatVec / lm_head onto 1D
  // workgroups with a runtime sg_size guard, but the shipping worker keeps both
  // paths disabled until the 1D reductions are verified on real Chrome 159 /
  // D3D12 / Vulkan / Metal hardware. Defaults stay false so the unit tests still
  // exercise the subgroup / shader-f16 code paths.
  const disableSubgroups = !!(options && options.disableSubgroups);
  const disableShaderF16 = !!(options && options.disableShaderF16);
  const probe = await probeWebGpuSupport();
  if (!probe.available) {
    throw new Error('WebGPU unavailable: ' + probe.reason);
  }
  const adapter = probe.adapter;
  const maxStorage = Math.min(adapter.limits.maxStorageBufferBindingSize || 134217728, 268435456);
  const maxBuf = Math.min(adapter.limits.maxBufferSize || 268435456, 536870912);
  // Storage-buffer binding offsets must be a multiple of this (default 256 B).
  const minAlign = adapter.limits.minStorageBufferOffsetAlignment || 256;
  const requiredLimits = {
    maxStorageBufferBindingSize: Math.max(128 * 1024 * 1024, maxStorage),
    maxBufferSize: Math.max(256 * 1024 * 1024, maxBuf),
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
  const deviceHasFeature = (name) =>
    !!(device.features && typeof device.features.has === 'function' && device.features.has(name));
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
  let deviceLostReason = '';
  // Set by destroy() on model switch so any in-flight generate() fails closed
  // instead of touching released GPU buffers.
  let destroyed = false;
  let rejectLostWaiters = null;
  const deviceLostAbort = new Promise((_, reject) => {
    rejectLostWaiters = reject;
  });
  // Prevent unhandled rejection when no mapAsync/wait is actively racing against it.
  deviceLostAbort.catch(() => {});
  if (device.lost && typeof device.lost.then === 'function') {
    device.lost.then((info) => {
      deviceLost = true;
      deviceLostReason = (info && info.message) || (info && info.reason) || 'device lost';
      if (rejectLostWaiters) rejectLostWaiters(new Error(`WebGPU device lost (${deviceLostReason})`));
    });
  }

  // Safely map a MAP_READ staging buffer while racing against `device.lost` /
  // `destroy()` so mobile Safari WebGPU can never hang forever on a lost context.
  async function mapBufferForRead(buf) {
    if (deviceLost || destroyed) {
      throw new Error(`WebGPU device lost${deviceLostReason ? ` (${deviceLostReason})` : ''}`);
    }
    await Promise.race([buf.mapAsync(GPUMapMode.READ), deviceLostAbort]);
    if (deviceLost || destroyed) {
      try { buf.unmap(); } catch (_) {}
      throw new Error(`WebGPU device lost${deviceLostReason ? ` (${deviceLostReason})` : ''}`);
    }
  }

  // Optional GPU queue pacing between prefill chunks so mobile Metal / Vulkan
  // drivers never accumulate 20+ simultaneous full-model command buffers or trip
  // per-submission GPU watchdog timers on multi-turn conversations.
  const prefillPaceChunks =
    Number.isFinite(Number(options.prefillPaceChunks)) && Number(options.prefillPaceChunks) >= 1
      ? Math.trunc(Number(options.prefillPaceChunks))
      : 2;
  async function flushGpuQueue() {
    if (deviceLost || destroyed) {
      throw new Error(`WebGPU device lost${deviceLostReason ? ` (${deviceLostReason})` : ''}`);
    }
    if (device.queue && typeof device.queue.onSubmittedWorkDone === 'function') {
      await Promise.race([device.queue.onSubmittedWorkDone(), deviceLostAbort]);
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
  const TOPK_GROUPS = 256;
  const TOPK_TOTAL = TOPK_GROUPS * 2; // 512 candidates
  // BATCH_CAP is chosen below from the adapter's real memory limits once the
  // per-layer fusion plans are known (see the allocation audit).
  // vec4 GDN state path needs a 16-byte-aligned inner dv dimension; otherwise the
  // scalar fallback shader keeps arbitrary ssm_dv correct.
  const gdnVec4 = cfg.ssm_dv % 4 === 0;
  const gdnStepWgsl = gdnVec4 ? buildGdnStepWgsl(normOpts) : WGSL_GDN_STEP_SCALAR;
  // Depthwise conv1d vectorizes four contiguous channels when QKV_DIM is
  // 4-aligned, else keeps the scalar-per-channel shader.
  const gdnConvVec4 = QKV_DIM % 4 === 0;
  const gdnConvWgsl = buildGdnConvWgsl({ vec4: gdnConvVec4 });

  const dataPtr = wasm.denno_model_data_ptr();
  // Total resident weight bytes actually allocated on the GPU (weight tensors,
  // packed projection buffers, norm/conv/ssm constants). Reported by
  // getPerfSummary so VRAM regressions are visible without a real device.
  let weightBytesTotal = 0;
  const trackWeight = (buf) => {
    weightBytesTotal += buf && typeof buf.size === 'number' ? buf.size : 0;
    return buf;
  };

  function uploadBytes(srcOffset, byteLen) {
    return trackWeight(uploadBytesFromMemory(device, wasm.memory.buffer, dataPtr + srcOffset, byteLen));
  }

  function uploadF32FromWasmPtr(ptr, count) {
    const byteLen = count * 4;
    const buf = device.createBuffer({
      size: Math.max(16, pad4(byteLen)),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const src = new Float32Array(wasm.memory.buffer, ptr, count);
    device.queue.writeBuffer(buf, 0, src);
    return trackWeight(buf);
  }

  function createZeroStorage(byteLen, extraUsage = 0) {
    return device.createBuffer({
      size: Math.max(16, pad4(byteLen)),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extraUsage,
    });
  }

  function createUniformU32(u32s) {
    const buf = device.createBuffer({
      size: Math.max(16, pad4(u32s.byteLength)),
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buf, 0, u32s);
    return buf;
  }

  // Compile all WGSL compute pipelines asynchronously with strict validation!
  if (onProgress) onProgress('gpu_compile', 0, 1);
  // On pipeline-creation failure, pull the module's compilation messages so the
  // thrown error carries exact WGSL L<line>:<col> diagnostics instead of the
  // opaque "pipeline creation failed" text.
  const mkPipe = async (code, label) => {
    const module = device.createShaderModule({ label, code });
    try {
      return await device.createComputePipelineAsync({
        label,
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
    } catch (err) {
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
      throw wrapped;
    }
  };

  // Kick every compute pipeline off *before* allocating the scratch/state
  // buffers below, so driver-side shader compilation runs concurrently with the
  // CPU-side createBuffer + uniform-staging work instead of serialising after
  // it. The promise is joined just before the first bind group is built.
  const corePipesPromise = Promise.all([
    mkPipe(buildMatmulWgsl('q4k', mmOpts), 'mm_q4k'),
    mkPipe(buildMatmulWgsl('q5k', mmOpts), 'mm_q5k'),
    mkPipe(buildMatmulWgsl('q6k', mmOpts), 'mm_q6k'),
    mkPipe(buildMatmulWgsl('q8_0', mmOpts), 'mm_q8_0'),
    mkPipe(buildMatmulWgsl('f32', mmOpts), 'mm_f32'),
    mkPipe(buildRmsNormWgsl(normOpts), 'rmsnorm'),
    mkPipe(gdnConvWgsl, 'gdn_conv'),
    mkPipe(gdnStepWgsl, 'gdn_step'),
    mkPipe(buildFullPrepWgsl(true, { ...normOpts, hasAttnGate, hasQkNorm, ropeNeox, dh: cfg.head_dim }), 'full_prep'),
    mkPipe(buildFullAttnWgsl(true, { hasAttnGate, dh: cfg.head_dim, ...normOpts }), 'full_attn'),
    mkPipe(buildFullAttnBatchWgsl(true, { hasAttnGate, dh: cfg.head_dim, ...normOpts }), 'full_attn_batch'),
    mkPipe(WGSL_SWIGLU, 'swiglu'),
    mkPipe(buildResAddRmsNormWgsl(normOpts), 'res_add_norm'),
    mkPipe(WGSL_RESIDUAL_POST, 'res_post'),
    mkPipe(WGSL_REPEAT_PENALTY, 'rep_penalty'),
    mkPipe(WGSL_TOPK_REDUCE, 'topk'),
    mkPipe(buildFusedSwiGLUWgsl('q4k', mmOpts), 'fused_swiglu_q4k'),
    mkPipe(buildFusedSwiGLUWgsl('q5k', mmOpts), 'fused_swiglu_q5k'),
    mkPipe(buildFusedSwiGLUWgsl('q6k', mmOpts), 'fused_swiglu_q6k'),
    mkPipe(buildFusedSwiGLUWgsl('q8_0', mmOpts), 'fused_swiglu_q8_0'),
    mkPipe(buildFusedSwiGLUWgsl('f32', mmOpts), 'fused_swiglu_f32'),
    mkPipe(buildPackedMatmulWgsl('q4k', mmOpts), 'packed_mm_q4k'),
    mkPipe(buildPackedMatmulWgsl('q5k', mmOpts), 'packed_mm_q5k'),
    mkPipe(buildPackedMatmulWgsl('q6k', mmOpts), 'packed_mm_q6k'),
    mkPipe(buildPackedMatmulWgsl('q8_0', mmOpts), 'packed_mm_q8_0'),
    mkPipe(buildPackedMatmulWgsl('f32', mmOpts), 'packed_mm_f32'),
  ]);

  // Specialised lm_head pipeline (shared-x staging + fused penalty/top-k). Only
  // compiled when the activation width fits the 2048-float workgroup staging
  // buffer and the head quant type is supported; otherwise the generic MatVec
  // path below handles E > 2048 cleanly. Started in the same tick as the core
  // set so it compiles while the scratch buffers below are allocated.
  const fusedLmHead = lmHeadFusedSupported({ E, ty: manifest.lm_head && manifest.lm_head.ty });
  const lmHeadPipesPromise = fusedLmHead
    ? Promise.all([
        mkPipe(buildLmHeadWgsl(TY_KIND[manifest.lm_head.ty] || 'f32', mmOpts), 'lm_head'),
        mkPipe(WGSL_PENALTY_MAP, 'penalty_map'),
        mkPipe(WGSL_TOPK_CAND, 'topk_cand'),
      ])
    : null;
  // If the core pipeline set fails first, the head set is never awaited; attach a
  // no-op catch so its (expected) rejection does not surface as unhandled.
  if (lmHeadPipesPromise) lmHeadPipesPromise.catch(() => {});

  device.pushErrorScope('validation');

  function assertSupportedTy(w, name) {
    if (!pipes.mv[w.ty]) {
      throw new Error(`Unsupported WebGPU quant type ${w.ty} for tensor ${name}`);
    }
  }

  // Single consolidated telemetry buffer: topIds | topVals | layerRms packed into
  // one storage buffer so a whole decode token is read back with 1 copy + 1 map.
  const TELEM_TOPK_BYTES = TOPK_TOTAL * 4;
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
  const maxBatchOpt = Number(options.maxBatchCap);
  if (Number.isFinite(maxBatchOpt) && maxBatchOpt >= 1) {
    BATCH_CAP = Math.min(BATCH_CAP, Math.trunc(maxBatchOpt));
  }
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
    combined: device.createBuffer({
      size: Math.max(16, pad4(TELEM_BYTES)),
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    }),
    capture: device.createBuffer({ size: N_LAYER * E * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
  };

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
  const fullPrepU = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const fullAttnU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  // Batched prefill attention params: n_head, n_kv_head, dh, base_pos, m + padding.
  const fullAttnBatchU = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const repPenU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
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
  };
  tokenViews.fpU32 = new Uint32Array(tokenViews.fpArr);
  tokenViews.fpF32 = new Float32Array(tokenViews.fpArr);
  tokenViews.rpU32 = new Uint32Array(tokenViews.rpArr);
  tokenViews.rpF32 = new Float32Array(tokenViews.rpArr);
  tokenViews.gdnU32 = new Uint32Array(tokenViews.gdnArr);
  tokenViews.gdnF32 = new Float32Array(tokenViews.gdnArr);
  const historyUpload = new HistoryUploader(cfg.max_ctx);
  // Reused readback destinations (no per-token .slice() allocation).
  const telemetryOut = {
    ids: new Uint32Array(TOPK_TOTAL),
    vals: new Float32Array(TOPK_TOTAL),
    rms: new Float32Array(N_LAYER),
  };

  // The shader compilations kicked off above have been running while every
  // scratch/state buffer and uniform was allocated; join them now, before the
  // first bind group (which needs each pipeline's layout) is created.
  const [
    mvQ4k, mvQ5k, mvQ6k, mvQ80, mvF32,
    pRms, pGdnConv, pGdnStep, pFullPrep, pFullAttn, pFullAttnBatch,
    pSwiglu, pResAddNorm, pResPost, pRepPen, pTopk,
    fq4k, fq5k, fq6k, fq80, ff32,
    pkQ4k, pkQ5k, pkQ6k, pkQ80, pkF32,
  ] = await corePipesPromise;

  const fusedPipes = {
    [GGML_Q4_K]: fq4k,
    [GGML_Q5_K]: fq5k,
    [GGML_Q6_K]: fq6k,
    [GGML_Q8_0]: fq80,
    [GGML_F32]: ff32,
  };

  // Packed multi-output projection pipelines, keyed by quant type. Used to fuse
  // the input-sharing qkv+gate+beta+alpha (GDN) and q+k+v (full attention)
  // projections into a single dispatch when they share a quant type.
  const packedPipes = {
    [GGML_Q4_K]: pkQ4k,
    [GGML_Q5_K]: pkQ5k,
    [GGML_Q6_K]: pkQ6k,
    [GGML_Q8_0]: pkQ80,
    [GGML_F32]: pkF32,
  };

  const pipes = {
    mv: {
      [GGML_Q4_K]: mvQ4k,
      [GGML_Q5_K]: mvQ5k,
      [GGML_Q6_K]: mvQ6k,
      [GGML_Q8_0]: mvQ80,
      [GGML_F32]: mvF32,
    },
    rmsnorm: pRms,
    gdnConv: pGdnConv,
    gdnStep: pGdnStep,
    fullPrep: pFullPrep,
    fullAttn: pFullAttn,
    fullAttnBatch: pFullAttnBatch,
    swiglu: pSwiglu,
    resAddNorm: pResAddNorm,
    resPost: pResPost,
    repPenalty: pRepPen,
    topk: pTopk,
  };

  let lmHeadPipe = null;
  let penaltyMapPipe = null;
  let topkCandPipe = null;
  if (fusedLmHead) {
    [lmHeadPipe, penaltyMapPipe, topkCandPipe] = await lmHeadPipesPromise;
  }

  // Helper to pre-build a MatMul dispatch object (weight buffer + static uniform + bindGroup).
  function makeMatvecOp(w, xBuf, yBuf, outOffset = 0, batchBuf = batchU, name = 'w') {
    assertSupportedTy(w, name);
    const wBuf = uploadBytes(w.off, w.bytes);
    const uBuf = createUniformU32(new Uint32Array([w.rows, w.cols, outOffset, 0]));
    const pipe = pipes.mv[w.ty];
    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: wBuf } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: yBuf } },
        { binding: 3, resource: { buffer: uBuf } },
        { binding: 4, resource: { buffer: batchBuf } },
      ],
    });
    return { pipe, bg, wgX: matvecWgCount(w.rows), wBuf };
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
    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: wGateBuf } },
        { binding: 1, resource: { buffer: wUpBuf } },
        { binding: 2, resource: { buffer: xBuf } },
        { binding: 3, resource: { buffer: yBuf } },
        { binding: 4, resource: { buffer: uBuf } },
        { binding: 5, resource: { buffer: batchU } },
      ],
    });
    return { pipe, bg, wgX: Math.ceil(wGate.rows / 8) };
  }

  function makeNormOp(wPtr, xBuf, yBuf) {
    const wBuf = uploadF32FromWasmPtr(wPtr, E);
    const uArr = new ArrayBuffer(16);
    new Uint32Array(uArr)[0] = E;
    new Float32Array(uArr)[1] = cfg.rms_eps;
    const uBuf = createUniformU32(new Uint32Array(uArr));
    const bg = device.createBindGroup({
      layout: pipes.rmsnorm.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: xBuf } },
        { binding: 1, resource: { buffer: wBuf } },
        { binding: 2, resource: { buffer: yBuf } },
        { binding: 3, resource: { buffer: uBuf } },
      ],
    });
    return { pipe: pipes.rmsnorm, bg, wgX: 1 };
  }

  // Packed multi-output projection: concatenates same-quant weight tensors into
  // one GPU buffer and dispatches one matmul writing to aligned sub-ranges of a
  // single contiguous output buffer. `specs` are [{ name, w }] in region order;
  // `plan` is the pure layout from planProjectionFusion().
  function makePackedMatvecOp(specs, plan, xBuf, yBuf, name) {
    const pipe = packedPipes[plan.ty];
    if (!pipe) return null;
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
    const wBuf = trackWeight(device.createBuffer({
      size: Math.max(16, pad4(packed.byteLength)),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }));
    device.queue.writeBuffer(wBuf, 0, packed);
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
    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: wBuf } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: yBuf } },
        { binding: 3, resource: { buffer: uBuf } },
        { binding: 4, resource: { buffer: batchU } },
      ],
    });
    return { pipe, bg, wgX: Math.ceil(plan.rowsTotal / 8), name };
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
    const bg = device.createBindGroup({
      layout: pipes.resAddNorm.getBindGroupLayout(0),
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

  const swigluBg = device.createBindGroup({
    layout: pipes.swiglu.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: scratch.ffnGate } },
      { binding: 1, resource: { buffer: scratch.ffnUp } },
      { binding: 2, resource: { buffer: swigluU } },
    ],
  });

  const repPenBg = device.createBindGroup({
    layout: pipes.repPenalty.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: scratch.logits } },
      { binding: 1, resource: { buffer: scratch.historyBuf } },
      { binding: 2, resource: { buffer: repPenU } },
    ],
  });
  const topkBg = device.createBindGroup({
    layout: pipes.topk.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: scratch.logits } },
      { binding: 1, resource: { buffer: scratch.telemetry, offset: 0, size: TELEM_TOPK_BYTES } },
      { binding: 2, resource: { buffer: scratch.telemetry, offset: TELEM_TOPK_BYTES, size: TELEM_TOPK_BYTES } },
      { binding: 3, resource: { buffer: topkU } },
    ],
  });

  // Upload all 24 layers + state buffers
  const gpuLayers = [];
  const stateBuffersToZero = [];
  // Fusion telemetry counters (reported through engine.capabilities).
  let fusedGdnProjLayers = 0;
  let fusedFullQkvLayers = 0;

  for (let li = 0; li < N_LAYER; li++) {
    if (onProgress && (li % 4 === 0 || li === N_LAYER - 1)) {
      onProgress('gpu_upload', li + 1, N_LAYER + 2);
    }
    const ml = manifest.layers[li];
    const attnNorm = makeNormOp(ml.attn_norm_ptr, scratch.x, scratch.xn);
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
    const ffnDown = makeMatvecOp(ml.ffn_down, scratch.ffnGate, scratch.ffnOut, 0, batchU, `blk.${li}.ffn_down`);

    // Static per-layer fused residual-2 + post uniform (layer index fixed).
    const resPostU = createUniformU32(new Uint32Array([E, li, 1, 0]));
    const resPostBg = device.createBindGroup({
      layout: pipes.resPost.getBindGroupLayout(0),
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
      const out = makeMatvecOp(ml.out, scratch.gdnY, scratch.attnOut, 0, batchU, `blk.${li}.ssm_out`);

      const convW = uploadF32FromWasmPtr(ml.conv1d_ptr, QKV_DIM * cfg.ssm_d_conv);
      // Pack [ssm_a (nv) | ssm_dt (nv) | ssm_norm (dv)] into one buffer (7 storage bindings <= 8!)
      const ssmPacked = new Float32Array(cfg.ssm_nv * 2 + cfg.ssm_dv);
      ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_a_ptr, cfg.ssm_nv), 0);
      ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_dt_ptr, cfg.ssm_nv), cfg.ssm_nv);
      ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_norm_ptr, cfg.ssm_dv), cfg.ssm_nv * 2);
      const ssmConst = trackWeight(device.createBuffer({
        size: Math.max(16, pad4(ssmPacked.byteLength)),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      }));
      device.queue.writeBuffer(ssmConst, 0, ssmPacked);

      const convState = createZeroStorage(QKV_DIM * (cfg.ssm_d_conv - 1) * 4);
      const ssmState = createZeroStorage(cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv * 4);
      stateBuffersToZero.push(convState, ssmState);

      const convBg = device.createBindGroup({
        layout: pipes.gdnConv.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: gdnProj.res.qkv },
          { binding: 1, resource: { buffer: convW } },
          { binding: 2, resource: { buffer: convState } },
          { binding: 3, resource: { buffer: scratch.convOut } },
          { binding: 4, resource: { buffer: convU } },
        ],
      });
      const stepBg = device.createBindGroup({
        layout: pipes.gdnStep.getBindGroupLayout(0),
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

      gpuLayers.push({
        kind: 'gdn',
        attnNorm,
        resAddNorm,
        projOps: gdnProj.ops,
        projDispatchCount: gdnProj.dispatchCount,
        out,
        convBg,
        stepBg,
        // Exact-rollback references for speculative decoding: the live GDN state
        // buffers plus their byte sizes (checkpoint/restore is a raw buffer copy).
        convState,
        ssmState,
        convBytes: QKV_DIM * (cfg.ssm_d_conv - 1) * 4,
        ssmBytes: cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv * 4,
        ffnFusedOp,
        ffnGate,
        ffnUp,
        ffnDown,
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
      const qkNormW = trackWeight(device.createBuffer({
        size: Math.max(16, pad4(auxPacked.byteLength)),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      }));
      device.queue.writeBuffer(qkNormW, 0, auxPacked);

      // Packed f16 KV cache: two columns per u32, halving KV bandwidth + VRAM.
      const KV_PACKED_WORDS = Math.ceil(KV_DIM / 2);
      const kvK = createZeroStorage(cfg.max_ctx * KV_PACKED_WORDS * 4);
      const kvV = createZeroStorage(cfg.max_ctx * KV_PACKED_WORDS * 4);
      stateBuffersToZero.push(kvK, kvV);

      const prepBg = device.createBindGroup({
        layout: pipes.fullPrep.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: fullProj.res.q },
          { binding: 1, resource: fullProj.res.k },
          { binding: 2, resource: fullProj.res.v },
          { binding: 3, resource: { buffer: qkNormW } },
          { binding: 4, resource: { buffer: scratch.q } },
          { binding: 5, resource: { buffer: kvK } },
          { binding: 6, resource: { buffer: kvV } },
          { binding: 7, resource: { buffer: fullPrepU } },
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
        attnEntries.push({ binding: 5, resource: { buffer: fullAttnU } });
      } else {
        attnEntries.push({ binding: 1, resource: { buffer: kvK } });
        attnEntries.push({ binding: 2, resource: { buffer: kvV } });
        attnEntries.push({ binding: 3, resource: { buffer: scratch.att } });
        attnEntries.push({ binding: 4, resource: { buffer: fullAttnU } });
      }
      const attnBg = device.createBindGroup({
        layout: pipes.fullAttn.getBindGroupLayout(0),
        entries: attnEntries,
      });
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
      const attnBatchBg = device.createBindGroup({
        layout: pipes.fullAttnBatch.getBindGroupLayout(0),
        entries: attnBatchEntries,
      });

      gpuLayers.push({
        kind: 'full',
        attnNorm,
        resAddNorm,
        projOps: fullProj.ops,
        projDispatchCount: fullProj.dispatchCount,
        o,
        prepBg,
        attnBg,
        attnBatchBg,
        ffnFusedOp,
        ffnGate,
        ffnUp,
        ffnDown,
        resPostBg,
      });
    }
  }

  // Output norm + lm_head split into K contiguous chunks, each <= min(104 MiB,
  // maxStorageBufferBindingSize). The chunk count adapts to the model: 0.8B
  // (vocab 248320, Q6_K) -> K=2, 2B -> K=4. The fused and generic MatVec paths
  // share one chunk plan so the row ranges and byte sizes always agree.
  if (onProgress) onProgress('gpu_upload', N_LAYER + 1, N_LAYER + 2);
  const outputNorm = makeNormOp(manifest.output_norm_ptr, scratch.logitX, scratch.logitXn);
  const head = manifest.lm_head;
  const rowBytes = head.bytes / head.rows;
  const maxChunkBytes = Math.min(LMHEAD_MAX_CHUNK_BYTES, maxStorage);
  const headChunks = planLmHeadChunks(head.rows, rowBytes, maxChunkBytes);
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
    scratch.penaltyMap = createZeroStorage(Math.ceil(VOCAB / 32) * 4);
    const mkHeadU = (rows, rowBase, candOffset) => {
      const ab = new ArrayBuffer(32);
      const u = new Uint32Array(ab);
      new Float32Array(ab)[4] = 1.0;
      u[0] = rows;
      u[1] = E;
      u[2] = rowBase;
      u[3] = candOffset;
      const buf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buf, 0, u);
      return buf;
    };
    const mkHeadBg = (wBuf, uBuf) =>
      device.createBindGroup({
        layout: lmHeadPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: wBuf } },
          { binding: 1, resource: { buffer: scratch.logitXn } },
          { binding: 2, resource: { buffer: scratch.penaltyMap } },
          { binding: 3, resource: { buffer: scratch.candIds } },
          { binding: 4, resource: { buffer: scratch.candVals } },
          { binding: 5, resource: { buffer: uBuf } },
        ],
      });
    const chunks = headChunks.map((c, i) => {
      const w = uploadBytes(head.off + c.rowStart * rowBytes, c.bytes);
      const u = mkHeadU(c.rows, c.rowStart, candOffsets[i]);
      return { rowStart: c.rowStart, rows: c.rows, wg: chunkWg[i], w, u, bg: mkHeadBg(w, u) };
    });
    const penaltyMapU = createUniformU32(new Uint32Array([0, VOCAB, 0, 0]));
    const penaltyMapBg = device.createBindGroup({
      layout: penaltyMapPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: scratch.penaltyMap } },
        { binding: 1, resource: { buffer: scratch.historyBuf } },
        { binding: 2, resource: { buffer: penaltyMapU } },
      ],
    });
    const topkCandU = createUniformU32(new Uint32Array([candCount, TOPK_GROUPS, 0, 0]));
    const topkCandBg = device.createBindGroup({
      layout: topkCandPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: scratch.candIds } },
        { binding: 1, resource: { buffer: scratch.candVals } },
        { binding: 2, resource: { buffer: scratch.telemetry, offset: 0, size: TELEM_TOPK_BYTES } },
        { binding: 3, resource: { buffer: scratch.telemetry, offset: TELEM_TOPK_BYTES, size: TELEM_TOPK_BYTES } },
        { binding: 4, resource: { buffer: topkCandU } },
      ],
    });
    fusedHead = {
      // Retained weight buffers + per-chunk metadata so speculative verification
      // can run the generic batched MatVec over the SAME lm_head weights (no
      // duplicate VRAM upload).
      chunks,
      candOffsets,
      candCount,
      penaltyMapU,
      penaltyMapBg,
      topkCandBg,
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
  if (onProgress) onProgress('gpu_upload', N_LAYER + 2, N_LAYER + 2);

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
        const conv = device.createBuffer({ size: Math.max(16, cb), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        const ssm = device.createBuffer({ size: Math.max(16, sb), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        ckpt.push({ l, conv, ssm });
        ckptBytes += cb + sb;
      }
      const specBudget = Math.min(maxStorage, maxBuf, 64 * 1024 * 1024);
      if (ckptBytes > specBudget) { specUnavailable = true; return null; }

      // 2. Batched verification scratch. `rows` holds one contiguous padded
      //    logits row per verified position so the standard top-k reduce can run
      //    unchanged; `readback` carries all M top-k blocks + one RMS slice.
      const rowStride = alignUp(VOCAB * 4, 256);
      const verifyXn = createZeroStorage(BATCH_CAP * E * 4);
      const logitsChunks = headChunks.map((c) => createZeroStorage(M * c.rows * 4));
      const rows = createZeroStorage(M * rowStride);
      const telem = createZeroStorage(M * TELEM_TOPK_BYTES);
      const readback = device.createBuffer({
        size: M * TELEM_TOPK_BYTES + N_LAYER * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });

      // 3. Per-position repeat-penalty history (base history + i draft tokens).
      const histBufs = [];
      for (let m = 0; m < M; m++) {
        histBufs.push(device.createBuffer({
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
      // 5. lm_head MatVec over the SAME weight buffers (no duplicate upload).
      const headPipe = pipes.mv[head.ty];
      if (!headPipe) { specUnavailable = true; return null; }
      const wBufs = fusedHead ? fusedHead.chunks.map((c) => c.w) : lmHeadOps.map((op) => op.wBuf);
      if (wBufs.length !== headChunks.length || wBufs.some((b) => !b)) { specUnavailable = true; return null; }
      const mkHead = (wBuf, rowsN, yBuf) => {
        const uBuf = createUniformU32(new Uint32Array([rowsN, E, 0, 0]));
        const bg = device.createBindGroup({
          layout: headPipe.getBindGroupLayout(0),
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
      const mvs = headChunks.map((c, i) => mkHead(wBufs[i], c.rows, logitsChunks[i]));

      // 6. Per-position rep_penalty + top-k bind groups.
      const topkU = createUniformU32(new Uint32Array([VOCAB, TOPK_GROUPS, 0, 0]));
      const rpBgs = [];
      const topkBgs = [];
      for (let m = 0; m < M; m++) {
        rpBgs.push(device.createBindGroup({
          layout: pipes.repPenalty.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: rows, offset: m * rowStride, size: rowStride } },
            { binding: 1, resource: { buffer: histBufs[m] } },
            { binding: 2, resource: { buffer: rpU[m] } },
          ],
        }));
        topkBgs.push(device.createBindGroup({
          layout: pipes.topk.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: rows, offset: m * rowStride, size: rowStride } },
            { binding: 1, resource: { buffer: telem, offset: m * TELEM_TOPK_BYTES, size: TELEM_TOPK_BYTES } },
            { binding: 2, resource: { buffer: telem, offset: m * TELEM_TOPK_BYTES + TELEM_TOPK_BYTES, size: TELEM_TOPK_BYTES } },
            { binding: 3, resource: { buffer: topkU } },
          ],
        }));
      }

      spec = {
        M,
        ckpt,
        verifyXn,
        logitsChunks,
        rows,
        rowStride,
        telem,
        readback,
        histBufs,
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
  function restoreGdnCheckpoint() {
    if (!spec) return;
    const enc = device.createCommandEncoder();
    for (const c of spec.ckpt) {
      enc.copyBufferToBuffer(c.conv, 0, c.l.convState, 0, c.l.convBytes);
      enc.copyBufferToBuffer(c.ssm, 0, c.l.ssmState, 0, c.l.ssmBytes);
    }
    device.queue.submit([enc.finish()]);
  }

  // Single consolidated readback of the M per-position top-k blocks + RMS slice.
  async function readVerifyTelemetry(M) {
    const sp = spec;
    await mapBufferForRead(sp.readback);
    try {
      const ab = sp.readback.getMappedRange();
      const u32 = new Uint32Array(ab);
      const f32 = new Float32Array(ab);
      const per = TELEM_TOPK_BYTES >> 2; // u32/f32 words per position
      for (let m = 0; m < M; m++) {
        sp.ids.set(u32.subarray(m * per, m * per + TOPK_TOTAL), m * TOPK_TOTAL);
        sp.vals.set(f32.subarray(m * per + TOPK_TOTAL, m * per + 2 * TOPK_TOTAL), m * TOPK_TOTAL);
      }
      sp.rms.set(f32.subarray(M * per, M * per + N_LAYER));
    } finally {
      try { sp.readback.unmap(); } catch (_) {}
    }
    return sp;
  }

  // Reusable WASM scratch for embedding lookup (BATCH_CAP rows).
  let embedWasmPtr = wasm.denno_alloc(E * 4);
  const embedAll = new Float32Array(BATCH_CAP * E);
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
    if (!wasm) return;
    const ptr = wasm.denno_alloc(N_LAYER * 4 * 4);
    const n = wasm.denno_read_controls(ptr, N_LAYER);
    const arr = new Float32Array(wasm.memory.buffer, ptr, n * 4);
    device.queue.writeBuffer(scratch.controls, 0, arr);
    // Track the exact controls currently materialized in GPU state.
    currentControls.set(arr.subarray(0, Math.min(arr.length, currentControls.length)));
    wasm.denno_dealloc(ptr, N_LAYER * 4 * 4);
  }

  /**
   * Rebind post-upload WASM companion callbacks (`denno_embed_row`,
   * `denno_decode_token_piece`, `denno_read_controls`) to a freshly
   * instantiated slim `WebAssembly.Instance` so the full-size GGUF
   * `WebAssembly.Memory` can be garbage-collected by the browser / iOS Safari.
   */
  function rebindWasm(newWasm) {
    wasm = newWasm;
    embedWasmPtr = wasm ? wasm.denno_alloc(E * 4) : 0;
    if (wasm) syncControlsFromWasm();
  }

  function syncRefusalDirs(floatArray) {
    device.queue.writeBuffer(scratch.refusalDirs, 0, floatArray);
    refusalCalibrated = true;
  }

  // Initialize default controls (all scales = 1.0, abliterate = 0.0) and verify 0 validation errors!
  syncControlsFromWasm();
  const initValErr = await device.popErrorScope();
  if (initValErr) {
    throw new Error('WebGPU init validation error: ' + initValErr.message);
  }

  function resetState() {
    historyUpload.reset();
    // Any full reset discards the reusable prefix and clears any poisoned flag.
    gpuFedIds.length = 0;
    gpuControlsSig = null;
    prefixCachePoisoned = false;
    const enc = device.createCommandEncoder();
    for (const b of stateBuffersToZero) enc.clearBuffer(b);
    device.queue.submit([enc.finish()]);
  }

  // Forget the reusable prefix without touching GPU state. The next generate()
  // fail-closes to a full reset because gpuFedIds becomes empty.
  function invalidatePrefixCache() {
    gpuFedIds.length = 0;
    gpuControlsSig = null;
  }

  function dispatchOp(pass, op) {
    pass.setPipeline(op.pipe);
    pass.setBindGroup(0, op.bg);
    pass.dispatchWorkgroups(op.wgX);
  }

  // Encode one batched prefill chunk (or a single decode step) into ONE command buffer
  // and submit it with a single queue.submit.
  function encodeChunk(tokens, basePos, opts) {
    const M = tokens.length;
    const needLogits = !!(opts && opts.needLogits);
    const verify = !!(opts && opts.verify);
    const captureFlag = opts && opts.capture ? 1 : 0;
    const history = opts && opts.history ? opts.history : null;
    const repeatPenalty = (opts && opts.repeatPenalty) || 1.12;

    // 1. Dequantize M embedding rows in WASM and upload them as one token-major block.
    for (let m = 0; m < M; m++) {
      wasm.denno_embed_row(tokens[m] >>> 0, embedWasmPtr, E);
      embedAll.set(new Float32Array(wasm.memory.buffer, embedWasmPtr, E), m * E);
    }
    device.queue.writeBuffer(scratch.x, 0, embedAll.subarray(0, M * E));

    // 2. Per-chunk uniforms written in place into pre-allocated views (zero alloc).
    const v = tokenViews;
    v.batch[0] = M;
    device.queue.writeBuffer(batchU, 0, v.batch);
    v.swiglu[0] = M * FF;
    device.queue.writeBuffer(swigluU, 0, v.swiglu);
    v.conv[0] = QKV_DIM;
    v.conv[1] = cfg.ssm_d_conv;
    v.conv[2] = M;
    device.queue.writeBuffer(convU, 0, v.conv);

    v.gdnU32[0] = cfg.ssm_nk;
    v.gdnU32[1] = cfg.ssm_nv;
    v.gdnU32[2] = cfg.ssm_dk;
    v.gdnU32[3] = cfg.ssm_dv;
    v.gdnF32[4] = cfg.rms_eps;
    v.gdnU32[5] = M;
    device.queue.writeBuffer(gdnU, 0, v.gdnU32);

    v.fpU32[0] = cfg.n_head;
    v.fpU32[1] = cfg.n_kv_head;
    v.fpU32[2] = cfg.head_dim;
    v.fpU32[3] = cfg.n_rot;
    v.fpU32[4] = basePos;
    v.fpU32[5] = cfg.max_ctx;
    v.fpF32[6] = cfg.rope_theta;
    v.fpF32[7] = cfg.rms_eps;
    device.queue.writeBuffer(fullPrepU, 0, v.fpU32);
    v.fullAttn[0] = cfg.n_head;
    v.fullAttn[1] = cfg.n_kv_head;
    v.fullAttn[2] = cfg.head_dim;
    v.fullAttn[3] = basePos;
    device.queue.writeBuffer(fullAttnU, 0, v.fullAttn);
    // Batched prefill attention (M > 1): one KV scan per head for all chunk rows.
    if (M > 1) {
      v.fullAttnBatch[0] = cfg.n_head;
      v.fullAttnBatch[1] = cfg.n_kv_head;
      v.fullAttnBatch[2] = cfg.head_dim;
      v.fullAttnBatch[3] = basePos;
      v.fullAttnBatch[4] = M;
      device.queue.writeBuffer(fullAttnBatchU, 0, v.fullAttnBatch);
    }

    const refFlag = refusalCalibrated && !captureFlag ? 1 : 0;
    v.postFlags[0] = refFlag;
    v.postFlags[1] = captureFlag;
    v.postFlags[2] = M;
    v.postFlags[3] = 0;
    device.queue.writeBuffer(postFlagsU, 0, v.postFlags);

    // 3. Repeat-penalty history: upload the prompt ONCE, then append only the new
    //    token(s) at the incremental cursor. A max_ctx wrap triggers a full rewrite.
    let rpPlan = null;
    if (needLogits && history && history.length > 0 && repeatPenalty > 1.001) {
      const plan = historyUpload.plan(history.length);
      rpPlan = plan;
      if (plan.mode === 'full') {
        for (let k = 0; k < plan.count; k++) v.historyDelta[k] = history[plan.histStart + k] >>> 0;
        device.queue.writeBuffer(scratch.historyBuf, 0, v.historyDelta.subarray(0, plan.count));
      } else if (plan.mode === 'append') {
        if (plan.count === 1) {
          v.singleTok[0] = history[plan.histStart] >>> 0;
          device.queue.writeBuffer(scratch.historyBuf, plan.bufferOffset * 4, v.singleTok);
        } else {
          for (let k = 0; k < plan.count; k++) v.historyDelta[k] = history[plan.histStart + k] >>> 0;
          device.queue.writeBuffer(scratch.historyBuf, plan.bufferOffset * 4, v.historyDelta.subarray(0, plan.count));
        }
      }
      v.rpU32[0] = plan.histLen;
      v.rpU32[1] = VOCAB;
      v.rpF32[2] = repeatPenalty;
      device.queue.writeBuffer(repPenU, 0, v.rpU32);
    }

    const enc = device.createCommandEncoder();
    // Optional pre-pass copies (GDN checkpoint, verify-history fan-out). They run
    // in the same submit, ordered before the transformer compute below.
    if (opts && typeof opts.preEncode === 'function') opts.preEncode(enc);
    const pass = enc.beginComputePass();
    const swigluWg = Math.ceil((M * FF) / 256);
    // vec4 conv: each of 64 lanes handles 4 channels -> 256 channels/WG.
    const convWg = gdnConvVec4 ? Math.ceil(QKV_DIM / 256) : Math.ceil(QKV_DIM / 64);

    for (let li = 0; li < N_LAYER; li++) {
      const l = gpuLayers[li];
      // attnNorm tiles one token per workgroup (wid.x == mi), so it MUST be
      // dispatched with M workgroups; dispatchOp would hardcode wgX=1 and leave
      // tokens 1..M-1 unnormalized.
      pass.setPipeline(l.attnNorm.pipe);
      pass.setBindGroup(0, l.attnNorm.bg);
      pass.dispatchWorkgroups(M);

      if (l.kind === 'gdn') {
        // Grouped projection ops: packed groups first, then any single matvecs.
        for (const op of l.projOps) dispatchOp(pass, op);

        // gdnConv -> gdnStep stays two dispatches. A full fusion is only exact
        // when ssm_nv === ssm_nk: gdnStep workgroup h reads q/k channels for
        // kh = h % nk, so when nv > nk several heads share the same q/k channels
        // and their depthwise conv_state ring buffers would be advanced once per
        // sharing head. The L2-norm reduction also needs all dk channels of a
        // head staged before the recurrence, which the per-head workgroup only
        // gets after conv+SiLU completes. Keeping conv separate is therefore
        // required; the win is instead taken inside gdnStep (single-write state).
        pass.setPipeline(pipes.gdnConv);
        pass.setBindGroup(0, l.convBg);
        pass.dispatchWorkgroups(convWg);

        pass.setPipeline(pipes.gdnStep);
        pass.setBindGroup(0, l.stepBg);
        pass.dispatchWorkgroups(cfg.ssm_nv);

        dispatchOp(pass, l.out);
      } else {
        // Grouped projection ops: packed groups first, then any single matvecs.
        for (const op of l.projOps) dispatchOp(pass, op);

        pass.setPipeline(pipes.fullPrep);
        pass.setBindGroup(0, l.prepBg);
        pass.dispatchWorkgroups(cfg.n_head + cfg.n_kv_head, M);

        if (M > 1) {
          // One workgroup per head scans the KV prefix once for every chunk row
          // (KV bandwidth / M vs the per-token decode grid).
          pass.setPipeline(pipes.fullAttnBatch);
          pass.setBindGroup(0, l.attnBatchBg);
          pass.dispatchWorkgroups(cfg.n_head);
        } else {
          pass.setPipeline(pipes.fullAttn);
          pass.setBindGroup(0, l.attnBg);
          pass.dispatchWorkgroups(cfg.n_head, M);
        }

        dispatchOp(pass, l.o);
      }

      // Residual 1 (needle attn_scale) + post-norm fused into one per-token pass.
      pass.setPipeline(pipes.resAddNorm);
      pass.setBindGroup(0, l.resAddNorm.bg);
      pass.dispatchWorkgroups(M);

      // SwiGLU FFN: one fused dispatch (gate+up+swiglu) when possible, else 3 passes.
      if (l.ffnFusedOp) {
        dispatchOp(pass, l.ffnFusedOp);
      } else {
        dispatchOp(pass, l.ffnGate);
        dispatchOp(pass, l.ffnUp);
        pass.setPipeline(pipes.swiglu);
        pass.setBindGroup(0, swigluBg);
        pass.dispatchWorkgroups(swigluWg);
      }
      dispatchOp(pass, l.ffnDown);

      // Fused residual 2 (needle ffn_scale) + refusal abliteration + RMS/capture.
      pass.setPipeline(pipes.resPost);
      pass.setBindGroup(0, l.resPostBg);
      pass.dispatchWorkgroups(M);
    }

    pass.end();

    if (verify) {
      // Batched verification head: RMS-norm every row of scratch.x, run every
      // lm_head weight chunk over all M rows, assemble one padded logits row per
      // position, then run the standard repeat-penalty + top-k kernels per row.
      // Everything lands in one readback with a single mapAsync.
      const sp = spec;
      const histLens = (opts && opts.histLens) || [];
      const usePen = !!(history && history.length > 0 && repeatPenalty > 1.001);
      for (let m = 0; m < M; m++) {
        if (!usePen) continue;
        sp.rpU32[m][0] = Math.max(0, Math.min(cfg.max_ctx, histLens[m] | 0));
        sp.rpF32[m][2] = repeatPenalty;
        device.queue.writeBuffer(sp.rpU[m], 0, sp.rpU32[m]);
      }
      const lp = enc.beginComputePass();
      lp.setPipeline(sp.normOp.pipe);
      lp.setBindGroup(0, sp.normOp.bg);
      lp.dispatchWorkgroups(M);
      for (const mv of sp.mvs) dispatchOp(lp, mv);
      lp.end();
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
      enc.copyBufferToBuffer(sp.telem, 0, sp.readback, 0, M * TELEM_TOPK_BYTES);
      enc.copyBufferToBuffer(scratch.telemetry, TELEM_RMS_OFFSET, sp.readback, M * TELEM_TOPK_BYTES, N_LAYER * 4);
    }

    if (needLogits) {
      // Copy the last token's hidden state into the single-token logits path.
      enc.copyBufferToBuffer(scratch.x, (M - 1) * E * 4, scratch.logitX, 0, E * 4);
      if (fusedHead) {
        // Fused path: no 993 KiB logits tensor. Rebuild the compact penalty
        // bitmap (cleared first), let lm_head emit per-workgroup top-2
        // candidates with the penalty already folded in, then a tiny final
        // reduce over ~60k candidates -> 512 telemetry entries.
        const pen = rpPlan ? repeatPenalty : 1.0;
        const hLen = rpPlan ? rpPlan.histLen : 0;
        enc.clearBuffer(scratch.penaltyMap);
        if (hLen > 0) {
          v.rpU32[0] = hLen;
          v.rpU32[1] = VOCAB;
          device.queue.writeBuffer(fusedHead.penaltyMapU, 0, v.rpU32);
        }
        v.lmhF32[0] = pen;
        for (const c of fusedHead.chunks) device.queue.writeBuffer(c.u, 16, v.lmhF32);
        const lp = enc.beginComputePass();
        dispatchOp(lp, outputNorm);
        if (hLen > 0) {
          lp.setPipeline(penaltyMapPipe);
          lp.setBindGroup(0, fusedHead.penaltyMapBg);
          lp.dispatchWorkgroups(Math.ceil(hLen / 64));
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
        const lp = enc.beginComputePass();
        dispatchOp(lp, outputNorm);
        for (const op of lmHeadOps) dispatchOp(lp, op);

        if (history && history.length > 0 && repeatPenalty > 1.001) {
          const hLen = Math.min(history.length, cfg.max_ctx);
          lp.setPipeline(pipes.repPenalty);
          lp.setBindGroup(0, repPenBg);
          lp.dispatchWorkgroups(Math.ceil(hLen / 64));
        }

        lp.setPipeline(pipes.topk);
        lp.setBindGroup(0, topkBg);
        lp.dispatchWorkgroups(TOPK_GROUPS);
        lp.end();
      }

      // One copy of the whole telemetry region -> one mapAsync in readTopAndRms.
      enc.copyBufferToBuffer(scratch.telemetry, 0, readback.combined, 0, TELEM_BYTES);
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
  async function readTopAndRms({ extractRms = true } = {}) {
    await mapBufferForRead(readback.combined);
    try {
      const ab = readback.combined.getMappedRange();
      const u32 = new Uint32Array(ab);
      const f32 = new Float32Array(ab);
      telemetryOut.ids.set(u32.subarray(0, TOPK_TOTAL));
      telemetryOut.vals.set(f32.subarray(TOPK_TOTAL, TOPK_TOTAL * 2));
      telemetryOut.rms.set(f32.subarray(TOPK_TOTAL * 2, TOPK_TOTAL * 2 + N_LAYER));
    } finally {
      try { readback.combined.unmap(); } catch (_) {}
    }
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
    return { ids, vals, rms: extractRms ? rms : lastRms };
  }

  async function capturePromptHidden(tokenIds) {
    resetState();
    const n = Math.min(tokenIds.length, cfg.max_ctx);
    const chunks = planPrefillChunks(n, BATCH_CAP);
    for (let ci = 0; ci < chunks.length; ci++) {
      const { start, m } = chunks[ci];
      const chunk = tokenIds.slice(start, start + m);
      const isLast = start + m === n;
      encodeChunk(chunk, start, { needLogits: false, capture: isLast });
      if (!isLast && (ci + 1) % prefillPaceChunks === 0) {
        await flushGpuQueue();
      }
    }
    await mapBufferForRead(readback.capture);
    let out;
    try {
      out = new Float32Array(readback.capture.getMappedRange()).slice();
    } finally {
      try { readback.capture.unmap(); } catch (_) {}
    }
    return out;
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

  async function generateImpl({ promptIds, maxNew, temperature, topK, topP, repeatPenalty, seed, isAborted, onPrefill, onToken, onRms, speculative }) {
    if (deviceLost) throw new Error('WebGPU device lost');
    const maxPrompt = Math.max(1, cfg.max_ctx - maxNew - 8);
    // max_ctx truncation re-heads the prompt, so the reusable prefix is unsafe.
    const truncated = promptIds.length > maxPrompt;
    const ids = truncated ? promptIds.slice(promptIds.length - maxPrompt) : promptIds.slice();
    const curSig = controlsSignature();

    // Exact prefix reuse: only continue when the new prompt strictly extends the
    // exact tokens already materialized in GPU state, under an identical controls
    // signature, with no prior abort/error and no max_ctx truncation. Everything
    // else fail-closes to a full reset (GDN conv/ssm state cannot be rewound).
    let reuseLen = 0;
    if (
      !prefixCachePoisoned &&
      !truncated &&
      gpuControlsSig !== null &&
      gpuControlsSig === curSig &&
      gpuFedIds.length > 0 &&
      gpuFedIds.length < ids.length
    ) {
      let match = true;
      for (let i = 0; i < gpuFedIds.length; i++) {
        if (gpuFedIds[i] !== (ids[i] >>> 0)) { match = false; break; }
      }
      if (match) reuseLen = gpuFedIds.length;
    }

    if (reuseLen === 0) {
      resetState();
      // The fresh GPU state is about to be built under the current controls.
      gpuControlsSig = curSig;
    } else if (historyUpload.written > reuseLen) {
      // Trim repeat-penalty cursor back to the reused prefix boundary so any
      // trailing token from the prior turn is cleanly overwritten on Turn 2+.
      historyUpload.written = reuseLen;
    }

    const history = ids.slice();
    const rng = createRng(seed);

    // 1. Batched prefill: only the NEW suffix (from reuseLen) is dispatched, in
    //    up to BATCH_CAP-token chunks, paced with `onSubmittedWorkDone` so mobile
    //    GPUs never pile up 20+ simultaneous command buffers or trip Metal watchdogs.
    const tPre0 = performance.now();
    const prefillChunks = planPrefillChunks(ids.length - reuseLen, BATCH_CAP);
    for (let ci = 0; ci < prefillChunks.length; ci++) {
      const { start, m } = prefillChunks[ci];
      const s = reuseLen + start;
      if (isAborted()) {
        prefixCachePoisoned = true;
        return { aborted: true, outputTokens: 0, promptTokens: ids.length, prefillTps: 0, decodeTps: 0, reusedTokens: reuseLen, ttftMs: 0, outputIds: [] };
      }
      const chunk = ids.slice(s, s + m);
      const isLast = s + m === ids.length;
      encodeChunk(chunk, s, {
        needLogits: isLast,
        history,
        repeatPenalty,
      });
      if (!isLast) {
        if ((ci + 1) % prefillPaceChunks === 0) {
          await flushGpuQueue();
        }
        if (onPrefill) onPrefill(s + m, ids.length);
      }
    }
    const first = await readTopAndRms();
    const preMs = Math.max(1, performance.now() - tPre0);
    // Throughput of the tokens actually prefilled this turn (the reused prefix
    // costs no forward pass at all, which is the TTFT win on Turn 2+).
    const prefillTps = +((ids.length - reuseLen) / (preMs / 1000)).toFixed(2);
    if (onPrefill) onPrefill(ids.length, ids.length);
    if (onRms) onRms(Array.from(first.rms));

    let nextTok = sampleTopCandidates(first.ids, first.vals, temperature, topK, topP, rng);
    let pos = ids.length;
    let steps = 0;
    // Generated token ids in order, so a caller (e.g. `runSelfBench`) can build
    // an exact continuation prompt that reuses the live prefix cache.
    const outIds = [];
    const tDec0 = performance.now();
    // Exact n-gram speculative decoding is opt-out (`speculative: false`) and only
    // valid for greedy sampling; anything else keeps the 1-token decode path.
    const specAllowed = options.speculative !== false && speculative !== false && !(temperature > 1e-4);
    let specOffered = 0;
    let specAccepted = 0;

    const outCap = 256;
    const outPtr = wasm.denno_alloc(outCap);
    const dec = new TextDecoder();

    try {
      while (steps < maxNew && pos < cfg.max_ctx) {
        if (isAborted()) break;
        const nBytes = wasm.denno_decode_token_piece(nextTok >>> 0, steps === 0 ? 1 : 0, outPtr, outCap);
        if (nBytes === -2) break;
        if (nBytes < 0) throw new Error('decode_token_piece failed');
        const piece = nBytes > 0 ? dec.decode(new Uint8Array(wasm.memory.buffer, outPtr, nBytes)) : '';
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
          const draft = maxDraft >= 1 ? proposeNgramDraft(history, maxDraft, 2, 3) : [];
          const sp = draft.length > 0 ? ensureSpec() : null;
          if (sp && draft.length > 0) {
            const k = Math.min(draft.length, sp.M - 1);
            draft.length = k;
            const Mv = k + 1;
            const basePos = pos;
            const histLen0 = history.length;
            specOffered += k;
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
            encodeChunk(verifyTokens, basePos, {
              needLogits: false,
              verify: true,
              history,
              repeatPenalty,
              histLens,
              preEncode: (enc) => {
                for (const c of sp.ckpt) {
                  enc.copyBufferToBuffer(c.l.convState, 0, c.conv, 0, c.l.convBytes);
                  enc.copyBufferToBuffer(c.l.ssmState, 0, c.ssm, 0, c.l.ssmBytes);
                }
              },
            });
            const vt = await readVerifyTelemetry(Mv);
            // 2. Greedy predicted token per position (same sampler semantics).
            const pred = new Array(Mv);
            for (let i = 0; i < Mv; i++) {
              pred[i] = sampleTopCandidates(
                vt.ids.subarray(i * TOPK_TOTAL, (i + 1) * TOPK_TOTAL),
                vt.vals.subarray(i * TOPK_TOTAL, (i + 1) * TOPK_TOTAL),
                0,
                1,
                1,
                rng,
              );
            }
            // 3. Longest matching draft prefix.
            let a = 0;
            while (a < k && (pred[a] >>> 0) === (draft[a] >>> 0)) a++;
            // 4. Emit accepted drafts; stop on EOS / maxNew / abort. Never emit or
            //    feed past EOS.
            let stop = false;
            let emitted = 0;
            for (let i = 0; i < a; i++) {
              if (steps >= maxNew || isAborted()) { stop = true; break; }
              const d = draft[i] >>> 0;
              const nb = wasm.denno_decode_token_piece(d, 0, outPtr, outCap);
              if (nb === -2) { stop = true; break; }
              if (nb < 0) throw new Error('decode_token_piece failed');
              const dp = nb > 0 ? dec.decode(new Uint8Array(wasm.memory.buffer, outPtr, nb)) : '';
              history.push(d);
              outIds.push(d);
              steps += 1;
              emitted += 1;
              specAccepted += 1;
              const el = Math.max(0.001, (performance.now() - tDec0) / 1000);
              const dt = +(steps / el).toFixed(2);
              if (dp && onToken) onToken(dp, steps, dt, prefillTps);
            }
            // 5. GPU state must hold exactly [nextTok, d1..d_emitted]. The verify
            //    pass fed k+1 tokens, so restore the GDN checkpoint and replay the
            //    confirmed prefix whenever it fed more than we keep.
            const feedLen = 1 + emitted;
            if (feedLen !== Mv) {
              if (basePos <= gpuFedIds.length) gpuFedIds.length = basePos;
              restoreGdnCheckpoint();
              encodeChunk(verifyTokens.slice(0, feedLen), basePos, {
                needLogits: false,
                history,
                repeatPenalty,
              });
            }
            pos = basePos + feedLen;
            if (onRms && (steps === 1 || steps % 2 === 0)) onRms(Array.from(vt.rms));
            if (stop) break;
            nextTok = pred[a];
            continue;
          }
        }

        encodeChunk([nextTok], pos, {
          needLogits: true,
          history,
          repeatPenalty,
        });
        const res = await readTopAndRms();
        pos += 1;
        if (onRms && (steps === 1 || steps % 2 === 0)) onRms(Array.from(res.rms));
        nextTok = sampleTopCandidates(res.ids, res.vals, temperature, topK, topP, rng);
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
      specStats: { offered: specOffered, accepted: specAccepted },
    };
  }

  // Fail-closed wrapper: any thrown error poisons the reusable prefix so the next
  // turn does a clean full reset rather than trusting a half-applied pass.
  async function generate(opts) {
    if (destroyed) throw new Error('engine destroyed');
    try {
      return await generateImpl(opts);
    } catch (err) {
      prefixCachePoisoned = true;
      throw err;
    }
  }

  // Release every GPU resource owned by this engine on model switch. The WASM
  // engine (and its GGUF bytes) is dropped separately by `denno_destroy`; here we
  // drop the WebGPU device + scratch/weight references so the next model starts
  // from a clean adapter memory budget instead of accumulating dead buffers.
  function destroy() {
    if (destroyed) return;
    destroyed = true;
    if (rejectLostWaiters) rejectLostWaiters(new Error('WebGPU engine destroyed'));
    try {
      for (const key of Object.keys(scratch)) {
        try { scratch[key] = null; } catch (_) {}
      }
    } catch (_) {}
    gpuLayers.length = 0;
    lmHeadOps.length = 0;
    try {
      if (device && typeof device.destroy === 'function') device.destroy();
    } catch (_) {}
    wasm = null;
    embedWasmPtr = 0;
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
      if (l.kind === 'gdn') n += l.projDispatchCount + 2 + 1; // proj groups + conv/step + out
      else n += l.projDispatchCount + 2 + 1; // qkv groups + prep/attn + o
      n += 1; // resAddNorm
      n += l.ffnFusedOp ? 1 : 3; // fused gate+up+swiglu or 3 passes
      n += 1; // ffnDown
      n += 1; // resPost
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
    const activeFastPaths = ['rows-per-lane-4', 'f16-kv', 'online-softmax', 'fused-resnorm', 'vec4-norm', 'gdn-step-single-pass'];
    if (BATCH_CAP > 1) activeFastPaths.push('batched-prefill');
    if (subgroupMode !== 'barrier') activeFastPaths.push('subgroup-reduce');
    if (reductionSubgroupMode !== 'barrier') activeFastPaths.push('subgroup-reduce-norm');
    if (shaderF16) activeFastPaths.push('shader-f16');
    // f16 activation staging now spans batched prefill MatMul (M > 1) and the
    // packed multi-output projection MatMul, not just M=1 decode.
    if (shaderF16 && BATCH_CAP > 1) activeFastPaths.push('shader-f16-prefill');
    if (shaderF16) activeFastPaths.push('shader-f16-packed');
    if (gdnVec4) activeFastPaths.push('vec4-gdn');
    if (gdnConvVec4) activeFastPaths.push('vec4-gdn-conv');
    if (fusedLmHead) activeFastPaths.push('fused-lm-head');
    if (allFfnFused) activeFastPaths.push('fused-swiglu');
    // Fused gate+up+swiglu now uses the 1D 8-row/WG (2 rows per lane) layout,
    // halving workgroups and reusing each staged activation tile across both
    // weight rows of both projections.
    if (allFfnFused) activeFastPaths.push('fused-swiglu-2row');
    if (allGdnPacked) activeFastPaths.push('packed-gdn-proj');
    if (allFullPacked) activeFastPaths.push('packed-full-qkv');
    return {
      rowsPerLane: { lmHead: LMHEAD_ROWS_PER_LANE, matvec: MATVEC_ROWS_PER_LANE },
      lmHeadRowsPerWg: LMHEAD_ROWS_PER_WG,
      matvecRowsPerWg: MATVEC_ROWS_PER_WG,
      fusedSwiGLURowsPerWg: 8,
      perTokenDispatches: perTokenDispatches(),
      perTokenPenaltyDispatches: 1,
      perTokenWeightBytes: perTokenWeightBytes(),
      lmHeadWgCounts: { chunks: chunkWgs, chunkCount: chunkWgs.length, total: lmHeadWgTotal },
      maxStorageBindings: audit.maxStorageBindings,
      maxSharedBytes: audit.maxSharedBytes,
      scratchBytes,
      scratchPlaceholders,
      // Full-sized q scratch is required even when the q/k/v input projections
      // are packed (fullPrep writes q_out, fullAttn reads q).
      scratchQBytes: scratch.q && typeof scratch.q.size === 'number' ? scratch.q.size : 0,
      weightBytes: weightBytesTotal,
      batchCap: BATCH_CAP,
      scratchAliased: !disableScratchAliasing,
      activeFastPaths,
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

  const capabilities = {
    batchedPrefill: BATCH_CAP > 1,
    prefillBatchCap: BATCH_CAP,
    subgroups: subgroupMode !== 'barrier',
    subgroupMode,
    shaderF16,
    // f16 activation staging for batched prefill (M > 1) and packed projections.
    shaderF16Prefill: shaderF16 && BATCH_CAP > 1,
    shaderF16Packed: shaderF16,
    // Single-write delta-rule state update (no redundant intermediate store).
    gdnStepSinglePass: true,
    f16Kv: true,
    fusedSwiglu: true,
    fusedLmHead: !!fusedLmHead,
    onlineSoftmax: true,
    vectorizedGdn: gdnVec4,
    fusedGdnProjLayers,
    fusedFullQkvLayers,
    fusedResNorm: true,
    // Exact n-gram speculative decoding (task 6090): needs a batched forward
    // (BATCH_CAP > 1) so [nextTok, d1..dk] verifies in one pass.
    ngramSpeculative: BATCH_CAP > 1,
  };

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
    rebindWasm,
    calibrateRefusal,
    generate,
    getPerfSummary,
    runSelfBench,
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

function jsSilu(x) { return x / (1 + Math.exp(-x)); }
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

function jsRmsnorm(X, w, M, n, eps) {
  const Y = new Float32Array(M * n);
  for (let m = 0; m < M; m++) {
    let ss = 0;
    for (let i = 0; i < n; i++) ss += X[m * n + i] * X[m * n + i];
    const inv = 1 / Math.sqrt(ss / n + eps);
    for (let i = 0; i < n; i++) Y[m * n + i] = X[m * n + i] * inv * w[i];
  }
  return Y;
}

function jsRopePartialInterleaved(vec, heads, dh, nRot, pos, theta) {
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
export function jsGdnStepVectorized(cfg, convOut, zBuf, alphaBuf, betaBuf, ssmConst, ssmState, M) {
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
      const eg = Math.exp(ssmConst[h] * jsSoftplus(alphaBuf[t * nv + h] + ssmConst[nv + h]));
      const b = jsSigmoid(betaBuf[t * nv + h]);
      const sBase = h * dk * dv;
      for (let c0 = 0; c0 < dv; c0 += 4) {
        const v4 = [0, 1, 2, 3].map((k) => convOut[toff + 2 * kd + h * dv + c0 + k]);
        const skDot = [0, 0, 0, 0];
        for (let r = 0; r < dk; r++) {
          const idx = sBase + r * dv + c0;
          const kr = convOut[toff + kd + kh * dk + r] * kInv;
          for (let k = 0; k < 4; k++) {
            // Pass 1 accumulates sk . (eg * state) without storing; the decay is
            // recomputed from the original state in pass 2 (one global write).
            skDot[k] += kr * (ssmState[idx + k] * eg);
          }
        }
        const delta = [0, 1, 2, 3].map((k) => b * (v4[k] - skDot[k]));
        for (let k = 0; k < 4; k++) o[c0 + k] = 0;
        for (let r = 0; r < dk; r++) {
          const idx = sBase + r * dv + c0;
          const qr = convOut[toff + kh * dk + r] * qInv;
          for (let k = 0; k < 4; k++) {
            const sv = ssmState[idx + k] * eg + convOut[toff + kd + kh * dk + r] * kInv * delta[k];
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
          for (let k = 0; k < 4; k++) skDot[k] += sk[r] * (ssmState[idx + k] * eg);
        }
        const delta = [0, 1, 2, 3].map((k) => b * (v4[k] - skDot[k]));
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
export function jsFullAttnOnlineSoftmax(q, K, V, dh, scale, tLen, opts = {}) {
  const laneCount = Number(opts.laneCount) > 0 ? Number(opts.laneCount) : Math.ceil(dh / 4);
  const gate = opts.gate || null;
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
      for (let k = 0; k < 4 && c0 + k < dh; k++) d4 += q[c0 + k] * krow[c0 + k];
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
  const maxS = new Float32Array(M).fill(-1e30);
  const sumP = new Float32Array(M);
  const acc = Array.from({ length: M }, () => new Float32Array(dh));
  const tEnd = basePos + M;
  for (let t = 0; t < tEnd; t++) {
    const krow = K[t];
    const vrow = V[t];
    for (let mi = 0; mi < M; mi++) {
      if (t > basePos + mi) continue;
      let dot = 0;
      for (let d = 0; d < dh; d++) dot += qRows[mi][d] * krow[d];
      const score = dot * scale;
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

// Run the reference model over `ids`. When opts.batch is true, prompt tokens are
// processed in MAX_PREFILL_B chunks with batched matmuls; otherwise token-by-token.
export function referencePrefill(model, ids, opts = {}) {
  const batch = opts.batch !== false;
  const c = model.cfg;
  const E = c.n_embd;
  const B = batch ? MAX_PREFILL_B : 1;
  const n = ids.length;
  const out = new Float32Array(n * E);

  // Per-layer recurrent state (fresh per call).
  const convState = [];
  const ssmState = [];
  const kvK = [];
  const kvV = [];
  for (let li = 0; li < c.n_layer; li++) {
    const L = model.layers[li];
    if (L.kind === 'gdn') {
      convState[li] = new Float32Array((c.ssm_nk * c.ssm_dk * 2 + c.ssm_nv * c.ssm_dv) * (c.ssm_d_conv - 1));
      ssmState[li] = new Float32Array(c.ssm_nv * c.ssm_dk * c.ssm_dv);
    } else {
      const kvDim = c.n_kv_head * c.head_dim;
      kvK[li] = new Float32Array(c.max_ctx * kvDim);
      kvV[li] = new Float32Array(c.max_ctx * kvDim);
    }
  }

  for (let s = 0; s < n; s += B) {
    const m = Math.min(B, n - s);
    let x = new Float32Array(m * E);
    for (let i = 0; i < m; i++) x.set(model.embed(ids[s + i]), i * E);

    for (let li = 0; li < c.n_layer; li++) {
      const L = model.layers[li];
      const ctrl = model.controls[li];
      const xn = jsRmsnorm(x, L.attnNorm, m, E, c.rms_eps);
      let attnOut;
      if (L.kind === 'gdn') attnOut = refGdn(L, xn, m, convState[li], ssmState[li], c);
      else attnOut = refFull(L, xn, m, s, kvK[li], kvV[li], c);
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
  return out;
}
