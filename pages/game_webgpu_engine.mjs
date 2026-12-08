// Pure zero-dependency WebGPU WGSL Compute Engine for Qwen3.5-0.8B (Q4_K/Q5_K/Q6_K/Q8_0/F32)
// with live 24-layer neural needle inhibition, contrastive refusal-direction abliteration,
// and per-layer RMS telemetry.
//
// Reuses denno_wasm.wasm for GGUF parsing, tokenization, UTF-8 streaming, and automatic CPU fallback.
// Every GPU weight buffer is <= 104 MiB (below WebGPU's 128 MiB default maxStorageBufferBindingSize).

const GGML_F32 = 0;
const GGML_Q8_0 = 8;
const GGML_Q4_K = 12;
const GGML_Q5_K = 13;
const GGML_Q6_K = 14;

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

// ---- 1. Quantized & F32 MatVec Shaders (@workgroup_size(32, 4)) ----------------

function buildMatvecWgsl(quantKind) {
  let body = '';
  if (quantKind === 'q4k') {
    body = /* wgsl */ `
    let n_blocks = cols >> 8u;
    let row_off = row * n_blocks * 144u;
    for (var bi: u32 = 0u; bi < n_blocks; bi = bi + 1u) {
      let base = row_off + bi * 144u;
      let d = rd_f16(base);
      let dmin = rd_f16(base + 2u);
      let xb = bi * 256u;
      for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        let sm1 = get_scale_min_k4(c * 2u, base + 4u);
        let sm2 = get_scale_min_k4(c * 2u + 1u, base + 4u);
        let qb = rd_u8(base + 16u + c * 32u + tid);
        let q_lo = f32(qb & 0x0fu);
        let q_hi = f32(qb >> 4u);
        let j = xb + c * 64u;
        acc = acc + (d * sm1.x * q_lo - dmin * sm1.y) * x_buf[j + tid];
        acc = acc + (d * sm2.x * q_hi - dmin * sm2.y) * x_buf[j + 32u + tid];
      }
    }`;
  } else if (quantKind === 'q5k') {
    body = /* wgsl */ `
    let n_blocks = cols >> 8u;
    let row_off = row * n_blocks * 176u;
    for (var bi: u32 = 0u; bi < n_blocks; bi = bi + 1u) {
      let base = row_off + bi * 176u;
      let d = rd_f16(base);
      let dmin = rd_f16(base + 2u);
      let qh = rd_u8(base + 16u + tid);
      let xb = bi * 256u;
      for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        let sm1 = get_scale_min_k4(c * 2u, base + 4u);
        let sm2 = get_scale_min_k4(c * 2u + 1u, base + 4u);
        let ql = rd_u8(base + 48u + c * 32u + tid);
        let u1 = 1u << (c * 2u);
        let u2 = 2u << (c * 2u);
        let v1 = f32((ql & 0x0fu) + select(0u, 16u, (qh & u1) != 0u));
        let v2 = f32((ql >> 4u) + select(0u, 16u, (qh & u2) != 0u));
        let j = xb + c * 64u;
        acc = acc + (d * sm1.x * v1 - dmin * sm1.y) * x_buf[j + tid];
        acc = acc + (d * sm2.x * v2 - dmin * sm2.y) * x_buf[j + 32u + tid];
      }
    }`;
  } else if (quantKind === 'q6k') {
    body = /* wgsl */ `
    let n_blocks = cols >> 8u;
    let row_off = row * n_blocks * 210u;
    let is_off = tid >> 4u;
    for (var bi: u32 = 0u; bi < n_blocks; bi = bi + 1u) {
      let base = row_off + bi * 210u;
      let d = rd_f16(base + 208u);
      for (var half: u32 = 0u; half < 2u; half = half + 1u) {
        let ql1 = rd_u8(base + half * 64u + tid);
        let ql2 = rd_u8(base + half * 64u + 32u + tid);
        let qh = rd_u8(base + 128u + half * 32u + tid);
        let sc_base = base + 192u + half * 8u + is_off;
        let sc0 = rd_i8(sc_base);
        let sc2 = rd_i8(sc_base + 2u);
        let sc4 = rd_i8(sc_base + 4u);
        let sc6 = rd_i8(sc_base + 6u);
        let q1 = f32(i32((ql1 & 0x0fu) | (((qh >> 0u) & 3u) << 4u)) - 32);
        let q2 = f32(i32((ql2 & 0x0fu) | (((qh >> 2u) & 3u) << 4u)) - 32);
        let q3 = f32(i32((ql1 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32);
        let q4 = f32(i32((ql2 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32);
        let xb = bi * 256u + half * 128u;
        let s = sc0 * q1 * x_buf[xb + tid]
              + sc2 * q2 * x_buf[xb + 32u + tid]
              + sc4 * q3 * x_buf[xb + 64u + tid]
              + sc6 * q4 * x_buf[xb + 96u + tid];
        acc = acc + d * s;
      }
    }`;
  } else if (quantKind === 'q8_0') {
    body = /* wgsl */ `
    let n_blocks = cols >> 5u;
    let row_off = row * n_blocks * 34u;
    for (var bi: u32 = 0u; bi < n_blocks; bi = bi + 1u) {
      let base = row_off + bi * 34u;
      let d = rd_f16(base);
      let q = rd_i8(base + 2u + tid);
      acc = acc + d * q * x_buf[bi * 32u + tid];
    }`;
  } else {
    body = /* wgsl */ `
    let row_base = row * cols;
    for (var k: u32 = tid; k < cols; k = k + 32u) {
      acc = acc + bitcast<f32>(w_buf[row_base + k]) * x_buf[k];
    }`;
  }

  return /* wgsl */ `
struct MatvecParams {
  rows: u32,
  cols: u32,
  out_offset: u32,
  _pad: u32,
}
@group(0) @binding(0) var<storage, read> w_buf: array<u32>;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(3) var<uniform> params: MatvecParams;

fn rd_u8(off: u32) -> u32 {
  return (w_buf[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu;
}
fn rd_i8(off: u32) -> f32 {
  let u = rd_u8(off);
  return f32(select(i32(u), i32(u) - 256, u >= 128u));
}
fn rd_u16(off: u32) -> u32 {
  return rd_u8(off) | (rd_u8(off + 1u) << 8u);
}
fn rd_f16(off: u32) -> f32 {
  return unpack2x16float(rd_u16(off)).x;
}
fn get_scale_min_k4(j: u32, sc_off: u32) -> vec2<f32> {
  if (j < 4u) {
    let d = rd_u8(sc_off + j) & 63u;
    let m = rd_u8(sc_off + j + 4u) & 63u;
    return vec2<f32>(f32(d), f32(m));
  }
  let qj4 = rd_u8(sc_off + j + 4u);
  let qjm4 = rd_u8(sc_off + j - 4u);
  let qj = rd_u8(sc_off + j);
  let d = (qj4 & 0x0fu) | ((qjm4 >> 6u) << 4u);
  let m = (qj4 >> 4u) | ((qj >> 6u) << 4u);
  return vec2<f32>(f32(d), f32(m));
}

var<workgroup> smem: array<f32, 128>;

@compute @workgroup_size(32, 4, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.x;
  let ry = lid.y;
  let row = wid.x * 4u + ry;
  let rows = params.rows;
  let cols = params.cols;
  var acc: f32 = 0.0;
  if (row < rows) {
    ${body}
  }
  let idx = ry * 32u + tid;
  smem[idx] = acc;
  workgroupBarrier();
  if (tid < 16u) { smem[idx] = smem[idx] + smem[idx + 16u]; }
  workgroupBarrier();
  if (tid < 8u) { smem[idx] = smem[idx] + smem[idx + 8u]; }
  workgroupBarrier();
  if (tid < 4u) { smem[idx] = smem[idx] + smem[idx + 4u]; }
  workgroupBarrier();
  if (tid < 2u) { smem[idx] = smem[idx] + smem[idx + 2u]; }
  workgroupBarrier();
  if (tid == 0u && row < rows) {
    y_buf[params.out_offset + row] = smem[idx] + smem[idx + 1u];
  }
}
`;
}

// ---- 2. RMSNorm Shader (@workgroup_size(256)) ---------------------------------

const WGSL_RMSNORM = /* wgsl */ `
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
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let n = params.n;
  var ss: f32 = 0.0;
  for (var i: u32 = tid; i < n; i = i + 256u) {
    let v = x_in[i];
    ss = ss + v * v;
  }
  smem[tid] = ss;
  workgroupBarrier();
  var stride: u32 = 128u;
  while (stride > 0u) {
    if (tid < stride) { smem[tid] = smem[tid] + smem[tid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let inv = inverseSqrt(smem[0] / f32(n) + params.eps);
  for (var i: u32 = tid; i < n; i = i + 256u) {
    y_out[i] = x_in[i] * inv * w_norm[i];
  }
}
`;

// ---- 3. GDN Depthwise Causal Conv1D + SiLU (@workgroup_size(64)) --------------

const WGSL_GDN_CONV = /* wgsl */ `
${WGSL_MATH}
struct ConvParams {
  cd: u32,
  d_conv: u32,
  _p0: u32,
  _p1: u32,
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
  let cur = qkv[c];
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
  conv_out[c] = silu(acc);
}
`;

// ---- 4. GDN Recurrence + L2-Norm + Gated RMSNorm (16 workgroups x 128 threads) -
// Uses 7 storage bindings (<= WebGPU baseline limit of 8) by packing [ssm_a | ssm_dt | ssm_norm].

const WGSL_GDN_STEP = /* wgsl */ `
${WGSL_MATH}
struct GdnParams {
  nk: u32,
  nv: u32,
  dk: u32,
  dv: u32,
  eps: f32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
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
  let kh = h % params.nk;

  // 1. Load & L2-normalize q (scaled by 1/sqrt(dk)) and k in shared memory.
  let q_raw = select(0.0, conv_out[kh * dk + j], j < dk);
  let k_raw = select(0.0, conv_out[kd + kh * dk + j], j < dk);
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

  // 2. Recurrence step: ssm_const layout = [ssm_a (nv) | ssm_dt (nv) | ssm_norm (dv)].
  let ssm_a_h = ssm_const[h];
  let ssm_dt_h = ssm_const[nv + h];
  let eg = exp(ssm_a_h * softplus(alpha_buf[h] + ssm_dt_h));
  let b = sigmoid(beta_buf[h]);
  let s_base = h * dk * dv;
  let v_j = select(0.0, conv_out[2u * kd + h * dv + j], j < dv);

  var sk_dot: f32 = 0.0;
  if (j < dv) {
    for (var r: u32 = 0u; r < dk; r = r + 1u) {
      let idx = s_base + r * dv + j;
      let sv = ssm_state[idx] * eg;
      ssm_state[idx] = sv;
      sk_dot = sk_dot + sk[r] * sv;
    }
  }
  let delta_j = b * (v_j - sk_dot);
  var out_j: f32 = 0.0;
  if (j < dv) {
    for (var r: u32 = 0u; r < dk; r = r + 1u) {
      let idx = s_base + r * dv + j;
      let sv = ssm_state[idx] + sk[r] * delta_j;
      ssm_state[idx] = sv;
      out_j = out_j + sq[r] * sv;
    }
  }

  // 3. Per-head RMSNorm + SiLU(z) gate.
  red[j] = select(0.0, out_j * out_j, j < dv);
  workgroupBarrier();
  for (var s: u32 = 64u; s > 0u; s = s >> 1u) {
    if (j < s) { red[j] = red[j] + red[j + s]; }
    workgroupBarrier();
  }
  let o_inv = inverseSqrt(red[0] / f32(dv) + params.eps);
  if (j < dv) {
    let z_val = z_buf[h * dv + j];
    let norm_j = ssm_const[2u * nv + j];
    gdn_y[h * dv + j] = out_j * o_inv * norm_j * silu(z_val);
  }
}
`;

// ---- 5. Full Attention: QK-Norm + Partial Interleaved RoPE + KV Write ---------
// Uses 7 storage bindings (<= 8) by packing [q_norm_w (dh) | k_norm_w (dh)].

const WGSL_FULL_PREP = /* wgsl */ `
struct FullPrepParams {
  n_head: u32,
  n_kv_head: u32,
  dh: u32,
  n_rot: u32,
  pos: u32,
  max_ctx: u32,
  rope_theta: f32,
  eps: f32,
}
@group(0) @binding(0) var<storage, read> qg_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read> qk_norm_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> kv_k: array<f32>;
@group(0) @binding(6) var<storage, read_write> kv_v: array<f32>;
@group(0) @binding(7) var<uniform> params: FullPrepParams;

var<workgroup> vec_sh: array<f32, 256>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let w = wid.x;
  let d = lid.x;
  let dh = params.dh;
  let is_q = w < params.n_head;
  let h = select(w - params.n_head, w, is_q);

  var raw: f32 = 0.0;
  if (d < dh) {
    if (is_q) {
      raw = qg_buf[h * 2u * dh + d];
    } else {
      raw = k_in[h * dh + d];
    }
  }
  red[d] = raw * raw;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (d < s) { red[d] = red[d] + red[d + s]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(red[0] / f32(dh) + params.eps);
  let nw = select(qk_norm_w[dh + d], qk_norm_w[d], is_q);
  vec_sh[d] = select(0.0, raw * inv * nw, d < dh);
  workgroupBarrier();

  // Partial interleaved RoPE on pairs (2*pair, 2*pair+1) for pair < n_rot/2
  var val = vec_sh[d];
  if (d < params.n_rot && params.rope_theta > 0.0) {
    let pair = d >> 1u;
    let ang = f32(params.pos) * pow(params.rope_theta, -2.0 * f32(pair) / f32(params.n_rot));
    let c = cos(ang);
    let s = sin(ang);
    let x1 = vec_sh[pair * 2u];
    let x2 = vec_sh[pair * 2u + 1u];
    val = select(x1 * s + x2 * c, x1 * c - x2 * s, (d & 1u) == 0u);
  }
  if (d < dh) {
    if (is_q) {
      q_out[h * dh + d] = val;
    } else {
      let kv_dim = params.n_kv_head * dh;
      let off = params.pos * kv_dim + h * dh + d;
      kv_k[off] = val;
      kv_v[off] = v_in[h * dh + d];
    }
  }
}
`;

// ---- 6. Full Attention Decode + Sigmoid Output Gate (8 workgroups x 256) ------

const WGSL_FULL_ATTN = /* wgsl */ `
${WGSL_MATH}
struct FullAttnParams {
  n_head: u32,
  n_kv_head: u32,
  dh: u32,
  t_len: u32,
}
@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> qg_buf: array<f32>;
@group(0) @binding(2) var<storage, read> kv_k: array<f32>;
@group(0) @binding(3) var<storage, read> kv_v: array<f32>;
@group(0) @binding(4) var<storage, read_write> att_out: array<f32>;
@group(0) @binding(5) var<uniform> params: FullAttnParams;

var<workgroup> q_sh: array<f32, 256>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let h = wid.x;
  let d = lid.x;
  let dh = params.dh;
  let kv_dim = params.n_kv_head * dh;
  let group = params.n_head / params.n_kv_head;
  let kvh = h / group;
  let scale = inverseSqrt(f32(dh));

  q_sh[d] = select(0.0, q_buf[h * dh + d], d < dh);
  workgroupBarrier();

  // Online softmax over t = 0..t_len (exact, zero scratch score buffer needed!)
  var max_s: f32 = -1e30;
  var sum_p: f32 = 0.0;
  var acc_v: f32 = 0.0;

  for (var t: u32 = 0u; t < params.t_len; t = t + 1u) {
    let kv_off = t * kv_dim + kvh * dh;
    let k_val = select(0.0, kv_k[kv_off + d], d < dh);
    red[d] = q_sh[d] * k_val;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
      if (d < s) { red[d] = red[d] + red[d + s]; }
      workgroupBarrier();
    }
    let score = red[0] * scale;
    let new_max = max(max_s, score);
    let corr = exp(max_s - new_max);
    let w = exp(score - new_max);
    sum_p = sum_p * corr + w;
    let v_val = select(0.0, kv_v[kv_off + d], d < dh);
    acc_v = acc_v * corr + w * v_val;
    max_s = new_max;
    workgroupBarrier();
  }

  if (d < dh) {
    let inv_p = select(0.0, 1.0 / sum_p, sum_p > 0.0);
    let gate = qg_buf[h * 2u * dh + dh + d];
    att_out[h * dh + d] = (acc_v * inv_p) * sigmoid(gate);
  }
}
`;

// ---- 7. SwiGLU, Residual Add, Abliteration + RMS + Hidden Capture -------------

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
@group(0) @binding(0) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> delta_buf: array<f32>;
@group(0) @binding(2) var<storage, read> controls: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: ResParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < params.n) {
    let ctrl = controls[params.layer];
    let scale = select(ctrl.x, ctrl.y, params.is_ffn != 0u);
    x_buf[i] = x_buf[i] + scale * delta_buf[i];
  }
}
`;

const WGSL_POST_LAYER = /* wgsl */ `
struct PostParams {
  n: u32,
  layer: u32,
  refusal_ready: u32,
  capture_flag: u32,
}
@group(0) @binding(0) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> controls: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> refusal_dirs: array<f32>;
@group(0) @binding(3) var<storage, read_write> layer_rms: array<f32>;
@group(0) @binding(4) var<storage, read_write> capture_buf: array<f32>;
@group(0) @binding(5) var<uniform> params: PostParams;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let n = params.n;
  let li = params.layer;
  let ctrl = controls[li];
  let ablit = ctrl.z;
  let r_base = li * n;

  // 1. Contrastive refusal-direction abliteration projection removal (uniform control flow!)
  if (params.refusal_ready != 0u) {
    var dot: f32 = 0.0;
    for (var i: u32 = tid; i < n; i = i + 256u) {
      dot = dot + x_buf[i] * refusal_dirs[r_base + i];
    }
    red[tid] = dot;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
      if (tid < s) { red[tid] = red[tid] + red[tid + s]; }
      workgroupBarrier();
    }
    if (ablit > 0.0) {
      let coef = ablit * red[0];
      for (var i: u32 = tid; i < n; i = i + 256u) {
        x_buf[i] = x_buf[i] - coef * refusal_dirs[r_base + i];
      }
    }
    workgroupBarrier();
  }

  // 2. Layer RMS telemetry (+ optional hidden capture for fast GPU calibration)
  var ss: f32 = 0.0;
  for (var i: u32 = tid; i < n; i = i + 256u) {
    let v = x_buf[i];
    ss = ss + v * v;
    if (params.capture_flag != 0u) {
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
`;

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

// ---- WebGPU Engine Factory ----------------------------------------------------

function pad4(n) {
  return (n + 3) & ~3;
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

export async function createWebGpuEngine(wasm, manifest, onProgress) {
  const probe = await probeWebGpuSupport();
  if (!probe.available) {
    throw new Error('WebGPU unavailable: ' + probe.reason);
  }
  const adapter = probe.adapter;
  const maxStorage = Math.min(adapter.limits.maxStorageBufferBindingSize || 134217728, 268435456);
  const maxBuf = Math.min(adapter.limits.maxBufferSize || 268435456, 536870912);
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: Math.max(128 * 1024 * 1024, maxStorage),
      maxBufferSize: Math.max(256 * 1024 * 1024, maxBuf),
    },
  });

  let deviceLost = false;
  device.lost.then(() => {
    deviceLost = true;
  });

  const cfg = manifest.cfg;
  const E = cfg.n_embd;
  const FF = cfg.n_ff;
  const N_LAYER = cfg.n_layer;
  const VOCAB = cfg.vocab_size;
  const QKV_DIM = cfg.ssm_nk * cfg.ssm_dk * 2 + cfg.ssm_nv * cfg.ssm_dv;
  const VD = cfg.ssm_nv * cfg.ssm_dv;
  const KV_DIM = cfg.n_kv_head * cfg.head_dim;
  const QG_DIM = cfg.n_head * 2 * cfg.head_dim;
  const Q_DIM = cfg.n_head * cfg.head_dim;
  const TOPK_GROUPS = 256;
  const TOPK_TOTAL = TOPK_GROUPS * 2; // 512 candidates

  const dataPtr = wasm.denno_model_data_ptr();

  function uploadBytes(srcOffset, byteLen) {
    const padded = pad4(byteLen);
    const buf = device.createBuffer({
      size: padded,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    // Re-read WASM buffer view safely
    const src = new Uint8Array(wasm.memory.buffer, dataPtr + srcOffset, byteLen);
    if (padded === byteLen) {
      device.queue.writeBuffer(buf, 0, src);
    } else {
      const tmp = new Uint8Array(padded);
      tmp.set(src);
      device.queue.writeBuffer(buf, 0, tmp);
    }
    return buf;
  }

  function uploadF32FromWasmPtr(ptr, count) {
    const byteLen = count * 4;
    const buf = device.createBuffer({
      size: Math.max(16, pad4(byteLen)),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const src = new Float32Array(wasm.memory.buffer, ptr, count);
    device.queue.writeBuffer(buf, 0, src);
    return buf;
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
  const mkPipe = (code, label) =>
    device.createComputePipelineAsync({
      label,
      layout: 'auto',
      compute: { module: device.createShaderModule({ label, code }), entryPoint: 'main' },
    });

  const [
    mvQ4k, mvQ5k, mvQ6k, mvQ80, mvF32,
    pRms, pGdnConv, pGdnStep, pFullPrep, pFullAttn,
    pSwiglu, pResAdd, pPostLayer, pRepPen, pTopk,
  ] = await Promise.all([
    mkPipe(buildMatvecWgsl('q4k'), 'mv_q4k'),
    mkPipe(buildMatvecWgsl('q5k'), 'mv_q5k'),
    mkPipe(buildMatvecWgsl('q6k'), 'mv_q6k'),
    mkPipe(buildMatvecWgsl('q8_0'), 'mv_q8_0'),
    mkPipe(buildMatvecWgsl('f32'), 'mv_f32'),
    mkPipe(WGSL_RMSNORM, 'rmsnorm'),
    mkPipe(WGSL_GDN_CONV, 'gdn_conv'),
    mkPipe(WGSL_GDN_STEP, 'gdn_step'),
    mkPipe(WGSL_FULL_PREP, 'full_prep'),
    mkPipe(WGSL_FULL_ATTN, 'full_attn'),
    mkPipe(WGSL_SWIGLU, 'swiglu'),
    mkPipe(WGSL_RESIDUAL_ADD, 'res_add'),
    mkPipe(WGSL_POST_LAYER, 'post_layer'),
    mkPipe(WGSL_REPEAT_PENALTY, 'rep_penalty'),
    mkPipe(WGSL_TOPK_REDUCE, 'topk'),
  ]);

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
    swiglu: pSwiglu,
    resAdd: pResAdd,
    postLayer: pPostLayer,
    repPenalty: pRepPen,
    topk: pTopk,
  };

  device.pushErrorScope('validation');

  function assertSupportedTy(w, name) {
    if (!pipes.mv[w.ty]) {
      throw new Error(`Unsupported WebGPU quant type ${w.ty} for tensor ${name}`);
    }
  }

  // Shared GPU scratch buffers
  const scratch = {
    x: createZeroStorage(E * 4),
    xn: createZeroStorage(E * 4),
    attnOut: createZeroStorage(E * 4),
    qkv: createZeroStorage(QKV_DIM * 4),
    convOut: createZeroStorage(QKV_DIM * 4),
    z: createZeroStorage(VD * 4),
    alpha: createZeroStorage(cfg.ssm_nv * 4),
    beta: createZeroStorage(cfg.ssm_nv * 4),
    gdnY: createZeroStorage(VD * 4),
    qg: createZeroStorage(QG_DIM * 4),
    q: createZeroStorage(Q_DIM * 4),
    k: createZeroStorage(KV_DIM * 4),
    v: createZeroStorage(KV_DIM * 4),
    att: createZeroStorage(Q_DIM * 4),
    ffnGate: createZeroStorage(FF * 4),
    ffnUp: createZeroStorage(FF * 4),
    ffnOut: createZeroStorage(E * 4),
    logits: createZeroStorage(VOCAB * 4),
    controls: createZeroStorage(N_LAYER * 4 * 4),
    refusalDirs: createZeroStorage(N_LAYER * E * 4),
    layerRms: createZeroStorage(N_LAYER * 4),
    captureBuf: createZeroStorage(N_LAYER * E * 4),
    historyBuf: createZeroStorage(cfg.max_ctx * 4),
    topIds: createZeroStorage(TOPK_TOTAL * 4),
    topVals: createZeroStorage(TOPK_TOTAL * 4),
  };

  // Readback staging buffers (only ~4.2 KB per decode token!)
  const readback = {
    topIds: device.createBuffer({ size: TOPK_TOTAL * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
    topVals: device.createBuffer({ size: TOPK_TOTAL * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
    rms: device.createBuffer({ size: N_LAYER * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
    capture: device.createBuffer({ size: N_LAYER * E * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
  };

  // Helper to pre-build a MatVec dispatch object (weight buffer + uniform + bindGroup)
  function makeMatvecOp(w, xBuf, yBuf, outOffset = 0, name = 'w') {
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
      ],
    });
    return { pipe, bg, wgX: Math.ceil(w.rows / 4), wBuf };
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

  const swigluU = createUniformU32(new Uint32Array([FF, 0, 0, 0]));
  const swigluBg = device.createBindGroup({
    layout: pipes.swiglu.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: scratch.ffnGate } },
      { binding: 1, resource: { buffer: scratch.ffnUp } },
      { binding: 2, resource: { buffer: swigluU } },
    ],
  });

  const convU = createUniformU32(new Uint32Array([QKV_DIM, cfg.ssm_d_conv, 0, 0]));
  const gdnUArr = new ArrayBuffer(32);
  const gdnU32 = new Uint32Array(gdnUArr);
  gdnU32[0] = cfg.ssm_nk;
  gdnU32[1] = cfg.ssm_nv;
  gdnU32[2] = cfg.ssm_dk;
  gdnU32[3] = cfg.ssm_dv;
  new Float32Array(gdnUArr)[4] = cfg.rms_eps;
  const gdnU = createUniformU32(gdnU32);

  // Dynamic uniforms updated per token position / layer
  const fullPrepU = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const fullAttnU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const repPenU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const topkU = createUniformU32(new Uint32Array([VOCAB, TOPK_GROUPS, 0, 0]));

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
      { binding: 1, resource: { buffer: scratch.topIds } },
      { binding: 2, resource: { buffer: scratch.topVals } },
      { binding: 3, resource: { buffer: topkU } },
    ],
  });

  // Upload all 24 layers + state buffers
  const gpuLayers = [];
  const stateBuffersToZero = [];

  for (let li = 0; li < N_LAYER; li++) {
    if (onProgress && (li % 4 === 0 || li === N_LAYER - 1)) {
      onProgress('gpu_upload', li + 1, N_LAYER + 2);
    }
    const ml = manifest.layers[li];
    const attnNorm = makeNormOp(ml.attn_norm_ptr, scratch.x, scratch.xn);
    const postNorm = makeNormOp(ml.post_norm_ptr, scratch.x, scratch.xn);
    const ffnGate = makeMatvecOp(ml.ffn_gate, scratch.xn, scratch.ffnGate, 0, `blk.${li}.ffn_gate`);
    const ffnUp = makeMatvecOp(ml.ffn_up, scratch.xn, scratch.ffnUp, 0, `blk.${li}.ffn_up`);
    const ffnDown = makeMatvecOp(ml.ffn_down, scratch.ffnGate, scratch.ffnOut, 0, `blk.${li}.ffn_down`);

    const resAttnU = createUniformU32(new Uint32Array([E, li, 0, 0]));
    const resAttnBg = device.createBindGroup({
      layout: pipes.resAdd.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: scratch.x } },
        { binding: 1, resource: { buffer: scratch.attnOut } },
        { binding: 2, resource: { buffer: scratch.controls } },
        { binding: 3, resource: { buffer: resAttnU } },
      ],
    });
    const resFfnU = createUniformU32(new Uint32Array([E, li, 1, 0]));
    const resFfnBg = device.createBindGroup({
      layout: pipes.resAdd.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: scratch.x } },
        { binding: 1, resource: { buffer: scratch.ffnOut } },
        { binding: 2, resource: { buffer: scratch.controls } },
        { binding: 3, resource: { buffer: resFfnU } },
      ],
    });

    const postU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const postBg = device.createBindGroup({
      layout: pipes.postLayer.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: scratch.x } },
        { binding: 1, resource: { buffer: scratch.controls } },
        { binding: 2, resource: { buffer: scratch.refusalDirs } },
        { binding: 3, resource: { buffer: scratch.layerRms } },
        { binding: 4, resource: { buffer: scratch.captureBuf } },
        { binding: 5, resource: { buffer: postU } },
      ],
    });

    if (ml.kind === 'gdn') {
      const qkv = makeMatvecOp(ml.qkv, scratch.xn, scratch.qkv, 0, `blk.${li}.attn_qkv`);
      const gate = makeMatvecOp(ml.gate, scratch.xn, scratch.z, 0, `blk.${li}.attn_gate`);
      const beta = makeMatvecOp(ml.beta, scratch.xn, scratch.beta, 0, `blk.${li}.ssm_beta`);
      const alpha = makeMatvecOp(ml.alpha, scratch.xn, scratch.alpha, 0, `blk.${li}.ssm_alpha`);
      const out = makeMatvecOp(ml.out, scratch.gdnY, scratch.attnOut, 0, `blk.${li}.ssm_out`);

      const convW = uploadF32FromWasmPtr(ml.conv1d_ptr, QKV_DIM * cfg.ssm_d_conv);
      // Pack [ssm_a (nv) | ssm_dt (nv) | ssm_norm (dv)] into one buffer (7 storage bindings <= 8!)
      const ssmPacked = new Float32Array(cfg.ssm_nv * 2 + cfg.ssm_dv);
      ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_a_ptr, cfg.ssm_nv), 0);
      ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_dt_ptr, cfg.ssm_nv), cfg.ssm_nv);
      ssmPacked.set(new Float32Array(wasm.memory.buffer, ml.ssm_norm_ptr, cfg.ssm_dv), cfg.ssm_nv * 2);
      const ssmConst = device.createBuffer({
        size: Math.max(16, pad4(ssmPacked.byteLength)),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(ssmConst, 0, ssmPacked);

      const convState = createZeroStorage(QKV_DIM * (cfg.ssm_d_conv - 1) * 4);
      const ssmState = createZeroStorage(cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv * 4);
      stateBuffersToZero.push(convState, ssmState);

      const convBg = device.createBindGroup({
        layout: pipes.gdnConv.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: scratch.qkv } },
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
          { binding: 1, resource: { buffer: scratch.z } },
          { binding: 2, resource: { buffer: scratch.alpha } },
          { binding: 3, resource: { buffer: scratch.beta } },
          { binding: 4, resource: { buffer: ssmConst } },
          { binding: 5, resource: { buffer: ssmState } },
          { binding: 6, resource: { buffer: scratch.gdnY } },
          { binding: 7, resource: { buffer: gdnU } },
        ],
      });

      gpuLayers.push({
        kind: 'gdn',
        attnNorm,
        postNorm,
        qkv,
        gate,
        beta,
        alpha,
        out,
        convBg,
        stepBg,
        ffnGate,
        ffnUp,
        ffnDown,
        resAttnBg,
        resFfnBg,
        postBg,
        postU,
      });
    } else {
      const q = makeMatvecOp(ml.q, scratch.xn, scratch.qg, 0, `blk.${li}.attn_q`);
      const k = makeMatvecOp(ml.k, scratch.xn, scratch.k, 0, `blk.${li}.attn_k`);
      const v = makeMatvecOp(ml.v, scratch.xn, scratch.v, 0, `blk.${li}.attn_v`);
      const o = makeMatvecOp(ml.o, scratch.att, scratch.attnOut, 0, `blk.${li}.attn_output`);
      const qkPacked = new Float32Array(cfg.head_dim * 2);
      qkPacked.set(new Float32Array(wasm.memory.buffer, ml.q_norm_ptr, cfg.head_dim), 0);
      qkPacked.set(new Float32Array(wasm.memory.buffer, ml.k_norm_ptr, cfg.head_dim), cfg.head_dim);
      const qkNormW = device.createBuffer({
        size: Math.max(16, pad4(qkPacked.byteLength)),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(qkNormW, 0, qkPacked);

      const kvK = createZeroStorage(cfg.max_ctx * KV_DIM * 4);
      const kvV = createZeroStorage(cfg.max_ctx * KV_DIM * 4);
      stateBuffersToZero.push(kvK, kvV);

      const prepBg = device.createBindGroup({
        layout: pipes.fullPrep.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: scratch.qg } },
          { binding: 1, resource: { buffer: scratch.k } },
          { binding: 2, resource: { buffer: scratch.v } },
          { binding: 3, resource: { buffer: qkNormW } },
          { binding: 4, resource: { buffer: scratch.q } },
          { binding: 5, resource: { buffer: kvK } },
          { binding: 6, resource: { buffer: kvV } },
          { binding: 7, resource: { buffer: fullPrepU } },
        ],
      });
      const attnBg = device.createBindGroup({
        layout: pipes.fullAttn.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: scratch.q } },
          { binding: 1, resource: { buffer: scratch.qg } },
          { binding: 2, resource: { buffer: kvK } },
          { binding: 3, resource: { buffer: kvV } },
          { binding: 4, resource: { buffer: scratch.att } },
          { binding: 5, resource: { buffer: fullAttnU } },
        ],
      });

      gpuLayers.push({
        kind: 'full',
        attnNorm,
        postNorm,
        q,
        k,
        v,
        o,
        prepBg,
        attnBg,
        ffnGate,
        ffnUp,
        ffnDown,
        resAttnBg,
        resFfnBg,
        postBg,
        postU,
      });
    }
  }

  // Output norm + lm_head split cleanly into 2 chunks (each <= 104 MiB < 128 MiB default limit!)
  if (onProgress) onProgress('gpu_upload', N_LAYER + 1, N_LAYER + 2);
  const outputNorm = makeNormOp(manifest.output_norm_ptr, scratch.x, scratch.xn);
  const head = manifest.lm_head;
  const rowBytes = head.bytes / head.rows;
  const halfRows = Math.floor(head.rows / 2);
  const remRows = head.rows - halfRows;
  const lmHead0 = makeMatvecOp(
    { off: head.off, bytes: halfRows * rowBytes, ty: head.ty, rows: halfRows, cols: head.cols },
    scratch.xn,
    scratch.logits,
    0,
    'lm_head.0',
  );
  const lmHead1 = makeMatvecOp(
    { off: head.off + halfRows * rowBytes, bytes: remRows * rowBytes, ty: head.ty, rows: remRows, cols: head.cols },
    scratch.xn,
    scratch.logits,
    halfRows,
    'lm_head.1',
  );
  if (onProgress) onProgress('gpu_upload', N_LAYER + 2, N_LAYER + 2);

  // Reusable WASM scratch for 1-row embed lookup (4 KB)
  const embedWasmPtr = wasm.denno_alloc(E * 4);
  const embedTmp = new Float32Array(E);
  let refusalCalibrated = false;
  let lastRms = new Float32Array(N_LAYER);

  function syncControlsFromWasm() {
    const ptr = wasm.denno_alloc(N_LAYER * 4 * 4);
    const n = wasm.denno_read_controls(ptr, N_LAYER);
    const arr = new Float32Array(wasm.memory.buffer, ptr, n * 4);
    device.queue.writeBuffer(scratch.controls, 0, arr);
    wasm.denno_dealloc(ptr, N_LAYER * 4 * 4);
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
    const enc = device.createCommandEncoder();
    for (const b of stateBuffersToZero) enc.clearBuffer(b);
    device.queue.submit([enc.finish()]);
  }

  function dispatchOp(pass, op) {
    pass.setPipeline(op.pipe);
    pass.setBindGroup(0, op.bg);
    pass.dispatchWorkgroups(op.wgX);
  }

  function encodeForwardPass(tokenId, pos, opts) {
    const needLogits = !!(opts && opts.needLogits);
    const captureFlag = opts && opts.capture ? 1 : 0;
    const history = opts && opts.history ? opts.history : null;
    const repeatPenalty = (opts && opts.repeatPenalty) || 1.12;

    // 1. Dequantize 1 embedding row (4 KB) in WASM and upload to scratch.x
    wasm.denno_embed_row(tokenId >>> 0, embedWasmPtr, E);
    embedTmp.set(new Float32Array(wasm.memory.buffer, embedWasmPtr, E));
    device.queue.writeBuffer(scratch.x, 0, embedTmp);

    // 2. Update position uniforms for Full Attention layers
    const fpArr = new ArrayBuffer(32);
    const fpU = new Uint32Array(fpArr);
    const fpF = new Float32Array(fpArr);
    fpU[0] = cfg.n_head;
    fpU[1] = cfg.n_kv_head;
    fpU[2] = cfg.head_dim;
    fpU[3] = cfg.n_rot;
    fpU[4] = pos;
    fpU[5] = cfg.max_ctx;
    fpF[6] = cfg.rope_theta;
    fpF[7] = cfg.rms_eps;
    device.queue.writeBuffer(fullPrepU, 0, fpU);

    const faU = new Uint32Array([cfg.n_head, cfg.n_kv_head, cfg.head_dim, pos + 1]);
    device.queue.writeBuffer(fullAttnU, 0, faU);

    // Update post-layer uniform flags (refusal_ready, capture_flag)
    const refFlag = refusalCalibrated && !captureFlag ? 1 : 0;
    for (let li = 0; li < N_LAYER; li++) {
      device.queue.writeBuffer(gpuLayers[li].postU, 0, new Uint32Array([E, li, refFlag, captureFlag]));
    }

    if (needLogits && history && history.length > 0 && repeatPenalty > 1.001) {
      const hLen = Math.min(history.length, cfg.max_ctx);
      device.queue.writeBuffer(scratch.historyBuf, 0, new Uint32Array(history.slice(-hLen)));
      const rpArr = new ArrayBuffer(16);
      const rpU = new Uint32Array(rpArr);
      rpU[0] = hLen;
      rpU[1] = VOCAB;
      new Float32Array(rpArr)[2] = repeatPenalty;
      device.queue.writeBuffer(repPenU, 0, rpU);
    }

    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    const resWg = Math.ceil(E / 256);
    const swigluWg = Math.ceil(FF / 256);
    const convWg = Math.ceil(QKV_DIM / 64);

    for (let li = 0; li < N_LAYER; li++) {
      const l = gpuLayers[li];
      dispatchOp(pass, l.attnNorm);

      if (l.kind === 'gdn') {
        dispatchOp(pass, l.qkv);
        dispatchOp(pass, l.gate);
        dispatchOp(pass, l.beta);
        dispatchOp(pass, l.alpha);

        pass.setPipeline(pipes.gdnConv);
        pass.setBindGroup(0, l.convBg);
        pass.dispatchWorkgroups(convWg);

        pass.setPipeline(pipes.gdnStep);
        pass.setBindGroup(0, l.stepBg);
        pass.dispatchWorkgroups(cfg.ssm_nv);

        dispatchOp(pass, l.out);
      } else {
        dispatchOp(pass, l.q);
        dispatchOp(pass, l.k);
        dispatchOp(pass, l.v);

        pass.setPipeline(pipes.fullPrep);
        pass.setBindGroup(0, l.prepBg);
        pass.dispatchWorkgroups(cfg.n_head + cfg.n_kv_head);

        pass.setPipeline(pipes.fullAttn);
        pass.setBindGroup(0, l.attnBg);
        pass.dispatchWorkgroups(cfg.n_head);

        dispatchOp(pass, l.o);
      }

      // Residual 1 (needle attn_scale)
      pass.setPipeline(pipes.resAdd);
      pass.setBindGroup(0, l.resAttnBg);
      pass.dispatchWorkgroups(resWg);

      // SwiGLU FFN
      dispatchOp(pass, l.postNorm);
      dispatchOp(pass, l.ffnGate);
      dispatchOp(pass, l.ffnUp);
      pass.setPipeline(pipes.swiglu);
      pass.setBindGroup(0, swigluBg);
      pass.dispatchWorkgroups(swigluWg);
      dispatchOp(pass, l.ffnDown);

      // Residual 2 (needle ffn_scale)
      pass.setPipeline(pipes.resAdd);
      pass.setBindGroup(0, l.resFfnBg);
      pass.dispatchWorkgroups(resWg);

      // Refusal abliteration + RMS telemetry (+ optional hidden capture)
      pass.setPipeline(pipes.postLayer);
      pass.setBindGroup(0, l.postBg);
      pass.dispatchWorkgroups(1);
    }

    if (needLogits) {
      dispatchOp(pass, outputNorm);
      dispatchOp(pass, lmHead0);
      dispatchOp(pass, lmHead1);

      if (history && history.length > 0 && repeatPenalty > 1.001) {
        const hLen = Math.min(history.length, cfg.max_ctx);
        pass.setPipeline(pipes.repPenalty);
        pass.setBindGroup(0, repPenBg);
        pass.dispatchWorkgroups(Math.ceil(hLen / 64));
      }

      pass.setPipeline(pipes.topk);
      pass.setBindGroup(0, topkBg);
      pass.dispatchWorkgroups(TOPK_GROUPS);
    }

    pass.end();

    if (needLogits) {
      enc.copyBufferToBuffer(scratch.topIds, 0, readback.topIds, 0, TOPK_TOTAL * 4);
      enc.copyBufferToBuffer(scratch.topVals, 0, readback.topVals, 0, TOPK_TOTAL * 4);
      enc.copyBufferToBuffer(scratch.layerRms, 0, readback.rms, 0, N_LAYER * 4);
    }
    if (captureFlag) {
      enc.copyBufferToBuffer(scratch.captureBuf, 0, readback.capture, 0, N_LAYER * E * 4);
    }

    device.queue.submit([enc.finish()]);
  }

  async function readTopAndRms() {
    await Promise.all([
      readback.topIds.mapAsync(GPUMapMode.READ),
      readback.topVals.mapAsync(GPUMapMode.READ),
      readback.rms.mapAsync(GPUMapMode.READ),
    ]);
    const ids = new Uint32Array(readback.topIds.getMappedRange()).slice();
    const vals = new Float32Array(readback.topVals.getMappedRange()).slice();
    lastRms = new Float32Array(readback.rms.getMappedRange()).slice();
    readback.topIds.unmap();
    readback.topVals.unmap();
    readback.rms.unmap();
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
    return { ids, vals, rms: lastRms };
  }

  async function capturePromptHidden(tokenIds) {
    resetState();
    const n = Math.min(tokenIds.length, cfg.max_ctx);
    for (let i = 0; i < n; i++) {
      encodeForwardPass(tokenIds[i], i, { needLogits: false, capture: i === n - 1 });
    }
    await readback.capture.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(readback.capture.getMappedRange()).slice();
    readback.capture.unmap();
    return out;
  }

  async function calibrateRefusal(refuseIds, benignIds) {
    // Temporarily upload neutral controls during calibration
    const neutral = new Float32Array(N_LAYER * 4);
    for (let i = 0; i < N_LAYER; i++) {
      neutral[i * 4] = 1.0;
      neutral[i * 4 + 1] = 1.0;
    }
    device.queue.writeBuffer(scratch.controls, 0, neutral);

    const hRef = await capturePromptHidden(refuseIds);
    const hBen = await capturePromptHidden(benignIds);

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

  async function generate({ promptIds, maxNew, temperature, topK, topP, repeatPenalty, seed, isAborted, onPrefill, onToken, onRms }) {
    if (deviceLost) throw new Error('WebGPU device lost');
    resetState();
    const maxPrompt = Math.max(1, cfg.max_ctx - maxNew - 8);
    const ids = promptIds.length > maxPrompt ? promptIds.slice(promptIds.length - maxPrompt) : promptIds.slice();
    const history = ids.slice();
    const rng = createRng(seed);

    // 1. Pipelined Prefill (zero GPU->CPU sync until the last prompt token!)
    const tPre0 = performance.now();
    for (let i = 0; i < ids.length; i++) {
      if (isAborted()) return { aborted: true, outputTokens: 0, promptTokens: ids.length, prefillTps: 0, decodeTps: 0 };
      const isLast = i === ids.length - 1;
      encodeForwardPass(ids[i], i, {
        needLogits: isLast,
        history,
        repeatPenalty,
      });
      if (!isLast && (i + 1) % 16 === 0 && onPrefill) {
        onPrefill(i + 1, ids.length);
      }
    }
    const first = await readTopAndRms();
    const preMs = Math.max(1, performance.now() - tPre0);
    const prefillTps = +(ids.length / (preMs / 1000)).toFixed(2);
    if (onPrefill) onPrefill(ids.length, ids.length);
    if (onRms) onRms(Array.from(first.rms));

    let nextTok = sampleTopCandidates(first.ids, first.vals, temperature, topK, topP, rng);
    let pos = ids.length;
    let steps = 0;
    const tDec0 = performance.now();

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
        steps += 1;

        const elapsed = Math.max(0.001, (performance.now() - tDec0) / 1000);
        const decodeTps = +(steps / elapsed).toFixed(2);
        if (piece && onToken) onToken(piece, steps, decodeTps, prefillTps);

        if (steps >= maxNew || pos + 1 >= cfg.max_ctx) break;

        encodeForwardPass(nextTok, pos, {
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

    const decMs = Math.max(1, performance.now() - tDec0);
    const decodeTps = steps > 0 ? +(steps / (decMs / 1000)).toFixed(2) : 0;
    return {
      aborted: isAborted(),
      outputTokens: steps,
      promptTokens: ids.length,
      prefillTps,
      decodeTps,
    };
  }

  return {
    adapterName: probe.adapterName,
    isLost: () => deviceLost,
    syncControlsFromWasm,
    calibrateRefusal,
    generate,
  };
}
