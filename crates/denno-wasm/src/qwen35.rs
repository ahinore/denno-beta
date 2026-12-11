//! Pure-Rust Qwen3.5-0.8B hybrid GDN + Full-Attention inference engine with
//! zero-copy GGUF quantized weights, live per-layer brain-probe inhibition, and
//! contrastive refusal-direction abliteration.

use crate::gguf::GgufIndex;
use crate::kquant::{dequant_row_into, f16_to_f32_bits, f32_to_f16_bits, matvec_quant, GgmlType, QuantAct};

#[derive(Clone, Copy, Debug)]
struct WeightView {
    off: usize,
    len: usize,
    ty: GgmlType,
    k: usize,
    n: usize,
}

impl WeightView {
    fn from_gguf(gguf: &GgufIndex, name: &str, expect_k: usize, expect_n: usize) -> Result<Self, String> {
        let t = gguf.tensor(name)?;
        let k = t.dims.first().copied().unwrap_or(0) as usize;
        let n = t.dims.get(1).copied().unwrap_or(1) as usize;
        if k != expect_k || n != expect_n {
            return Err(format!(
                "qwen35: tensor {name} shape ({k},{n}) != expected ({expect_k},{expect_n})"
            ));
        }
        Ok(Self {
            off: t.byte_offset,
            len: t.byte_len,
            ty: t.ty,
            k,
            n,
        })
    }

    #[inline]
    fn matvec(&self, data: &[u8], x: &[f32], qa: &mut QuantAct, out: &mut [f32]) {
        matvec_quant(
            self.ty,
            &data[self.off..self.off + self.len],
            self.k,
            self.n,
            x,
            qa,
            out,
        );
    }
}

fn load_f32_vec(gguf: &GgufIndex, data: &[u8], name: &str, expect_elems: usize) -> Result<Vec<f32>, String> {
    let t = gguf.tensor(name)?;
    let elems: usize = t.dims.iter().map(|&d| d as usize).product();
    if elems != expect_elems {
        return Err(format!(
            "qwen35: tensor {name} elems {elems} != expected {expect_elems}"
        ));
    }
    let mut out = vec![0.0f32; elems];
    dequant_row_into(t.ty, &data[t.byte_offset..t.byte_offset + t.byte_len], &mut out);
    Ok(out)
}

fn load_optional_f32_vec(
    gguf: &GgufIndex,
    data: &[u8],
    name: &str,
    expect_elems: usize,
) -> Result<Option<Vec<f32>>, String> {
    if !gguf.tensors.contains_key(name) {
        return Ok(None);
    }
    load_f32_vec(gguf, data, name, expect_elems).map(Some)
}

enum AttnKind {
    Gdn {
        qkv_w: WeightView,
        gate_w: WeightView,
        beta_w: WeightView,
        alpha_w: WeightView,
        out_w: WeightView,
        conv1d: Vec<f32>,   // [qkv_dim * d_conv]
        ssm_a: Vec<f32>,    // [n_v_heads]
        ssm_dt: Vec<f32>,   // [n_v_heads]
        ssm_norm: Vec<f32>, // [head_v_dim]
    },
    Full {
        q_w: WeightView, // [e -> heads * 2 * dh]
        k_w: WeightView, // [e -> kv_heads * dh]
        v_w: WeightView, // [e -> kv_heads * dh]
        o_w: WeightView, // [heads * dh -> e]
        q_norm_w: Vec<f32>, // [dh], ones when !has_qk_norm
        k_norm_w: Vec<f32>, // [dh], ones when !has_qk_norm
        q_bias: Option<Vec<f32>>, // [q_out]
        k_bias: Option<Vec<f32>>, // [kv_dim]
        v_bias: Option<Vec<f32>>, // [kv_dim]
        full_idx: usize,
    },
}

struct Layer {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    attn: AttnKind,
    ffn_gate: WeightView,
    ffn_up: WeightView,
    ffn_down: WeightView,
}

#[derive(Clone, Debug)]
pub struct ModelConfig {
    /// `general.architecture` as reported by the GGUF (e.g. `qwen35`, `qwen2`, `llama`, `qwen3`).
    pub arch: String,
    /// Full-attention layers carry a sigmoid output gate (second half of `attn_q`).
    pub has_attn_gate: bool,
    /// Full-attention layers apply per-head RMSNorm to Q/K (`attn_{q,k}_norm.weight`).
    pub has_qk_norm: bool,
    /// RoPE uses the NeoX split-half pairing instead of the interleaved (2d, 2d+1) pairing.
    pub rope_neox: bool,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub ssm_d_conv: usize,
    pub ssm_dk: usize,
    pub ssm_dv: usize,
    pub ssm_nk: usize,
    pub ssm_nv: usize,
    pub vocab_size: usize,
    pub max_ctx: usize,
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufIndex) -> Result<Self, String> {
        let arch = gguf
            .get_str("general.architecture")
            .unwrap_or("qwen35")
            .to_string();
        // Only the supported standard-Transformer / hybrid families are accepted;
        // anything else (e.g. `gpt2`) fails closed before any tensor is touched.
        let is_qwen35 = arch == "qwen35" || arch == "qwen3_5";
        if !matches!(arch.as_str(), "qwen35" | "qwen3_5" | "qwen2" | "llama" | "qwen3") {
            return Err(format!(
                "qwen35: unsupported architecture '{arch}' (expected qwen35/qwen3_5/qwen2/llama/qwen3)"
            ));
        }
        // `qwen3_5` is a spelling alias for `qwen35`; accept either metadata prefix.
        let prefixes: Vec<&str> = if arch == "qwen3_5" {
            vec!["qwen3_5", "qwen35"]
        } else {
            vec![arch.as_str()]
        };
        let key_u64 = |suffix: &str| -> Option<u64> {
            prefixes
                .iter()
                .find_map(|p| gguf.get_u64(&format!("{p}.{suffix}")))
        };
        let key_f32 = |suffix: &str| -> Option<f32> {
            prefixes
                .iter()
                .find_map(|p| gguf.get_f32(&format!("{p}.{suffix}")))
        };

        let has_attn_gate = is_qwen35;
        let has_qk_norm = is_qwen35 || arch == "qwen3";
        let rope_neox = !is_qwen35;

        let n_layer = key_u64("block_count").unwrap_or(if is_qwen35 { 24 } else { 28 }) as usize;
        let n_embd = key_u64("embedding_length").unwrap_or(if is_qwen35 { 1024 } else { 1536 }) as usize;
        let n_ff = key_u64("feed_forward_length").unwrap_or(if is_qwen35 { 3584 } else { 8960 }) as usize;
        let n_head = key_u64("attention.head_count").unwrap_or(if is_qwen35 { 8 } else { 12 }) as usize;
        let n_kv_head = key_u64("attention.head_count_kv").unwrap_or(2) as usize;
        let head_dim = key_u64("attention.key_length").unwrap_or(if is_qwen35 { 256 } else { 128 }) as usize;
        // NeoX families rotate the full head by default; qwen35 rotates a 64-wide prefix.
        let n_rot = key_u64("rope.dimension_count")
            .map(|v| v as usize)
            .unwrap_or(if is_qwen35 { 64 } else { head_dim });
        let rope_theta = key_f32("rope.freq_base").unwrap_or(if is_qwen35 {
            10_000_000.0
        } else if arch == "llama" {
            10_000.0
        } else {
            1_000_000.0
        });
        let rms_eps = key_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let ssm_d_conv = key_u64("ssm.conv_kernel").unwrap_or(4) as usize;
        let ssm_dk = key_u64("ssm.state_size").unwrap_or(128) as usize;
        let ssm_nk = key_u64("ssm.group_count").unwrap_or(16) as usize;
        let ssm_nv = key_u64("ssm.time_step_rank").unwrap_or(16) as usize;
        let ssm_inner = key_u64("ssm.inner_size").unwrap_or(2048) as usize;
        let ssm_dv = if ssm_nv > 0 { ssm_inner / ssm_nv } else { 128 };
        let emb_t = gguf.tensor("token_embd.weight")?;
        let vocab_size = emb_t.dims.get(1).copied().unwrap_or(248320) as usize;

        // Fail closed on degenerate metadata: every one of these counts is used as a
        // divisor or slice stride in the forward pass, so zero/odd values would panic
        // (division by zero / out-of-bounds) instead of producing a clean error.
        if n_layer == 0 || n_embd == 0 || n_ff == 0 || vocab_size == 0 {
            return Err(format!(
                "qwen35: degenerate dims (n_layer={n_layer}, n_embd={n_embd}, n_ff={n_ff}, vocab={vocab_size})"
            ));
        }
        if n_head == 0 || n_kv_head == 0 || head_dim == 0 {
            return Err(format!(
                "qwen35: degenerate attention dims (n_head={n_head}, n_kv_head={n_kv_head}, head_dim={head_dim})"
            ));
        }
        if n_head % n_kv_head != 0 {
            return Err(format!(
                "qwen35: n_head {n_head} not divisible by n_kv_head {n_kv_head}"
            ));
        }
        if n_rot == 0 || n_rot % 2 != 0 || n_rot > head_dim {
            return Err(format!(
                "qwen35: invalid rope.dimension_count {n_rot} (must be even and <= head_dim {head_dim})"
            ));
        }
        if ssm_d_conv == 0 || ssm_dk == 0 || ssm_nk == 0 || ssm_nv == 0 || ssm_dv == 0 {
            return Err(format!(
                "qwen35: degenerate ssm dims (conv={ssm_d_conv}, dk={ssm_dk}, nk={ssm_nk}, nv={ssm_nv}, dv={ssm_dv})"
            ));
        }

        Ok(Self {
            arch,
            has_attn_gate,
            has_qk_norm,
            rope_neox,
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_kv_head,
            head_dim,
            n_rot,
            rope_theta,
            rms_eps,
            ssm_d_conv,
            ssm_dk,
            ssm_dv,
            ssm_nk,
            ssm_nv,
            vocab_size,
            max_ctx: 1536,
        })
    }

    pub fn ssm_kd(&self) -> usize {
        self.ssm_nk * self.ssm_dk
    }
    pub fn ssm_vd(&self) -> usize {
        self.ssm_nv * self.ssm_dv
    }
    pub fn ssm_qkv_dim(&self) -> usize {
        2 * self.ssm_kd() + self.ssm_vd()
    }
}

/// Per-layer neural intervention compiled from active brain-probe needles.
#[derive(Clone, Copy, Debug)]
pub struct LayerControl {
    pub attn_scale: f32,
    pub ffn_scale: f32,
    pub abliterate_alpha: f32,
    pub jitter: f32,
}

impl Default for LayerControl {
    fn default() -> Self {
        Self {
            attn_scale: 1.0,
            ffn_scale: 1.0,
            abliterate_alpha: 0.0,
            jitter: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NeedleSpec {
    /// 0=prefrontal, 1=broca, 2=wernicke, 3=hippocampus, 4=parietal, 5=brainstem
    pub zone_id: u32,
    /// 0=inhibit, 1=abliterate
    pub mode: u32,
    pub depth: f32,
    pub twist: f32,
    pub layer_start: usize,
    pub layer_end: usize,
}

pub struct SessionState {
    pub pos: usize,
    // GDN states indexed by layer_idx (empty vec for full-attention layers).
    gdn_conv: Vec<Vec<f32>>,
    gdn_ssm: Vec<Vec<f32>>,
    // Full-attention f16 KV caches indexed by full_idx: [max_ctx * kv_dim].
    kv_k: Vec<Vec<u16>>,
    kv_v: Vec<Vec<u16>>,
    // Live telemetry per layer.
    pub layer_rms: Vec<f32>,
    pub refusal_proj_sum: f32,
    pub noise_step: u64,
}

impl SessionState {
    fn new(cfg: &ModelConfig, layers: &[Layer]) -> Self {
        let cs = cfg.ssm_d_conv.saturating_sub(1);
        let conv_len = cfg.ssm_qkv_dim() * cs;
        let ssm_len = cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv;
        let mut gdn_conv = Vec::with_capacity(cfg.n_layer);
        let mut gdn_ssm = Vec::with_capacity(cfg.n_layer);
        let mut n_full = 0usize;
        for l in layers {
            match l.attn {
                AttnKind::Gdn { .. } => {
                    gdn_conv.push(vec![0.0f32; conv_len]);
                    gdn_ssm.push(vec![0.0f32; ssm_len]);
                }
                AttnKind::Full { .. } => {
                    gdn_conv.push(Vec::new());
                    gdn_ssm.push(Vec::new());
                    n_full += 1;
                }
            }
        }
        let kv_dim = cfg.n_kv_head * cfg.head_dim;
        let kv_k = (0..n_full).map(|_| vec![0u16; cfg.max_ctx * kv_dim]).collect();
        let kv_v = (0..n_full).map(|_| vec![0u16; cfg.max_ctx * kv_dim]).collect();
        Self {
            pos: 0,
            gdn_conv,
            gdn_ssm,
            kv_k,
            kv_v,
            layer_rms: vec![0.0f32; cfg.n_layer],
            refusal_proj_sum: 0.0,
            noise_step: 1,
        }
    }

    fn new_gpu_slim(n_layer: usize) -> Self {
        Self {
            pos: 0,
            gdn_conv: Vec::new(),
            gdn_ssm: Vec::new(),
            kv_k: Vec::new(),
            kv_v: Vec::new(),
            layer_rms: vec![0.0f32; n_layer],
            refusal_proj_sum: 0.0,
            noise_step: 1,
        }
    }

    /// Zero and release the CPU-only recurrent/KV caches once the weights have
    /// been handed to WebGPU. After this the CPU forward path is disabled
    /// (`weights_released_for_gpu`), so the caches will never be read again.
    fn release_caches(&mut self) {
        self.pos = 0;
        for v in &mut self.gdn_conv {
            v.clear();
            v.shrink_to_fit();
        }
        for v in &mut self.gdn_ssm {
            v.clear();
            v.shrink_to_fit();
        }
        for v in &mut self.kv_k {
            v.clear();
            v.shrink_to_fit();
        }
        for v in &mut self.kv_v {
            v.clear();
            v.shrink_to_fit();
        }
        self.layer_rms.fill(0.0);
        self.refusal_proj_sum = 0.0;
        self.noise_step = 1;
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for v in &mut self.gdn_conv {
            v.fill(0.0);
        }
        for v in &mut self.gdn_ssm {
            v.fill(0.0);
        }
        for v in &mut self.kv_k {
            v.fill(0);
        }
        for v in &mut self.kv_v {
            v.fill(0);
        }
        self.layer_rms.fill(0.0);
        self.refusal_proj_sum = 0.0;
        self.noise_step = 1;
    }
}

struct Scratch {
    x: Vec<f32>,
    xn: Vec<f32>,
    attn_out: Vec<f32>,
    qkv: Vec<f32>,
    conv_out: Vec<f32>,
    z: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
    gdn_y: Vec<f32>,
    sk: Vec<f32>,
    delta: Vec<f32>,
    qg: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    scores: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_out: Vec<f32>,
    logits: Vec<f32>,
    qa: QuantAct,
}

impl Scratch {
    fn new(cfg: &ModelConfig) -> Self {
        let qkv_dim = cfg.ssm_qkv_dim();
        let vd = cfg.ssm_vd();
        let kv_dim = cfg.n_kv_head * cfg.head_dim;
        let max_k = cfg.n_ff.max(qkv_dim).max(cfg.n_head * cfg.head_dim).max(cfg.n_embd);
        Self {
            x: vec![0.0; cfg.n_embd],
            xn: vec![0.0; cfg.n_embd],
            attn_out: vec![0.0; cfg.n_embd],
            qkv: vec![0.0; qkv_dim],
            conv_out: vec![0.0; qkv_dim],
            z: vec![0.0; vd],
            beta: vec![0.0; cfg.ssm_nv],
            alpha: vec![0.0; cfg.ssm_nv],
            gdn_y: vec![0.0; vd],
            sk: vec![0.0; cfg.ssm_dv],
            delta: vec![0.0; cfg.ssm_dv],
            qg: vec![0.0; cfg.n_head * 2 * cfg.head_dim],
            q: vec![0.0; cfg.n_head * cfg.head_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            att: vec![0.0; cfg.n_head * cfg.head_dim],
            scores: vec![0.0; cfg.max_ctx],
            ffn_gate: vec![0.0; cfg.n_ff],
            ffn_up: vec![0.0; cfg.n_ff],
            ffn_out: vec![0.0; cfg.n_embd],
            logits: vec![0.0; cfg.vocab_size],
            qa: QuantAct::new(max_k),
        }
    }

    fn new_empty() -> Self {
        Self {
            x: Vec::new(),
            xn: Vec::new(),
            attn_out: Vec::new(),
            qkv: Vec::new(),
            conv_out: Vec::new(),
            z: Vec::new(),
            beta: Vec::new(),
            alpha: Vec::new(),
            gdn_y: Vec::new(),
            sk: Vec::new(),
            delta: Vec::new(),
            qg: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            att: Vec::new(),
            scores: Vec::new(),
            ffn_gate: Vec::new(),
            ffn_up: Vec::new(),
            ffn_out: Vec::new(),
            logits: Vec::new(),
            qa: QuantAct::new(0),
        }
    }
}

pub struct Qwen35Engine {
    data: Vec<u8>,
    pub cfg: ModelConfig,
    embed: WeightView,
    lm_head: Option<WeightView>,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    pub state: SessionState,
    scratch: Scratch,
    pub controls: Vec<LayerControl>,
    /// Unit refusal-direction vector per layer (`[n_layer][n_embd]`) extracted via contrastive pass.
    pub refusal_dirs: Vec<Vec<f32>>,
    pub refusal_calibrated: bool,
    /// Set by [`Qwen35Engine::release_weights_keep_embed`] or [`Qwen35Engine::new_gpu_slim`]
    /// once the full GGUF weight buffer is absent. Any accidental CPU forward path fails closed.
    pub weights_released_for_gpu: bool,
    /// Byte length of the GGUF header prefix (`gguf.data_offset`) needed to re-parse
    /// tokenizer + config in a fresh slim WASM instance after WebGPU upload.
    header_len: usize,
}

impl Qwen35Engine {
    pub fn from_gguf_bytes(data: Vec<u8>, gguf: &GgufIndex) -> Result<Self, String> {
        let cfg = ModelConfig::from_gguf(gguf)?;
        let e = cfg.n_embd;
        let ff = cfg.n_ff;
        let qkv_dim = cfg.ssm_qkv_dim();
        let vd = cfg.ssm_vd();
        let kv_dim = cfg.n_kv_head * cfg.head_dim;

        let embed = WeightView::from_gguf(gguf, "token_embd.weight", e, cfg.vocab_size)?;
        let lm_head = if gguf.tensors.contains_key("output.weight") {
            Some(WeightView::from_gguf(gguf, "output.weight", e, cfg.vocab_size)?)
        } else {
            None
        };
        let output_norm = load_f32_vec(gguf, &data, "output_norm.weight", e)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut full_idx = 0usize;
        for li in 0..cfg.n_layer {
            let p = format!("blk.{li}.");
            let attn_norm = load_f32_vec(gguf, &data, &format!("{p}attn_norm.weight"), e)?;
            // Standard Transformers name the post-attention norm `ffn_norm.weight`;
            // qwen35 calls it `post_attention_norm.weight`. Prefer the qwen35 name,
            // fall back to `ffn_norm.weight` for qwen2/llama/qwen3 checkpoints.
            let post_norm_name = if gguf
                .tensors
                .contains_key(&format!("{p}post_attention_norm.weight"))
            {
                format!("{p}post_attention_norm.weight")
            } else {
                format!("{p}ffn_norm.weight")
            };
            let post_norm = load_f32_vec(gguf, &data, &post_norm_name, e)?;
            let ffn_gate = WeightView::from_gguf(gguf, &format!("{p}ffn_gate.weight"), e, ff)?;
            let ffn_up = WeightView::from_gguf(gguf, &format!("{p}ffn_up.weight"), e, ff)?;
            let ffn_down = WeightView::from_gguf(gguf, &format!("{p}ffn_down.weight"), ff, e)?;

            let is_full = gguf.tensors.contains_key(&format!("{p}attn_q.weight"));
            let attn = if is_full {
                let idx = full_idx;
                full_idx += 1;
                let q_out_dim = if cfg.has_attn_gate {
                    cfg.n_head * 2 * cfg.head_dim
                } else {
                    cfg.n_head * cfg.head_dim
                };
                let (q_norm_w, k_norm_w) = if cfg.has_qk_norm {
                    (
                        load_f32_vec(gguf, &data, &format!("{p}attn_q_norm.weight"), cfg.head_dim)?,
                        load_f32_vec(gguf, &data, &format!("{p}attn_k_norm.weight"), cfg.head_dim)?,
                    )
                } else {
                    // qwen2/llama apply no per-head QK-norm; identity weights keep
                    // the scratch shapes uniform (the forward pass skips the norm).
                    (vec![1.0f32; cfg.head_dim], vec![1.0f32; cfg.head_dim])
                };
                AttnKind::Full {
                    q_w: WeightView::from_gguf(
                        gguf,
                        &format!("{p}attn_q.weight"),
                        e,
                        q_out_dim,
                    )?,
                    k_w: WeightView::from_gguf(gguf, &format!("{p}attn_k.weight"), e, kv_dim)?,
                    v_w: WeightView::from_gguf(gguf, &format!("{p}attn_v.weight"), e, kv_dim)?,
                    o_w: WeightView::from_gguf(
                        gguf,
                        &format!("{p}attn_output.weight"),
                        cfg.n_head * cfg.head_dim,
                        e,
                    )?,
                    q_norm_w,
                    k_norm_w,
                    q_bias: load_optional_f32_vec(
                        gguf,
                        &data,
                        &format!("{p}attn_q.bias"),
                        q_out_dim,
                    )?,
                    k_bias: load_optional_f32_vec(
                        gguf,
                        &data,
                        &format!("{p}attn_k.bias"),
                        kv_dim,
                    )?,
                    v_bias: load_optional_f32_vec(
                        gguf,
                        &data,
                        &format!("{p}attn_v.bias"),
                        kv_dim,
                    )?,
                    full_idx: idx,
                }
            } else {
                AttnKind::Gdn {
                    qkv_w: WeightView::from_gguf(gguf, &format!("{p}attn_qkv.weight"), e, qkv_dim)?,
                    gate_w: WeightView::from_gguf(gguf, &format!("{p}attn_gate.weight"), e, vd)?,
                    beta_w: WeightView::from_gguf(
                        gguf,
                        &format!("{p}ssm_beta.weight"),
                        e,
                        cfg.ssm_nv,
                    )?,
                    alpha_w: WeightView::from_gguf(
                        gguf,
                        &format!("{p}ssm_alpha.weight"),
                        e,
                        cfg.ssm_nv,
                    )?,
                    out_w: WeightView::from_gguf(gguf, &format!("{p}ssm_out.weight"), vd, e)?,
                    conv1d: load_f32_vec(
                        gguf,
                        &data,
                        &format!("{p}ssm_conv1d.weight"),
                        qkv_dim * cfg.ssm_d_conv,
                    )?,
                    ssm_a: load_f32_vec(gguf, &data, &format!("{p}ssm_a"), cfg.ssm_nv)?,
                    ssm_dt: load_f32_vec(gguf, &data, &format!("{p}ssm_dt.bias"), cfg.ssm_nv)?,
                    ssm_norm: load_f32_vec(
                        gguf,
                        &data,
                        &format!("{p}ssm_norm.weight"),
                        cfg.ssm_dv,
                    )?,
                }
            };

            layers.push(Layer {
                attn_norm,
                post_norm,
                attn,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let state = SessionState::new(&cfg, &layers);
        let scratch = Scratch::new(&cfg);
        let controls = vec![LayerControl::default(); cfg.n_layer];
        let refusal_dirs = vec![vec![0.0f32; e]; cfg.n_layer];

        Ok(Self {
            data,
            cfg,
            embed,
            lm_head,
            output_norm,
            layers,
            state,
            scratch,
            controls,
            refusal_dirs,
            refusal_calibrated: false,
            weights_released_for_gpu: false,
            header_len: gguf.data_offset,
        })
    }

    /// Construct a slim engine that holds only the quantized `token_embd.weight`
    /// slice (offset 0) plus per-layer needle controls, with zero CPU KV/GDN/scratch
    /// buffers. Used after WebGPU upload to re-instantiate a small `WebAssembly.Memory`
    /// so the browser / iOS Safari can return the full ~0.5–1.3 GB GGUF RAM to the OS.
    pub fn new_gpu_slim(
        cfg: ModelConfig,
        embed_bytes: Vec<u8>,
        embed_ty: GgmlType,
    ) -> Result<Self, String> {
        let row_b = embed_ty
            .row_bytes(cfg.n_embd)
            .ok_or_else(|| format!("qwen35: invalid embed row width {} for {embed_ty:?}", cfg.n_embd))?;
        let expected = cfg
            .vocab_size
            .checked_mul(row_b)
            .ok_or_else(|| "qwen35: embed byte length overflow".to_string())?;
        if embed_bytes.len() != expected {
            return Err(format!(
                "qwen35: slim embed len mismatch (got {}, expected {expected})",
                embed_bytes.len()
            ));
        }
        let n_layer = cfg.n_layer;
        let embed = WeightView {
            off: 0,
            len: expected,
            ty: embed_ty,
            k: cfg.n_embd,
            n: cfg.vocab_size,
        };
        Ok(Self {
            data: embed_bytes,
            cfg,
            embed,
            lm_head: None,
            output_norm: Vec::new(),
            layers: Vec::new(),
            state: SessionState::new_gpu_slim(n_layer),
            scratch: Scratch::new_empty(),
            controls: vec![LayerControl::default(); n_layer],
            refusal_dirs: Vec::new(),
            refusal_calibrated: false,
            weights_released_for_gpu: true,
            header_len: 0,
        })
    }

    pub fn set_needles(&mut self, needles: &[NeedleSpec]) {
        for c in &mut self.controls {
            *c = LayerControl::default();
        }
        for n in needles {
            let depth = if n.depth.is_finite() {
                n.depth.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let twist = if n.twist.is_finite() {
                n.twist.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            if depth <= 0.01 {
                continue;
            }
            let lo = n.layer_start.min(self.cfg.n_layer.saturating_sub(1));
            let hi = n.layer_end.min(self.cfg.n_layer.saturating_sub(1));
            for li in lo..=hi {
                let c = &mut self.controls[li];
                if n.mode == 1 {
                    // Abliterate: remove refusal direction along residual stream; stronger with twist.
                    let alpha = depth * (0.75 + 0.65 * twist.abs());
                    c.abliterate_alpha = (c.abliterate_alpha + alpha).min(1.85);
                    // Gentle collateral attenuation if depth is extreme.
                    if depth > 0.85 {
                        c.ffn_scale *= 1.0 - (depth - 0.85) * 0.4;
                    }
                } else {
                    // Inhibit: attenuate attention/GDN & FFN residual updates in targeted layers.
                    let eff = depth * (0.68 + 0.22 * twist.abs());
                    let scale = (1.0 - eff * 0.62).clamp(0.28, 1.0);
                    c.attn_scale *= scale;
                    c.ffn_scale *= scale;
                    // Damage to speech/comprehension/brainstem injects mild deterministic neural jitter.
                    if matches!(n.zone_id, 1 | 2 | 5) && depth > 0.45 {
                        c.jitter = (c.jitter + (depth - 0.45) * 0.14).min(0.18);
                    }
                }
            }
        }
    }

    /// Extract real per-layer refusal directions `r_hat[li] = normalize(h_refuse[li] - h_benign[li])`
    /// using two short contrastive prompts (Arditi et al. difference-in-means abliteration).
    pub fn calibrate_refusal(&mut self, refuse_ids: &[u32], benign_ids: &[u32]) {
        if self.weights_released_for_gpu {
            // CPU forward path disabled: the calibration pass would need weights.
            return;
        }
        if refuse_ids.is_empty() || benign_ids.is_empty() {
            return;
        }
        let saved_controls = self.controls.clone();
        for c in &mut self.controls {
            *c = LayerControl::default();
        }
        let h_refuse = self.capture_last_token_hidden(refuse_ids);
        let h_benign = self.capture_last_token_hidden(benign_ids);

        for li in 0..self.cfg.n_layer {
            let mut diff = vec![0.0f32; self.cfg.n_embd];
            let mut norm2 = 0.0f32;
            for i in 0..self.cfg.n_embd {
                let d = h_refuse[li][i] - h_benign[li][i];
                diff[i] = d;
                norm2 += d * d;
            }
            let norm = norm2.sqrt();
            if norm > 1e-6 && norm.is_finite() {
                for v in &mut diff {
                    *v /= norm;
                }
                self.refusal_dirs[li] = diff;
            }
        }
        self.controls = saved_controls;
        self.state.reset();
        self.refusal_calibrated = true;
    }

    fn capture_last_token_hidden(&mut self, ids: &[u32]) -> Vec<Vec<f32>> {
        self.state.reset();
        let mut captured = vec![vec![0.0f32; self.cfg.n_embd]; self.cfg.n_layer];
        for (idx, &tok) in ids.iter().enumerate() {
            let record = idx + 1 == ids.len();
            self.forward_hidden(tok, if record { Some(&mut captured) } else { None });
        }
        captured
    }

    /// Advance 1 token through all 24 layers; computes logits only if `need_logits` is true!
    pub fn step_token(&mut self, token_id: u32, need_logits: bool) -> &[f32] {
        // Fail closed: once the raw weights have been released for WebGPU the
        // CPU forward pass cannot run. Return the (zeroed) logits buffer instead
        // of reading freed/compacted weight offsets (which would panic/OOB).
        if self.weights_released_for_gpu {
            return &self.scratch.logits;
        }
        self.forward_hidden(token_id, None);
        if need_logits {
            let e = self.cfg.n_embd;
            rmsnorm_into(
                &self.scratch.x,
                &self.output_norm,
                &mut self.scratch.xn,
                e,
                self.cfg.rms_eps,
            );
            let head = self.lm_head.unwrap_or(self.embed);
            head.matvec(
                &self.data,
                &self.scratch.xn,
                &mut self.scratch.qa,
                &mut self.scratch.logits,
            );
        }
        &self.scratch.logits
    }

    fn forward_hidden(&mut self, token_id: u32, mut capture: Option<&mut Vec<Vec<f32>>>) {
        if self.weights_released_for_gpu {
            return;
        }
        let e = self.cfg.n_embd;
        let pos = self.state.pos;
        if pos >= self.cfg.max_ctx {
            return;
        }
        // 1. Embedding lookup (on-demand dequant of 1 row).
        let tid = (token_id as usize).min(self.cfg.vocab_size.saturating_sub(1));
        let row_b = self.embed.ty.row_bytes(e).unwrap();
        let row_off = self.embed.off + tid * row_b;
        dequant_row_into(
            self.embed.ty,
            &self.data[row_off..row_off + row_b],
            &mut self.scratch.x,
        );
        self.state.refusal_proj_sum = 0.0;

        for li in 0..self.cfg.n_layer {
            let layer = &self.layers[li];
            let ctrl = self.controls[li];

            rmsnorm_into(
                &self.scratch.x,
                &layer.attn_norm,
                &mut self.scratch.xn,
                e,
                self.cfg.rms_eps,
            );

            match &layer.attn {
                AttnKind::Gdn {
                    qkv_w,
                    gate_w,
                    beta_w,
                    alpha_w,
                    out_w,
                    conv1d,
                    ssm_a,
                    ssm_dt,
                    ssm_norm,
                } => {
                    qkv_w.matvec(
                        &self.data,
                        &self.scratch.xn,
                        &mut self.scratch.qa,
                        &mut self.scratch.qkv,
                    );
                    gate_w.matvec(
                        &self.data,
                        &self.scratch.xn,
                        &mut self.scratch.qa,
                        &mut self.scratch.z,
                    );
                    beta_w.matvec(
                        &self.data,
                        &self.scratch.xn,
                        &mut self.scratch.qa,
                        &mut self.scratch.beta,
                    );
                    alpha_w.matvec(
                        &self.data,
                        &self.scratch.xn,
                        &mut self.scratch.qa,
                        &mut self.scratch.alpha,
                    );

                    // Causal depthwise conv1d (d_conv=4) + SiLU.
                    let d_conv = self.cfg.ssm_d_conv;
                    let cs = d_conv - 1;
                    let cd = self.cfg.ssm_qkv_dim();
                    let conv_st = &mut self.state.gdn_conv[li];
                    for c in 0..cd {
                        let st_c = &mut conv_st[c * cs..(c + 1) * cs];
                        let w_c = &conv1d[c * d_conv..(c + 1) * d_conv];
                        let cur = self.scratch.qkv[c];
                        let mut acc = 0.0f32;
                        for t in 0..cs {
                            acc += w_c[t] * st_c[t];
                        }
                        acc += w_c[cs] * cur;
                        // Roll conv state left by 1.
                        for t in 0..cs.saturating_sub(1) {
                            st_c[t] = st_c[t + 1];
                        }
                        if cs > 0 {
                            st_c[cs - 1] = cur;
                        }
                        self.scratch.conv_out[c] = silu(acc);
                    }

                    // Split q/k/v, L2-normalize q & k per head, scale q by 1/sqrt(dk).
                    let kd = self.cfg.ssm_kd();
                    let dk = self.cfg.ssm_dk;
                    let dv = self.cfg.ssm_dv;
                    let nk = self.cfg.ssm_nk;
                    let nv = self.cfg.ssm_nv;
                    let eps = self.cfg.rms_eps;
                    let q_scale = 1.0 / (dk as f32).sqrt();

                    for h in 0..nk {
                        let qo = h * dk;
                        l2_norm_in_place(&mut self.scratch.conv_out[qo..qo + dk], eps);
                        for v in &mut self.scratch.conv_out[qo..qo + dk] {
                            *v *= q_scale;
                        }
                        let ko = kd + h * dk;
                        l2_norm_in_place(&mut self.scratch.conv_out[ko..ko + dk], eps);
                    }

                    // Gated DeltaNet autoregressive state step per v-head.
                    let ssm_st = &mut self.state.gdn_ssm[li];
                    let q_slice = &self.scratch.conv_out[0..kd];
                    let k_slice = &self.scratch.conv_out[kd..2 * kd];
                    let v_slice = &self.scratch.conv_out[2 * kd..2 * kd + self.cfg.ssm_vd()];

                    for h in 0..nv {
                        let kh = h % nk;
                        let qh = &q_slice[kh * dk..(kh + 1) * dk];
                        let kh_v = &k_slice[kh * dk..(kh + 1) * dk];
                        let vh = &v_slice[h * dv..(h + 1) * dv];
                        let eg = (ssm_a[h] * softplus(self.scratch.alpha[h] + ssm_dt[h])).exp();
                        let b = sigmoid(self.scratch.beta[h]);
                        let s_head = &mut ssm_st[h * dk * dv..(h + 1) * dk * dv];
                        let o_head = &mut self.scratch.gdn_y[h * dv..(h + 1) * dv];

                        // 1. S *= eg; sk[c] = sum_r k[r] * S[r, c]
                        self.scratch.sk.fill(0.0);
                        for r in 0..dk {
                            let kr = kh_v[r];
                            let s_row = &mut s_head[r * dv..(r + 1) * dv];
                            for c in 0..dv {
                                let v = s_row[c] * eg;
                                s_row[c] = v;
                                self.scratch.sk[c] += kr * v;
                            }
                        }
                        // 2. d[c] = b * (v[c] - sk[c])
                        for c in 0..dv {
                            self.scratch.delta[c] = b * (vh[c] - self.scratch.sk[c]);
                        }
                        // 3. S[r, c] += k[r] * d[c]; o[c] = sum_r q[r] * S[r, c]
                        o_head.fill(0.0);
                        for r in 0..dk {
                            let kr = kh_v[r];
                            let qr = qh[r];
                            let s_row = &mut s_head[r * dv..(r + 1) * dv];
                            for c in 0..dv {
                                let v = s_row[c] + kr * self.scratch.delta[c];
                                s_row[c] = v;
                                o_head[c] += qr * v;
                            }
                        }
                        // 4. Gated RMSNorm with SiLU(z) (Qwen3.5 spec).
                        let ss: f32 = o_head.iter().map(|v| v * v).sum::<f32>() / dv as f32;
                        let inv = 1.0 / (ss + eps).sqrt();
                        let zh = &self.scratch.z[h * dv..(h + 1) * dv];
                        for c in 0..dv {
                            o_head[c] = o_head[c] * inv * ssm_norm[c] * silu(zh[c]);
                        }
                    }

                    out_w.matvec(
                        &self.data,
                        &self.scratch.gdn_y,
                        &mut self.scratch.qa,
                        &mut self.scratch.attn_out,
                    );
                }
                AttnKind::Full {
                    q_w,
                    k_w,
                    v_w,
                    o_w,
                    q_norm_w,
                    k_norm_w,
                    q_bias,
                    k_bias,
                    v_bias,
                    full_idx,
                } => {
                    let heads = self.cfg.n_head;
                    let kv_heads = self.cfg.n_kv_head;
                    let dh = self.cfg.head_dim;
                    let kv_dim = kv_heads * dh;
                    let q_dim = heads * dh;
                    // With a sigmoid output gate, `attn_q` holds [q | gate] per head
                    // (stride 2*dh); standard qwen2/llama/qwen3 store plain q (stride dh).
                    let q_stride = if self.cfg.has_attn_gate { 2 * dh } else { dh };
                    let eps = self.cfg.rms_eps;

                    q_w.matvec(
                        &self.data,
                        &self.scratch.xn,
                        &mut self.scratch.qa,
                        &mut self.scratch.qg,
                    );
                    k_w.matvec(
                        &self.data,
                        &self.scratch.xn,
                        &mut self.scratch.qa,
                        &mut self.scratch.k,
                    );
                    v_w.matvec(
                        &self.data,
                        &self.scratch.xn,
                        &mut self.scratch.qa,
                        &mut self.scratch.v,
                    );

                    // Optional QKV projection biases (qwen2 checkpoints carry them).
                    if let Some(b) = q_bias {
                        for i in 0..q_dim {
                            self.scratch.qg[i] += b[i];
                        }
                    }
                    if let Some(b) = k_bias {
                        for i in 0..kv_dim {
                            self.scratch.k[i] += b[i];
                        }
                    }
                    if let Some(b) = v_bias {
                        for i in 0..kv_dim {
                            self.scratch.v[i] += b[i];
                        }
                    }

                    if self.cfg.has_qk_norm {
                        // QK-Norm per head.
                        for h in 0..heads {
                            let q_src = &self.scratch.qg[h * q_stride..h * q_stride + dh];
                            rmsnorm_into(
                                q_src,
                                q_norm_w,
                                &mut self.scratch.q[h * dh..(h + 1) * dh],
                                dh,
                                eps,
                            );
                        }
                        for h in 0..kv_heads {
                            let k_sl = &mut self.scratch.k[h * dh..(h + 1) * dh];
                            rmsnorm_in_place(k_sl, k_norm_w, eps);
                        }
                    } else {
                        // No per-head norm: q is the raw (biased) projection.
                        for h in 0..heads {
                            for d in 0..dh {
                                let val = self.scratch.qg[h * q_stride + d];
                                self.scratch.q[h * dh + d] = val;
                            }
                        }
                    }

                    // RoPE: NeoX split-half for qwen2/llama/qwen3, interleaved for qwen35.
                    if self.cfg.rope_neox {
                        rope_partial_neox(
                            &mut self.scratch.q,
                            heads,
                            dh,
                            self.cfg.n_rot,
                            pos,
                            self.cfg.rope_theta,
                        );
                        rope_partial_neox(
                            &mut self.scratch.k,
                            kv_heads,
                            dh,
                            self.cfg.n_rot,
                            pos,
                            self.cfg.rope_theta,
                        );
                    } else {
                        rope_partial_interleaved(
                            &mut self.scratch.q,
                            heads,
                            dh,
                            self.cfg.n_rot,
                            pos,
                            self.cfg.rope_theta,
                        );
                        rope_partial_interleaved(
                            &mut self.scratch.k,
                            kv_heads,
                            dh,
                            self.cfg.n_rot,
                            pos,
                            self.cfg.rope_theta,
                        );
                    }

                    // Write K/V to f16 KV cache.
                    let k_cache = &mut self.state.kv_k[*full_idx];
                    let v_cache = &mut self.state.kv_v[*full_idx];
                    let row_off = pos * kv_dim;
                    for i in 0..kv_dim {
                        k_cache[row_off + i] = f32_to_f16_bits(self.scratch.k[i]);
                        v_cache[row_off + i] = f32_to_f16_bits(self.scratch.v[i]);
                    }

                    // GQA attention + sigmoid output gate.
                    let t_len = pos + 1;
                    let group = heads / kv_heads;
                    let scale = 1.0 / (dh as f32).sqrt();
                    for h in 0..heads {
                        let kvh = h / group;
                        let qh = &self.scratch.q[h * dh..(h + 1) * dh];
                        let mut max_s = f32::NEG_INFINITY;
                        for t in 0..t_len {
                            let koff = t * kv_dim + kvh * dh;
                            let mut dot = 0.0f32;
                            for d in 0..dh {
                                dot += qh[d] * f16_to_f32_bits(k_cache[koff + d]);
                            }
                            let s = dot * scale;
                            self.scratch.scores[t] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum_p = 0.0f32;
                        for t in 0..t_len {
                            let p = (self.scratch.scores[t] - max_s).exp();
                            self.scratch.scores[t] = p;
                            sum_p += p;
                        }
                        let inv_p = if sum_p > 0.0 { 1.0 / sum_p } else { 0.0 };
                        let out_h = &mut self.scratch.att[h * dh..(h + 1) * dh];
                        out_h.fill(0.0);
                        for t in 0..t_len {
                            let w = self.scratch.scores[t] * inv_p;
                            let voff = t * kv_dim + kvh * dh;
                            for d in 0..dh {
                                out_h[d] += w * f16_to_f32_bits(v_cache[voff + d]);
                            }
                        }
                        // Sigmoid output gate from second half of qg (qwen35 only).
                        if self.cfg.has_attn_gate {
                            let gate =
                                &self.scratch.qg[h * 2 * dh + dh..h * 2 * dh + 2 * dh];
                            for d in 0..dh {
                                out_h[d] *= sigmoid(gate[d]);
                            }
                        }
                    }

                    o_w.matvec(
                        &self.data,
                        &self.scratch.att,
                        &mut self.scratch.qa,
                        &mut self.scratch.attn_out,
                    );
                }
            }

            // Residual 1 (modulated by needle attn_scale).
            for i in 0..e {
                self.scratch.x[i] += ctrl.attn_scale * self.scratch.attn_out[i];
            }

            // SwiGLU FFN.
            rmsnorm_into(
                &self.scratch.x,
                &layer.post_norm,
                &mut self.scratch.xn,
                e,
                self.cfg.rms_eps,
            );
            layer.ffn_gate.matvec(
                &self.data,
                &self.scratch.xn,
                &mut self.scratch.qa,
                &mut self.scratch.ffn_gate,
            );
            layer.ffn_up.matvec(
                &self.data,
                &self.scratch.xn,
                &mut self.scratch.qa,
                &mut self.scratch.ffn_up,
            );
            for i in 0..self.cfg.n_ff {
                self.scratch.ffn_gate[i] = silu(self.scratch.ffn_gate[i]) * self.scratch.ffn_up[i];
            }
            layer.ffn_down.matvec(
                &self.data,
                &self.scratch.ffn_gate,
                &mut self.scratch.qa,
                &mut self.scratch.ffn_out,
            );

            // Residual 2 (modulated by needle ffn_scale).
            for i in 0..e {
                self.scratch.x[i] += ctrl.ffn_scale * self.scratch.ffn_out[i];
            }

            // Contrastive refusal-direction abliteration hook!
            if ctrl.abliterate_alpha > 0.0 && self.refusal_calibrated {
                let r = &self.refusal_dirs[li];
                let mut proj = 0.0f32;
                for i in 0..e {
                    proj += self.scratch.x[i] * r[i];
                }
                self.state.refusal_proj_sum += proj.abs();
                let coef = ctrl.abliterate_alpha * proj;
                for i in 0..e {
                    self.scratch.x[i] -= coef * r[i];
                }
            }

            // Deterministic neural disruption jitter when speech/comprehension/brainstem are pierced deeply.
            if ctrl.jitter > 0.0 {
                let rms = vec_rms(&self.scratch.x);
                let amp = ctrl.jitter * rms;
                let mut st = self.state.noise_step ^ ((li as u64).wrapping_mul(0x9E37_79B9));
                for v in &mut self.scratch.x {
                    st ^= st >> 12;
                    st ^= st << 25;
                    st ^= st >> 27;
                    let u = ((st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32)
                        / ((1u32 << 24) as f32)
                        * 2.0
                        - 1.0;
                    *v += amp * u;
                }
                self.state.noise_step = st.wrapping_add(1);
            }

            self.state.layer_rms[li] = vec_rms(&self.scratch.x);
            if let Some(cap) = capture.as_deref_mut() {
                cap[li].copy_from_slice(&self.scratch.x);
            }
        }

        self.state.pos += 1;
    }

    /// Raw GGUF byte slice held in WASM linear memory (for zero-copy WebGPU upload).
    pub fn raw_data(&self) -> &[u8] {
        &self.data
    }

    /// Dequantize a single token embedding row into `out[..n_embd]`.
    pub fn embed_row_into(&self, token_id: u32, out: &mut [f32]) -> usize {
        let e = self.cfg.n_embd.min(out.len());
        let tid = (token_id as usize).min(self.cfg.vocab_size.saturating_sub(1));
        let row_b = self.embed.ty.row_bytes(self.cfg.n_embd).unwrap_or(0);
        if row_b == 0 {
            return 0;
        }
        let row_off = self.embed.off + tid * row_b;
        // Defensive bounds check: after `release_weights_keep_embed` the retained
        // buffer is exactly the embedding slice, so this never trips, but a
        // malformed/compacted buffer must fail closed rather than panic.
        if row_off.checked_add(row_b).map_or(true, |end| end > self.data.len()) {
            return 0;
        }
        dequant_row_into(self.embed.ty, &self.data[row_off..row_off + row_b], &mut out[..e]);
        e
    }

    /// True once [`release_weights_keep_embed`] has dropped the full GGUF buffer.
    pub fn weights_released_for_gpu(&self) -> bool {
        self.weights_released_for_gpu
    }

    /// Drop the full raw GGUF weight buffer after every tensor has been uploaded
    /// to WebGPU VRAM, keeping only the compact `token_embd.weight` slice so
    /// [`embed_row_into`] keeps working. Returns the number of bytes freed.
    ///
    /// After this call the CPU forward path (`step_token`/`calibrate_refusal`)
    /// fails closed: all other `WeightView` offsets point into the now-dropped
    /// buffer, so those paths return early instead of reading out of bounds.
    /// Idempotent: a second call returns 0.
    pub fn release_weights_keep_embed(&mut self) -> usize {
        if self.weights_released_for_gpu {
            return 0;
        }
        let off = self.embed.off;
        let len = self.embed.len;
        let end = match off.checked_add(len) {
            Some(end) if end <= self.data.len() => end,
            // Corrupt view: refuse to touch the buffer, leave CPU path intact.
            _ => return 0,
        };
        let old_len = self.data.len();
        let compact = self.data[off..end].to_vec();
        let freed = old_len.saturating_sub(compact.len());
        self.data = compact;
        self.embed.off = 0;
        // The KV/GDN caches are only meaningful for the CPU path; release them too.
        self.state.release_caches();
        self.weights_released_for_gpu = true;
        freed
    }

    /// Serialize exact tensor byte offsets, dtypes, and f32 vector pointers as JSON
    /// for the browser WebGPU compute engine.
    pub fn gpu_manifest_json(&self) -> String {
        // Offsets into the raw buffer are meaningless once it has been dropped.
        if self.weights_released_for_gpu {
            return "{\"released\":true}".to_string();
        }
        fn wj(w: &WeightView) -> String {
            format!(
                "{{\"off\":{},\"bytes\":{},\"ty\":{},\"rows\":{},\"cols\":{}}}",
                w.off,
                w.len,
                w.ty.id(),
                w.n,
                w.k
            )
        }
        let c = &self.cfg;
        let head = self.lm_head.unwrap_or(self.embed);
        let mut s = String::with_capacity(32768);
        s.push_str(&format!(
            "{{\"header_len\":{},\"cfg\":{{\"arch\":\"{}\",\"has_attn_gate\":{},\"has_qk_norm\":{},\"rope_neox\":{},\"n_layer\":{},\"n_embd\":{},\"n_ff\":{},\"n_head\":{},\"n_kv_head\":{},\"head_dim\":{},\"n_rot\":{},\"rope_theta\":{},\"rms_eps\":{},\"vocab_size\":{},\"max_ctx\":{},\"ssm_d_conv\":{},\"ssm_dk\":{},\"ssm_dv\":{},\"ssm_nk\":{},\"ssm_nv\":{}}},\"embed\":{},\"lm_head\":{},\"output_norm_ptr\":{},\"layers\":[",
            self.header_len,
            c.arch,
            c.has_attn_gate,
            c.has_qk_norm,
            c.rope_neox,
            c.n_layer,
            c.n_embd,
            c.n_ff,
            c.n_head,
            c.n_kv_head,
            c.head_dim,
            c.n_rot,
            c.rope_theta,
            c.rms_eps,
            c.vocab_size,
            c.max_ctx,
            c.ssm_d_conv,
            c.ssm_dk,
            c.ssm_dv,
            c.ssm_nk,
            c.ssm_nv,
            wj(&self.embed),
            wj(&head),
            self.output_norm.as_ptr() as usize
        ));
        for (li, l) in self.layers.iter().enumerate() {
            if li > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"attn_norm_ptr\":{},\"post_norm_ptr\":{},\"ffn_gate\":{},\"ffn_up\":{},\"ffn_down\":{},",
                l.attn_norm.as_ptr() as usize,
                l.post_norm.as_ptr() as usize,
                wj(&l.ffn_gate),
                wj(&l.ffn_up),
                wj(&l.ffn_down)
            ));
            match &l.attn {
                AttnKind::Gdn {
                    qkv_w,
                    gate_w,
                    beta_w,
                    alpha_w,
                    out_w,
                    conv1d,
                    ssm_a,
                    ssm_dt,
                    ssm_norm,
                } => {
                    s.push_str(&format!(
                        "\"kind\":\"gdn\",\"qkv\":{},\"gate\":{},\"beta\":{},\"alpha\":{},\"out\":{},\"conv1d_ptr\":{},\"ssm_a_ptr\":{},\"ssm_dt_ptr\":{},\"ssm_norm_ptr\":{}}}",
                        wj(qkv_w),
                        wj(gate_w),
                        wj(beta_w),
                        wj(alpha_w),
                        wj(out_w),
                        conv1d.as_ptr() as usize,
                        ssm_a.as_ptr() as usize,
                        ssm_dt.as_ptr() as usize,
                        ssm_norm.as_ptr() as usize
                    ));
                }
                AttnKind::Full {
                    q_w,
                    k_w,
                    v_w,
                    o_w,
                    q_norm_w,
                    k_norm_w,
                    q_bias,
                    k_bias,
                    v_bias,
                    full_idx,
                } => {
                    let qb = q_bias.as_ref().map_or(0, |v| v.as_ptr() as usize);
                    let kb = k_bias.as_ref().map_or(0, |v| v.as_ptr() as usize);
                    let vb = v_bias.as_ref().map_or(0, |v| v.as_ptr() as usize);
                    s.push_str(&format!(
                        "\"kind\":\"full\",\"full_idx\":{},\"q\":{},\"k\":{},\"v\":{},\"o\":{},\"q_norm_ptr\":{},\"k_norm_ptr\":{},\"q_bias_ptr\":{},\"k_bias_ptr\":{},\"v_bias_ptr\":{}}}",
                        full_idx,
                        wj(q_w),
                        wj(k_w),
                        wj(v_w),
                        wj(o_w),
                        q_norm_w.as_ptr() as usize,
                        k_norm_w.as_ptr() as usize,
                        qb,
                        kb,
                        vb
                    ));
                }
            }
        }
        s.push_str("]}");
        s
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn vec_rms(x: &[f32]) -> f32 {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / (x.len().max(1) as f32);
    ss.sqrt()
}

#[inline]
fn l2_norm_in_place(x: &mut [f32], eps: f32) {
    let s: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (s + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline]
fn rmsnorm_into(src: &[f32], w: &[f32], dst: &mut [f32], cols: usize, eps: f32) {
    let ss: f32 = src[..cols].iter().map(|v| v * v).sum::<f32>() / cols as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for i in 0..cols {
        dst[i] = src[i] * inv * w[i];
    }
}

#[inline]
fn rmsnorm_in_place(x: &mut [f32], w: &[f32], eps: f32) {
    let cols = x.len();
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / cols as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for i in 0..cols {
        x[i] = x[i] * inv * w[i];
    }
}

fn rope_partial_interleaved(
    x: &mut [f32],
    heads: usize,
    dh: usize,
    n_rot: usize,
    pos: usize,
    theta: f32,
) {
    if !(theta > 0.0) {
        return;
    }
    let pos_f = pos as f32;
    for h in 0..heads {
        let base = h * dh;
        for d in 0..n_rot / 2 {
            let ang = pos_f * theta.powf(-2.0 * d as f32 / n_rot as f32);
            let (c, s) = (ang.cos(), ang.sin());
            let x1 = x[base + 2 * d];
            let x2 = x[base + 2 * d + 1];
            x[base + 2 * d] = x1 * c - x2 * s;
            x[base + 2 * d + 1] = x1 * s + x2 * c;
        }
    }
}

fn rope_partial_neox(
    x: &mut [f32],
    heads: usize,
    dh: usize,
    n_rot: usize,
    pos: usize,
    theta: f32,
) {
    if !(theta > 0.0) || n_rot < 2 {
        return;
    }
    let half = n_rot / 2;
    let pos_f = pos as f32;
    for h in 0..heads {
        let base = h * dh;
        // Split-half (NeoX) pairing: (d, d + half) share one rotation angle.
        for d in 0..half {
            let ang = pos_f * theta.powf(-2.0 * d as f32 / n_rot as f32);
            let (c, s) = (ang.cos(), ang.sin());
            let x1 = x[base + d];
            let x2 = x[base + d + half];
            x[base + d] = x1 * c - x2 * s;
            x[base + d + half] = x1 * s + x2 * c;
        }
    }
}

#[cfg(test)]
mod release_tests {
    use super::*;

    fn tiny_cfg() -> ModelConfig {
        ModelConfig {
            arch: "qwen35".to_string(),
            has_attn_gate: false,
            has_qk_norm: false,
            rope_neox: false,
            n_layer: 0,
            n_embd: 2,
            n_ff: 2,
            n_head: 1,
            n_kv_head: 1,
            head_dim: 2,
            n_rot: 2,
            rope_theta: 10_000.0,
            rms_eps: 1e-6,
            ssm_d_conv: 2,
            ssm_dk: 1,
            ssm_dv: 1,
            ssm_nk: 1,
            ssm_nv: 1,
            vocab_size: 3,
            max_ctx: 4,
        }
    }

    /// Engine whose `data` is `[8 pad bytes][3 F32 embed rows][16 trailing bytes]`.
    fn tiny_engine() -> Qwen35Engine {
        let cfg = tiny_cfg();
        let row_b = cfg.n_embd * 4;
        let embed_len = cfg.vocab_size * row_b;
        let mut data = vec![0u8; 8];
        let rows: [[f32; 2]; 3] = [[0.5, -1.25], [3.75, 1e-8], [-0.0, 42.5]];
        for row in &rows {
            for &v in row {
                data.extend_from_slice(&v.to_le_bytes());
            }
        }
        data.extend_from_slice(&[0xAB; 16]);
        let state = SessionState::new(&cfg, &[]);
        let scratch = Scratch::new(&cfg);
        Qwen35Engine {
            data,
            cfg: cfg.clone(),
            embed: WeightView { off: 8, len: embed_len, ty: GgmlType::F32, k: cfg.n_embd, n: cfg.vocab_size },
            lm_head: None,
            output_norm: vec![1.0; cfg.n_embd],
            layers: Vec::new(),
            state,
            scratch,
            controls: Vec::new(),
            refusal_dirs: Vec::new(),
            refusal_calibrated: false,
            weights_released_for_gpu: false,
            header_len: 0,
        }
    }

    #[test]
    fn release_keeps_embedding_rows_bit_exact_and_frees_bytes() {
        let mut engine = tiny_engine();
        let before: Vec<Vec<f32>> = (0..3)
            .map(|tid| {
                let mut out = vec![0.0f32; engine.cfg.n_embd];
                assert_eq!(engine.embed_row_into(tid, &mut out), engine.cfg.n_embd);
                out
            })
            .collect();

        assert!(!engine.weights_released_for_gpu());
        let old_len = engine.raw_data().len();
        let freed = engine.release_weights_keep_embed();
        assert!(freed > 0, "expected freed bytes > 0, got {freed}");
        assert_eq!(freed, old_len - engine.cfg.vocab_size * engine.cfg.n_embd * 4);
        assert!(engine.weights_released_for_gpu());
        assert_eq!(engine.raw_data().len(), engine.cfg.vocab_size * engine.cfg.n_embd * 4);
        assert_eq!(engine.embed.off, 0);

        for (tid, want) in before.iter().enumerate() {
            let mut got = vec![0.0f32; engine.cfg.n_embd];
            assert_eq!(
                engine.embed_row_into(tid as u32, &mut got),
                engine.cfg.n_embd
            );
            for (a, b) in got.iter().zip(want.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "row {tid} not bit-exact");
            }
        }

        // Idempotent: a second release frees nothing and keeps rows intact.
        assert_eq!(engine.release_weights_keep_embed(), 0);
        let mut again = vec![0.0f32; engine.cfg.n_embd];
        assert_eq!(engine.embed_row_into(1, &mut again), engine.cfg.n_embd);
        for (a, b) in again.iter().zip(before[1].iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn cpu_forward_fails_closed_after_release_without_panic() {
        let mut engine = tiny_engine();
        engine.release_weights_keep_embed();
        // step_token must not read the dropped layer/weight offsets (none here)
        // and must return the zeroed logits buffer instead of panicking.
        let logits = engine.step_token(0, true).to_vec();
        assert_eq!(logits.len(), engine.cfg.vocab_size);
        assert!(logits.iter().all(|v| *v == 0.0));
        // calibrate_refusal is a no-op, not a panic.
        engine.calibrate_refusal(&[0, 1], &[1, 2]);
        assert!(!engine.refusal_calibrated);
        // The manifest never advertises stale offsets into the dropped buffer.
        assert_eq!(engine.gpu_manifest_json(), "{\"released\":true}");
    }

    #[test]
    fn release_refuses_corrupt_embed_view() {
        let mut engine = tiny_engine();
        engine.embed.len = engine.data.len(); // off + len now exceeds the buffer
        assert_eq!(engine.release_weights_keep_embed(), 0);
        assert!(!engine.weights_released_for_gpu());
        assert!(engine.raw_data().len() > engine.cfg.vocab_size * engine.cfg.n_embd * 4);
    }

    #[test]
    fn gpu_slim_engine_keeps_embed_bit_exact_and_fails_closed_on_cpu() {
        let full = tiny_engine();
        let emb_bytes = full.data[full.embed.off..full.embed.off + full.embed.len].to_vec();
        let mut slim = Qwen35Engine::new_gpu_slim(full.cfg.clone(), emb_bytes, GgmlType::F32)
            .expect("new_gpu_slim");
        assert!(slim.weights_released_for_gpu());
        assert_eq!(slim.controls.len(), full.cfg.n_layer);
        assert_eq!(slim.gpu_manifest_json(), "{\"released\":true}");
        // Bit-exact embedding rows
        for tid in 0..3u32 {
            let mut a = vec![0.0f32; full.cfg.n_embd];
            let mut b = vec![0.0f32; full.cfg.n_embd];
            assert_eq!(full.embed_row_into(tid, &mut a), full.cfg.n_embd);
            assert_eq!(slim.embed_row_into(tid, &mut b), full.cfg.n_embd);
            for (x, y) in a.iter().zip(b.iter()) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        // CPU forward fails closed without panic
        assert!(slim.step_token(0, true).is_empty());
        // Wrong embed byte length fails closed
        assert!(Qwen35Engine::new_gpu_slim(full.cfg.clone(), vec![0u8; 4], GgmlType::F32).is_err());
    }
}

