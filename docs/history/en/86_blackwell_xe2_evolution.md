> Japanese original: [../86_blackwell_xe2_evolution.md](../86_blackwell_xe2_evolution.md)

# Volume 10 — Blackwell (RTX 5090) Optimization, Intel Arc Pro B60 Xe2 Port, and 5-Agent Autonomous Development (2026-11-18 to 12-06)

This volume continues [Volume 9](85_flash_next_autonomous.md) (which ended on 2026-11-17 at RTX 5090 decode 15.3 ms/tok and prefill 2.44 s / 6.30 s) through 2026-12-06, documenting how `denno-beta` reached **117.6 tok/s decode, 4,367–4,422 tok/s 14k prefill, and 0.17–0.20 s turn-2 KV reuse on RTX 5090**, **1,235 tok/s 14k prefill and ~33.3 tok/s decode on Intel Arc Pro B60 (`arc-port`)**, and extensive quality/security/CI hardening.

---

## 1. Fleet Expansion and Verification Infrastructure (4 → 5 Dev Agents)

The autonomous team expanded from 4 to 5 workers plus 1 supervisor:

- **dev1 (RTX 5090)**: `flash-next-UD-IQ3_XXS` **decode** optimization (long-term target: `7.5 ms/tok` = 133.3 tok/s).
- **dev2 / dev3 (RTX 5090)**: **prefill** optimization (long-term targets: 3,826 tok `0.84 s`, 14,018 tok `1.75 s`).
- **dev4 (Intel Arc Pro B60, `arc-port`)**: Level Zero / OpenCL Xe2 (XMX DPAS) optimization (`DEVICE_LOST = 0`, `spill = 0`).
- **dev5 (CPU-only)**: security, boundary fuzzing, numeric equivalence, and 2-vCPU CI determinism audits.
- **Gate Registry & Modular Wiring Tests**: As environment gates grew past 800, `env_gates.rs` / `gate_audit.rs` became the single source of truth with auto-generated `docs/ENV_GATES.md`, and `kernel_invariants` was split into modular suites under `crates/denno-engine/tests/kernel_wiring/` with per-file invariant scoping (`br4314`).

---

## 2. RTX 5090 (`flash-next-UD-IQ3_XXS`) Performance Trajectory

### 2.1 End-to-End KPI Progression (2026-11-17 → 2026-12-06, `int-auto` = `c36cd1cde4`)

| Metric | 2026-11-17 (Vol. 9 end) | 2026-11-24 (prev README) | **2026-12-06 (clean best / median)** | Long-term target |
|---|---:|---:|---:|---:|
| **short decode** | 15.3 ms/tok (65.4 tok/s) | 9.30 ms/tok (107.5 tok/s) | **8.50 ms/tok (117.6 tok/s)** / single **8.4 ms (119.0 tok/s)** | 7.5 ms/tok |
| **c8000 decode** (post-14k) | — | 10.16 ms/tok (98.5 tok/s) | **10.05–10.30 ms/tok (97–100 tok/s)** | — |
| **c2000 cold prefill** (3,826 tok) | 2.44 s (1,568 tok/s) | 1.32 s (`pp2048`) | **1.42 s (2,694 tok/s)** | 0.84 s |
| **c8000 cold prefill** (14,018 tok) | 6.30 s (2,225 tok/s) | 4.88 s (2,870 tok/s) | **3.21 s median (4,367 tok/s)** / **3.17 s single (4,422 tok/s)** | 1.75 s |
| **c2000 turn-2** (KV reuse) | — | 0.80 s | **0.17 s (beats 0.18 s target ✅)** | 0.18 s |
| **c8000 turn-2** (KV reuse) | — | 0.86 s | **0.19–0.20 s (beats 0.23 s target ✅)** | 0.23 s |

### 2.2 Key Breakthroughs

1. **`tc8q3` INT8 Tensor Core Quantized Expert GEMMs (late Nov – early Dec)**
   - On-the-fly dequantization of 512-expert `IQ2_S` / `IQ3_XXS` / `IQ4_NL` / `Q2_0` weights directly into INT8 Tensor Core (`mma.sync`) tiles (`kernels_exp_iq_tc8q3.cu`), slashing 14k prefill from 4.88 s into the 3.2 s range.
2. **Both Turn-2 Prefill Targets Beaten (`br4332`, `DENNO_PF_TURN2_OPT2` default ON)**
   - Retaining the f32 KV mirror via 1-row D2D copies slashed turn-2 H2D transfers from **`695 MB → 0.08 MB`**, cutting `c2000_turn2` by `-19.9%` (**`0.17 s`**) and `c8000_turn2` by `-20.2%` (**`0.19–0.20 s`**).
3. **Eliminating 10× Redundant Expert Activation Quantization (`P4451`, `DENNO_PF_EXP_GLUE_OPT` default ON)**
   - `dno_exp_tc8q3_quant` previously re-quantized the same token row once per routed expert (~10×, reading `68.9 GB` across 6.73M rows at 14k). Switching to single per-token quantization (`6.9 GB`) with `BYTOK` gate/up kernels cut 14k `total gpu_busy` by **`-2.16% to -3.18%`** (`experts -5.7% / -49.3 ms`) with **bit-identical** output.
4. **0-OOM Two-Win Bundle Promotion (`P4476`, `DENNO_PF_ATTN9` + `DENNO_PF_GDN_OPT4` default ON)**
   - Combined `P4452` (`DENNO_PF_ATTN9`: `wmma.m16n16k16` QK + register-resident softmax/PV + `cp.async` + 2-head GQA sharing, `max_abs <= 7.3e-5`, 14k `full -11.9%/-10.3%`) with `P4441` (`DENNO_PF_GDN_OPT4`: `scan_opt3` `-19.2%` + bank-conflict-free stride-136 `wy_opt4` `-15%`, bit-identical).
   - Verified 0 OOM on `depth8kaux` with **14k `full -11.7%/-12.2%`, `ssm -4.7%/-5.3%`, and `total gpu_busy -71.7/-73.3 ms (-3.1%/-3.2%)`** (14k pure GPU busy `~2,225 ms`; single-run `c8000_cold 3.17 s`, `c2000_cold 1.42 s`), merged to `int-auto` (`c36cd1cde4`).

---

## 3. Intel Arc Pro B60 (`arc-port`, Xe2 / Level Zero / OpenCL) Acceleration

On 24 GB Intel Arc Pro B60 (`qwen38-swift15-abl/IQ3_S`), strict adherence to `DEVICE_LOST = 0` and `spill = 0` (`audit_xe.py`) delivered five consecutive prefill promotions on 2026-12-05/06:

| Metric | 2026-11-24 (prev README) | 2026-12-05 | **2026-12-06 (serving default)** | Notes |
|---|---:|---:|---:|---|
| **c8000 prefill** (14,018 tok) | 16.86 s (`pp8192`) | 12.65 s (1,108 tok/s) | **11.35 s (1,235 tok/s)** | **-1.30 s / +11.4%** across 5 wins |
| **c2000 prefill** (3,826 tok) | 4.74 s (`pp2048`) | > 4.0 s | **3.76–3.84 s (996–1,018 tok/s)** | Broke 1,000 tok/s |
| **decode** (`a.json`) | 58.6 ms/tok (17.1 tok/s) | 41.0 ms/tok (profiled) | **~30.0 ms/tok (~33.3 tok/s)** | Unprofiled serving speed (`P4448`; 35.0 ms with `KTIME`) |

1. **P4373 (`ssm` INT8 XMX + `int32` accum)**: Per-row single-scale packing removed 37% `cvt+fma` → c8000 `ssm -117.5 ms (-10.0%)`, `total_gpu -122.3 ms` (`11.92 s`).
2. **P4378 (`mix` INT8 XMX + bf16 gate)**: Halved 574 MB×2 round-trip (and fixed a real `kblocks % 4 != 0` OOB bug) → `mix -170.7 ms (-26.9%)`, `total_gpu -184.0 ms` (`11.73 s`).
3. **P4408 (`full/pf_attn20` hoisted causal mask)**: Hoisted causal mask out of hot loop (`spill=0`, `max_abs 2.4e-6`) → `full -132.2 ms (-12.3%)`, `total_gpu -128.4 ms` (`11.67 s` = `1,201 tok/s`).
4. **P4453 (opt-in 3-win bundle)**: Promoted `ty1 IQ3_XXS` (`-89 ms`) + `full i8hm2` (`-56 ms`) + `mix down int32` (`-28 ms`) → c8000 **`11.49 s` (`1,220 tok/s`, `-182.9 ms`)**, c2000 **`3.76 s` (`1,018 tok/s`)**.
5. **P4458 (`shared` expert INT8 XMX)**: Moved `shared` chain from bf16 to INT8 XMX → **`shared 413.2 → 245.1 ms (-40.7%)`**, c8000 **`11.35 s` (`1,235 tok/s`, `-176.5 ms`)**.

---

## 4. Model Compatibility, Security, and CI Hardening (`dev5`)

- **Qwen4-35B-A3B**: Verified end-to-end execution on the `qwen4exp` GGUF (`UD-IQ3_XXS`) path.
- **2-vCPU GitHub CI Stability (`br4394`)**: Eliminated timing races in `chunked_radix_server_4289` and `stream_disconnect_recovery_2791` (verified 25/25 under 6-hog CPU load).
- **Production Bug & Security Fixes**: case-insensitive `.gguf`/`.GGUF` discovery (`P4409`), `GgufTokenizer` control-token injection guard (`P4419`), `MtpFile` duplicate-tensor-name rejection (`P4454`), `denno-view` path-traversal & SSE hygiene (`P4459`, 45 Rust + 639 Node tests), `env_parse` ASCII-only whitespace fix (`P4464`), MoE router `ne == 0` panic fix (`P4474`), `prefix_cache::total_weight` saturating addition (`P4484`), and `sampler::is_greedy` `NaN`-temperature alignment (`P4494`), alongside broad fuzz/invariant suites (`P4439`, `P4444`, `P4449`, `P4469`, `P4489`, `P4499`, `P4504`, `P4509`).

---

## 5. Rejected Approaches and Hard Lessons

- **Zero-Extra-Persistent-VRAM Discipline (`br4321` OOM)**: A 192 MiB persistent `thread_local` packed-weight cache starved layer 36 of 3 MiB in `depth8kaux` (only ~23 MiB headroom under `EXPERT_VRAM=22000 + WEIGHT=12000`). Immediately reverted (`a21f645a`); `P4462` (`mix` INT8 TC `-12%`) likewise lost net gain because 21 MiB of extra buffers displaced VRAM experts. Every prefill change must now add **0 persistent VRAM** and pass `depth8kaux` with **0 OOM**.
- **RTX 5090 Decode Frontier (`P4392`–`P4480`)**: Actual GPU compute is only **`4.49 ms/tok`**; the remaining ~4 ms is host CPU work (`mix` `1.84 ms/tok`) plus **160 blocking host waits/tok** (36 `ssm` GDN blocking `to_vec` D2H, 46 MoE `EXP_SUM_ZC` pinned-write + host residual add, 49 `mix` chain waits). CUDA Graphs alone (`P4385`/`P4430`) and GPU router without sync removal (`P4455`, `+7.4%`) cannot shrink these waits.
- **Confirmed Physical Floors**:
  - **RTX 5090**: warm `exp-pf-stream` host copy is at DDR 2-stream ceiling `31 GB/s` (`P4446`); `tc8q3` is not occupancy-bound (`P4457` `+12.6%`, `P4371` `+4.2%`); `ld.u16` on odd-offset IQ weights fails with CUDA error 716; `BM=256` regresses/OOMs (`P4416`).
  - **Arc Pro B60**: decode Q8_0 kernels sit at the DRAM physical floor (`P4368`); `mix` non-GEMM kernels sit at 87–88% of measured `398 GB/s` DRAM ceiling (`P4503`); GDN non-GEMM is DRAM-bound (`P4468`); `pf_attn20` softmax is only `7.7 ms/layer` while 90% (`71 ms/layer`) is QK/PV DPAS + K/V loads (`P4473`); `pf_iq_gemm` A-staging (`1,152 ms`) is bound by per-n-tile global A re-reads (`P4443`); splitting down/gu handles causes `DEVICE_LOST` (`P4328`).
