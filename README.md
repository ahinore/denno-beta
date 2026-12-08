# denno-beta

[![CI](https://github.com/ahinore/denno-beta/actions/workflows/ci.yml/badge.svg)](https://github.com/ahinore/denno-beta/actions/workflows/ci.yml)

English | [日本語](README.ja.md)

An Anthropic Messages API–compatible LLM server written in Rust, built as a **learning project to understand how LLMs work (tokenization → forward pass → sampling → decode loop) from the inside out**. Every inference kernel—CPU, CUDA, Intel Xe2, WebAssembly SIMD128, and WebGPU—is written from scratch without existing ML/LLM libraries such as candle. Structural reference: [ashhart/TensorFold](https://github.com/ashhart/TensorFold).

- **WebAssembly + WebGPU port & live browser demo (GitHub Pages):** Try a small LLM (**Qwen3.5-0.8B**, Apache 2.0) running 100% inside your browser—zero backend or install required—at **[https://ahinore.github.io/denno-beta/](https://ahinore.github.io/denno-beta/)**. Powered by our zero-dependency Rust WASM engine (`crates/denno-wasm`, 245 KB `.wasm`) with **WebGPU WGSL acceleration** (~46–51 tok/s decode / ~80 tok/s prefill on desktop GPU, auto-falling back to WASM SIMD128 CPU at ~5–6 tok/s). Note: first-time model load downloads ~533 MB from HuggingFace into browser OPFS cache (0 MB on subsequent visits; zero-download Simulation mode is also available).
- **3-tier expert caching (VRAM → RAM → SSD):** runs large sparse MoE models such as **Qwen3.8-Flash-Next** (`UD-IQ3_XXS`, 512 experts, 83.6 GB) on consumer hardware (32 GB VRAM + 64 GB RAM) by pulling up only the router-selected experts
- **Deterministic decoding:** at `temperature: 0`, identical inputs produce identical outputs (verified in CI)
- **Live visualization, intervention & interrogation game:** [denno-view](docs/VIEWER.en.md) lets you watch activations, toggle experts or apply live Abliteration steering, and play the 3D **Brain-Probe Interrogation Game (`/game`)**
- **Multi-GPU & browser backends:** CUDA on `main` (RTX 5090, etc.), a native Intel Arc Pro B60 (Xe2 / Level Zero / OpenCL) port on `arc-port` running the exact same `UD-IQ3_XXS` weights, and a browser-native **WebGPU + WebAssembly SIMD128** port (`crates/denno-wasm`)

## Performance

Measured on `serve-flash` with `temperature: 0`, 1 request at a time, using **Qwen3.8-Flash-Next (`UD-IQ3_XXS`, 83.6 GB)** on both GPUs (2026-12-07):

| Machine / Branch | Model / Weights | Short Decode | 3.8k Cold Prefill (3,826 tok) | 14k Cold Prefill (14,018 tok) | Turn-2 KV Reuse TTFT (2k / 8k) |
|---|---|---|---|---|---|
| **RTX 5090 32 GB** (`main`) | Qwen3.8-Flash-Next `UD-IQ3_XXS` | **119.0–119.8 tok/s** (8.35–8.40 ms/tok) | **2,694 tok/s** (1.42 s) | **4,367 tok/s** (3.21 s median; best 4,422 tok/s / 3.17 s) | **0.17 s** / **0.19–0.21 s** |
| **Intel Arc Pro B60 24 GB** (`arc-port`) | Qwen3.8-Flash-Next `UD-IQ3_XXS` | **29.4 tok/s** (34.0 ms/tok) | **979 tok/s** GPU (3.91 s) | **1,232 tok/s** GPU (11.38 s, `DEVICE_LOST = 0`) | — |

- RTX 5090 machine: Ryzen 7 9800X3D, 64 GB DDR5, PCIe Gen5 x16. Also supports **Qwen4-35B-A3B**, Qwen3.5 / Qwen3 / Qwen2.5, and GPT-2.
- **Browser WebGPU / WASM (`Qwen3.5-0.8B-Q4_K_M`, zero-dependency `crates/denno-wasm`):** **46–51 tok/s decode / ~80 tok/s prefill** on WebGPU WGSL (desktop GPU), or **4.4–4.8 tok/s decode / ~6 tok/s prefill** on single-threaded WASM SIMD128 CPU — live at **[https://ahinore.github.io/denno-beta/](https://ahinore.github.io/denno-beta/)**.
- For per-stage breakdowns, older measurements, and other GPUs / quantizations, see [docs/DETAILS.en.md](docs/DETAILS.en.md) and [Development history](docs/history/en/README.md).

## Quick Start

### 1. Download the model

Download `UD-IQ3_XXS` (83.6 GB; runs comfortably on 64 GB RAM) from [`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (no login required):

```bash
pip install -U huggingface_hub
hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --revision f5d175de2cf7f720d45d6064019a81fcf056e986 \
  --include "UD-IQ3_XXS/*" --local-dir ~/models/qwen38-flash-next-1113
```

Keep one quantization set per directory (`--dir` loads all `*.gguf` files in that folder).

### 2. Build and start the server

```bash
cargo build --release --features cuda -p denno-cli -p denno-engine

DENNO_CUDA=1 DENNO_PREFILL_BATCH=1 DENNO_PREFILL_BATCH_CHUNK=512 DENNO_STRIP_TOOLS=1 \
DENNO_START_PREFETCH=1 DENNO_GPU_WEIGHT_MB=12000 \
DENNO_EXPERT_GPU=0 DENNO_EXPERT_BATCH=1 DENNO_EXPERT_IQ_GPU=1 \
DENNO_EXPERT_VRAM_MB=22000 DENNO_EXPERT_GPU_MIN_HIT=0 \
DENNO_GEMV_V3=1 DENNO_MIX_GPU=1 DENNO_ROUTER_GPU=1 \
DENNO_MOE_BATCH_PTX=crates/denno-engine/kernels/kernels_moe_batch.ptx \
./target/release/denno serve-flash \
  --dir ~/models/qwen38-flash-next-1113/UD-IQ3_XXS \
  --port 8098 --max-ctx 65536 --max-tokens 4096
```

(Settings above are tuned for a 32 GB VRAM GPU. See [docs/DETAILS.en.md](docs/DETAILS.en.md) for smaller GPUs, other models via `denno serve`, and the full environment variable reference.)

### 3. Call the API

```bash
curl http://127.0.0.1:8098/v1/messages \
  -H "content-type: application/json" \
  -d '{"model":"qwen3.8-flash-next","max_tokens":256,
       "messages":[{"role":"user","content":"1+1=?"}]}'
```

```python
import anthropic
c = anthropic.Anthropic(base_url="http://127.0.0.1:8098", api_key="sk-test")
print(c.messages.create(model="qwen3.8-flash-next", max_tokens=256,
      messages=[{"role":"user","content":"Hello"}]).content[0].text)
```

- Set `"stream": true` for SSE streaming. `GET /v1/models` and `GET /health` are also available.
- Multi-turn conversations automatically reuse the KV prefix cache (~0.17–0.21 s TTFT on RTX 5090 even at 2k–8k context).

## Live Visualization & Intervention (`denno-view`)

![denno-view 2D viewer](docs/assets/denno_2d.png)

`serve-flash` enables telemetry by default (add `DENNO_TELEMETRY_ACT=1 DENNO_TELEMETRY_ARCH=1 DENNO_TELEMETRY_TOPK=1` for full activations, architecture metadata, and sampler top-k). Start `denno-view` in another terminal and open `http://localhost:8093/2d`:

```bash
VIEW_UPSTREAM=ws://127.0.0.1:8098/v1/telemetry/ws \
  cargo run --release -p denno-view
```

- **Built-in chat & live topology:** chat directly via `/chat` while watching all 48 layers, GDN/QSA mixers, router, and 512 experts light up in real time (3D view at `/3d`, dashboard at `/`, interrogation game at `/game`).
- **Selector queries & live intervention:** filter experts with queries (e.g. `expert: rate > 0.05 | top 5 by count per layer`), switch selected experts/blocks on or off live (`/v1/intervene`), and record/apply activation steering (`/v1/steer`). See [docs/VIEWER.en.md](docs/VIEWER.en.md) for details.

## Brain-Probe Interrogation Game (`/game`)

> **Play directly in your browser (GitHub Pages):** **[https://ahinore.github.io/denno-beta/](https://ahinore.github.io/denno-beta/)** — runs **Qwen3.5-0.8B** (`Apache 2.0`) locally via **WebGPU / WASM SIMD128** (~533 MB first-time download from HuggingFace, cached locally in OPFS; Wi-Fi recommended) or starts immediately in zero-download **Simulation mode (0 MB)**.

An interactive 3D brain-surgery interrogation game built on `denno-view`. LLM subsystems are mapped onto 6 anatomical brain regions; a hidden `system` prompt guards a secret answer and refuses ordinary questions. Insert and twist surgical probes from arbitrary 3D angles to inhibit circuits or apply live Abliteration until the subject reveals the secret. Supports **Japanese / English live toggle**, **speech-bubble interrogation chat**, **procedural visceral SFX & vocal groans**, and an in-game **How to Play** guide.

| Interrogation Gameplay | Case Cleared (Rank S · Secret Extracted) | Brain Destroyed / Collapse (Game Over) |
|---|---|---|
| ![Brain-Probe gameplay](docs/assets/denno_game_en.png) | ![Brain-Probe case cleared](docs/assets/denno_game_clear_en.png) | ![Brain-Probe brain collapse](docs/assets/denno_game_collapse_en.png) |

### How to Launch

1. **Standalone Simulation Mode (no GPU or model weights required)**

```bash
cargo run --release -p denno-view
```

Open **`http://localhost:8093/game`** in your browser to play immediately with the deterministic Mock Subject (change port via `VIEW_PORT`).

2. **Live LLM Mode (probe & Abliterate a live model)**

With `denno serve-flash --port 8098` already running, start `denno-view` in another terminal:

```bash
VIEW_UPSTREAM=ws://127.0.0.1:8098/v1/telemetry/ws \
  cargo run --release -p denno-view
```

Open `http://localhost:8093/game`—it automatically syncs with the live server. Click **`calibrate refusal`** in the top bar once to extract the live refusal direction for Prefrontal Abliteration.

### Controls & Gameplay

- **Objective:** Extract the hidden secret answer before destroying the subject's mind. Probing the Prefrontal / Inhibitory Cortex lowers refusal guard via live Abliteration, while over-probing Broca's area, Hippocampus, or Brainstem causes **aphasia, amnesia, or fatal collapse (game over)**.
- **3D Brain Camera:** Left-drag to orbit, scroll wheel to zoom, right-drag to pan.
- **Surgical Probes (up to 5):**
  - Click anywhere on the brain surface to insert a probe along the surface normal (or click `insert center probe`)
  - **`Shift` + drag** or use the **`pitch tilt` / `yaw tilt`** sliders to aim the probe at any arbitrary 3D angle
  - Adjust **`depth`** (`0..1`) for penetration track, **`twist`** (`-180..180°`) for effect strength/radius, and **`mode`** (`auto` / `inhibit` / `abliterate`)
  - Click any probe to select it; **`pull out selected`** removes one probe, **`reset all needles`** pulls all probes and clears live server interventions/steering
- **Mapping, Vitals & Custom Cases:**
  - **`details / mapping · 詳細 / マッピング`:** toggles translucent 3D lobe highlights and the 6-region Brain-to-LLM mapping table (Prefrontal = Refusal/Abliteration, Broca = Speech, Wernicke = Comprehension, Hippocampus = Memory, Parietal = Attention, Cerebellum/Brainstem = Vitals)
  - **EEG & Vitals:** watch `guard` / `coherence` / `memory` / `damage`, the live EEG oscilloscope (`calm` / `tense` / `critical` / `flatline`), and `SIGNAL LEAK` hints to fine-tune needle placement
  - **`custom case…`:** create custom secrets, personas, and refusal directives with JSON export/import (`audio` toggles procedural SFX; `mode` switches Simulation / Live LLM)

### Browser-Only WebAssembly Edition (GitHub Pages + Qwen3.5-0.8B)

The Brain Probe game also builds as a **zero-backend static site (~3.3 MB)** for GitHub Pages (`scripts/build_github_pages.sh` + `.github/workflows/pages.yml`), live at **[https://ahinore.github.io/denno-beta/](https://ahinore.github.io/denno-beta/)** and powered by the zero-dependency pure-Rust SIMD128 engine in `crates/denno-wasm/` (**245 KB `.wasm`**):

- **Startup Bandwidth Notice & Instant Start:** Displays a clear bilingual notice on launch explaining the ~533 MB (508 MiB) first-time model download (Wi-Fi recommended), letting you either download `Qwen3.5-0.8B`, start immediately in zero-download **Simulation mode (0 MB)**, or load a local `.gguf` file.
- **In-Browser `Qwen3.5-0.8B` (Apache 2.0):** Streams `Qwen3.5-0.8B-Q4_K_M.gguf` (~533 MB / 508 MiB) directly from HuggingFace Hub into browser OPFS cache (second visit loads locally in ~1–2 s with 0 MB network traffic), or accepts a dragged-and-dropped local `.gguf` file.
- **WebGPU GPU Acceleration + WASM SIMD128 Fallback:** Automatically runs all 24 layers (18 GDN + 6 Full Attention + quantized `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` matvec + live needle inhibition, contrastive refusal-direction abliteration, and RMS telemetry) in **WebGPU WGSL compute shaders** (~46–51 tok/s decode / ~80 tok/s prefill on desktop GPU), falling back seamlessly to single-threaded **WASM SIMD128** (~5–6 tok/s) on non-WebGPU browsers—with zero `SharedArrayBuffer` or COOP/COEP headers required.

```bash
# Build static GitHub Pages bundle locally into dist/pages/
rustup target add wasm32-unknown-unknown
bash scripts/build_github_pages.sh dist/pages
```

## Documentation

- [Details](docs/DETAILS.en.md) — model layout, per-stage breakdown, environment variables, other models
- [denno-view](docs/VIEWER.en.md) — 2D/3D viewer and `/game` usage, selector syntax, telemetry frames
- [Architecture](docs/ARCHITECTURE.en.md) / [Numeric policy](docs/NUMERIC_POLICY.en.md) / [API spec](docs/api.md)
- [Development history](docs/history/en/README.md) / [Tasks & benchmark protocol](docs/TASKS.md)

## License

Code: dual-licensed under MIT or Apache License 2.0 ([LICENSE-MIT](LICENSE-MIT) / [LICENSE-APACHE](LICENSE-APACHE)).

Model weights are not included in this repository and remain under their respective licenses (Qwen3.8-Flash-Next uses the [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)). Reference implementation credits are listed in [docs/history/80_licenses.md](docs/history/80_licenses.md) (llama.cpp for k-quant formats and GDN formulas; Qwen model sources and [TensorFold](https://github.com/ashhart/TensorFold) for structure).
