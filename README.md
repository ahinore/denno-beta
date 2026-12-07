# denno-beta

[![CI](https://github.com/ahinore/denno-beta/actions/workflows/ci.yml/badge.svg)](https://github.com/ahinore/denno-beta/actions/workflows/ci.yml)

English | [日本語](README.ja.md)

An Anthropic Messages API–compatible LLM server written in Rust, built as a **learning project to understand how LLMs work (tokenization → forward pass → sampling → decode loop) from the inside out**. Every inference kernel—CPU, CUDA, and Intel Xe2—is written from scratch without existing ML/LLM libraries such as candle. Structural reference: [ashhart/TensorFold](https://github.com/ashhart/TensorFold).

- **3-tier expert caching (VRAM → RAM → SSD):** runs large sparse MoE models such as **Qwen3.8-Flash-Next** (`UD-IQ3_XXS`, 512 experts, 83.6 GB) on consumer hardware (32 GB VRAM + 64 GB RAM) by pulling up only the router-selected experts
- **Deterministic decoding:** at `temperature: 0`, identical inputs produce identical outputs (verified in CI)
- **Live visualization & intervention:** [denno-view](docs/VIEWER.en.md) lets you watch activations, inspect MoE routing, and toggle experts or apply steering in real time from a browser
- **Multi-GPU backends:** CUDA on `main` (RTX 5090, etc.) and a native Intel Arc Pro B60 (Xe2 / Level Zero / OpenCL) port on `arc-port` running the exact same `UD-IQ3_XXS` weights

## Performance

Measured on `serve-flash` with `temperature: 0`, 1 request at a time, using **Qwen3.8-Flash-Next (`UD-IQ3_XXS`, 83.6 GB)** on both GPUs (2026-12-07):

| Machine / Branch | Model / Weights | Short Decode | 3.8k Cold Prefill (3,826 tok) | 14k Cold Prefill (14,018 tok) | Turn-2 KV Reuse TTFT (2k / 8k) |
|---|---|---|---|---|---|
| **RTX 5090 32 GB** (`main`) | Qwen3.8-Flash-Next `UD-IQ3_XXS` | **118.3 tok/s** (8.45 ms/tok) | **2,694 tok/s** (1.42 s) | **4,367 tok/s** (3.21 s median; best 4,422 tok/s / 3.17 s) | **0.17 s** / **0.19–0.20 s** |
| **Intel Arc Pro B60 24 GB** (`arc-port`) | Qwen3.8-Flash-Next `UD-IQ3_XXS` | **29.4 tok/s** (34.0 ms/tok) | **972 tok/s** GPU (3.93 s) | **1,226 tok/s** GPU (11.44 s, `DEVICE_LOST = 0`) | — |

- RTX 5090 machine: Ryzen 7 9800X3D, 64 GB DDR5, PCIe Gen5 x16. Also supports **Qwen4-35B-A3B**, Qwen3.5 / Qwen3 / Qwen2.5, and GPT-2.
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
- Multi-turn conversations automatically reuse the KV prefix cache (~0.17–0.20 s TTFT on RTX 5090 even at 2k–8k context).

## Live Visualization & Intervention (`denno-view`)

![denno-view 2D viewer](docs/assets/denno_2d.png)

`serve-flash` enables telemetry by default (add `DENNO_TELEMETRY_ACT=1 DENNO_TELEMETRY_ARCH=1 DENNO_TELEMETRY_TOPK=1` for full activations, architecture metadata, and sampler top-k). Start `denno-view` in another terminal and open `http://localhost:8093/2d`:

```bash
VIEW_UPSTREAM=ws://127.0.0.1:8098/v1/telemetry/ws \
  cargo run --release -p denno-view
```

- **Built-in chat & live topology:** chat directly via `/chat` while watching all 48 layers, GDN/QSA mixers, router, and 512 experts light up in real time (3D view at `/3d`, dashboard at `/`).
- **Selector queries & live intervention:** filter experts with queries (e.g. `expert: rate > 0.05 | top 5 by count per layer`), switch selected experts/blocks on or off live (`/v1/intervene`), and record/apply activation steering (`/v1/steer`). See [docs/VIEWER.en.md](docs/VIEWER.en.md) for details.

## Documentation

- [Details](docs/DETAILS.en.md) — model layout, per-stage breakdown, environment variables, other models
- [denno-view](docs/VIEWER.en.md) — 2D/3D viewer usage, selector syntax, telemetry frames
- [Architecture](docs/ARCHITECTURE.en.md) / [Numeric policy](docs/NUMERIC_POLICY.en.md) / [API spec](docs/api.md)
- [Development history](docs/history/en/README.md) / [Tasks & benchmark protocol](docs/TASKS.md)

## License

Code: dual-licensed under MIT or Apache License 2.0 ([LICENSE-MIT](LICENSE-MIT) / [LICENSE-APACHE](LICENSE-APACHE)).

Model weights are not included in this repository and remain under their respective licenses (Qwen3.8-Flash-Next uses the [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)). Reference implementation credits are listed in [docs/history/80_licenses.md](docs/history/80_licenses.md) (llama.cpp for k-quant formats and GDN formulas; Qwen model sources and [TensorFold](https://github.com/ashhart/TensorFold) for structure).
