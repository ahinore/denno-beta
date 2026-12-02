# denno Quick Reference

One page for the things you need most often: which guide to read, which
subcommand to run, which route to call, and which `DENNO_*` variable to set.

Every command, route, flag, and environment variable on this page was checked
with `grep` against `crates/` on this tree. Defaults are the values in the
code. Examples bind to loopback only.

## Documentation index

| Guide | Read it for |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) / [ARCHITECTURE.en.md](ARCHITECTURE.en.md) / [ARCHITECTURE.ja.md](ARCHITECTURE.ja.md) | Crates, model internals, tensor layout, per-stage dataflow |
| [DETAILS.en.md](DETAILS.en.md) / [DETAILS.ja.md](DETAILS.ja.md) | Model dimensions, environment variables, other model families |
| [ENV_VARS.md](ENV_VARS.md) | Every user-facing `DENNO_*` / `VIEW_*` variable and its default |
| [FEATURES.md](FEATURES.md) | One-page feature matrix: protocols, subcommands, viewer pages |
| [API_COOKBOOK.md](API_COOKBOOK.md) | Copy-pasteable examples for the Anthropic, OpenAI, and Ollama wire protocols |
| [CLIENTS.md](CLIENTS.md) | Client integration examples for the three wire protocols |
| [API_COMPAT.md](API_COMPAT.md) | Protocol-by-protocol compatibility matrix and divergences |
| [api.md](api.md) | API reference notes (request/response shapes, error envelope) |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Running the two HTTP front ends, auth, CORS, body limits, shutdown, health probes |
| [SECURITY.md](SECURITY.md) | Security model, redaction policy, threat surface |
| [PERFORMANCE_TUNING.md](PERFORMANCE_TUNING.md) | VRAM budgets, expert cache, prefill/decode knobs, auto-config |
| [BENCHMARKING.md](BENCHMARKING.md) | Reproducible `denno bench` runs and regression gating |
| [OBSERVABILITY.md](OBSERVABILITY.md) | `/metrics`, JSON access logs, `denno doctor`, telemetry traces |
| [TELEMETRY_PROTOCOL.md](TELEMETRY_PROTOCOL.md) | Binary frame format shared by server, viewer, and `denno-telemetry` |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | Startup failures, slow requests, crashes, empty viewer |
| [VIEWER.en.md](VIEWER.en.md) / [VIEWER.ja.md](VIEWER.ja.md) | `denno-view` pages, selector syntax, telemetry controls |
| [ABLITERATION_GUIDE.md](ABLITERATION_GUIDE.md) | Residual capture, ablation, steering recipes, OFF/ON evaluation |
| [QUANT_SUPPORT_MATRIX.md](QUANT_SUPPORT_MATRIX.md) | Which GGUF quantization types are implemented and tested |
| [NUMERIC_POLICY.en.md](NUMERIC_POLICY.en.md) / [NUMERIC_POLICY.ja.md](NUMERIC_POLICY.ja.md) | Rounding and determinism rules for kernels |
| [DECODE_PATH.md](DECODE_PATH.md) / [PREFILL_PATH.md](PREFILL_PATH.md) | Decode and prefill hot paths, per-operator notes |
| [KPI.md](KPI.md) | Throughput and latency targets |
| [TASKS.md](TASKS.md) | Task log and measurement protocol |

## CLI cheat sheet

`denno` has two server front ends. `serve` is the multi-protocol server for the
27B-class engine; `serve-flash` is the minimal server for
Qwen3.8-Flash-Next (`qwen4exp`). Model-management and client subcommands work
against either.

| Subcommand | Purpose | Typical use |
|---|---|---|
| `denno pull <repo>` | Download a model from Hugging Face into the local cache | One-time setup |
| `denno models` | List cached models | Check what is available offline |
| `denno info <repo>` | Show resolved model information | Verify config/quantization before serving |
| `denno generate <repo> --prompt …` | Single-shot generation (debugging, no server) | Sanity-check weights and sampler |
| `denno serve <repo>` | Start the Anthropic-compatible multi-protocol HTTP server | Production 27B serving |
| `denno serve-flash` | Start the Qwen3.8-Flash-Next HTTP server | Flash-Next serving |
| `denno chat` | Interactive REPL against a running server | Manual testing of either API |
| `denno bench` | Reproducible pp/tg benchmark against a running server | Throughput and regression checks |
| `denno abliterate` | Record residuals, fit a direction, export `.dns`/recipe, evaluate OFF/ON | Steering/ablation workflow |
| `denno inspect <path>` | Read only the GGUF header: architecture, quant histogram, VRAM estimate | Preflight without loading weights |
| `denno tokenize --dir <dir>` | Tokenize text using only tokenizer metadata | Debug prompts and chat templates |
| `denno doctor` | Check CPU SIMD, RAM, CUDA/Level Zero presence, missing GGUF parts | First thing to run on a new host |
| `denno version` | Print crate version, enabled cargo features, and build target | Bug reports and support |

### Server flags

| Command | Flag | Default | Meaning |
|---|---|---|---|
| `serve` | `--host` | `127.0.0.1` | Bind address |
| `serve` | `--port` | `8080` | Bind port |
| `serve` | `--name` | repo id | Advertised model id; clients send this as `model` |
| `serve` | `--api-key` | unset | Require `x-api-key` or an `Authorization` bearer header |
| `serve` | `--api-keys` | unset | Comma-separated keys; union with `--api-key` and `DENNO_API_KEYS` |
| `serve` | `--max-tokens` | `256` (accepted, unused) | Parsed for CLI compatibility only; the server uses its own default of `1024` (explicit request values clamp at `4096`) |
| `serve` | `--seed` | unset | Default seed; fixing it makes generation deterministic |
| `serve` | `--quant` | `fp32` | Weight quantization mode (`fp32` or `int8`) |
| `serve` | `--repetition-penalty` | unset | Default `repetition_penalty` applied only when a request omits it |
| `serve` | `--temperature-cap` | unset | Upper bound applied to the effective request temperature |
| `serve` | `--prefix-cache-tokens` | context length | Multi-entry prefix-cache budget |
| `serve` | `--max-queue-depth` (alias `--max-queue`) | `32` | Requests allowed to wait behind the one in flight |
| `serve` | `--request-timeout-secs` | `0` (off) | Wall-clock limit per request |
| `serve` | `--log-format` | `text` | `text` or one-JSON-line-per-request `json` |
| `serve` | `--cors-origin` | loopback only | `*` or comma-separated allowed origins |
| `serve` | `--max-body-mb` | `16` | Request body limit (MiB); overflow returns 413 |
| `serve` | `--max-request-items` | `4096` | Array-field element limit (`messages` / `tools` / `stop`); overflow returns 400 |
| `serve-flash` | `--dir` | `DENNO_FLASH_DIR` | Split-GGUF directory |
| `serve-flash` | `--host` / `--port` | `127.0.0.1` / `8098` | Bind address and port |
| `serve-flash` | `--max-ctx` | `4096` | KV/GDN context capacity |
| `serve-flash` | `--name` | `qwen3.8-flash-next` | Advertised model id |
| `serve-flash` | `--max-tokens` | `512` | Per-request generation cap |
| `serve-flash` | `--kv-slots` | `2` | Context slots; `>= 3` enables the LCP/LRU prefix cache |
| `serve-flash` | `--mtp-path` | `DENNO_MTP_PATH` | Optional MTP (nextn) head safetensors |
| `serve-flash` | `--steer-recipe` | `DENNO_STEER_RECIPE` | Startup steering recipe (JSON) |
| `serve-flash` | `--vram-budget` | `DENNO_AUTO_CONFIG` | `auto` or MiB override; fills only unset `DENNO_*` values |
| `serve-flash` | `--config` | unset | TOML config file |
| `serve-flash` | `--print-config` | off | Print the resolved config and exit |
| `serve-flash` | `--strict-env` | off | Refuse to start when the startup `DENNO_*` diagnostics find any warning (also `DENNO_FLASH_STRICT_ENV=1`) |

### Client flags

| Command | Flag | Default | Meaning |
|---|---|---|---|
| `chat` | `--url` | `http://127.0.0.1:8098` | Server base URL |
| `chat` | `--api` | `anthropic` | `anthropic` (`/v1/messages`) or `openai` (`/v1/chat/completions`) |
| `chat` | `--max-tokens` | `512` | Per-turn cap |
| `chat` | `--temperature` | `0.7` | Sampling temperature |
| `chat` | `--system` | unset | System prompt |
| `chat` | `--model` | unset | Model id; the first `/v1/models` entry when unset |
| `chat` | `--api-key` | unset | Credential forwarded to the server |
| `chat` | `--timeout` | `600` | HTTP read timeout in seconds |
| `bench` | `--url` | `http://127.0.0.1:8098` | Server base URL |
| `bench` | `--api` | `anthropic` | `anthropic` (`/v1/messages`) or `openai` (`/v1/chat/completions`) |
| `bench` | `--pp` | `512,2048,8192` | Prompt-processing token counts |
| `bench` | `--tg` | `128` | Generation token count |
| `bench` | `--depths` | `0,2048,8192` | Context depths |
| `bench` | `--rounds` | `3` | Repetitions; median is reported |
| `bench` | `--json <path>` | unset | Write a JSON report |
| `bench` | `--markdown` | on | Print the Markdown summary |
| `bench` | `--no-flush` | off | Do not flush KV/prefix cache between rounds |
| `bench` | `--flush-tokens` | `0` (auto) | Flush prompt token count; auto is context length minus 64 |
| `bench` | `--seed` | `801` | Prompt generation and calibration seed |
| `bench` | `--det-tokens` | `16` | Generation tokens for the determinism check |
| `bench` | `--reuse-depth` | `2048` | Context length for the turn-2 KV reuse measurement |
| `bench` | `--timeout` | `600` | HTTP read timeout in seconds |
| `bench` | `--compare <base> <new>` | unset | Compare two JSON reports without running |
| `bench` | `--fail-on-regress-pct` | unset | Exit non-zero when a metric regresses beyond this percentage |
| `bench` | `--compare-json <path>` | unset | Write the `--compare` summary as JSON (`-` is stdout) |
| `abliterate` | `--url` | `http://127.0.0.1:8098` | Server base URL |
| `abliterate` | `--pos-file` / `--neg-file` | required | One prompt per line; `#` starts a comment |
| `abliterate` | `--eval-file` | unset | Prompt set for the OFF/ON evaluation; no evaluation when omitted |
| `abliterate` | `--capture-mode` | `all` | `all` or `last_prompt_token` |
| `abliterate` | `--alpha` | `1.0` | Steering strength |
| `abliterate` | `--out-dir` | `.` | `.dns` output directory |
| `abliterate` | `--out-recipe` | unset | Write a portable recipe JSON |
| `abliterate` | `--tag` | `ablit` | Snapshot-name prefix (`<tag>_pos` / `<tag>_neg`) |
| `abliterate` | `--model` | unset | Model id; the first `/v1/models` entry when unset |
| `abliterate` | `--eval-max-tokens` | `32` | Generation cap for the OFF/ON evaluation |
| `abliterate` | `--embed-snapshots` | off | Embed `.dns` snapshots into the recipe |
| `abliterate` | `--timeout` | `600` | HTTP read timeout in seconds |
| `abliterate` | `--dry-run` | off | Validate arguments and input files without contacting the server |
| `inspect` | `--json` | off | Machine-readable output |
| `inspect` | `--expert-cache-mib` | `4096` | Expert-cache allowance for the VRAM estimate |
| `tokenize` | `--dir` | required | Single GGUF or a directory of split GGUF parts |
| `tokenize` | `--text` / `--stdin` | one required | Input text |
| `tokenize` | `--system` / `--user` | unset | Chat-template preview (use together) |
| `tokenize` | `--messages-json` | unset | Chat-template preview from a messages JSON file |
| `tokenize` | `--json` | off | Machine-readable output |
| `doctor` | `--dir` | unset | Also check a split-GGUF directory |
| `doctor` | `--json` | off | Machine-readable output |
| `version` | `--json` | off | Machine-readable output |

### Generation flags

| Command | Flag | Default | Meaning |
|---|---|---|---|
| `generate` | `--prompt` | required | Prompt text to generate from |
| `generate` | `--system` | unset | System prompt |
| `generate` | `--max-tokens` | `128` | Generation token cap |
| `generate` | `--temperature` | unset | Sampling temperature; sampler default when omitted |
| `generate` | `--seed` | unset | Random seed; fixing it makes generation deterministic |
| `generate` | `--repetition-penalty` | unset | Repetition penalty (e.g. `1.1`); disabled when omitted |
| `generate` | `--frequency-penalty` | unset | OpenAI-compatible frequency penalty; disabled when omitted or `0` |
| `generate` | `--presence-penalty` | unset | OpenAI-compatible presence penalty |
| `generate` | `--no-repeat-ngram-size` | unset | Forbid repeating an n-gram of this size (`>= 2`); disabled when omitted |
| `generate` | `--quant` | `fp32` | Weight quantization mode (`fp32` or `int8`) |
| `generate` | `--raw` | off | Do not apply the chat template (raw prompt) |

## HTTP routes

`serve` implements the OpenAI, Anthropic, Ollama, and operations/admin groups
below. `serve-flash` implements the Anthropic routes, `/v1/models`,
`/v1/telemetry/ws`, liveness/readiness (`/health`, `/healthz`, `/ready`),
`/metrics`, the model-control routes, and the steering/admin routes — it
returns `404` for the OpenAI chat completions/completions routes and all Ollama
routes.

### OpenAI

| Method | Path | Notes |
|---|---|---|
| `GET` | `/v1/models` | Model list; `serve` includes `model_dir` and weight mtime, `serve-flash` returns the advertised id and capability flags |
| `GET` | `/v1/models/{id}` | Single model object (`serve` only) |
| `POST` | `/v1/chat/completions` | Chat completions, streaming and non-streaming |
| `POST` | `/v1/completions` | Legacy text completions |

### Anthropic

| Method | Path | Notes |
|---|---|---|
| `POST` | `/v1/messages` | Messages API, non-streaming and SSE |
| `POST` | `/v1/messages/count_tokens` | Token count without generating (`serve` only) |

### Ollama

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/tags` | Installed-model list |
| `GET` | `/api/version` | Version string |
| `POST` | `/api/chat` | Chat facade |
| `POST` | `/api/generate` | Generate facade |
| `POST` | `/api/show` | Model metadata for one model |
| `GET` | `/api/ps` | Running-model list |

### Operations and admin

| Method | Path | Notes |
|---|---|---|
| `GET` | `/health` | Liveness; no auth |
| `GET` | `/ready` | Readiness; `503` while draining |
| `GET` | `/healthz` | Liveness alias (`serve-flash` only) |
| `GET` | `/metrics` | Prometheus text; `serve` keeps the route but freezes counters with `DENNO_SERVER_METRICS=0`; `serve-flash` removes the route with `DENNO_METRICS=0` |
| `GET` | `/v1/telemetry/ws` | Binary telemetry WebSocket |
| `GET` | `/v1/cache/stats` | Prefix-cache hit/miss/entry stats (both servers) |
| `GET` | `/v1/cache` | Cache stats (`serve-flash`) |
| `DELETE` | `/v1/cache` | Drop retained prefix entries; in-flight work is untouched |
| `GET` | `/v1/limits` | Advertised context and token limits (`serve-flash`) |
| `GET` | `/v1/model/shape` | Model topology description (`serve-flash`) |
| `GET` | `/v1/model/choices` | List selectable models (`serve-flash`) |
| `POST` | `/v1/model/select` | Switch the active model (`serve-flash`) |
| `GET`/`POST`/`DELETE` | `/v1/intervene` | Read, set, or clear expert/block interventions (`serve-flash`) |
| `GET` | `/v1/experts/stats` | Expert-residency counters (`serve-flash`) |
| `POST` | `/v1/abort` | Abort the in-flight generation (`serve-flash`) |
| `GET` | `/v1/steer` | Steering state (`serve-flash`) |
| `POST` | `/v1/steer/record`, `/v1/steer/record/stop` | Start/stop activation recording (`serve-flash`) |
| `POST` | `/v1/steer/apply` | Apply a direction (`serve-flash`); `DELETE` clears it |
| `POST` | `/v1/steer/analyze` | Fit a direction from recorded snapshots (`serve-flash`) |
| `GET` | `/v1/steer/export` | Export steering state (`serve-flash`) |
| `POST` | `/v1/steer/import` | Import steering state (`serve-flash`) |
| `POST` | `/v1/steer/recipe/export`, `/v1/steer/recipe/import` | Move recipes (`serve-flash`) |
| `DELETE` | `/v1/steer/snapshots/{name}` | Delete one snapshot (`serve-flash`) |

### Viewer (`denno-view`)

| Method | Path | Notes |
|---|---|---|
| `GET` | `/` | Dashboard: rates, KV/VRAM, op graph, API examples |
| `GET` | `/2d` | 2D architecture map, interventions, ablation workbench |
| `GET` | `/3d` | 3D topology view with chat |
| `GET` | `/ws` | Viewer WebSocket proxying upstream telemetry |
| `GET` | `/status` | Relay status JSON (upstream state, frame count, last frame time) |
| `GET` | `/healthz` | Minimal liveness probe for the viewer process |
| `GET`/`POST` | `/chat` | Chat page and relay to upstream `/v1/messages` |
| any | `/api/*` | REST proxy to the upstream server |
| `GET` | `/frames.mjs`, `/dash.mjs`, `/view2d.mjs`, `/arch2d.mjs`, `/nodes2d.mjs`, `/hud2d.mjs`, `/keys3d.mjs`, `/chat.mjs`, `/reconnect.mjs` | JS modules |
| `GET` | `/vendor/*path` | Vendored Three.js modules (whitelisted paths only) |
| `GET` | `/tokenizer.json` | Tokenizer metadata when `VIEW_TOKENIZER` is set |
| `GET` | `/v1/limits` | Proxy of the upstream `/v1/limits` with a built-in fallback |
| `GET` | `/code/src` | JSON bundle of `scheduler.rs`, `engine.rs`, `llama.rs` for the source viewer |
| `GET` | `/replay`, `/capture.bin` | Recorded frame stream (`VIEW_REPLAY`, `VIEW_CAPTURE`) |

## Environment variables

Resolution order for `serve-flash` is CLI flag > `DENNO_*` > `--config` file >
built-in default. Empty or whitespace-only values count as unset. `denno serve`
uses the same order without a config file; the single documented rule (and the
invalid-value policy) is in `ENV_VARS.md`.

### Serving and HTTP

| Variable | Default | Effect |
|---|---|---|
| `DENNO_API_KEYS` | unset | Comma-separated accepted API keys (`serve`); union with `--api-key`/`--api-keys` |
| `DENNO_CORS_ORIGIN` | loopback only | `*` or comma-separated origins (`serve`) |
| `DENNO_MAX_BODY_MB` | `16` | Request body limit in MiB (`serve`) |
| `DENNO_MAX_REQUEST_ITEMS` | `4096` | Array-field element limit (`serve`) |
| `DENNO_MAX_QUEUE_DEPTH` | `32` | Queue depth before overload responses (`serve`) |
| `DENNO_REQUEST_TIMEOUT_SECS` | `0` (off) | Per-request wall-clock limit (`serve`) |
| `DENNO_PREFIX_CACHE_MAX_TOKENS` | context length | Prefix-cache token budget (`serve`) |
| `DENNO_MODEL_ALIASES` | unset | Extra `model` aliases, `alias` or `alias=target`, comma-separated |
| `DENNO_DRAIN_TIMEOUT_MS` | unset (10 s fallback) | How long shutdown waits for in-flight generation, in milliseconds; lower priority than `DENNO_DRAIN_TIMEOUT_SECS` |
| `DENNO_DRAIN_TIMEOUT_SECS` | unset | Same limit in seconds; takes precedence over the ms variable |
| `DENNO_SERVER_METRICS` | on | `0`/`false`/`no` stops recording metrics (`serve`); the route stays |
| `DENNO_METRICS` | on | `0`/`false`/`no` removes `/metrics` (`serve-flash`) |
| `DENNO_PROFILE` | off | `1` emits one-line slot-release/profile logs (`serve`) |

### Flash-Next server

| Variable | Default | Effect |
|---|---|---|
| `DENNO_FLASH_DIR` | unset | Split-GGUF directory (`--dir`) |
| `DENNO_FLASH_HOST` | `127.0.0.1` | Bind address |
| `DENNO_FLASH_PORT` | `8098` | Bind port |
| `DENNO_FLASH_MAX_CTX` | `4096` | Context capacity |
| `DENNO_FLASH_NAME` | `qwen3.8-flash-next` | Advertised model id |
| `DENNO_FLASH_STRICT_ENV` | off | `1` refuses to start when startup `DENNO_*` diagnostics find any warning |
| `DENNO_FLASH_MAX_TOKENS` | `512` | Per-request generation cap |
| `DENNO_KV_SLOTS` | `2` | Context slots; `>= 3` enables the prefix cache |
| `DENNO_MTP_PATH` | unset | MTP/nextn head safetensors; unset means no MTP |
| `DENNO_STEER_RECIPE` | unset | Startup steering recipe |
| `DENNO_AUTO_CONFIG` | unset | `1`/`auto` derives unset defaults from VRAM and RAM |
| `DENNO_MODEL_CHOICES` | unset | File listing selectable model ids |
| `DENNO_MODEL_SELECT` | unset | File holding the current selection |
| `DENNO_TELEM_LAZY` | on | Skip top-k/activation/arch frame construction while no telemetry subscriber is connected; `0`/`off`/`false` always builds them |

### Telemetry and viewer

| Variable | Default | Effect |
|---|---|---|
| `DENNO_TELEMETRY` | on (`serve-flash`); off (`serve`) | `0` disables the telemetry channel and thread |
| `DENNO_TELEMETRY_ACT` | off | `1` sends per-layer neuron activations; `DENNO_TELEMETRY_ACT_TOPK` sets K (default 64) |
| `DENNO_TELEMETRY_TOPK` | off | `1` sends sampler top-8 and entropy |
| `DENNO_TELEMETRY_ARCH` | off | `1` sends role activations and router top-k |
| `DENNO_TELEM_EXPERT_SKIP` | off | `1` also sends skipped-expert frames (needs `DENNO_TELEMETRY_ARCH`) |
| `VIEW_UPSTREAM` | `ws://127.0.0.1:8080/v1/telemetry/ws` | Upstream telemetry WebSocket |
| `VIEW_PORT` | `8093` | Viewer listen port |
| `VIEW_RECORD` | unset | Append received frames to this file |
| `VIEW_REPLAY` | unset | Serve a recording at `/replay` |
| `VIEW_CAPTURE` | unset | Serve a frame stream at `/capture.bin` |
| `VIEW_TOKENIZER` | unset | `tokenizer.json` used to render token text |

### Performance (27B path)

| Variable | Default | Effect |
|---|---|---|
| `DENNO_EXPERT_VRAM_MB` | `0` (off) | Cap for resident experts in VRAM (MiB) |
| `DENNO_GPU_WEIGHT_MB` | `0` (unlimited) | Dense-weight registry byte cap; least-recently-used entries are evicted |
| `DENNO_VRAM_RESERVE_MB` | `1024` | Headroom subtracted from the card budget |
| `DENNO_EXPERT_GPU` | off | Run supported expert GEMV on the GPU |
| `DENNO_EXPERT_IQ_GPU` | off | Enable the IQ-family expert VRAM path |
| `DENNO_EXPERT_GPU_MIN_HIT` | `0.5` | Recent-hit threshold below which the CPU path is used (0 = always GPU) |
| `DENNO_EXPERT_RAM_MB` | unset | Host-RAM expert cache size |
| `DENNO_KV_RADIX` | off | Radix-tree KV reuse when slots allow it |
| `DENNO_Q4_PROFILE` | off | Emit per-request layer-phase profile lines (`serve-flash`) |

The full knob list, with measured values and caveats, is in
[PERFORMANCE_TUNING.md](PERFORMANCE_TUNING.md).

## Common recipes

```bash
# 1. Download, inspect, and serve a 27B-class model on all protocols
denno pull <org>/<model>
denno inspect /path/to/model.gguf
denno serve <org>/<model> --host 127.0.0.1 --port 8080 --name demo

# 2. Serve Flash-Next and attach the viewer
DENNO_TELEMETRY=1 denno serve-flash \
  --dir /path/to/qwen38-flash-next-gguf --port 8098 --max-ctx 65536
VIEW_UPSTREAM=ws://127.0.0.1:8098/v1/telemetry/ws \
  VIEW_TOKENIZER=/path/to/tokenizer.json \
  denno-view            # open http://127.0.0.1:8093/ and /3d

# 3. Measure and gate
denno bench --url http://127.0.0.1:8098 --json /tmp/bench.json
denno bench --compare /tmp/base.json /tmp/bench.json --fail-on-regress-pct 5

# 4. Preflight
denno doctor --dir /path/to/qwen38-flash-next-gguf
```

## Conventions worth remembering

- `serve` binds `127.0.0.1:8080` by default; `serve-flash` binds
  `127.0.0.1:8098`; `denno-view` binds port `8093`.
- Authentication is off unless a key is configured. When configured,
  `serve` accepts `x-api-key` and an `Authorization` bearer header.
- `/health` and `/ready` never require auth. `/metrics` does not either, because
  scrapers carry no key.
- `serve-flash` answers only the Anthropic route set plus the model/steering
  admin routes; use `serve` when a client needs OpenAI or Ollama compatibility.
- `denno bench` is a client: it never loads weights, so numbers belong to the
  server process.
- Telemetry is on by default for `serve-flash`; enable it explicitly with
  `DENNO_TELEMETRY=1` for `serve`.
