# llama.cpp on RTX 5070 + 32 GB RAM

My setup to run local models on [llama.cpp](https://github.com/ggml-org/llama.cpp)'s
router server (`--models-preset`), tuned for an RTX 5070 12 GB GPU with 32 GB
system RAM. Larger models run via partial GPU offload: `fit = on` lets llama.cpp
decide the layer split between VRAM and RAM.

## Files

| File | Purpose |
|---|---|
| `model.ini` | Model presets (one INI section per model, `[*]` = globals shared by all) |
| `serve.sh` | Render the preset + launch `llama-server` (router mode, port 8080) |
| `restart-serve.sh` | Kill the running server and relaunch it detached, wait for readiness |
| `kill-serve.sh` | Stop the server and all its child slot workers (process-group kill) |
| `reports/` | Benchmark reports (FreeToken vs llama.cpp) with the methodology behind the numbers below |

## Quick start

```bash
./serve.sh                 # router on http://127.0.0.1:8080, models load on demand
./restart-serve.sh         # restart detached, blocks until a model answers
./kill-serve.sh            # stops the server and its slot workers
PORT=8081 ./serve.sh       # different port
```

`serve.sh` runs `llama-server` in router mode with `--models-max 1` and
`--sleep-idle-seconds 900` (idle models are unloaded after 15 min). Pick a model
by setting `"model": "<section name>"` in any OpenAI-compatible request.

## How `model.ini` works

- Each `[section]` defines a preset; the section name is the model alias used in
  API requests. `[*]` holds defaults inherited by every model.
- Keys are llama-server arguments without the leading dashes: `ctx-size` →
  `--ctx-size`, `cache-type-k` → `--cache-type-k`, etc.
- `model = <path>` loads a local GGUF file; `hf = <repo>` downloads/loads from
  Hugging Face on first use (cached afterwards).
- `fit = on` auto-splits layers between GPU and CPU RAM — this is how the
  18–20 GB MoE models run on a 12 GB card.

### Measured performance (this box: RTX 5070 12 GB + 32 GB RAM)

Single stream, median of 3 runs, unique prompts (defeats prefix caches),
TTFT = send → first streamed token. Measured 2026-09-01 through the router
with each model's exact preset; prompt sizes ≈ 0.7k / 8.6k / 26k tokens
(Nemotron capped at 9k). Decode/prefill/TTFT ranges are short-prompt → 26k-prompt.

| Model | Size / quant | Context | Spec decoding | Decode (t/s) | Prefill (t/s) | TTFT |
|---|---|---|---|---|---|---|
| `gemma-4-E4B` | dense, in VRAM | 32k | — | 119 → 90 | 22k → 138k | 0.03 → 0.19 s |
| `qwen-3.5-9B` | dense, in VRAM | 32k | — | 97 → 85 | 2.7k → 3.6k | 0.27 → 7.3 s |
| `gemma-4-26B-A4B` | QAT Q4_K_XL | 75k | MTP (draft n=2) | 86 → 81 | 1.4k → 2.0k | 0.6 → 12.8 s |
| `qwen-3.6-35B-A3B` | UD-Q4_K_M | 80k | MTP (draft n=2) | 74 → 56 | 0.8k → 1.0k | 1.0 → 28.7 s |
| `qwen-4-35B-A3B` (2026-12-08) | Q4_K | 80k | — | 43.8 → 38.8 | 492 → 1,474 | 1.46 → 17.76 s |
| `qwen-3.8-27B` | GSQ-RCO IQ3_XXS | 64k | none (see note) | 17 → 13 | 650 → 900 | 1.2 → 29.4 s |
| `nemotron-3.5-lightning-30B-A3B` | UD-Q4_K_XL | 64k | MTP | ~53 (flat to 9k) | 370 → 580 | 2.1 → 15.6 s |
| `ornith-1.5-35B-A3B` | Q4_K_M | 100k | n-gram map k4v12 | 111 → 99 | 0.76k → 0.91k | 1.0 → 29.0 s |
| `ornith-1.5-9B` | Q4_K_M | 64k | n-gram map k4v12 | 92 → 82 | 2.7k → 3.6k | 0.29 → 7.3 s |
| `laguna-xs-2.1` | Q4_K_M | 50k | dFlash (draft n=4) | 68 → 56 | 0.84k → 1.02k | 0.9 → 26.1 s |

Notes:

- **N-gram spec decoding shines on the Ornith models** — `ornith-1.5-35B-A3B`
  decodes at 99–111 t/s, beating even the MTP setups, and `ornith-1.5-9B` is
  the fastest dense model per parameter here. (Individual runs sometimes spike
  higher when n-gram acceptance is very high; medians are reported.)
- **`gemma-4-26B-A4B`** is the most consistent 26B-class MoE preset: flat
  81–86 t/s decode regardless of context, ~2k t/s prefill at 26k prompt. With
  MTP off the same setup decodes 74 → 50 t/s (1.29–1.37× MTP uplift, 76–87%
  draft acceptance).
- **`qwen-3.6-35B-A3B`** decode degrades the most with long prompts
  (74 → 56 t/s) — MTP acceptance drops as context grows.
- **`qwen-3.8-27B`**: the GSQ-RCO quant strips the MTP/draft heads, so it
  runs without speculative decoding. It matches BF16 on AIME25 (per RepoChad's
  video, linked in References) and beats smaller Q4 quants at the same size
  (higher quality, but slower than the MTP-equipped Q3_K_XL). N-gram spec
  decoding was tested and *regressed* (−12.7% overall, ~10% draft acceptance
  on code); keep it off.

### Max context (verified on this box)

Computed from each model's measured KV cost (probed at preset ctx from
llama.cpp's own buffer logs) and **verified by actually loading every preset
at its native maximum** — all 9 loaded successfully with `fit = on`. Memory
is never the binding constraint on this machine (12 GB VRAM + 32 GB RAM);
the practical limits are decode speed once `fit` starts shifting weights to
CPU.

| Model | Native max ctx | KV @ max ctx | Verified load | Practical note |
|---|---|---|---|---|
| `gemma-4-E4B` | 131 072 | ~1.1 GB (+21 MiB fixed SWA) | ✅ 26 s | native is fine |
| `qwen-3.5-9B` | 262 144 | ~4.3 GB | ✅ 26 s | fits almost fully in VRAM even at max |
| `gemma-4-26B-A4B` | 131 072 | ~1.8 GB (incl. MTP draft) | ✅ 50 s | small KV; native usable |
| `qwen-3.6-35B-A3B` | 262 144 | ~3.2 GB | ✅ 63 s | more CPU offload at max → slower |
| `qwen-3.8-27B` | 262 144 | ~4.5 GB | ✅ 48 s | keep ≤ ~80k: decode collapses at high ctx on 12 GB (llama.cpp #27623) |
| `nemotron-3.5-lightning-30B-A3B` | 1 048 576 | ~4.2 GB (+ fixed Mamba state) | ✅ 76 s | Mamba keeps KV tiny; very long ctx possible |
| `ornith-1.5-35B-A3B` | 262 144 | ~2.7 GB | ✅ 62 s | ~100k is the sweet spot on this box |
| `ornith-1.5-9B` | 262 144 | ~4.3 GB | ✅ 25 s | nearly full-GPU even at max |
| `laguna-xs-2.1` | 262 144 | ~5.5 GB (heaviest KV) | ✅ 54 s | ~50–100k realistic |

The presets in `model.ini` sit well below these ceilings on purpose — at max
context the fit split puts most MoE weights on CPU and throughput drops
accordingly.



## Portable model paths (`MODELS_DIR`)

`model.ini` refers to GGUF files through a `${MODELS_DIR}` placeholder, e.g.:

```ini
model = ${MODELS_DIR}/GSQ-RCO/Qwen3.8-27B-GSQ-RCO-IQ3_XXS.gguf
```

**llama-server does not expand variables or `~` in INI values** (values are
passed through verbatim), so `serve.sh` / `restart-serve.sh` render the file
before launching:

- Default models directory: `~/Work/llama-models`
- Override: `MODELS_DIR=/path/to/ggufs ./serve.sh`
- The rendered preset is written atomically to
  `${XDG_CACHE_HOME:-~/.cache}/llama-preset.ini` and that file is what
  `kill-serve.sh` / `restart-serve.sh` use to find and restart the server.

The rendered file is what the server actually reads, so re-run
`serve.sh` (or `restart-serve.sh`) after changing `model.ini`.

## References

- [**STOP. You're Installing Local AI Right Now (Llama.cpp)** — SchizoDev](https://www.youtube.com/watch?v=ydFikMBJG1g)
  The video that motivated this whole setup. Go watch it before over-engineering your own local-AI stack.
- [**Run Qwen3.8-27B on ANY GPU (8GB to 32GB): Here's How** — RepoChad](https://www.youtube.com/watch?v=0xUxO_9zqTU)
  Source of the quant recommendation for `qwen-3.8-27B` (the 12 GB-tier pick).

## Benchmark reports

- [`reports/freetokenreport.md`](reports/freetokenreport.md) — FreeToken 0.1.2 vs
  llama.cpp across the lineup (2026-08-29)
- [`reports/freetoken-gemma4-26B-report.md`](reports/freetoken-gemma4-26B-report.md) —
  deep-dive on `gemma-4-26B-A4B` (2026-08-30)
