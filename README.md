# llama.cpp on RTX 5070 + 32 GB RAM

My setup to run local models on [llama.cpp](https://github.com/ggml-org/llama.cpp)'s
router server (`--models-preset`), tuned for an **RTX 5070 12 GB** GPU with
**32 GB system RAM**. Larger models run via partial GPU offload (`fit = on` lets
llama.cpp decide the layer split between VRAM and RAM).

## Files

| File | Purpose |
|---|---|
| `model.ini` | Model presets (one INI section per model, `[*]` = globals shared by all) |
| `serve.sh` | Render the preset + launch `llama-server` (router mode, port 8080) |
| `restart-serve.sh` | Kill the running server and relaunch it detached, wait for readiness |
| `kill-serve.sh` | Stop the server **and** all its child slot workers (process-group kill) |
| `reports/` | Benchmark reports (FreeToken vs llama.cpp) with the methodology behind the numbers below |

## Quick start

```bash
./serve.sh                 # router on http://127.0.0.1:8080, models load on demand
./restart-serve.sh         # restart detached, blocks until a model answers
./kill-serve.sh            # full stop (no orphaned slot workers on :8080)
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

### Measured performance (similar setup: RTX 5070 12 GB + 32 GB RAM)

Single stream, median of 3 runs, unique prompts (defeats prefix caches),
TTFT = send → first streamed token. Details in `reports/`.

| Model | Size / quant | Context | Spec decoding | Decode (t/s) | Prefill | TTFT |
|---|---|---|---|---|---|---|
| `gemma-4-E4B` | dense, in VRAM | 32k | — | 107–119 | — | — |
| `qwen-3.5-9B` | dense, in VRAM | 32k | — | 92–97 | — | — |
| `gemma-4-26B-A4B` | QAT Q4_K_XL | 75k | MTP (draft n=2) | ~98 (0.3k) → ~70 (60k) | ~1900–2000 t/s | ~8.6 s @17.4k prompt |
| `qwen-3.6-35B-A3B` | UD-Q4_K_M | 80k | MTP (draft n=2) | ~75 (short) → ~68 @35.7k | ~980 t/s @35.7k | ~36 s @35.7k prompt |
| `qwen-3.8-27B-fast` | GSQ-RCO IQ3_XXS | 64k | none (see note) | ~14 | ~490 t/s | — |
| `qwen-3.8-27B-fat` | UD-Q4_K_XL | 32k | none | ~4–5 | — | — |
| `nemotron-3.5-lightning-30B-A3B` | UD-Q4_K_XL | 64k | MTP (47–96% acceptance) | ~14–23 | ~12–25 t/s | — |
| `ornith-1.5-35B-A3B` | Q4_K_M | 100k | n-gram map k4v12 | not benchmarked yet | | |
| `ornith-1.5-9B` | Q4_K_M | 64k | n-gram map k4v12 | not benchmarked yet | | |
| `laguna-xs-2.1` | Q4_K_M | 50k | dFlash (draft n=4) | not benchmarked yet | | |

Notes:

- **`qwen-3.8-27B-fast`**: the GSQ-RCO quant strips the MTP/draft heads, so it
  runs without speculative decoding. It matches BF16 on AIME25 (per RepoChad's
  video, linked in References) and beats smaller Q4 quals at the same size —
  higher quality, but slower than the MTP-equipped Q3_K_XL. N-gram spec
  decoding was tested and *regressed* (−12.7% overall, ~10% draft acceptance
  on code); keep it off.
- **`gemma-4-26B-A4B`** numbers are with MTP on (1.29–1.37× uplift, 76–87%
  draft acceptance); without MTP the same setup decodes 74 → 50 t/s.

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

Consequence: edits to `model.ini` need a re-render — just re-run
`serve.sh` (or `restart-serve.sh`) after changing it.

## References

- [**STOP. You're Installing Local AI Right Now (Llama.cpp)** — SchizoDev](https://www.youtube.com/watch?v=ydFikMBJG1g)
  The video that motivated this whole setup — go watch it before over-engineering your own local-AI stack.
- [**Run Qwen3.8-27B on ANY GPU (8GB to 32GB): Here's How** — RepoChad](https://www.youtube.com/watch?v=0xUxO_9zqTU)
  Source of the quant recommendation for `qwen-3.8-27B-fast` (the 12 GB-tier pick).

## Benchmark reports

- [`reports/freetokenreport.md`](reports/freetokenreport.md) — FreeToken 0.1.2 vs
  llama.cpp across the lineup (2026-08-29)
- [`reports/freetoken-gemma4-26B-report.md`](reports/freetoken-gemma4-26B-report.md) —
  deep-dive on `gemma-4-26B-A4B` (2026-08-30)
