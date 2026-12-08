# llama.cpp on RTX 5070 + 32 GB RAM

I run local models through the [llama.cpp router](https://github.com/ggml-org/llama.cpp)
with `--models-preset` on an RTX 5070 with 12 GB of VRAM and 32 GB of system RAM.
For larger models, `fit = on` lets llama.cpp split layers between the GPU and CPU.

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

- Each section defines a model preset. Use the section name as the model alias
  in API requests. The `[*]` section sets defaults for all models.
- Keys use the `llama-server` flag names without the leading dashes. For
  example, `ctx-size` corresponds to `--ctx-size`.
- Use `model = <path>` for a local GGUF file or `hf = <repo>` for a Hugging Face
  model. llama.cpp downloads and caches Hugging Face models on first use.
- With `fit = on`, llama.cpp can run the 18 to 20 GB MoE models on this 12 GB
  card by placing some layers in system RAM.

### Measured performance

I tested each model through the router with its preset on September 1, 2026.
The `qwen-4-35B-A3B` row is from December 8, 2026. Each result is the median
of three single-stream runs. I used a different prompt each time to avoid
prefix cache hits. Time to first token (TTFT) runs from request submission to
the first streamed token.

Prompts were about 700, 8,600, and 26,000 tokens. The table shows the shortest
and longest prompts tested for each model. The longest Nemotron prompt was
9,000 tokens.

| Model | Size / quant | Context | Spec decoding | Decode (t/s) | Prefill (t/s) | TTFT |
|---|---|---|---|---|---|---|
| `gemma-4-E4B` | dense, in VRAM | 32k | n/a | 119 to 90 | 22k to 138k | 0.03 to 0.19 s |
| `qwen-3.5-9B` | dense, in VRAM | 32k | n/a | 97 to 85 | 2.7k to 3.6k | 0.27 to 7.3 s |
| `gemma-4-26B-A4B` | QAT Q4_K_XL | 75k | MTP (draft n=2) | 86 to 81 | 1.4k to 2.0k | 0.6 to 12.8 s |
| `qwen-3.6-35B-A3B` | UD-Q4_K_M | 80k | MTP (draft n=2) | 74 to 56 | 0.8k to 1.0k | 1.0 to 28.7 s |
| `qwen-4-35B-A3B` (2026-12-08) | Q4_K | 80k | n/a | 43.8 to 38.8 | 492 to 1,474 | 1.46 to 17.76 s |
| `qwen-3.8-27B` | GSQ-RCO IQ3_XXS | 64k | none (see note) | 17 to 13 | 650 to 900 | 1.2 to 29.4 s |
| `nemotron-3.5-lightning-30B-A3B` | UD-Q4_K_XL | 64k | MTP | ~53 (flat to 9k) | 370 to 580 | 2.1 to 15.6 s |
| `ornith-1.5-35B-A3B` | Q4_K_M | 100k | n-gram map k4v12 | 111 to 99 | 0.76k to 0.91k | 1.0 to 29.0 s |
| `ornith-1.5-9B` | Q4_K_M | 64k | n-gram map k4v12 | 92 to 82 | 2.7k to 3.6k | 0.29 to 7.3 s |
| `laguna-xs-2.1` | Q4_K_M | 50k | dFlash (draft n=4) | 68 to 56 | 0.84k to 1.02k | 0.9 to 26.1 s |

- With n-gram speculative decoding, `ornith-1.5-35B-A3B` decoded at 99 to 111
  tokens/s. Individual runs were faster when draft acceptance was higher.
- `gemma-4-26B-A4B` decoded at 81 to 86 tokens/s with MTP and at 50 to 74
  tokens/s with MTP off. With MTP on, it prefilled at about 2,000 tokens/s on
  the 26,000-token prompt. See the [Gemma benchmark report](reports/freetoken-gemma4-26B-report.md)
  for a separate MTP control with the same model.
- `qwen-3.6-35B-A3B` dropped from 74 to 56 tokens/s as the prompt grew. MTP
  draft acceptance also fell.
- The GSQ-RCO quant for `qwen-3.8-27B` removes the MTP draft heads. RepoChad
  reports that it matched BF16 on AIME25 and outscored smaller Q4 quants of
  similar size. It decodes more slowly than Q3_K_XL with MTP. I left n-gram
  speculative decoding off after it reduced benchmark performance by 12.7%
  overall and accepted about 10% of draft tokens on code.

### Maximum context

All nine presets in this table loaded at their native maximum context with
`fit = on`. I estimated maximum KV cache sizes from llama.cpp's buffer logs
at each preset's configured context and ran separate load tests at the native
maximum.

| Model | Native max ctx | KV @ max ctx | Verified load | Practical note |
|---|---|---|---|---|
| `gemma-4-E4B` | 131 072 | ~1.1 GB (+21 MiB fixed SWA) | 26 s | loaded at native maximum |
| `qwen-3.5-9B` | 262 144 | ~4.3 GB | 26 s | fits almost fully in VRAM even at max |
| `gemma-4-26B-A4B` | 131 072 | ~1.8 GB (incl. MTP draft) | 50 s | loaded at native maximum |
| `qwen-3.6-35B-A3B` | 262 144 | ~3.2 GB | 63 s | more CPU offload slows decode |
| `qwen-3.8-27B` | 262 144 | ~4.5 GB | 48 s | keep ≤ ~80k: decode slows at long contexts on 12 GB (llama.cpp #27623) |
| `nemotron-3.5-lightning-30B-A3B` | 1 048 576 | ~4.2 GB (+ fixed Mamba state) | 76 s | Mamba state uses a fixed amount of memory |
| `ornith-1.5-35B-A3B` | 262 144 | ~2.7 GB | 62 s | preset uses about 100k tokens |
| `ornith-1.5-9B` | 262 144 | ~4.3 GB | 25 s | nearly full-GPU even at max |
| `laguna-xs-2.1` | 262 144 | ~5.5 GB (heaviest KV) | 54 s | ~50–100k realistic |

The presets use shorter contexts because `fit` moves more MoE weights to
system RAM at maximum context. That slows decoding.

## Portable model paths (`MODELS_DIR`)

`model.ini` refers to GGUF files through a `${MODELS_DIR}` placeholder, e.g.:

```ini
model = ${MODELS_DIR}/GSQ-RCO/Qwen3.8-27B-GSQ-RCO-IQ3_XXS.gguf
```

`llama-server` reads INI values literally. It does not expand environment
variables or `~`. The launch scripts expand the model paths before starting
the server.

- The default model directory is `~/Work/llama-models`.
- To use a different directory, run `MODELS_DIR=/path/to/ggufs ./serve.sh`.
- The scripts write the rendered preset atomically to
  `${XDG_CACHE_HOME:-~/.cache}/llama-preset.ini`. The stop and restart scripts
  use that path to identify the running server.

Run `./restart-serve.sh` after editing `model.ini` while the server is running.

## References

- [**STOP. You're Installing Local AI Right Now (Llama.cpp)** — SchizoDev](https://www.youtube.com/watch?v=ydFikMBJG1g)
  The video that motivated this whole setup. Go watch it before over-engineering your own local-AI stack.
- [**Run Qwen3.8-27B on ANY GPU (8GB to 32GB): Here's How** — RepoChad](https://www.youtube.com/watch?v=0xUxO_9zqTU)
  Source of the quant recommendation for `qwen-3.8-27B` (the 12 GB-tier pick).

## Benchmark reports

- [FreeToken 0.1.2 vs llama.cpp across models](reports/freetokenreport.md),
  August 29, 2026.
- [FreeToken vs llama.cpp on gemma-4-26B-A4B](reports/freetoken-gemma4-26B-report.md),
  August 30, 2026.
