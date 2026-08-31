# FreeToken vs llama.cpp — Benchmark Report

**Machine:** AMD Ryzen 7 7700X (8C/16T) · 30 GiB RAM · RTX 5070 12 GB (sm_120) · CUDA 13.3
**Date:** 2026-08-29
**Engines:** FreeToken 0.1.2 vs llama.cpp 0.2.0-dev (b10566, your existing router on :8080)

Everything below has been uninstalled; this file is the only artifact that remains.

---

## Executive summary

**llama.cpp stays your daily driver.** On every model it can run, llama.cpp matches or
beats FreeToken 0.1.2 in single-stream decode, with far less configuration. FreeToken's
genuine wins: ~3× faster prefill on very long prompts, and an architecture aimed at
frontier-scale MoE (290B-class) that this machine can't host anyway. Its Qwen3.8-Flash-Next
target requires 47.7 GiB *pinned* host RAM — impossible on a 30 GiB machine.

## Methodology

Shared harness (`bench-compare.py`): identical synthetic prompts (~195 / 2.2k / 10.7k /
35.7k tokens), a unique prompt per run (defeats prefix caches), temperature 0, fixed seed,
max_tokens 512, median of 3 runs, streamed TTFT measured to first content token.
llama.cpp served through your existing `model.ini` router; FreeToken via `ft serve` with
nvidia NVFP4 safetensors checkpoints.

## Results — decode & prefill (median tok/s, single stream)

### gemma-4-26B-A4B (MoE)

| engine | format | gen t/s (short) | gen t/s (long 10.7k) | prefill t/s (short→long) |
|---|---|---|---|---|
| **llama.cpp** | UD-Q4_K_M GGUF | **51.0** | **49.4** | 526 → 1691 |
| FreeToken | NVFP4 safetensors | 37.9 | 36.5 | 379 → 1719 |

llama.cpp wins decode by ~37%; prefill is a wash.

### qwen-3.6-35B-A3B (MoE, your ~65 t/s MTP setup)

| config | max ctx | gen t/s (short) | gen t/s (huge 35.7k) | huge prefill | huge TTFT |
|---|---|---|---|---|---|
| **llama.cpp MTP (model.ini)** | 65k | **75.0** | **68.5** | 979 t/s | 36.5 s |
| FreeToken auto (2880 cache) | ~8.2k | **83.6** | doesn't fit | — | — |
| FreeToken 2000 cache | 12.3k | 69.9 | doesn't fit | — | — |
| FreeToken 1500 cache | 40k | 64.0 | 60.6 | 2439 t/s | 14.6 s |
| FreeToken 1024 cache (`--num-tokens 66560`) | 65k | 57.1 | 53.3 | **3074 t/s** | **11.6 s** |

- At equal 65k capability llama.cpp decodes ~30% faster.
- FreeToken prefills ~3× faster on big prompts (TTFT 11.6 s vs 36.5 s @ 35.7k tokens).
- FreeToken's 85 t/s decode only exists below ~8k context — the VRAM it spends on the
  expert cache is VRAM taken from KV.

### Small dense models — not comparable

| model | llama.cpp | FreeToken |
|---|---|---|
| gemma-4-E4B | 107–119 t/s | **UNSUPPORTED** — GGUF loader is MoE-only (requires `gemma4.expert_count`) |
| qwen-3.5-9B | 92–97 t/s | **UNSUPPORTED** — no dense Qwen3.5 architecture |

### qwen-3.8-27B — skipped (per agreed gate rule)

No small dense model ran on FreeToken, so the dense comparison gate failed. Additionally,
dense models on FreeToken use the `fused` backend = full VRAM residency; a 27B NVFP4
(~15 GB) cannot fit the 12 GB card. (llama.cpp reference: 4–5 t/s.)

### Qwen3.8-Flash-Next — impossible on this machine

Requires a 47.7 GiB **pinned** PLE n-gram table in host RAM plus weights. Pinned memory
cannot swap and the machine has 30 GiB total. Engine init would fail before the first
token even after the ~200 GB download. Not attempted.

## Operational notes (FreeToken 0.1.2, if you ever revisit)

- Installs cleanly on Arch + RTX 5070 via `uv pip install "freetoken[accel]"`; needs
  `ninja` in the venv for JIT kernels, plus `sentencepiece`/`tiktoken` for some tokenizers.
- **GGUF support is Gemma-4-only and rejected both unsloth UD-Q4_K_M and MXFP4_MOE
  packings** (weight-layout assert). Only nvidia NVFP4 safetensors worked without patches.
- Two local venv patches were needed to even test Gemma-4 GGUF:
  `freetoken/models/gemma4/gguf.py` (scalar `attention.head_count_kv`) and
  `freetoken/layers/base.py` (assert that names the mismatched tensor).
- KV/context sizing is implicit: `--moe-cache-auto` trades KV pages for expert cache and
  capped KV at ~8.2k tokens on 12 GB. Explicit sizing for 65k:
  `ft serve --model <dir> --num-tokens 66560 --moe-cache-size 1024 --memory-ratio 0.95`.
- With prefill-overlap on, `moe-cache-size` must be ≥ 2× the model's expert count.
- `ft serve` leaves orphaned worker processes when killed; free VRAM and check port 1920
  (torch TCP store) before restarting.
- `ft bench bw` calibration on this box: CPU-MoE 47.5 GB/s vs PCIe 24.5 GB/s (nvfp4)
  → `offload` backend recommended; `hybrid` helped only marginally (73.7 vs 70.3 t/s).
- Raw engine logs included a known-issues-adjacent quirk: gemma-4 GGUF tool-call/stop-token
  handling bugs (#201, #203) — not hit in this text-only benchmark.

## What was removed

- `~/Work/freetoken-bench/` (venv, harness, logs, raw result JSONs)
- HF cache: `nvidia/Gemma-4-26B-A4B-NVFP4` (18.8 GB), `nvidia/Qwen3.6-35B-A3B-NVFP4` (23.5 GB),
  `unsloth/gemma-4-26B-A4B-it-GGUF` MXFP4_MOE GGUF (16.6 GB), `~/.cache/freetoken`
- `uv` itself was installed during this work (shadowed by your mise shims) — left in place;
  remove with `rm -rf ~/.local/bin/uv ~/.local/bin/uvx` if unwanted.

## Bottom line

For your model.ini lineup, llama.cpp is faster or equal everywhere it matters, runs your
dense models (which FreeToken cannot), gives you full context headroom, and needs no
checkpoint re-downloads. FreeToken is worth revisiting only if you move to frontier-scale
MoE models and/or add RAM (64 GB+).
