# FreeToken vs llama.cpp on an RTX 5070

I ran these benchmarks on August 29, 2026, using an AMD Ryzen 7 7700X with
8 cores and 16 threads, 30 GiB of RAM, an RTX 5070 with 12 GB of VRAM
(`sm_120`), and CUDA 13.3. I tested FreeToken 0.1.2 and llama.cpp 0.2.0-dev
(b10566), using the existing llama.cpp router on port 8080.

## Summary

llama.cpp decoded Gemma faster and led on Qwen at the same 65k context.
FreeToken decoded Qwen faster on short prompts with its automatic cache
configuration, which limited context to about 8,200 tokens. At 35,700 prompt
tokens and a 65k context, FreeToken processed the Qwen prompt about three
times as fast as llama.cpp. FreeToken could not load the small dense models
in this test.

## Methodology

I tested both engines with `bench-compare.py`, using the same synthetic prompt
sets of about 195, 2,200, 10,700, and 35,700 tokens. Each run used a unique
prompt to avoid prefix cache hits. I set temperature to 0, fixed the seed,
and set `max_tokens` to 512. Results are medians of three single-stream runs.
Time to first token (TTFT) measures the time until the first streamed content
token.

I used the existing `model.ini` router for llama.cpp and ran `ft serve` with
NVIDIA NVFP4 safetensors checkpoints for FreeToken.

## Decode and prefill results

### gemma-4-26B-A4B (MoE)

| engine | format | gen t/s (short) | gen t/s (long 10.7k) | prefill t/s (short to long) |
|---|---|---|---|---|
| **llama.cpp** | UD-Q4_K_M GGUF | **51.0** | **49.4** | 526 to 1691 |
| FreeToken | NVFP4 safetensors | 37.9 | 36.5 | 379 to 1719 |

llama.cpp decoded about 37% faster. At 10,700 prompt tokens, prefill was
1,691 tokens/s on llama.cpp and 1,719 tokens/s on FreeToken.

### qwen-3.6-35B-A3B with MTP in llama.cpp

| config | max ctx | gen t/s (short) | gen t/s (huge 35.7k) | huge prefill | huge TTFT |
|---|---|---|---|---|---|
| **llama.cpp MTP (model.ini)** | 65k | **75.0** | **68.5** | 979 t/s | 36.5 s |
| FreeToken auto (2880 cache) | ~8.2k | **83.6** | doesn't fit | n/a | n/a |
| FreeToken 2000 cache | 12.3k | 69.9 | doesn't fit | n/a | n/a |
| FreeToken 1500 cache | 40k | 64.0 | 60.6 | 2439 t/s | 14.6 s |
| FreeToken 1024 cache (`--num-tokens 66560`) | 65k | 57.1 | 53.3 | **3074 t/s** | **11.6 s** |

- At a 65k context, llama.cpp decoded about 30% faster.
- FreeToken prefilled about three times as fast at 35,700 prompt tokens.
  TTFT was 11.6 seconds on FreeToken and 36.5 seconds on llama.cpp.
- FreeToken reached 83.6 tokens/s with its automatic cache, which left enough
  VRAM for about 8,200 context tokens.

### Small dense models

| model | llama.cpp | FreeToken |
|---|---|---|
| gemma-4-E4B | 107–119 t/s | Unsupported. The GGUF loader requires `gemma4.expert_count`. |
| qwen-3.5-9B | 92–97 t/s | Unsupported. FreeToken lacks dense Qwen3.5 support. |

### qwen-3.8-27B

I skipped this comparison after neither smaller dense model loaded in
FreeToken. The `fused` backend keeps dense weights in VRAM, and the 27B NVFP4
checkpoint needs about 15 GB on a 12 GB card. The llama.cpp reference rate was
4 to 5 tokens/s.

### Qwen3.8-Flash-Next

I skipped this model because its PLE n-gram table alone requires 47.7 GiB of
pinned host RAM. The machine has 30 GiB, and pinned memory cannot swap.
The download would have been about 200 GB.

## FreeToken 0.1.2 setup notes

- I installed FreeToken on Arch Linux with an RTX 5070 with `uv pip install "freetoken[accel]"`. JIT kernels need `ninja` in the
  virtual environment. Some tokenizers need `sentencepiece` or `tiktoken`.
- **GGUF support is Gemma-4-only and rejected both unsloth UD-Q4_K_M and MXFP4_MOE
  packings** (weight-layout assert). Only nvidia NVFP4 safetensors worked without patches.
- Two local venv patches were needed to even test Gemma-4 GGUF:
  `freetoken/models/gemma4/gguf.py` (scalar `attention.head_count_kv`) and
  `freetoken/layers/base.py` (assert that names the mismatched tensor).
- KV/context sizing is implicit: `--moe-cache-auto` trades KV pages for expert cache and
  capped KV at ~8.2k tokens on 12 GB. Explicit sizing for 65k:
  `ft serve --model <dir> --num-tokens 66560 --moe-cache-size 1024 --memory-ratio 0.95`.
- With prefill-overlap on, `moe-cache-size` must be ≥ 2× the model's expert count.
- `ft serve` leaves orphaned worker processes when killed. Before restarting, free VRAM and check port 1920, which the
  torch TCP store uses.
- `ft bench bw` calibration on this box: CPU-MoE 47.5 GB/s vs PCIe 24.5 GB/s (nvfp4)
  I used `offload`. Decode measured 73.7 tokens/s with `hybrid` and 70.3 with
  `offload` in this check.
- The logs mentioned Gemma GGUF issues #201 and #203 involving tool calls and
  stop tokens. The text-only benchmark did not reproduce them.

## What 
