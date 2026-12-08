# FreeToken vs llama.cpp on gemma-4-26B-A4B

I ran these benchmarks on August 30, 2026, on Arch Linux with an AMD Ryzen 7
7700X, 8 cores and 16 threads, 30 GiB of RAM, and an RTX 5070 with 12 GB of
VRAM (`sm_120`). I tested FreeToken 0.1.2 against the 64k llama.cpp preset in
`model.ini`, which uses a QAT GGUF and MTP speculative decoding. This report
supersedes the Gemma results in the [August 29 report](freetokenreport.md).

## Summary

With MTP enabled, llama.cpp decoded faster than FreeToken and supported a
longer context. At 17,400 prompt tokens, llama.cpp also processed the prompt
faster and returned the first token sooner. FreeToken decoded 6 to 15% faster than the llama.cpp control
with MTP disabled at the three prompt lengths both engines could run.

| | llama.cpp MTP (model.ini) | llama.cpp no-MTP (control) | FreeToken best (bal18k) |
|---|---|---|---|
| decode @0.3k | **97.7 t/s** | 73.8 t/s | 78.0 t/s |
| decode @3.5k | **88–93 t/s** | 68.1 t/s | 75.9 t/s |
| decode @17.4k | **84–95 t/s** | 62.6 t/s | 71.8 t/s |
| decode @60.2k | **69–75 t/s** | 50.4 t/s | n/a (24.5k in the larger cache configuration) |

The MTP results cover both repetition and natural generation tasks. The
FreeToken results use the `ft-bal18k` configuration.

### Prefill, time to first token, and context

| | llama.cpp (QAT+MTP, 64k ctx) | FreeToken best (bal18k) |
|---|---|---|
| prefill @17.4k | **2009 t/s** | 1531 t/s |
| TTFT @17.4k | **8.6 s** | 11.4 s |
| context in this comparison | 65,536 | 24,576 |
| weights on disk | 14 GB GGUF (QAT) + 241 MB MTP draft | 18 GB NVFP4 safetensors |

## Methodology

I used the same `bench-compare.py` script as the first report, in
`~/Work/freetoken-bench/`.

- Both engines received the same synthetic prompt sets of about 300, 3,500,
  and 17,400 tokens, as reported by `prompt_tokens`. I also tested a prompt
  of about 60,200 tokens on llama.cpp.
- I drew words using a seeded random generator so each run used a unique
  prompt and avoided prefix cache hits.
- I set temperature to 0, fixed the seed, and set `max_tokens` to 512. Time
  to first token (TTFT) measures the time until the first streamed delta.
- Gemma emits `reasoning_content` before content on both engines. I counted
  both types of delta. To calculate decode rate, I subtracted one from
  `completion_tokens` and divided by the time between the first and last
  delta. The result matched llama.cpp's `predicted_per_second` within 1%.
- Each result is the median of three runs. With thinking enabled by default
  in the Jinja template, both engines spent all 512 output tokens on thinking
  for short prompts. Those runs measure the speed of generating thinking
  tokens.

## Decode and prefill results

Rates are single-stream medians in tokens per second.

| engine / config | ctx | cache slots | 0.3k dec | 3.5k dec | 17.4k dec | prefill 3.5k / 17.4k | TTFT 17.4k |
|---|---|---|---|---|---|---|---|
| **llama.cpp MTP QAT (model.ini)** | 65k | n/a | **97.8** | **93.1** | **94.6** | **1896 / 2009** | **8.6 s** |
| llama.cpp (60.2k prompt) | 65k | n/a | 74.8 | n/a | n/a | 1727 (60k) | 34.9 s |
| ft-bal18k | 18.4k | 704 | 78.0 | 75.9 | 71.8 | 1678 / 1531 | 11.4 s |
| ft-bal18k-chunk16k (`--max-prefill-length 16384`) | 18.4k | 704 | 77.8 | 76.2 | 71.7 | 1678 / 1529 | 11.4 s |
| ft-auto (`--moe-cache-auto`, ratio 0.9) | 8.2k | 686 | 77.6 | 75.8 | n/a | 1670 / n/a | n/a |
| ft-cache1k | 8.7k | 1024 | 78.2 | n/a | n/a | n/a / n/a | n/a |
| ft-maxctx24k | 24.5k | 448 | 77.0 | 74.9 | 70.3 | 1672 / 1527 | 11.4 s |
| ft-mid28k | 26.6k | 256 | 62.1 | 59.2 | 54.9 | 1664 / 1527 | 11.4 s |
| ft-hybrid (`--moe-backend hybrid`) | 8.2k | 688 | 55.2 | 51.1–52.1 | n/a | 1681 / n/a | n/a |

FreeToken rejected the 31,600-token prompt because it exceeded the KV cache
of the smaller configurations. Only llama.cpp fit the 60,200-token prompt.

## FreeToken limits on this machine

1. **Expert cache.** Decode reached about 62 tokens/s with 256 slots, 77.6
   with 686, and 78.2 with 1,024. Increasing the cache to 1,152 slots
   produced no further gain. The offload path appears to limit decode above
   about 700 slots.
2. **Offload.** For NVFP4, `ft bench bw` measured 46.4 GB/s for CPU MoE
   and 24.4 GB/s for PCIe, a ratio of 1.90. The `hybrid` backend fetches
   some data over PCIe and decoded at 51 to 55 tokens/s.
3. **NVFP4 kernels.** Both `marlin` and `flashinfer` rejected Gemma's
   `gelu_tanh` experts because they require SiLU routed experts. I used
   `triton`.
4. **Context and memory.** The 24,576-token configuration used 448 expert
   slots and decoded at 70.3 tokens/s on the 17,400-token prompt. The
   26.6k configuration listed in the table used 256 slots and decoded at
   54.9 tokens/s on that prompt. Weights and the engine took about 5.9 GiB. The FP8 KV cache used
   127 KiB per token across 25 layers with a 1,024-token sliding window and
   five full-attention layers. Each expert slot used about 2 MB. With
   8,000-token prefill chunks, about 4.1 GiB was available for KV cache and
   expert slots. A 65k context would require about 8 GiB for KV alone.
5. **Prefill.** FreeToken was slower at every tested Gemma prompt length.
   At 17,400 tokens it reached 1,531 tokens/s, compared with 2,009 for
   llama.cpp. Increasing the prefill chunk size to 16k had little effect.
6. **Speculative decoding.** FreeToken 0.1.2 had no speculative decoding
   flags in `ft serve`. The package referred to MTP when dropping the
   embedded GLM layer at load time or describing DSV4 checkpoint fields.
   FreeToken ran Gemma without draft weights. In the llama.cpp control,
   MTP increased decode throughput by 1.29 to 1.37 times in the repetition
   tests, with 76 to 87% draft acceptance.

## FreeToken configurations

```bash
# 18.4k context, 78 tokens/s on the short prompt and 71.8 at 17.4k
ft serve --model ~/Work/freetoken-models/Gemma-4-26B-A4B-NVFP4 \
  --num-tokens 18432 --moe-cache-size 704 --memory-ratio 0.95

# 24.5k context, about 70 tokens/s at 17.4k
ft serve --model ~/Work/freetoken-models/Gemma-4-26B-A4B-NVFP4 \
  --num-tokens 24576 --moe-cache-size 448 --memory-ratio 0.95
```

Install `ninja` for JIT kernels and `sentencepiece` and `tiktoken` for
tokenizers. Stop `llama-server.service` to free GPU memory before running
FreeToken. Check for worker processes that may still hold VRAM.

## Artifacts

On August 30, I removed the benchmark script, raw JSONL results, server logs,
virtual environment, NVFP4 checkpoint, and `~/.cache/freetoken`. This freed
about 25 GB. The benchmark files were under `~/Work/freetoken-bench/` and
the checkpoint was under `~/Work/freetoken-models/`.

To reproduce the setup, run
`uv pip install "freetoken[accel]" ninja sentencepiece tiktoken` in a virtual
environment and download `nvidia/Gemma-4-26B-A4B-NVFP4`. Stop
`llama-server.service` before testing FreeToken. Use the configurations above
and the prompt sizes in the methodology. For llama.cpp, use the
`model.ini` router. Remove the draft model arguments for the control.
