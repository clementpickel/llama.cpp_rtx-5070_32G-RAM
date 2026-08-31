# FreeToken vs llama.cpp — gemma-4-26B-A4B focus report

**Machine:** AMD Ryzen 7 7700X (8C/16T) · 30 GiB RAM · RTX 5070 12 GB (sm_120) · Arch Linux
**Date:** 2026-08-30
**Focus:** gemma-4-26B-A4B only — push FreeToken as far as it goes on this box, against the
production llama.cpp setup from `model.ini` (QAT GGUF + MTP speculative decoding, 64k ctx).
**Prior report:** `freetokenreport.md` (2026-08-29, all models). This one supersedes it for gemma-4.

## TL;DR

**With your model.ini preset (QAT + MTP), llama.cpp wins in every measured dimension on this
model.** But the control run shows *where the win comes from*: FreeToken 0.1.2 has **no
speculative decoding support at all**, and against llama.cpp's raw non-MTP decode FreeToken is
actually **6–15% faster**. The 1.29–1.37× uplift from MTP speculative decoding (80–87% draft
acceptance) is what puts llama.cpp ahead. FreeToken still loses on prefill, TTFT, and — decisively —
context (24.5k max vs 65k).

| | llama.cpp MTP (model.ini) | llama.cpp no-MTP (control) | FreeToken best (bal18k) |
|---|---|---|---|
| decode @0.3k | **97.7 t/s** | 73.8 t/s | 78.0 t/s |
| decode @3.5k | **88–93 t/s** | 68.1 t/s | 75.9 t/s |
| decode @17.4k | **84–95 t/s** | 62.6 t/s | 71.8 t/s |
| decode @60.2k | **69–75 t/s** | 50.4 t/s | n/a (max 24.5k ctx) |
| MTP uplift | — | 1.29–1.37× | n/a (unsupported) |

(MTP rows span the repetition-task and natural-generation runs; FreeToken numbers from bal18k.)

Full-detail comparison (prefill / TTFT / capability):

| | llama.cpp (QAT+MTP, 64k ctx) | FreeToken best (bal18k) |
|---|---|---|
| prefill @17.4k | **2009 t/s** | 1531 t/s |
| TTFT @17.4k | **8.6 s** | 11.4 s |
| max context | 65,536 | 24,576 |
| weights on disk | 14 GB GGUF (QAT) + 241 MB MTP draft | 18 GB NVFP4 safetensors |

## Methodology

Same harness and discipline as the prior report (`bench-compare.py`, in `~/Work/freetoken-bench/`):

- Identical synthetic prompts across engines: ~0.3k / 3.5k / 17.4k tokens measured
  (`prompt_tokens` from usage; a ~60.2k run where the engine accepted it)
- Unique prompt per run (seeded random word draws) — defeats prefix caches
- temperature 0, fixed seed, max_tokens 512, streaming; TTFT = send → first streamed delta
- gemma-4 emits `reasoning_content` (thinking) before content on both engines; deltas of both
  kinds are counted identically. Decode t/s = (completion_tokens−1) / (last−first delta),
  cross-checked against llama.cpp's internal `predicted_per_second` (match within 1%).
- Median of 3 runs per point. Note: gemma-4 spends the whole 512-token budget thinking on
  short prompts on *both* engines, so the measured window is the thinking phase — identical
  for both engines, and representative of real usage (thinking is on by default with jinja).

## Results — decode & prefill (median t/s, single stream)

| engine / config | ctx | cache slots | 0.3k dec | 3.5k dec | 17.4k dec | prefill 3.5k / 17.4k | TTFT 17.4k |
|---|---|---|---|---|---|---|---|
| **llama.cpp MTP QAT (model.ini)** | 65k | — | **97.8** | **93.1** | **94.6** | **1896 / 2009** | **8.6 s** |
| llama.cpp (60.2k prompt) | 65k | — | 74.8 | — | — | 1727 (60k) | 34.9 s |
| ft-bal18k ← **best FT** | 18.4k | 704 | 78.0 | 75.9 | 71.8 | 1678 / 1531 | 11.4 s |
| ft-bal18k-chunk16k (`--max-prefill-length 16384`) | 18.4k | 704 | 77.8 | 76.2 | 71.7 | 1678 / 1529 | 11.4 s |
| ft-auto (`--moe-cache-auto`, ratio 0.9) | 8.2k | 686 | 77.6 | 75.8 | — | 1670 / — | — |
| ft-cache1k | 8.7k | 1024 | 78.2 | — | — | — / — | — |
| ft-maxctx24k | 24.5k | 448 | 77.0 | 74.9 | 70.3 | 1672 / 1527 | 11.4 s |
| ft-mid28k | 26.6k | 256 | 62.1 | 59.2 | 54.9 | 1664 / 1527 | 11.4 s |
| ft-hybrid (`--moe-backend hybrid`) | 8.2k | 688 | 55.2 | 51.1–52.1 | — | 1681 / — | — |

Prompt sizes are measured tokens (a "31.6k" ladder point exceeded the smaller FT configs' KV
and was correctly refused; the 60.2k point only fits llama.cpp's 65k ctx).

## What limits FreeToken on this machine

1. **Decode ceiling ≈ 78 t/s** — the expert-cache curve saturates: 256 slots → 62 t/s,
   686 → 77.6, 1024 → 78.2, 1152 → no gain. ~700 slots is the knee; beyond it the bottleneck
   is the offload execution path itself, not cache hits.
2. **`offload` is correct on this box** — `ft bench bw`: CPU-MoE 46.4 GB/s vs PCIe 24.4 GB/s
   (1.90×) for NVFP4. Forcing `hybrid` (partial PCIe fetch) measured *worse*: 51–55 t/s.
3. **No alternative NVFP4 kernel exists for gemma-4**: both `marlin` and `flashinfer` reject
   the model — "only supports silu routed experts; this model's experts use gelu_tanh".
   `triton` is the only option.
4. **Context ceiling ≈ 24.5k**: weights + engine ≈ 5.9 GiB, KV = 127 KiB/token (FP8, 30 layers,
   25 of them SWA-1024 + 5 full), expert slot ≈ 2 MB. 65k ctx would need ~8.3 GiB of KV alone.
   Budget that works: KV-GiB + slots×2 MB ≲ 4.1 GiB (at 8k prefill chunks), e.g.
   18.4k tok + 704 slots, or 24.5k tok + 448 slots.
5. **Prefill**: unlike Qwen3.6-35B (where FT prefill was ~3× faster), gemma-4 prefill is
   *slower* on FT at every length (1531 vs 2009 t/s @17.4k). Bigger chunks (16k) changed nothing.
6. **No speculative decoding** — `ft serve` has no spec/draft/MTP/eagle flags; the package's
   only MTP references drop the embedded MTP layer at load time (GLM) or describe checkpoint
   fields (DSV4). Gemma-4's MTP draft weights have no FreeToken counterpart, so its decode is
   plain autoregressive. Control run: llama.cpp without MTP = 73.8 / 68.1 / 62.6 / 50.4 t/s
   (0.3k→60k) — i.e. MTP alone is worth 1.29–1.37×, and llama.cpp's non-MTP core is *below*
   FreeToken's 78 t/s ceiling on short-to-mid prompts.

## FreeToken configs that actually work (for the record)

```bash
# best all-rounder: 78 t/s short / 71.8 @17.4k, 18.4k ctx
ft serve --model ~/Work/freetoken-models/Gemma-4-26B-A4B-NVFP4 \
  --num-tokens 18432 --moe-cache-size 704 --memory-ratio 0.95

# max context: 24.5k ctx, ~70 t/s @17.4k
ft serve --model ~/Work/freetoken-models/Gemma-4-26B-A4B-NVFP4 \
  --num-tokens 24576 --moe-cache-size 448 --memory-ratio 0.95
```

Needs `ninja` on PATH (JIT kernels), `sentencepiece`/`tiktoken`, and a fully-free GPU —
stop `llama-server.service` first; orphaned workers can hold VRAM after a kill.

## Verdict

For gemma-4-26B-A4B on the RTX 5070, **llama.cpp + your model.ini preset remains the right
answer** — but the margin is entirely speculative decoding: raw decode is actually FreeToken
78.0 vs llama.cpp 73.8 t/s (+6% FT) at short ctx, and MTP (1.29–1.37×, 76–87% acceptance on
repetitive decode) flips it. FreeToken also loses prefill (~25%), TTFT, and the capability
row that matters most: context (24.5k vs 65k) — no config fixes that on 12 GB. FreeToken
0.1.2's architecture targets frontier-scale MoE (290B+) and mid-size models with silu experts
and lighter per-token KV; gemma-4-26B's gelu_tanh experts + heavy FP8 KV sit outside its sweet
spot. Worth re-testing when: FreeToken ships speculative/MTP decoding, marlin/flashinfer gain
gelu_tanh support, or a KV-quantization story beats 127 KiB/token.

## Artifacts

Removed on request (2026-08-30, ~25 GB reclaimed): harness + raw JSONLs + serve logs
(`~/Work/freetoken-bench/`), NVFP4 checkpoint (`~/Work/freetoken-models/`), venv, and
`~/.cache/freetoken`. This report and `freetokenreport.md` are the surviving record.

To reproduce: `uv pip install "freetoken[accel]" ninja sentencepiece tiktoken` in a venv,
re-download `nvidia/Gemma-4-26B-A4B-NVFP4`, stop `llama-server.service`, then use the
`ft serve` configs above with the methodology described here. llama.cpp side needs nothing
beyond the existing `model.ini` router (drop the draft-model args for the no-MTP control).

