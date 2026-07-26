# ISSUE_REVISED.md — Corrected 2026-07-26

> **Correction**: An earlier draft of this file incorrectly centered on a claimed FA2 regression
> that was later identified as a false positive (cold first-run JIT). This version reflects only
> verified, reproducible data.

## Issue Title (recommended)

**Documentation request: expected single-GPU throughput and attention backend guidance for Logics-Parsing-v2 on AMD GPUs**

## Goal / question for maintainers

Could the repository document:
1. Expected single-GPU throughput ranges for `model.generate()`?
2. Whether FA2 or SDPA is the recommended attention backend per platform?
3. That characters ≠ tokens in HTML output (2-4 chars/token)?

## Environment

4× AMD gfx1100 (RDNA3), 48 GB | ROCm 7.2.1, HIP 7.2 | PyTorch 2.9.1 | Transformers 5.13.0 | Flash-Attention 2.8.3 | Python 3.12.3
Model: Logics-Parsing-v2, SHA256 `72b365eb...`

## Measured single-GPU throughput

Tested on 10 OmniDocBench v1.6 demo pages. Single GPU (cuda:0), concurrency=1, bf16, SDPA/FA2,
greedy decoding, 512 max_new_tokens, output tokens counted from `generated_ids[input_len:]`,
`torch.cuda.synchronize()` for timing.

| Page | Input tok | Output tok | Time | tok/s |
|------|-----------|------------|------|-------|
| Simple textbook | 2492 | 413 | 23.6s | 17.5 |
| Financial report | 3810 | 512 | 32.5s | 15.8 |
| Chinese textbook | 5346 | 256 | 23.6s | 10.8 |
| Facsimile journal A | 3602 | 512 | 255.7s | 2.0 |
| Facsimile journal B | 3022 | 512 | 217.3s | 2.4 |

Median: ~9 tok/s. Range: 2.0–17.5. FA2 and SDPA perform identically (11.1 vs 11.0 tok/s test).

## Key observations

1. **FA2 and SDPA are equivalent** on ROCm for this model — users can use either.
2. **Page complexity is the dominant factor** in throughput, not the framework — 7× range (2–17 tok/s).
3. **Greedy vs sampling** makes no measurable difference after warmup.
4. **Chars ≠ tokens**: HTML output has 2-4 chars/token. Using char counts to estimate tokens inflates throughput by 2-4×.

## Estimate for full 1651-page run (single GPU)

At median ~9 tok/s, 1000 output tokens/page: ~51 hours.
At 4× parallel workers: ~13 hours.

## Questions

1. Is 2–17 tok/s the expected single-GPU throughput range for Logics-Parsing-v2?
2. The repo's `adapter/run_adapter.py` defaults to `do_sample=True` — is greedy (`do_sample=False`) a supported mode with equivalent output quality?
3. Could the README document recommended attention backend per GPU vendor?
