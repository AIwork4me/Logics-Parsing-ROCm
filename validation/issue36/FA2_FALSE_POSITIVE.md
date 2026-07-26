# FA2 regression investigation — FALSE POSITIVE report

## Summary

On 2026-07-26 we investigated a claim that `flash_attention_2` was ~10× slower than `sdpa`
for Qwen3-VL (Logics-Parsing-v2) inference on AMD ROCm gfx1100. After controlled re-testing
with fresh model loads, warmup, and `torch.cuda.synchronize()`, **the claimed regression does
not reproduce.** FA2 and SDPA perform identically:

| Backend | Cold (64 tok) | Warm (256 tok) |
|---------|-------------|---------------|
| flash_attention_2 | 5.6 tok/s (11.3s) | 11.1 tok/s (23.0s) |
| sdpa | 5.3 tok/s (12.1s) | 11.0 tok/s (23.4s) |

## Root cause of false positive

The initial observation of "FA2 1.0 tok/s" was the **very first inference call** after system
boot/wake, before ROCm HIP kernels were compiled and cached. This first-run JIT compilation cost
(~170 seconds) was included in the timed interval. The `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`
environment variable may have also contributed by triggering additional Triton kernel compilation
on the first call.

After a 32-token warmup run (not timed), both backends achieve identical throughput.

## Verified facts (single GPU, SDPA/FA2, bf16, greedy, AMD gfx1100)

| Page category | Input tokens | Throughput |
|--------------|-------------|-----------|
| Simple textbook page | 2492 | 17.5 tok/s |
| Financial report | 3810 | 15.8 tok/s |
| Complex facsimile journal | 3022–3618 | 2.0–2.4 tok/s |

Median across 10 pages: ~9 tok/s (warm).

## What this means for issue #36

The original issue's core complaint — "Transformers is impractically slow" — conflates
three separate factors:

1. **GPU count asymmetry**: Single-GPU transformers vs 4-GPU vLLM
2. **Concurrency model**: Sequential (concurrency=1) vs continuous batching (concurrency=4-8)
3. **Page complexity variance**: 2–17 tok/s range depending on visual complexity

None of these are a Transformers or flash-attn bug. They are architectural differences
between a Python inference loop and a production serving engine.

## What we still don't know

- "vLLM 5-8 minutes for 1651 pages" — repo docs say 5-6 hours; 60× discrepancy unresolved
- The specific 30-page sample from the original issue — not reproducible (data not available)
- NVIDIA baseline — FA2 may be faster than SDPA on NVIDIA; we can't confirm or deny
- Whether the `FLASH_ATTENTION_TRITON_AMD_ENABLE` flag causes systematic slowdowns

## Corrected recommendation

**Do NOT file a bug with flash-attn.** There is no evidence of a flash-attn regression.

Instead, recommend to alibaba/Logics-Parsing:
1. Document expected single-GPU throughput ranges
2. Clarify that the `inference_v2.py` script is a functional demo, not optimized for batch processing
3. Note that characters ≠ tokens in HTML output (2-4 chars/token)
4. Resolve the 5-8 minutes vs 5-6 hours vLLM timing discrepancy
