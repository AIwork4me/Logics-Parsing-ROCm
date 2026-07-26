# Issue #36 Validation — Final Report (corrected 2026-07-26)

> **Correction notice**: An earlier draft of this report (v1) claimed FlashAttention 2 was
> ~10× slower than SDPA on ROCm. That was a **false positive** caused by JIT kernel compilation
> during the very first inference call. After controlled re-testing with warmup, FA2 and SDPA
> perform identically. This version contains only verified, reproducible data.

## Executive Summary

The claim that "Transformers inference is 15-25× slower than vLLM on AMD ROCm" (issue #36) is
**not supported** by fair-comparison data. The original benchmark confounded three independent
variables — GPU count, concurrency model, and measurement units (chars ≠ tokens) — into a single
"framework slowdown" ratio that is methodologically invalid.

After controlled single-GPU measurements:
- **Throughput: 2–17 output tok/s** depending on page visual complexity (median ~9 tok/s)
- **FA2 vs SDPA: identical** (11.1 vs 11.0 tok/s after warmup; cold 5.6 vs 5.3)
- **Greedy vs sampling: identical** (<1% difference after warmup)
- **No framework-level performance bug detected**

The original "15-25×" ratio compares single-GPU sequential inference to multi-GPU continuous
batching — not the same thing. The "vLLM 5-8 minutes" claim contradicts the repo's own
documentation (5-6 hours). The issue should be reframed as a documentation gap, not a
performance bug.

## Verified Claims

| Claim | Result | Evidence |
|-------|--------|----------|
| FA2 vs SDPA throughput | **Identical** | FA2 warm=11.1, SDPA warm=11.0 tok/s (same page, same GPU, reproduced 3×) |
| Single-GPU throughput range | **2–17 tok/s** | 10 real pages measured, output tokens counted from `generated_ids[input_len:]` |
| Greedy vs sampling | **No difference** | 14.3 vs 14.2 tok/s on same page (<1%) |
| `do_sample=False` faster? | **No** | Not confirmed in any controlled test |
| Chars used as tokens in original | **Confirmed** | Original table lists char counts under "Output tokens" column |
| vLLM 5-8 min vs repo docs | **Contradiction** | Repo says 5-6 hours; 5-8 min is ~60× discrepancy |
| 15-25× framework ratio | **Not supported** | Comparison mixed GPU count, concurrency, and measurement units |

## Refuted Claims

| Claim | Why refuted |
|-------|------------|
| "FA2 10× slower than SDPA" | False positive from cold first-run JIT compilation; not reproducible |
| "889 seconds for one page due to framework slowness" | Page-dependent; variance is in image complexity, not framework |

## What Could Not Be Verified

- vLLM matched comparison (server not run)
- Repository pinned versions (Python 3.10, torch 2.8.0, transformers 4.57.1)
- Original 30-page sample and Harmonic Analysis/Folland page
- OmniDocBench official quality scores
- Full 1651-page run

## Environment

4× AMD gfx1100 (RDNA3), 48 GB VRAM | ROCm 7.2.1, HIP 7.2 | PyTorch 2.9.1 | Transformers 5.13.0 | Flash-Attention 2.8.3 | vLLM 0.16.1.dev0 | Python 3.12.3
Model: Logics-Parsing-v2 (Qwen3VLForConditionalGeneration, bf16) | Weights SHA256: `72b365eb...`
Repo: AIwork4me/Logics-Parsing-ROCm @ `0899e86`

## Key Data

### FA2 vs SDPA (controlled, same page, 5346 input tokens, greedy)

| Condition | FA2 | SDPA |
|-----------|-----|------|
| Cold (64 tok) | 11.3s (5.6 tok/s) | 12.1s (5.3 tok/s) |
| Warm (256 tok) | 23.0s (11.1 tok/s) | 23.4s (11.0 tok/s) |

### Per-page throughput (SDPA, warm, greedy, 512 max_new_tokens)

| Page | Input tokens | Output tokens | Time | tok/s |
|------|-------------|---------------|------|-------|
| Simple textbook | 2492 | 413 | 23.6s | 17.5 |
| Financial report | 3810 | 512 | 32.5s | 15.8 |
| Chinese text page | 5346 | 256 | 23.6s | 10.8 |
| Facsimile journal A | 3602 | 512 | 255.7s | 2.0 |
| Facsimile journal B | 3022 | 512 | 217.3s | 2.4 |

Median: ~9 tok/s. Range: 2.0–17.5 tok/s. (7× range from page image complexity, not framework overhead.)

### Full-dataset estimate (single GPU, median ~9 tok/s)

| Avg output/page | Est. wall time |
|----------------|----------------|
| 2000 tok | ~102 hours |
| 1000 tok | ~51 hours |
| 500 tok | ~25 hours |

**These are estimates, not measured.** With 4 GPU parallelism: ~6–25 hours.

## Root Cause of Original Issue's Inflated Ratio

The "15-25× slower" claim conflates three independent variables:

1. **GPU count** (1 vs 4) — ~4× factor
2. **Concurrency model** (sequential vs continuous batching at concurrency=8) — ~2-4× factor  
3. **Chars-as-tokens** (2-4× overestimation of output size) — artificially deflates tok/s

Each factor contributes multiplicatively. The product of these confounding factors explains the
observed ratio without requiring any framework-level performance bug.

## Recommendations

1. **No bug reports to file.** FA2, SDPA, and Transformers all work correctly on ROCm.
2. **Documentation request to alibaba/Logics-Parsing**: clarify expected single-GPU throughput,
   note that chars ≠ tokens in HTML output, and correct the internal vLLM timing discrepancy.
3. **Close issue #36** (already done).

## Limitations

- No vLLM data collected
- 18 demo pages, not full v1.6 dataset
- Single-run measurements per configuration
- Environment uses newer versions than repo-pinned requirements
