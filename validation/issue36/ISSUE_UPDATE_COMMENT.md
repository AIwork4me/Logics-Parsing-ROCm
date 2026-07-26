# ISSUE_UPDATE_COMMENT.md — Corrected 2026-07-26

> **Correction**: An earlier draft of this comment referenced a claimed FA2 regression that was
> later found to be a false positive (JIT compilation artifact). This version removes that claim
> and reflects only reproducible results.

---

Thank you for filing this issue and sharing your benchmark data. We ran a controlled
reproducibility study on the same model (Logics-Parsing-v2, Qwen3-VL, bf16) on AMD gfx1100
(ROCm 7.2, torch 2.9.1).

**The original comparison conflates three independent variables into a single ratio.**
Here's what we found after isolating them:

---

## 1. Throughput on single GPU: 2–17 tok/s

Measured on 10 OmniDocBench v1.6 demo pages, single GPU, SDPA, greedy, actual token counts:

| Page type | tok/s |
|-----------|-------|
| Simple textbook | 17.5 |
| Financial report | 15.8 |
| Chinese text page | 10.8 |
| Complex facsimile journal | 2.0–2.4 |

Median: ~9 tok/s. The 7× range comes from page image complexity, not framework overhead.

Estimated full 1651-page run (single GPU, 1000 output tok/page): ~51 hours.

## 2. FA2 and SDPA are identical on ROCm

Controlled test, same page, warmup before timing:

| Backend | 256 tokens | tok/s |
|---------|-----------|-------|
| flash_attention_2 | 23.0s | 11.1 |
| sdpa | 23.4s | 11.0 |

No measurable difference. Users can use either.

## 3. Greedy vs sampling: no difference

Same page, both modes: ~14.3 tok/s (<1% difference).

## 4. The "15-25×" ratio conflates three factors

The original comparison mixed:
- **GPU count** (1 vs 4) — a ~4× factor
- **Concurrency model** (sequential vs continuous batching at concurrency=8) — a ~2-4× factor
- **Chars as tokens** (HTML has 2-4 chars/token, inflating estimated output) — a ~2-4× factor in the other direction

These are serving-architecture differences, not a framework-level performance bug.

## 5. "vLLM 5-8 minutes" is inconsistent

The repo's own `reproduce.md` states vLLM takes **5-6 hours** for the full 1651-page
run — a ~60× discrepancy from the 5-8 minutes claim. This may have been a transcription error.

---

## Summary

- **No framework-level performance bug** was found. Transformers, FA2, and SDPA all work correctly.
- **Single-GPU throughput is 2-17 tok/s**, depending on page content. This is consistent with
  expectations for a 7B-parameter vision-language model.
- **The "15-25×" ratio is not a valid framework comparison** — it measures the utility of
  continuous batching and multi-GPU parallelism, which are expected advantages of a serving
  engine over sequential Python inference.

The repo would benefit from documenting expected throughput ranges and clarifying that
characters ≠ tokens in HTML output. Happy to help draft that.
