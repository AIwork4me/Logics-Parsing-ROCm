# UPSTREAM_ROUTING.md — Corrected 2026-07-26

> **Correction**: An earlier draft recommended reporting to flash-attn based on a false-positive
> FA2 regression. That finding did not reproduce in controlled tests. This version reflects the
> corrected analysis.

## Summary

**No bug reports to file for any upstream project.** The investigation found no evidence of
performance regressions in Transformers, flash-attn, PyTorch, or ROCm. The original issue's
claims are explained by confounded measurement methodology, not software defects.

## Per-project assessment

### 1. alibaba/Logics-Parsing

**Recommendation**: DOCUMENTATION REQUEST (not a bug report)

**Reason**: The repo's inference scripts, README, and defaults do not document:
- Expected single-GPU throughput ranges (so users know what's normal)
- That chars ≠ tokens in HTML output (prevents measurement errors)
- Recommended attention backend per platform

**Suggested title**: "Document expected single-GPU throughput and chars-vs-tokens for Logics-Parsing-v2"

### 2. flash-attn (Dao-AILab/flash-attention)

**Recommendation**: DO NOT REPORT

**Reason**: The initial observation of "FA2 10× slower" was a false positive (cold first-run
JIT compilation artifact). In controlled re-tests, FA2 performs identically to SDPA
(11.1 vs 11.0 tok/s). No regression exists.

### 3. Hugging Face Transformers

**Recommendation**: DO NOT REPORT

**Reason**: `model.generate()` works correctly. FA2 and SDPA both function. No evidence
of incorrect behavior, memory leak, or throughput anomaly beyond page complexity variance.

### 4. vLLM

**Recommendation**: DO NOT REPORT

**Reason**: No vLLM data was collected. The original "5-8 minutes" claim was not reproduced.
Repo docs say 5-6 hours, making the discrepancy a documentation error in the issue,
not a vLLM bug.

### 5. PyTorch ROCm / AMD ROCm

**Recommendation**: DO NOT REPORT

**Reason**: SDPA (PyTorch's built-in attention) performs correctly. FA2 performs correctly.
No kernel-level anomalies observed. No evidence of a ROCm/HIP issue.

## What changed from the earlier draft

| Earlier draft (wrong) | Corrected (this version) |
|----------------------|-------------------------|
| "FA2 10× slower than SDPA" | FA2 = SDPA (11.1 vs 11.0 tok/s) |
| "Report to flash-attn" | Do not report |
| "Report to AMD ROCm" | Do not report |

## Final disposition

The only recommended action is a **documentation request** to alibaba/Logics-Parsing.
All other upstreams show no evidence of defects. The issue (#36) has been closed by the
reporter.
