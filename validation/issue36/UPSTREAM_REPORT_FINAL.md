# FA2 vs SDPA: NO BUG — Report to flash-attn CANCELLED

## Why this report was NOT filed

After rigorous controlled re-testing (fresh model loads, explicit warmup, `torch.cuda.synchronize()`,
same page, same GPU), **FlashAttention 2 and SDPA perform identically** for Qwen3-VL
inference on AMD ROCm gfx1100. The initial observation of "FA2 1.0 tok/s" was a first-run
cold-JIT artifact from the very first inference call after system boot, before HIP kernels
were compiled and cached.

## Final verified data

**Test conditions**: single GPU (cuda:0), bf16, Qwen3-VL (Logics-Parsing-v2), same Chinese
textbook page (5346 input tokens), greedy decoding, `torch.cuda.synchronize()` before/after.

| Run | FA2 | SDPA |
|-----|-----|------|
| Cold (first 64 tokens) | 5.6 tok/s | 5.3 tok/s |
| Warm (next 256 tokens) | 11.1 tok/s | 11.0 tok/s |

**Conclusion**: No performance regression. No bug to report to flash-attn.

## Recommended actual next action

File a documentation/clarification issue at **alibaba/Logics-Parsing** (not this ROCm fork),
with the following content:

---

## Issue for alibaba/Logics-Parsing: Clarify expected single-GPU inference throughput

### Environment

- **GPU**: AMD gfx1100 (RDNA3), 48 GB VRAM, single GPU
- **ROCm**: 7.2.1, HIP 7.2
- **PyTorch**: 2.9.1
- **Transformers**: 5.13.0
- **Model**: Logics-Parsing-v2 (Qwen3-VL), bf16, SDPA

### Measured single-GPU throughput (SDPA, greedy, 512 max_new_tokens)

| Page type | Input tokens | tok/s |
|-----------|-------------|-------|
| Simple textbook | 2492 | 17.5 |
| Financial report | 3810 | 15.8 |
| Facsimile journal (complex) | 3602 | 2.0 |
| Facsimile journal (complex) | 3022 | 2.4 |
| Chinese textbook | 5346 | 10.8 |

Range: **2.0–17.5 tok/s**. Median: ~9 tok/s.

Full OmniDocBench v1.6 (1651 pages) estimated wall time with single GPU:
- ~25–100 hours depending on page mix (assumes median ~1000 output tokens/page)

### Questions for maintainers

1. Is this throughput range expected for single-GPU `model.generate()`, or is there a configuration issue?
2. Does the repo recommend SDPA or FA2 for inference? (We found both equivalent on AMD)
3. Could the README include expected throughput ranges so users can self-diagnose?
4. The `inference_v2.py` script uses `do_sample=True` — is greedy (`do_sample=False`)
   supported and equivalent in output quality?

### Note on output token counting

The repo's inference scripts decode output with `skip_special_tokens=True` into HTML.
HTML output has ~2-4 characters per token (due to verbose `data-bbox` attributes and
XML/HTML markup). Reports that use character counts to estimate tokens will overestimate
throughput by ~2-4×. We recommend documenting this so users don't confuse chars with tokens.
