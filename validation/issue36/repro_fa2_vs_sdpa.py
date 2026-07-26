#!/usr/bin/env python3
"""Minimal reproducer: FA2 vs SDPA for Qwen3-VL on AMD ROCm.

Usage:
  CUDA_VISIBLE_DEVICES=0 python repro_fa2_vs_sdpa.py

Expected outcome on AMD gfx1100 (ROCm 7.2, flash-attn 2.8.3):
  FA2 is ~10x SLOWER than SDPA for this model.

On NVIDIA hardware this gap should not exist — FA2 should be
faster or equivalent. If you see FA2 ≈ SDPA, this is ROCm-specific.
"""
from __future__ import annotations

import os
import sys
import time
import json
from pathlib import Path

import torch

WEIGHTS_DIR = os.environ.get(
    "MODEL_PATH",
    "/workspace/Logics-Parsing-ROCm/weights/Logics-Parsing-v2",
)

# Use a real document page to trigger meaningful generation.
# In-repo demo page that reliably reproduces the FA2 slowdown.
DEMO_IMG = os.environ.get(
    "DEMO_IMG",
    "/workspace/OmniDocBench/demo_data/omnidocbench_demo/images/"
    "docstructbench_dianzishu_zhongwenzaixian-o.O-60599898.pdf_30.jpg",
)


def load_model(attn: str):
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        WEIGHTS_DIR,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation=attn,
    )
    processor = AutoProcessor.from_pretrained(WEIGHTS_DIR)
    processor.image_processor.max_pixels = 7200 * 32 * 32
    processor.image_processor.min_pixels = 3136
    return model, processor


def benchmark(attn: str, max_new_tokens: int = 256, warmup_tokens: int = 32):
    print(f"\n{'='*60}")
    print(f"  attn_implementation = {attn}")
    print(f"{'='*60}")

    # Fresh load to avoid cross-contamination
    model, processor = load_model(attn)
    device = next(model.parameters()).device
    print(f"  device          = {device}")
    print(f"  dtype           = {next(model.parameters()).dtype}")

    # Build input — real document page, not a blank image
    from PIL import Image
    img = Image.open(DEMO_IMG).convert("RGB")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": "QwenVL HTML"},
    ]}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text], images=[img], return_tensors="pt"
    ).to(device)
    input_len = inputs["input_ids"].shape[-1]
    print(f"  input_tokens    = {input_len}")

    # ── warmup (not counted) ──
    print(f"  warmup ({warmup_tokens} tok)...", end=" ", flush=True)
    torch.cuda.synchronize()
    with torch.no_grad():
        _ = model.generate(
            **inputs,
            max_new_tokens=warmup_tokens,
            do_sample=False,
        )
    torch.cuda.synchronize()
    print("done")

    # ── benchmark ──
    print(f"  benchmark ({max_new_tokens} tok)...", end=" ", flush=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    output_tokens = generated[0][input_len:].shape[0]
    tok_per_s = output_tokens / elapsed if elapsed > 0 else float("inf")
    html = processor.decode(
        generated[0][input_len:], skip_special_tokens=True
    )

    print(f"done")
    print(f"  output_tokens   = {output_tokens}")
    print(f"  elapsed         = {elapsed:.2f} s")
    print(f"  tok/s           = {tok_per_s:.1f}")
    print(f"  finish_reason   = {'max_tokens' if output_tokens >= max_new_tokens else 'eos'}")

    # Free GPU memory
    del model, processor, inputs, generated
    torch.cuda.empty_cache()

    return {
        "attn": attn,
        "input_tokens": input_len,
        "output_tokens": output_tokens,
        "elapsed_s": round(elapsed, 2),
        "tok_per_s": round(tok_per_s, 1),
        "max_new_tokens": max_new_tokens,
        "finish_reason": "max_tokens" if output_tokens >= max_new_tokens else "eos",
    }


def main():
    print("=" * 60)
    print("  FLASH-ATTN BUG REPORT — MINIMAL REPRODUCER")
    print("  Qwen3-VL (Logics-Parsing-v2) on AMD ROCm")
    print("=" * 60)

    # ── Environment ──
    info = {
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_arch": torch.cuda.get_device_properties(0).gcnArchName,
    }
    try:
        import flash_attn
        info["flash_attn"] = flash_attn.__version__
    except Exception:
        info["flash_attn"] = "not installed"
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except Exception:
        info["transformers"] = "unknown"

    for k, v in info.items():
        print(f"  {k:20s} = {v}")

    results = {}

    # ── Run SDPA first (expected to be fast) ──
    results["sdpa"] = benchmark("sdpa")

    # ── Run FA2 (expected to be slow on ROCm) ──
    results["flash_attention_2"] = benchmark("flash_attention_2")

    # ── Summary ──
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    for attn, r in results.items():
        print(f"  {attn:25s}  {r['tok_per_s']:6.1f} tok/s  ({r['elapsed_s']:6.1f}s for {r['output_tokens']} tokens)")

    fa2_tps = results["flash_attention_2"]["tok_per_s"]
    sdpa_tps = results["sdpa"]["tok_per_s"]
    ratio = sdpa_tps / fa2_tps if fa2_tps > 0 else float("inf")
    print(f"\n  SDPA / FA2 ratio = {ratio:.1f}x")
    print(f"  => FA2 is {ratio:.0f}x SLOWER than SDPA")

    if ratio > 3:
        print(f"\n  *** THIS IS A BUG ***")
        print(f"  FA2 should be faster or equivalent to SDPA, not {ratio:.0f}x slower.")
    else:
        print(f"\n  Performance difference is within expected range.")

    # ── Save for upstream ──
    report = {
        "environment": info,
        "results": results,
        "ratio": round(ratio, 1),
        "conclusion": "BUG" if ratio > 3 else "OK",
    }
    out_path = Path("/tmp/opencode/issue36_validation/repro_result.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n  Report saved to {out_path}")


if __name__ == "__main__":
    main()
