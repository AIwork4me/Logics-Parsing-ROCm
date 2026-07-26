#!/usr/bin/env python3
"""Benchmark Transformers inference for Logics-Parsing-v2 on ROCm.

Usage:
  python benchmark_transformers.py --img-dir <dir> --out-dir <dir> \\
      --max-new-tokens 64 --runs 3 --attn flash_attention_2 --do-sample
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import hashlib
from datetime import datetime
from pathlib import Path

import torch

# ── helpers ──

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def vram_info(device: int = 0):
    free, total = torch.cuda.mem_get_info(device)
    return {"free_gb": free / (1024**3), "total_gb": total / (1024**3),
            "used_gb": (total - free) / (1024**3)}

def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

# ── main benchmark ──

def run_benchmark(
    img_dir: str,
    out_dir: str,
    weights_dir: str = "/workspace/Logics-Parsing-ROCm/weights/Logics-Parsing-v2",
    max_new_tokens: int = 16384,
    attn_implementation: str = "flash_attention_2",
    do_sample: bool = True,
    temperature: float = 0.1,
    top_p: float = 0.5,
    repetition_penalty: float = 1.05,
    warmup_runs: int = 1,
    benchmark_runs: int = 3,
    seed: int = 42,
    max_pixels: int = 7200 * 32 * 32,
    min_pixels: int = 3136,
    prompt: str = "QwenVL HTML",
    timeout_per_request: int = 900,
    resume: bool = False,
):
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    from PIL import Image

    IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    images = sorted([p for p in Path(img_dir).iterdir() if p.suffix.lower() in IMG_EXT])

    results_file = out_path / "results.jsonl"
    existing = set()
    if resume and results_file.exists():
        with open(results_file) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    existing.add(r.get("image", ""))

    # ── setuptorch ──
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
    except Exception:
        pass
    torch.backends.cuda.matmul.allow_tf32 = False

    # ── VRAM beforeload ──
    pre_load = vram_info(0) if torch.cuda.is_available() else {}

    # ── loadmodel ──
    t0 = time.time()
    sync()
    dtype = torch.bfloat16
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        weights_dir,
        torch_dtype=dtype,
        device_map="auto",
        attn_implementation=attn_implementation,
    )
    processor = AutoProcessor.from_pretrained(weights_dir)
    processor.image_processor.max_pixels = max_pixels
    processor.image_processor.min_pixels = min_pixels
    sync()
    load_time = time.time() - t0
    post_load = vram_info(0) if torch.cuda.is_available() else {}

    model_config = {
        "load_time_s": load_time,
        "device": str(next(model.parameters()).device),
        "attn_implementation": attn_implementation,
        "dtype": "bfloat16",
        "pre_load_vram": pre_load,
        "post_load_vram": post_load,
    }

    # ── processimages ──
    results = []
    for idx, img_path in enumerate(images):
        stem = img_path.stem
        if stem in existing:
            print(f"[{idx+1}/{len(images)}] SKIP {img_path.name} (already in results)")
            continue

        # Image metadata
        img_bytes = img_path.read_bytes()
        img_hash = hashlib.sha256(img_bytes).hexdigest()
        try:
            from PIL import Image as PILImage
            pil_img = PILImage.open(img_path)
            orig_size = pil_img.size
        except Exception:
            orig_size = (0, 0)

        for run_idx in range(warmup_runs + benchmark_runs):
            is_warmup = run_idx < warmup_runs
            run_label = f"warmup_{run_idx}" if is_warmup else f"run_{run_idx - warmup_runs}"

            t_start_req = time.time()
            sync()

            try:
                image = Image.open(str(img_path)).convert("RGB")
                messages = [
                    {"role": "user", "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ]}
                ]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
                input_len = inputs["input_ids"].shape[-1]

                t_after_preproc = time.time()
                sync()

                gen_kwargs = {
                    "max_new_tokens": max_new_tokens,
                    "temperature": temperature if do_sample else None,
                    "top_p": top_p if do_sample else None,
                    "repetition_penalty": repetition_penalty,
                    "do_sample": do_sample,
                }
                # Clean None values
                gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}

                with torch.no_grad():
                    generated = model.generate(**inputs, **gen_kwargs)

                sync()
                t_gen_end = time.time()

                generated_ids = generated[0]
                generated_only = generated_ids[input_len:]
                output_tokens = generated_only.shape[-1]

                html = processor.decode(generated_only, skip_special_tokens=True)
                char_count = len(html)

                preproc_time = t_after_preproc - t_start_req
                gen_time = t_gen_end - t_after_preproc
                e2e_time = t_gen_end - t_start_req

                # Decode speed
                if output_tokens > 0:
                    decode_tok_per_s = output_tokens / gen_time if gen_time > 0 else 0
                else:
                    decode_tok_per_s = 0

                # E2E speed
                e2e_tok_per_s = output_tokens / e2e_time if e2e_time > 0 else 0

                finish_reason = "eos" if output_tokens < max_new_tokens else "max_tokens"

                record = {
                    "image": img_path.name,
                    "stem": stem,
                    "img_sha256": img_hash,
                    "orig_size": list(orig_size),
                    "input_tokens": input_len,
                    "output_tokens": output_tokens,
                    "char_count": char_count,
                    "finish_reason": finish_reason,
                    "preproc_s": round(preproc_time, 3),
                    "gen_s": round(gen_time, 3),
                    "e2e_s": round(e2e_time, 3),
                    "decode_tok_per_s": round(decode_tok_per_s, 2),
                    "e2e_tok_per_s": round(e2e_tok_per_s, 2),
                    "run": run_label,
                    "is_warmup": is_warmup,
                    "seed": seed,
                    "do_sample": do_sample,
                    "attn_implementation": attn_implementation,
                    "max_new_tokens": max_new_tokens,
                    "temperature": temperature if do_sample else None,
                    "top_p": top_p if do_sample else None,
                    "repetition_penalty": repetition_penalty,
                    "timestamp": datetime.now().isoformat(),
                }

                # Save output
                html_path = out_path / f"{stem}_{run_label}.html"
                html_path.write_text(html, encoding="utf-8")
                record["output_file"] = str(html_path)

                print(f"[{idx+1}/{len(images)}] {img_path.name}"
                      f" {'[WARMUP]' if is_warmup else '[BENCH]'}"
                      f" out_tok={output_tokens} gen={gen_time:.1f}s"
                      f" e2e={e2e_time:.1f}s"
                      f" decode={decode_tok_per_s:.1f}tok/s"
                      f" finish={finish_reason}")

            except Exception as e:
                sync()
                t_end = time.time()
                record = {
                    "image": img_path.name,
                    "stem": stem,
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "e2e_s": round(t_end - t_start_req, 3),
                    "run": run_label,
                    "is_warmup": is_warmup,
                    "timestamp": datetime.now().isoformat(),
                }
                print(f"[{idx+1}/{len(images)}] {img_path.name} ERROR: {e}")

            results.append(record)

            # Append to JSONL immediately
            with open(results_file, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # Clean up
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── summary ──
    bench_results = [r for r in results if not r.get("is_warmup") and "error" not in r]
    total_output_tokens = sum(r["output_tokens"] for r in bench_results)
    total_gen_time = sum(r["gen_s"] for r in bench_results)
    total_e2e_time = sum(r["e2e_s"] for r in bench_results)
    success_count = len([r for r in results if "error" not in r and not r.get("is_warmup")])
    error_count = len([r for r in results if "error" in r])

    summary = {
        "model_config": model_config,
        "total_images": len(images),
        "warmup_runs": warmup_runs,
        "benchmark_runs": benchmark_runs,
        "success_count": success_count,
        "error_count": error_count,
        "total_output_tokens": total_output_tokens,
        "avg_decode_tok_per_s": round(total_output_tokens / total_gen_time, 2) if total_gen_time > 0 else 0,
        "avg_e2e_tok_per_s": round(total_output_tokens / total_e2e_time, 2) if total_e2e_time > 0 else 0,
    }
    summary_path = out_path / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n=== Benchmark complete ===")
    print(f"  Images: {len(images)}, Success: {success_count}, Errors: {error_count}")
    print(f"  Total output tokens: {total_output_tokens}")
    print(f"  Avg decode tok/s: {summary['avg_decode_tok_per_s']:.1f}")
    print(f"  Avg e2e tok/s: {summary['avg_e2e_tok_per_s']:.1f}")
    print(f"  Results: {results_file}")
    print(f"  Summary: {summary_path}")

    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Benchmark Transformers inference for Logics-Parsing-v2")
    p.add_argument("--img-dir", required=True, help="Directory containing page images")
    p.add_argument("--out-dir", required=True, help="Output directory for results")
    p.add_argument("--weights-dir", default="/workspace/Logics-Parsing-ROCm/weights/Logics-Parsing-v2")
    p.add_argument("--max-new-tokens", type=int, default=16384)
    p.add_argument("--attn", default="flash_attention_2", choices=["flash_attention_2", "sdpa", "eager"])
    p.add_argument("--do-sample", action="store_true", default=False, help="Enable sampling mode")
    p.add_argument("--greedy", action="store_true", default=False, help="Use greedy decoding (do_sample=False)")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--top-p", type=float, default=0.5)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--max-pixels", type=int, default=7200 * 32 * 32)
    p.add_argument("--min-pixels", type=int, default=3136)
    p.add_argument("--prompt", default="QwenVL HTML")
    p.add_argument("--timeout", type=int, default=900)
    args = p.parse_args()

    do_sample = True if args.do_sample else (False if args.greedy else True)
    run_benchmark(
        img_dir=args.img_dir,
        out_dir=args.out_dir,
        weights_dir=args.weights_dir,
        max_new_tokens=args.max_new_tokens,
        attn_implementation=args.attn,
        do_sample=do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        warmup_runs=args.warmup,
        benchmark_runs=args.runs,
        seed=args.seed,
        max_pixels=args.max_pixels,
        min_pixels=args.min_pixels,
        prompt=args.prompt,
        timeout_per_request=args.timeout,
        resume=args.resume,
    )
