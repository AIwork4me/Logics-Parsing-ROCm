#!/usr/bin/env python3
"""Logics-Parsing-ROCm adapter — implements the omnidocbench-rocm contract.

Backends:
  vllm         OpenAI-compatible calls to vLLM server serving Qwen3-VL
  transformers Direct Qwen3VLForConditionalGeneration on AMD GPU
  smoke        No-GPU placeholder for CI
"""
from __future__ import annotations
import argparse, asyncio, json, sys, time
from pathlib import Path
from typing import Any

import aiohttp

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
PLATFORMS = ("linux-rocm", "windows-hip")

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import adapter_config


def _load_adapter_config():
    return adapter_config


def run_adapter(img_dir: Path, out_dir: Path, *, platform: str, config: dict) -> dict:
    assert platform in PLATFORMS, f"unknown platform: {platform}"
    cfg = {**adapter_config.as_dict(), **config}
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(p for p in Path(img_dir).iterdir() if p.suffix.lower() in IMG_EXT)
    backend = cfg.get("backend", "smoke")
    skip_existing = bool(cfg.get("skip_existing"))

    errors_path = out_dir / "_errors.jsonl"
    errors_fp = open(str(errors_path), "a")

    if backend in ("vllm",):
        result = asyncio.run(_run_vllm(imgs, out_dir, cfg, skip_existing, errors_fp))
    elif backend == "transformers":
        result = _run_transformers(imgs, out_dir, cfg, skip_existing, errors_fp)
    else:
        result = _run_smoke(imgs, out_dir, skip_existing, errors_fp)

    errors_fp.close()
    (out_dir / "_run_stats.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _output_ok(stem: str, md: str, out_dir: Path, seconds: float, attempts: int = 1) -> dict:
    target = out_dir / f"{stem}.md"
    target.write_text(md, encoding="utf-8")
    return {"image": stem, "status": "ok", "seconds": seconds, "attempts": attempts}


def _output_min_len_check(md: str) -> bool:
    stripped = md.strip()
    if not stripped:
        return False
    if len(stripped) < 10:
        return False
    return True


async def _call_vllm(session: aiohttp.ClientSession, server_url: str, api_model_name: str,
                     img_path: Path, params: dict, max_retries: int = 3) -> str:
    import base64
    b64 = base64.b64encode(img_path.read_bytes()).decode()
    payload = {
        "model": api_model_name,
        "messages": [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": params.get("prompt", "QwenVL HTML")},
            ]}
        ],
        "temperature": params.get("temperature", 0.1),
        "top_p": params.get("top_p", 0.5),
        "repetition_penalty": params.get("repetition_penalty", 1.05),
        "max_tokens": params.get("max_new_tokens", 16384),
    }
    last_err = None
    for attempt in range(max_retries):
        try:
            async with session.post(f"{server_url}/chat/completions", json=payload, timeout=aiohttp.ClientTimeout(total=900)) as resp:
                data = await resp.json()
                if resp.status == 200:
                    content = data["choices"][0]["message"]["content"]
                    if not content:
                        raise RuntimeError("empty response from vLLM")
                    return content
                elif resp.status in (429, 503):
                    last_err = RuntimeError(f"vLLM server busy ({resp.status})")
                    await asyncio.sleep(2 ** attempt)
                    continue
                else:
                    raise RuntimeError(f"vLLM error {resp.status}: {data.get('error', data)}")
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            last_err = e
            if attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)
    raise last_err or RuntimeError("max retries exceeded")


def _cast_html_to_markdown(html: str) -> str:
    """Post-process QwenVL HTML output to Markdown using qwenvl_cast_html_tag."""
    try:
        import importlib.util, sys
        spec = importlib.util.spec_from_file_location(
            "cast", str(Path(__file__).parent / "setup" / "qwenvl_cast.py"))
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.qwenvl_cast_html_tag(html)
    except Exception:
        pass
    return html


async def _run_vllm(imgs: list[Path], out_dir: Path, cfg: dict, skip_existing: bool,
                    errors_fp) -> dict:
    server_url = cfg.get("server_url", "http://127.0.0.1:8000/v1")
    api_model_name = cfg.get("api_model_name", "logics-parsing-v2")
    params = cfg.get("inference_params", adapter_config.INFERENCE_PARAMS)
    concurrency = int(cfg.get("concurrency", 4))

    count = len(imgs)
    stats: list[dict] = []
    ok = fail = fallback = 0
    start_time = time.time()

    connector = aiohttp.TCPConnector(limit=concurrency + 4)
    async with aiohttp.ClientSession(connector=connector) as session:
        sem = asyncio.Semaphore(concurrency)

        async def process_one(img: Path, idx: int):
            nonlocal ok, fail, fallback
            stem = img.stem
            target = out_dir / f"{stem}.md"
            t0 = time.time()

            if skip_existing and target.exists():
                try:
                    existing = target.read_text(encoding="utf-8")
                    if not existing.strip():
                        fail += 1
                        stats.append({"image": img.name, "status": "failed: empty existing prediction", "seconds": 0.0, "attempts": 0})
                        return
                except (OSError, UnicodeDecodeError):
                    pass
                stats.append({"image": img.name, "status": "ok", "seconds": 0.0, "attempts": 0})
                return

            async with sem:
                try:
                    html = await _call_vllm(session, server_url, api_model_name, img, params)
                    md = _cast_html_to_markdown(html)
                    if not _output_min_len_check(md):
                        fallback += 1
                        stats.append({"image": img.name, "status": f"fallback: min_len ({len(md.strip())} chars)", "seconds": time.time() - t0, "attempts": 1})
                        errors_fp.write(json.dumps({"image": img.name, "reason": "min_len", "output_len": len(md.strip())}) + "\n")
                        errors_fp.flush()
                        target.write_text(md, encoding="utf-8")
                        return
                    target.write_text(md, encoding="utf-8")
                    ok += 1
                    stats.append({"image": img.name, "status": "ok", "seconds": time.time() - t0, "attempts": 1})
                except Exception as e:
                    fail += 1
                    stats.append({"image": img.name, "status": f"failed: {e}", "error": repr(e), "seconds": time.time() - t0, "attempts": 0})
                    errors_fp.write(json.dumps({"image": img.name, "reason": repr(e)}) + "\n")
                    errors_fp.flush()
                    if target.exists():
                        try:
                            target.unlink()
                        except OSError:
                            pass

        tasks = [process_one(img, i) for i, img in enumerate(imgs)]
        await asyncio.gather(*tasks)

    elapsed = time.time() - start_time
    print(f"[Logics-Parsing-v2 vllm] {count} pages | ok={ok} fail={fail} fallback={fallback} | {count / elapsed:.1f} pages/min | {elapsed:.0f}s total")

    return {
        "schema_version": 1,
        "count": count, "ok": ok, "fail": fail, "fallback": fallback,
        "limit_pages": cfg.get("limit_pages"),
        "engine": "vllm",
        "stats": stats,
    }


def _run_smoke(imgs: list[Path], out_dir: Path, skip_existing: bool, errors_fp) -> dict:
    stats: list[dict] = []
    for img in imgs:
        target = out_dir / f"{img.stem}.md"
        if skip_existing and target.exists():
            stats.append({"image": img.name, "status": "ok", "seconds": 0.0, "attempts": 0})
            continue
        md = f"# {img.stem}\n\n(smoke output — backend=smoke in Logics-Parsing-ROCm)\n"
        target.write_text(md, encoding="utf-8")
        stats.append({"image": img.name, "status": "ok", "seconds": 0.0, "attempts": 1})
    return {
        "schema_version": 1,
        "count": len(imgs), "ok": len(imgs), "fail": 0, "fallback": 0,
        "limit_pages": None, "engine": "smoke",
        "stats": stats,
    }


def _run_transformers(imgs: list[Path], out_dir: Path, cfg: dict, skip_existing: bool,
                      errors_fp) -> dict:
    """Direct model loading via Qwen3VLForConditionalGeneration."""
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

    weights_dir = cfg.get("weights_dir", adapter_config.WEIGHTS_DIR)
    params = cfg.get("inference_params", adapter_config.INFERENCE_PARAMS)
    dtype = getattr(torch, params.get("dtype", "bfloat16"))
    attn = params.get("attn_implementation", "flash_attention_2")

    try:
        torch.backends.cudnn.deterministic = True
    except Exception:
        pass
    torch.backends.cuda.matmul.allow_tf32 = False

    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        print(f"[transformers] GPU VRAM: {free / 1024**3:.1f} GB free / {total / 1024**3:.1f} GB total")

    print(f"[transformers] Loading Qwen3VLForConditionalGeneration from {weights_dir} ...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        weights_dir,
        torch_dtype=dtype,
        device_map="auto",
        attn_implementation=attn,
    )
    processor = AutoProcessor.from_pretrained(weights_dir)
    processor.image_processor.max_pixels = params.get("max_pixels", 7200 * 32 * 32)
    processor.image_processor.min_pixels = params.get("min_pixels", 3136)
    print(f"[transformers] Model loaded. device={next(model.parameters()).device}")

    stats: list[dict] = []
    ok = fail = fallback = 0
    start_time = time.time()

    for img in imgs:
        stem = img.stem
        target = out_dir / f"{stem}.md"
        t0 = time.time()

        if skip_existing and target.exists():
            try:
                existing = target.read_text(encoding="utf-8")
                if not existing.strip():
                    fail += 1
                    stats.append({"image": img.name, "status": "failed: empty existing", "seconds": 0.0, "attempts": 0})
                    continue
            except (OSError, UnicodeDecodeError):
                pass
            stats.append({"image": img.name, "status": "ok", "seconds": 0.0, "attempts": 0})
            continue

        try:
            from PIL import Image
            image = Image.open(str(img)).convert("RGB")
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": params.get("prompt", "QwenVL HTML")},
                ]}
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=params.get("max_new_tokens", 16384),
                                           temperature=params.get("temperature", 0.1),
                                           top_p=params.get("top_p", 0.5),
                                           repetition_penalty=params.get("repetition_penalty", 1.05),
                                           do_sample=True)
            html = processor.decode(generated[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            md = _cast_html_to_markdown(html)
            if not _output_min_len_check(md):
                fallback += 1
                stats.append({"image": img.name, "status": f"fallback: min_len ({len(md.strip())} chars)", "seconds": time.time() - t0, "attempts": 1})
                errors_fp.write(json.dumps({"image": img.name, "reason": "min_len", "output_len": len(md.strip())}) + "\n")
                errors_fp.flush()
                target.write_text(md, encoding="utf-8")
                continue
            target.write_text(md, encoding="utf-8")
            ok += 1
            stats.append({"image": img.name, "status": "ok", "seconds": time.time() - t0, "attempts": 1})
        except Exception as e:
            fail += 1
            stats.append({"image": img.name, "status": f"failed: {e}", "error": repr(e), "seconds": time.time() - t0, "attempts": 0})
            errors_fp.write(json.dumps({"image": img.name, "reason": repr(e)}) + "\n")
            errors_fp.flush()
            if target.exists():
                try:
                    target.unlink()
                except OSError:
                    pass

        # Clean intermediate tensors
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed = time.time() - start_time
    print(f"[Logics-Parsing-v2 transformers] {len(imgs)} pages | ok={ok} fail={fail} fallback={fallback} | {len(imgs) / elapsed:.1f} pages/min | {elapsed:.0f}s total")

    return {
        "schema_version": 1,
        "count": len(imgs), "ok": ok, "fail": fail, "fallback": fallback,
        "limit_pages": cfg.get("limit_pages"),
        "engine": "transformers",
        "stats": stats,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--img-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--platform", required=True, choices=PLATFORMS)
    p.add_argument("--backend", default="smoke")
    p.add_argument("--server-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--api-model-name", default="logics-parsing-v2")
    p.add_argument("--skip-existing", action="store_true")
    a = p.parse_args()
    run_adapter(Path(a.img_dir), Path(a.out_dir), platform=a.platform,
                config={"backend": a.backend, "server_url": a.server_url,
                        "api_model_name": a.api_model_name, "skip_existing": a.skip_existing})
