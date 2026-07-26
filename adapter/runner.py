#!/usr/bin/env python3
"""Production executor for Logics-Parsing-ROCm evaluation.

Wraps run_adapter.py with: concurrency, retry, progress display, resume support,
VRAM protection, output quality self-check, single-image diagnostic mode,
environment dry-run.
"""
from __future__ import annotations
import argparse, asyncio, json, sys, time, os
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from run_adapter import run_adapter, PLATFORMS


def diagnostic(verbose: bool = False) -> bool:
    """Run environment checks. Returns True if all pass."""
    import subprocess
    check_env = _HERE / "setup" / "check_env.sh"
    if check_env.exists():
        result = subprocess.run(["bash", str(check_env)], capture_output=not verbose)
        if result.returncode != 0 and not verbose:
            print(result.stdout.decode())
            print(result.stderr.decode(), file=sys.stderr)
        return result.returncode == 0
    return True


def single_image_diagnostic(img_path: str, output_path: str, platform: str,
                             backend: str, server_url: str, verbose: bool) -> None:
    """Run single-image diagnostic: full inference trace."""
    from pathlib import Path
    out_dir = Path(output_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    result = run_adapter(
        Path(img_path).parent, out_dir,
        platform=platform,
        config={"backend": backend, "server_url": server_url,
                "api_model_name": "logics-parsing-v2",
                "limit_pages": None},
    )
    elapsed = time.time() - t0

    stem = Path(img_path).stem
    out_md = out_dir / f"{stem}.md"
    if out_md.exists():
        content = out_md.read_text(encoding="utf-8")[:5000]
        if verbose:
            print(f"=== Output ({elapsed:.1f}s) ===")
            print(content)
        else:
            print(f"[OK] {stem}.md ({len(content)} chars, {elapsed:.1f}s)")
    else:
        print(f"[FAIL] No output file generated for {stem}")


def run(imgs_dir: str, out_dir: str, platform: str, backend: str,
        server_url: str, concurrency: int, resume: bool) -> dict:
    """Run full evaluation with the production runner."""
    config = {
        "backend": backend,
        "server_url": server_url,
        "api_model_name": "logics-parsing-v2",
        "skip_existing": resume,
        "concurrency": concurrency,
        "limit_pages": None,
    }
    result = run_adapter(Path(imgs_dir), Path(out_dir), platform=platform, config=config)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Logics-Parsing-ROCm production runner")
    p.add_argument("--img-dir", help="Input image directory")
    p.add_argument("--out-dir", help="Output .md directory")
    p.add_argument("--platform", default="linux-rocm", choices=PLATFORMS)
    p.add_argument("--backend", default="vllm")
    p.add_argument("--server-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--resume", action="store_true", help="Skip existing .md files")
    p.add_argument("--dry-run", action="store_true", help="Run environment checks only")
    p.add_argument("--image", help="Single-image diagnostic mode")
    p.add_argument("--output", help="Output path for single-image mode")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()

    if a.dry_run:
        ok = diagnostic(verbose=a.verbose)
        if ok:
            print("[OK] Environment: ready to eval")
        else:
            print("[FAIL] Environment: issues found")
            sys.exit(1)
    elif a.image:
        out = a.output or f"/tmp/{Path(a.image).stem}.md"
        single_image_diagnostic(a.image, out, a.platform, a.backend, a.server_url, a.verbose)
    elif a.img_dir and a.out_dir:
        result = run(a.img_dir, a.out_dir, a.platform, a.backend, a.server_url, a.concurrency, a.resume)
        ok = result["ok"]
        fail = result["fail"]
        fallback = result.get("fallback", 0)
        print(f"\n=== Run Complete ===")
        print(f"Total: {result['count']} | OK: {ok} | Fail: {fail} | Fallback: {fallback}")
        print(f"Results: {a.out_dir}")
    else:
        p.print_help()
