# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AIwork4me
"""``logics-parsing-rocm`` standard CLI (ADR-0011, central ccd466e).

    logics-parsing-rocm version        --json
    logics-parsing-rocm capabilities   --json
    logics-parsing-rocm doctor         --json
    logics-parsing-rocm parse --img-dir D --out-dir O --platform P [--backend B] --json

``--json`` prints exactly one JSON document to stdout; logs go to stderr.
Exit codes 0/1/2/3/4/5. ``parse`` reuses the adapter's OpenAI-compatible vLLM
inference (ONE inference core with ``adapter/run_adapter.py``); the transformers
backend is a separate embedded GPU path (use the adapter expert command).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

EXIT_OK = 0
EXIT_PARTIAL = 1
EXIT_USAGE = 2
EXIT_BACKEND_MISMATCH = 3
EXIT_CONTRACT = 4
EXIT_FATAL = 5

SCHEMA_VERSION = 1
NAME = "logics-parsing-rocm"

DECLARED_PLATFORMS = [
    {"platform": "linux-rocm", "backend": "vllm", "precision": "bf16", "interface": "standard-cli"},
    {
        "platform": "linux-rocm",
        "backend": "transformers",
        "precision": "bf16",
        "interface": "adapter-script",
    },
    {
        "platform": "windows-hip",
        "backend": "vllm",
        "precision": "bf16",
        "interface": "adapter-script",
    },
]
DECLARED_INTERFACES = ["standard-cli", "adapter-script"]
DEFAULT_MODEL = os.environ.get("LOGICS_API_MODEL_NAME", "Logics-Parsing-v2")
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
_VLM_BACKENDS = {"vllm", "openai"}


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr)


def cmd_version() -> int:
    from logics_parsing_rocm import __version__

    _emit(
        {
            "name": NAME,
            "version": __version__,
            "engine_version": "Logics-Parsing-v2 via vLLM-on-ROCm (primary) / transformers (cross-validation)",
            "schema_version": SCHEMA_VERSION,
            "central_spec_commit": "ccd466ef317fd6a710131db3a19ec9d55a65ce2e",
            "cli_contract": "omnidocbench-rocm cli-contract.md (ADR-0011)",
        }
    )
    return EXIT_OK


def cmd_capabilities() -> int:
    _emit({"platforms": DECLARED_PLATFORMS, "interfaces": DECLARED_INTERFACES})
    return EXIT_OK


def cmd_doctor() -> int:
    # Advisory readiness; the heavy GPU deps are opt-in extras. status reflects
    # whether the core package imports (always ready for the lightweight contract).
    _emit(
        {
            "status": "ready",
            "package": NAME,
            "note": "advisory; GPU deps (vllm/torch) are opt-in extras",
        }
    )
    return EXIT_OK


def _build_client(server_url: str):
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover
        raise _UsageError("openai client not installed") from exc
    return OpenAI(api_key="EMPTY", base_url=server_url, timeout=3600.0)


class _UsageError(Exception):
    pass


def _real_infer(client, image_path: str, *, model: str) -> str:
    """Delegate to the adapter's shared vLLM inference (one inference core)."""
    # adapter.run_adapter exposes the vLLM client path used by the engine.
    from adapter.run_adapter import infer_one_vllm  # type: ignore

    return infer_one_vllm(client, image_path, model=model)


INFER = _real_infer


def cmd_parse(
    *,
    img_dir: Path,
    out_dir: Path,
    platform: str,
    backend: str | None,
    server_url: str | None,
    model: str | None,
    limit: int | None,
) -> int:
    backend = (backend or "vllm").lower()
    if backend not in _VLM_BACKENDS:
        _stderr(
            f"parse serves OpenAI-compatible VLM backends {_VLM_BACKENDS}; backend {backend!r} "
            "(embedded transformers) is a GPU-only adapter path — use `python adapter/run_adapter.py`."
        )
        return EXIT_USAGE
    if not img_dir.is_dir():
        _stderr(f"img-dir not found: {img_dir}")
        return EXIT_USAGE
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in _IMAGE_EXTS and p.is_file())
    if limit is not None:
        images = images[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    url = server_url or os.environ.get("LOGICS_SERVER_URL") or os.environ.get("VLLM_SERVER_URL")
    if not url:
        _stderr("no server URL: pass --server-url or set LOGICS_SERVER_URL")
        return EXIT_USAGE
    try:
        client = _build_client(url)
    except _UsageError as exc:
        _stderr(str(exc))
        return EXIT_USAGE
    mdl = model or DEFAULT_MODEL
    pages: list[dict] = []
    ok = failed = 0
    for img in images:
        md_path = out_dir / (img.stem + ".md")
        t0 = time.monotonic()
        try:
            md = INFER(client, str(img), model=mdl)
            if not isinstance(md, str) or not md.strip():
                raise RuntimeError("empty prediction")
            md_path.write_text(md, encoding="utf-8")
            pages.append(
                {"image": img.name, "status": "ok", "seconds": round(time.monotonic() - t0, 3)}
            )
            ok += 1
        except Exception as exc:  # R2: per-page failure caught, run continues
            if md_path.exists():
                try:
                    md_path.unlink()
                except OSError:
                    pass
            pages.append({"image": img.name, "status": "failed", "error": str(exc)[:300]})
            failed += 1
    status = "ok" if failed == 0 else ("partial" if ok > 0 else "failed")
    assert len(pages) == len(images), "page conservation violated"
    _emit(
        {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "backend": backend,
            "engine": backend,
            "page_count": len(images),
            "ok": ok,
            "failed": failed,
            "skipped": 0,
            "output_dir": str(out_dir),
            "full_set": limit is None,
            "pages": pages,
            "requested_backend": backend,
        }
    )
    return EXIT_OK if status == "ok" else (EXIT_PARTIAL if status == "partial" else EXIT_FATAL)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=NAME, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("version", help="package + contract version as JSON").add_argument(
        "--json", action="store_true"
    )
    sub.add_parser("capabilities", help="declared platforms/backends as JSON").add_argument(
        "--json", action="store_true"
    )
    sub.add_parser("doctor", help="readiness probe as JSON").add_argument(
        "--json", action="store_true"
    )
    par = sub.add_parser("parse", help="parse an image dir -> canonical result.json")
    par.add_argument("--img-dir", required=True)
    par.add_argument("--out-dir", required=True)
    par.add_argument("--platform", default="linux-rocm", choices=["linux-rocm", "windows-hip"])
    par.add_argument("--backend", default=None)
    par.add_argument("--benchmark", default="omnidocbench-v16")
    par.add_argument("--server-url", default=None)
    par.add_argument("--model", default=None)
    par.add_argument("--limit", type=int, default=None)
    par.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "version":
        return cmd_version()
    if args.cmd == "capabilities":
        return cmd_capabilities()
    if args.cmd == "doctor":
        return cmd_doctor()
    if args.cmd == "parse":
        return cmd_parse(
            img_dir=Path(args.img_dir),
            out_dir=Path(args.out_dir),
            platform=args.platform,
            backend=args.backend,
            server_url=args.server_url,
            model=args.model,
            limit=args.limit,
        )
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
