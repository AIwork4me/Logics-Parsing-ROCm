#!/usr/bin/env python3
"""Reliable 4-GPU parallel evaluation for Logics-Parsing-ROCm transformers backend.

Problem: concurrent model loads cause I/O thrashing and silent GPU hangs.
Solution: staggered launches, round-robin chunking, independent output dirs, GPU binding.
"""
from __future__ import annotations
import json, os, subprocess, sys, tempfile, time
from pathlib import Path

DATA_DIR = "/root/datasets/omnidocbench-rocm-data/datasets/v16/images"
OUT_BASE = Path("/workspace/Logics-Parsing-ROCm/predictions/logics-parsing-v2-transformers")
ADAPTER = "/workspace/Logics-Parsing-ROCm/adapter/run_adapter.py"
NUM_GPUS = 4
STAGGER_SEC = 15  # delay between GPU launches to avoid I/O contention

def main():
    OUT_BASE.mkdir(parents=True, exist_ok=True)

    all_imgs = sorted(p for p in Path(DATA_DIR).iterdir()
                      if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'})

    # Round-robin chunking: GPU g gets images g, g+NUM_GPUS, g+2*NUM_GPUS, ...
    # This balances document types across GPUs better than contiguous chunks
    chunks = [[] for _ in range(NUM_GPUS)]
    for i, img in enumerate(all_imgs):
        chunks[i % NUM_GPUS].append(img)

    processes = []
    tmpdirs = []

    for gpu_id in range(NUM_GPUS):
        gpu_out = OUT_BASE / f"gpu{gpu_id}"
        gpu_out.mkdir(parents=True, exist_ok=True)

        # Create symlink dir for this GPU's subset
        tmpdir = Path(tempfile.mkdtemp(prefix=f"gpu{gpu_id}_imgs_"))
        tmpdirs.append(tmpdir)
        for img in chunks[gpu_id]:
            (tmpdir / img.name).symlink_to(img)

        log_file = Path(f"/tmp/tf_gpu{gpu_id}.log")
        log_file.write_text("")  # truncate

        # Launch with staggered delay
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            sys.executable, ADAPTER,
            "--img-dir", str(tmpdir),
            "--out-dir", str(gpu_out),
            "--platform", "linux-rocm",
            "--backend", "transformers",
        ]

        with open(str(log_file), "w") as log_fp:
            proc = subprocess.Popen(cmd, env=env, stdout=log_fp, stderr=subprocess.STDOUT)
            processes.append((gpu_id, proc, log_file))
            print(f"GPU{gpu_id}: PID {proc.pid}, {len(chunks[gpu_id])} images, log={log_file}")

        if gpu_id < NUM_GPUS - 1:
            print(f"  Waiting {STAGGER_SEC}s before next GPU launch...")
            time.sleep(STAGGER_SEC)

    print(f"\nAll {NUM_GPUS} GPUs launched. Waiting for completion...\n")

    # Monitor progress
    while True:
        all_done = True
        for gpu_id, proc, log_file in processes:
            poll = proc.poll()
            md_count = len(list((OUT_BASE / f"gpu{gpu_id}").glob("*.md")))
            status = "DONE" if poll is not None else f"RUNNING ({md_count}/{len(chunks[gpu_id])})"
            if poll is not None and poll != 0:
                status = f"FAILED (exit={poll})"
            elif poll is None:
                all_done = False
            print(f"  GPU{gpu_id}: {status}")
        if all_done:
            break
        print(f"  --- {time.strftime('%H:%M:%S')} ---")
        time.sleep(30)

    # Collect results
    total_ok = total_fail = total_fallback = 0
    for gpu_id, proc, log_file in processes:
        stats_path = OUT_BASE / f"gpu{gpu_id}" / "_run_stats.json"
        if stats_path.exists():
            stats = json.loads(stats_path.read_text())
            ok = stats.get("ok", 0)
            fail = stats.get("fail", 0)
            fb = stats.get("fallback", 0)
            print(f"GPU{gpu_id}: ok={ok} fail={fail} fallback={fb}")
            total_ok += ok
            total_fail += fail
            total_fallback += fb
        else:
            print(f"GPU{gpu_id}: no _run_stats.json — check {log_file}")

    print(f"\nTotal: ok={total_ok} fail={total_fail} fallback={total_fallback} / {len(all_imgs)}")

if __name__ == "__main__":
    main()
