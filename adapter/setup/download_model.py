#!/usr/bin/env python3
"""Download Logics-Parsing-v2 weights from ModelScope."""
from __future__ import annotations
import sys
from pathlib import Path

MODEL_ID = "Alibaba-DT/Logics-Parsing-v2"
TARGET = Path("weights/Logics-Parsing-v2")

def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    model_dir = str(TARGET.resolve())
    try:
        from modelscope import snapshot_download
        snapshot_download(MODEL_ID, cache_dir=model_dir)
        print(f"[OK] Downloaded {MODEL_ID} to {model_dir}")
    except ImportError:
        print("[ERROR] modelscope not installed. Run: pip install modelscope", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Download failed: {e}", file=sys.stderr)
        print("[HINT] Try: GIT_LFS_SKIP_SMUDGE=1 modelscope download ...", file=sys.stderr)
        sys.exit(1)
    verify = list(TARGET.rglob("*.json"))
    if not verify:
        print("[ERROR] No model files found after download", file=sys.stderr)
        sys.exit(1)
    print(f"[OK] Verified: {len(verify)} config files present in {model_dir}")
    # Write SHA256 manifest
    import hashlib, json
    manifest = {}
    for p in sorted(TARGET.rglob("*")):
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            manifest[str(p.relative_to(TARGET))] = h
    (TARGET / "sha256_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[OK] SHA256 manifest written ({len(manifest)} files)")

if __name__ == "__main__":
    main()
