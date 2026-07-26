#!/usr/bin/env python3
"""Collect comprehensive environment information for issue #36 validation."""
import platform
import torch
import transformers
import flash_attn
import sys
import json
import os
import datetime
from pathlib import Path

MODEL_PATH = "/workspace/Logics-Parsing-ROCm/weights/Logics-Parsing-v2"

def collect() -> dict:
    info = {
        "timestamp": datetime.datetime.now().isoformat(),
        "uname": platform.uname()._asdict(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
    }
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        info[f"gpu_{i}"] = {
            "name": torch.cuda.get_device_name(i),
            "total_memory_gb": props.total_memory / (1024**3),
            "multi_processor_count": props.multi_processor_count,
            "gcn_arch": getattr(props, "gcnArchName", "unknown"),
        }
    info["transformers_version"] = transformers.__version__
    info["flash_attn_version"] = getattr(flash_attn, "__version__", str(flash_attn))
    try:
        import vllm
        info["vllm_version"] = vllm.__version__
    except Exception:
        info["vllm_version"] = "not available"

    if os.path.exists(MODEL_PATH):
        config = json.loads(Path(MODEL_PATH, "config.json").read_text())
        gen_config = json.loads(Path(MODEL_PATH, "generation_config.json").read_text())
        info["model_config"] = config
        info["generation_config"] = gen_config
        info["model_files"] = sorted([p.name for p in Path(MODEL_PATH).glob("*.safetensors")] +
                                      [p.name for p in Path(MODEL_PATH).glob("*.json")])
        # SHA256 of config
        import hashlib
        config_bytes = Path(MODEL_PATH, "config.json").read_bytes()
        info["model_config_sha256"] = hashlib.sha256(config_bytes).hexdigest()

    # Repo info
    repo_path = "/workspace/Logics-Parsing-ROCm"
    import subprocess
    for cmd, key in [
        (["git", "-C", repo_path, "rev-parse", "HEAD"], "repo_commit"),
        (["git", "-C", repo_path, "rev-parse", "--abbrev-ref", "HEAD"], "repo_branch"),
        (["git", "-C", repo_path, "remote", "-v"], "repo_remotes"),
    ]:
        try:
            info[key] = subprocess.check_output(cmd, text=True).strip()
        except Exception as e:
            info[key] = str(e)

    info["env_relevant"] = {k: v for k, v in sorted(os.environ.items())
                            if any(x in k.upper() for x in
                                   ['HIP','ROCR','CUDA','TORCH','PYTHONPATH','TRANSFORMERS',
                                    'VLLM','FLASH','HSA','AMD','GPU','DEVICE','VISIBLE'])}
    return info

if __name__ == "__main__":
    info = collect()
    print(json.dumps(info, indent=2, default=str))
