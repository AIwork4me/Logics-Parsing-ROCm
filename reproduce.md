---
model_id: "logics-parsing-v2"
backend: "vllm"
hardware:
  gpu: "AMD gfx1100"
  vram_min_gb: 48
environment:
  type: "venv"
  rocm: "7.12"
command: |
  omnidocbench-rocm run --stage all --platform linux-rocm --version v16 --revision 2b161d0 \
    --adapter adapter/run_adapter.py --model-id logics-parsing-v2 \
    --backend vllm --server-url http://127.0.0.1:8000/v1 --api-model-name logics-parsing-v2
expected_overall:
  value: 90.42
  tolerance: 0.5
---

# Reproduce logics-parsing-v2 on AMD ROCm

## Prerequisites

1. `rocminfo` outputs GPU info: `rocminfo | grep -E "Name:|VRAM"`
2. `/dev/kfd` accessible: `ls -la /dev/kfd`
3. VRAM >= 48 GB

## Quickstart

### 1. Download weights
```bash
python adapter/setup/download_model.py
```

### 2. Start vLLM server
```bash
vllm serve weights/Logics-Parsing-v2 --host 0.0.0.0 --port 8000 --dtype bfloat16
```

### 3. Run evaluation
```bash
make eval-linux
```

## Expected output

Overall **90.42** (+/-0.5 tolerance). Full 1651-page run takes ~5-6 hours with vLLM (8 concurrent, AMD gfx1100).

## If it fails

See [OmniDocBench-ROCm pitfalls](https://github.com/AIwork4me/OmniDocBench-ROCm/docs/pitfalls.md).
