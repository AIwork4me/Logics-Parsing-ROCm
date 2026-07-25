#!/usr/bin/env bash
set -euo pipefail
echo "=== Logics-Parsing-ROCm Environment Diagnostic ==="
echo ""

# ROCm
echo "[1/5] ROCm driver"
if command -v rocminfo &>/dev/null; then
    rocminfo | grep -E "Name:|Marketing Name" | head -4
    echo "  [OK] ROCm accessible"
else
    echo "  [FAIL] rocminfo not found"
fi
echo ""

# GPU VRAM
echo "[2/5] GPU memory"
if command -v rocm-smi &>/dev/null; then
    rocm-smi --showmeminfo vram --json 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin)
for g in d:
    tot=int(json.dumps(g).split('\"VRAM Total Memory (B)\": \"')[1].split('\"')[0])
    used=int(json.dumps(g).split('\"VRAM Total Used Memory (B)\": \"')[1].split('\"')[0])
    print(f'  GPU {g.get(\"GPU\",\"?\")}: {(tot-used)//1024**3:.0f} GB free / {tot//1024**3:.0f} GB total')
" 2>/dev/null || rocm-smi --showmeminfo vram 2>/dev/null | head -12
fi
echo ""

# Python
echo "[3/5] Python"
python3 --version
python3 -c "import torch; print(f'  torch {torch.__version__}, cuda={torch.cuda.is_available()}')" 2>/dev/null || echo "  [WARN] torch not available"
python3 -c "import transformers; print(f'  transformers {transformers.__version__}')" 2>/dev/null || echo "  [WARN] transformers not available"
echo ""

# Weights
echo "[4/5] Model weights"
WEIGHTS_DIR="$(cd "$(dirname "$0")" && pwd)/../../weights/Logics-Parsing-v2"
if [ -d "$WEIGHTS_DIR" ] && [ -n "$(ls -A "$WEIGHTS_DIR" 2>/dev/null)" ]; then
    COUNT=$(ls "$WEIGHTS_DIR"/*.json 2>/dev/null | wc -l)
    echo "  [OK] Weights found: $WEIGHTS_DIR ($COUNT config files)"
    if [ -f "$WEIGHTS_DIR/sha256_manifest.json" ]; then
        echo "  [OK] SHA256 manifest present"
    fi
else
    echo "  [WARN] Weights not found at $WEIGHTS_DIR"
    echo "  Run: python3 adapter/setup/download_model.py"
fi
echo ""

# vLLM
echo "[5/5] vLLM server"
SERVER_URL="${SERVER_URL:-http://127.0.0.1:8000/v1}"
if python3 -c "import urllib.request; urllib.request.urlopen('$SERVER_URL/models', timeout=3)" 2>/dev/null; then
    echo "  [OK] vLLM server reachable at $SERVER_URL"
else
    echo "  [WARN] vLLM server not reachable at $SERVER_URL"
    echo "  Start with: vllm serve <weights_path> --host 0.0.0.0 --port 8000"
fi
echo ""
echo "=== Diagnostic complete ==="
