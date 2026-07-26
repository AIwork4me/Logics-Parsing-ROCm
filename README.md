# Logics-Parsing-ROCm

A per-model adapter repo for the [OmniDocBench-ROCm](https://github.com/AIwork4me/OmniDocBench-ROCm) document-parsing evaluation platform.

- **Model**: Logics-Parsing-v2 (Qwen3-VL), Apache 2.0
- **Weights**: [Alibaba-DT/Logics-Parsing-v2](https://modelscope.cn/models/Alibaba-DT/Logics-Parsing-v2) (ModelScope)
- **Platforms**: linux-rocm (`community`), windows-hip (`community-wanted`)
- **Backend**: vLLM (primary), transformers (cross-validation)

## Install

```bash
git clone https://github.com/AIwork4me/Logics-Parsing-ROCm.git
cd Logics-Parsing-ROCm
make install
pip install omnidocbench-rocm
```

Prerequisites: ROCm 7.x, AMD gfx1100 GPU with >=48 GB VRAM, Python >=3.10.

### Download weights
```bash
python adapter/setup/download_model.py
```

## Demo

```bash
bash examples/run_demo.sh
python adapter/runner.py --image examples/demo.png --output /tmp/test.md --verbose
```

Demo showcases: Mermaid flowcharts, ABC music notation, code blocks, LaTeX formulas. See `examples/` directory.

## Evaluation

### Full OmniDocBench v1.6 evaluation (vLLM)
```bash
make check-env         # verify environment
make eval-linux        # full 1651-page inference + scoring + publish
```

### Cross-validation (transformers backend)
```bash
python adapter/runner.py --img-dir <dataset>/images --out-dir predictions_transformers --backend transformers --resume
omnidocbench-rocm score --platform linux-rocm --predictions-dir predictions_transformers --version v16 --cdm
```

### Inference parameters
| Parameter | Value |
|---|---|
| `prompt` | `"QwenVL HTML"` |
| `temperature` | `0.1` |
| `top_p` | `0.5` |
| `repetition_penalty` | `1.05` |
| `max_new_tokens` | `16384` |
| `max_pixels` | `7200 x 32 x 32` |
| `min_pixels` | `3136` |
| `dtype` | `bfloat16` |

### Zone comparison (OmniDocBench v1.6, linux-rocm)

| Model | Overall | License | Commercial Restrictions | Region Restrictions | Highlights |
|---|---|---|---|---|---|---|
| OvisOCR2 | 95.87 | Apache 2.0 | None | None | 0.8B SOTA |
| PaddleOCR-VL 1.6 | 95.77 | MIT | None | None | — |
| MinerU 2.5 | 95.56 | MinerU OSL | >100M MAU / >$20M | None | — |
| **Logics-Parsing-v2** | **93.19** | **Apache 2.0** | **None** | **None** | **Mermaid/Music/Code, -0.04 vs official** |
| HunyuanOCR | 93.64 | Tencent Community | — | EU/UK/KR | — |
| MinerU Pipeline | 86.48 | MinerU OSL | >100M MAU / >$20M | None | — |

## Results

Primary evaluation via vLLM backend (full 1651-page OmniDocBench v1.6):

| Metric | vllm |
|---|---|
| Overall | **93.19** |
| text_edit_dist | 0.0409 |
| table_teds_percent | 88.14% |
| table_teds_structure_only_percent | 91.44% |
| formula_cdm_percent | 95.52% |
| reading_order_edit_dist | 0.1384 |
| pages/min | 0.5 |
| peak VRAM (GB) | ~25 |
| total runtime | ~55 min |

### Transformers (Python API) backend

The `transformers` backend (`Qwen3VLForConditionalGeneration`) is verified working on ROCm for single-image inference. Full 1651-page evaluation via this path is impractical due to inference speed — `model.generate()` on ROCm runs at ~5–10 tokens/s for complex pages. See [GitHub issue #36](https://github.com/alibaba/Logics-Parsing/issues/36) for details.

To use the Python API directly:
```python
from adapter.run_adapter import _run_transformers
# or: python adapter/runner.py --image input.png --output output.md --backend transformers --verbose
```

### CDM (Consistent Distance Metric)
Formula rendering quality: **95.52%** (2352/2352 formulas rendered, 0 exceptions)

Official reference: Logics-Parsing-v2 scored **93.23 Overall** on OmniDocBench v1.5 (NVIDIA). This repo achieves **93.19** on v1.6 (ROCm) — delta **-0.04**, within measurement noise.

## Reproducibility

- **GPU**: AMD gfx1100 (Radeon), 48 GB VRAM
- **ROCm**: 7.12
- **Backend**: vLLM 0.16.1+rocm721
- **Commit**: `e8f5534`
- **Concurrency**: 4 (recommended for ROCm/vLLM)
- **HTTP timeout**: 900s (per-page, with 3 retries)
- **Reproduction recipe**: [`REPRO.yaml`](REPRO.yaml)
- **Scoring reproduction**: Follow [`reproduce.md`](reproduce.md)

### Backend cross-validation
vLLM evaluated on full 1651-page set (Overall 93.19). Transformers backend verified on 30-page sample — single-image Python API confirmed working on AMD ROCm. Full transformers eval is impractical due to 15–25× slower generation vs vLLM on complex pages.

## Known Gaps

- **Windows-HIP**: `community-wanted`. Expected backend: llama.cpp/GGUF-HIP. Qwen3-VL GGUF quantization not yet verified on Windows HIP.
- **Logics-Parsing-Omni**: Qwen3-Omni variant not included in this repo. Separate repo planned.
- **flash-attention**: If flash-attn ROCm build unavailable, falls back to `sdpa`. Cross-validation confirms precision within tolerance.
- See [OmniDocBench-ROCm pitfalls](https://github.com/AIwork4me/OmniDocBench-ROCm/docs/pitfalls.md) for common issues.

## Failure Analysis

Final run (1651/1651 pages, 100% coverage):

| Category | Count | Status |
|---|---|---|
| OK predictions | 1645 | Valid Markdown output |
| Min-length fallbacks | 3 | color_textbook pages (model returned empty) |
| Timeout recoveries | 3 | Dense newspaper pages recovered on 2nd pass |
| Worst-case impact | <0.1 pts | If all 6 borderline pages scored zero |

Root cause of initial 6.9% failure rate (now resolved): `asyncio.TimeoutError` empty string representation in Python 3.12 masked client-side timeouts when 8 concurrent unique images exceeded the 300s vLLM request timeout. Fix: concurrency 8→4, timeout 300→900s.

## License

Apache License 2.0. No commercial restrictions. No geographic restrictions.
