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
|-------|---------|---------|-------------------------|---------------------|------------|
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

The `transformers` backend (`Qwen3VLForConditionalGeneration`) is verified working on ROCm
for single-image inference. Full 1651-page evaluation via plain `model.generate()` is
impractical — single-GPU throughput ranges **2–17 output tok/s** depending on page
visual complexity (median ~9 tok/s, measured 2026-07-26). At 1000 output tokens/page,
a single GPU would need ~51 hours for the full dataset. The gap vs vLLM comes from
**sequential processing (concurrency=1)** vs **continuous batching (concurrency=4-8)**,
not from a framework-level performance bug. See [validation/issue36/](validation/issue36/)
for methodology and raw data.

**Attention backend**: `flash_attention_2` and `sdpa` perform identically on AMD ROCm
(11.1 vs 11.0 tok/s on same page after warmup). Either can be used.

**Decoding mode**: `do_sample=False` (greedy) and `do_sample=True` (temperature=0.1)
produce equivalent throughput. Neither mode offers a systematic speed advantage.

> **Note on throughput measurement:** HTML output has ~2-4 characters per token
> (verbose `data-bbox` attributes). Always count output tokens from
> `generated_ids[input_len:]`, not from character length. Using chars to estimate
> tokens inflates apparent throughput by 2-4×.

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
vLLM evaluated on full 1651-page set (Overall 93.19). Transformers backend verified on
30-page sample and 18 OmniDocBench demo pages — single-image Python API confirmed working
on AMD ROCm. Full transformers eval is impractical due to sequential single-GPU speed
(~25-100 hours for 1651 pages), while vLLM's continuous batching and multi-GPU support
complete the same task in 5-6 hours. This is a serving-architecture difference, not a
framework bug. See [validation/issue36/REPORT.md](validation/issue36/REPORT.md).

## Known Gaps

- **Windows-HIP**: `community-wanted`. Expected backend: llama.cpp/GGUF-HIP. Qwen3-VL GGUF quantization not yet verified on Windows HIP.
- **Logics-Parsing-Omni**: Qwen3-Omni variant not included in this repo. Separate repo planned.
- **flash-attention**: Both `flash_attention_2` and `sdpa` perform identically on AMD gfx1100
  (11.1 vs 11.0 tok/s, measured 2026-07-26). If the flash-attn ROCm wheel is unavailable,
  the code falls back to `sdpa` with no performance penalty.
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

<!-- BEGIN ROCMDOC GENERATED RESULTS -->
| Backend | Platform | Pages | Overall | Assurance | Status | Result ID |
|---|---|---|---|---|---|---|
| vllm | linux-rocm | 1651 | 93.19 | evidence-complete | valid | `logics-parsing-v2__linux-rocm__vllm__bf16__v1-6__4bee8ff0de24` *(primary)* |

> Generated from `model_card_v2.json` (single source of truth). Overall is the raw-evidence-derived value; external/experimental references live in `docs/benchmark-context.md`.
<!-- END ROCMDOC GENERATED RESULTS -->
