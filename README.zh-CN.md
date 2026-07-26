# Logics-Parsing-ROCm

用于 [OmniDocBench-ROCm](https://github.com/AIwork4me/OmniDocBench-ROCm) 文档解析评测平台的单模型适配器仓库。

- **模型**：Logics-Parsing-v2（Qwen3-VL），Apache 2.0
- **权重**：[Alibaba-DT/Logics-Parsing-v2](https://modelscope.cn/models/Alibaba-DT/Logics-Parsing-v2)（ModelScope）
- **平台**：linux-rocm（`community`），windows-hip（`community-wanted`）
- **后端**：vLLM（主，全量 1651 页评测），transformers（Python API，已验证单图推理可用）

## 安装（Install）

```bash
git clone https://github.com/AIwork4me/Logics-Parsing-ROCm.git
cd Logics-Parsing-ROCm
make install
pip install omnidocbench-rocm
```

前提：ROCm 7.x，AMD gfx1100 GPU 48 GB+ VRAM，Python >=3.10。

### 下载权重
```bash
python adapter/setup/download_model.py
```

## 演示（Demo）

```bash
bash examples/run_demo.sh
python adapter/runner.py --image examples/demo.png --output /tmp/test.md --verbose
```

特色展示：Mermaid 流程图、ABC 乐谱、代码块、LaTeX 公式。详见 `examples/` 目录。

## 评测（Evaluation）

### 完整 OmniDocBench v1.6 评测（vLLM）
```bash
make check-env
make eval-linux
```

### 推理参数
| 参数 | 值 |
|---|---|
| `prompt` | `"QwenVL HTML"` |
| `temperature` | `0.1` |
| `top_p` | `0.5` |
| `max_new_tokens` | `16384` |
| `max_pixels` | `7200 x 32 x 32` |
| `dtype` | `bfloat16` |

### 同区对比（OmniDocBench v1.6, linux-rocm）

| 模型 | Overall | License | 特色 |
|---|---|---|---|---|
| OvisOCR2 | 95.87 | Apache 2.0 | 0.8B SOTA |
| PaddleOCR-VL 1.6 | 95.77 | MIT | — |
| MinerU 2.5 | 95.56 | MinerU OSL | — |
| **Logics-Parsing-v2** | **93.19** | **Apache 2.0** | **Mermaid/乐谱/代码，与官方偏差仅 -0.04** |
| HunyuanOCR | 93.64 | Tencent Community | — |

**差异化优势**：Apache 2.0 无任何限制 + 93.19 Overall（与官方 NVIDIA 偏差仅 -0.04）+ 代码/乐谱/流程图特色输出。

## 复现性（Reproducibility）

- **GPU**：AMD gfx1100，48 GB VRAM
- **ROCm**：7.12
- **后端**：vLLM 0.16.1+rocm721
- **复现配方**：[`REPRO.yaml`](REPRO.yaml)
- **评分复现**：[`reproduce.md`](reproduce.md)

## 已知局限（Known Gaps）

- **Windows-HIP**：`community-wanted`。预期后端 llama.cpp/GGUF-HIP，Qwen3-VL GGUF 量化尚未在 Windows HIP 上验证。
- **flash-attention**：如 ROCm 构建不可用，回退至 `sdpa`。交叉验证确认精度在容限内。
