# Benchmark Context — External References (Logics-Parsing-ROCm)

Numbers that are NOT this project's canonical result live here.

## External reference
| source | Overall | engine | note |
|---|---|---|---|
| Official Logics-Parsing-v2 | 93.23 | NVIDIA | OmniDocBench **v1.5**; [alibaba/Logics-Parsing](https://github.com/alibaba/Logics-Parsing). This repo is 93.19 on **v1.6 (ROCm)** — delta -0.04 includes dataset-version + engine differences. NOT a same-engine comparison. |

## Canonical project result
See `model_card_v2.json` + the generated README block: **linux-rocm vLLM = 93.19**
(`evidence-complete`). The README's legacy cross-model comparison table should
eventually move to the central Hub (deferred); it is not the source of truth.
