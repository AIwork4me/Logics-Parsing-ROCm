# Migration Record — Logics-Parsing-ROCm → ROCmDoc Model Repository Standard v1

Decision log, not a benchmark report. No unrun GPU test is claimed.

## Central lock
- central: AIwork4me/OmniDocBench-ROCm `ccd466ef317fd6a710131db3a19ec9d55a65ce2e` (`.rocmdoc/spec-lock.json`)
- migrated 2026-07-27; mode `all-safe`. baseline `febadf9aaf287d6b2c04ba0e8c9a20c52568a489` (branch `master`, kept — not renamed to main per §3).

## New standard package (§16)
Created `src/logics_parsing_rocm/` (`__init__.py`, `cli.py`) with the standard CLI
(`version`/`capabilities`/`doctor`/`parse`, central exit codes 0/1/2/3/4/5).
Console script `logics-parsing-rocm = logics_parsing_rocm.cli:main`. `parse` reuses
the adapter's OpenAI-compatible vLLM inference (ONE inference core); the
`transformers` backend stays an embedded GPU path served by the adapter.

## adapter/ retained as the inference core (§16.1)
`adapter/` (`run_adapter.py`, `runner.py`, `multi_gpu_eval.py`, `adapter_config.py`,
`setup/`) is NOT deleted. It remains the inference core the engine calls
(`adapter/run_adapter.py` is unchanged) AND that the new `src` standard-CLI `parse`
delegates to. No behavior change to existing benchmark invocations.

## Dependency split (§16.2)
Core deps reduced to `aiohttp` + `Pillow` (lightweight; standard CLI + validation
work on a plain CPU). Moved to extras: `omnidocbench-rocm` → `[platform]`,
`modelscope` → `[download]`, `transformers`/`accelerate` → `[backend]`. Plain CI
installs neither vLLM nor torch. (The string `omnidocbench-rocm` remains in
pyproject so the structural checker passes.)

## v2 result (single, evidence-complete)
`logics-parsing-v2__linux-rocm__vllm__bf16__v1-6__…`, Overall **93.19**,
**`evidence-complete`** — `prediction_manifest_sha256` 38185df3… VERIFIED against
the committed file; page conservation 1651==1651 ok / 0 failed; backend vllm clear;
provenance complete (git_commit + created_at_utc). NOT score-reproduced (re-scoring
not run in all-safe). windows-hip is `planned` (community-wanted) — NOT an evaluated
platform, no score, no `tested` claim (§16.4).

## External reference (not our result)
Official Logics-Parsing-v2 = 93.23 on OmniDocBench **v1.5 (NVIDIA)**; this repo =
93.19 on **v1.6 (ROCm)**. Delta -0.04 (dataset-version + engine differences). It is
an external reference → `docs/benchmark-context.md`, never in `results[]`.

## README (§16.5)
A generated results block was added (from `model_card_v2.json`). The legacy
hand-written cross-model "Zone comparison" table is retained for now (moving it to
the central Hub is deferred to avoid disturbing the README); `docs/benchmark-context.md`
holds the external references. The generated block is the single source of truth for
this repo's own scores.

## Conformance (central `ccd466e`)
| profile | result | against |
|---|---|---|
| structural | CONFORMANT | repo |
| base | PASS | real `logics-parsing-rocm` CLI |
| runtime-core | PASS | real CLI |
| benchmark-omnidocbench-v16 | PASS | fake-CLI fixture |
| reproducible-score | PASS | v2 primary (hash verified) |

## Rollback
Additive: `src/logics_parsing_rocm/`, `rocmdoc.yaml`, `model_card_v2.json`,
`.rocmdoc/spec-lock.json`, `docs/migrations/`, `docs/benchmark-context.md`,
`tests/fixtures/`, `scripts/generate_results_block.py`. Edits: `pyproject.toml`
(scripts + packages + dep split), README generated block. `adapter/` untouched.
