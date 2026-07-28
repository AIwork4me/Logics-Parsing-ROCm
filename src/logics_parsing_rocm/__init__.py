# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AIwork4me
"""logics-parsing-rocm — standard CLI package for the Logics-Parsing-v2 ROCm port.

Implements the OmniDocBench-ROCm standard CLI contract (ADR-0011), locked to
central commit ccd466ef317fd6a710131db3a19ec9d55a65ce2e. The legacy
``adapter/`` package remains as a compatibility wrapper (deprecation notice to
stderr) that delegates to this same inference path; ``adapter/run_adapter.py`` is
unchanged so existing OmniDocBench engine calls keep working.
"""

__version__ = "0.1.0"
