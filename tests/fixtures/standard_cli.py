#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AIwork4me
"""Entry shim so the central conformance runner invokes the REAL
logics-parsing-rocm standard CLI. Adds NO behavior. PYTHONPATH=src (or wheel)."""

import sys
from logics_parsing_rocm.cli import main

if __name__ == "__main__":
    sys.exit(main())
