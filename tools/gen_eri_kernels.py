#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""CLI entry point for generating PH+MD ERI kernels and manifests.

Implementation lives in the `tools/phmd_codegen/` package:
  * algebra.py  -- PH+MD polynomial expansion and cross-component CSE
  * ir.py       -- Typed Stage-2/TN-UV intermediate representation
  * optimize.py -- BM-CSE, alias folding, TSP/2-opt, TN-UV planning, strategy selection
  * emit_cxx.py -- Pure C++ kernel renderer with automatic statement chunking
  * manifest.py -- Single source of truth for quartet tables & build manifests
  * cli.py      -- Command-line mode dispatcher
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phmd_codegen.cli import main

if __name__ == "__main__":
    main()
