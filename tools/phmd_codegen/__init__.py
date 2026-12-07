# SPDX-License-Identifier: Apache-2.0
"""Modular PH+MD ERI kernel code generator for libaoint.

Package layout:
  * algebra.py     -- Pople-Hehre / McMurchie-Davidson exact integer polynomial
                      expansion and cross-component accumulator CSE.
  * verify.py      -- Algebraic reconstruction verification, optional SymPy
                      cross-check, and diagnostic report CLI.
  * ir.py          -- Typed intermediate representation (VarRef, LinComb,
                      ProdTerm, OutputAccum, BM-CSE and TN-UV plans).
  * optimize.py    -- Brayton-McMullen cube extraction, alias folding, TSP/2-opt
                      ordering, exact DP affinity partitioning, TN-UV planning,
                      and minimum-depth ket monomial DAGs.
  * emit_common.py -- Sign-aware C++ expression renderer, Stage-1/BM/TN-UV
                      building blocks, and automatic statement chunking.
  * emit_cxx.py    -- Pure string emitters for single and split-block kernels.
  * emit_pair.py   -- Pure string emitter for batched raised+lowered pair kernels.
  * sharding.py    -- Multi-file split-block writer and parallel pair sharding.
  * manifest.py    -- Single source of truth for canonical quartet lists, shard
                      layout, dispatch headers (.inc), and CMake source manifest.
  * cli.py         -- Command-line entry point invoked by tools/gen_eri_kernels.py.
"""
