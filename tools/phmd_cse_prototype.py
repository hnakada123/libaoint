#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Compatibility shim for `tools/phmd_codegen/algebra.py`.

Kept so documentation scripts (such as `tools/doc_examples/dpps_generator_order.py`)
and interactive experiments can continue importing `CART`, `ATOMS`, `NF`,
`build_accumulator_table`, etc. directly from `phmd_cse_prototype`.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phmd_codegen.algebra import (  # noqa: F401
    ATOMS,
    BRA_ATOM_NAMES,
    CART,
    KET_ATOM_NAMES,
    NF,
    PolyCtx,
    build_accumulator_table,
    build_cse_plan,
    decompose_monomial,
    e1d_poly,
    eri_component_poly,
    main,
    poly_add,
    poly_mul,
    poly_scalar_mul,
    r_poly_all,
    report,
    sympy_component,
    sympy_cross_check,
    verify_reconstruction,
)

if __name__ == "__main__":
    main()
