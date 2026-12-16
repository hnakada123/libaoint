# tools — generators and helper scripts

English | [日本語](README.ja.md)

The kernels, the Boys function tables, the Yukawa tables, and the Rys coefficient
tables in `src/engine/generated/` are produced by the generators in this directory.
Do not edit them by hand.

## Regenerating

```bash
python3 tools/regenerate.py            # PH+MD kernels, Boys tables, Yukawa tables (about 3 minutes)
python3 tools/regenerate.py --rys      # also the Rys coefficient tables (quadruple precision, about 10 more minutes)
python3 tools/regenerate.py --check    # generate into a temporary directory and compare with the files in the repository
python3 tools/regenerate.py --only kernels|boys|yukawa|rys
```

Requirements: Python 3 with the packages listed in [`requirements.txt`](requirements.txt)
(sympy and mpmath for the kernels and the Boys/Yukawa tables, numpy and scipy for the
scripts used in the documentation), and a C++ compiler that can use libquadmath (for
the Rys coefficient tables; choose it with the `CXX` environment variable).

The unit tests of the generators themselves run with:

```bash
python3 -m unittest discover -s tools/tests -v
```

After regenerating, build libaoint and make sure the tests pass. If you rebuilt the
Rys coefficient tables, check the moments of the roots and weights with
`ctest -R rys_quadrature_moments` in particular.

| Generated files | Generator and options |
|---|---|
| `src/engine/generated/md_d_kern_ph_L0..L8.cpp` | `gen_eri_kernels.py d_kern_ph_L<N>` |
| `src/engine/generated/md_f_kern_ph_L3..L7.cpp` | `gen_eri_kernels.py f_kern_ph_L<N>` |
| `src/engine/generated/md_d_kern_ph_coplanar_L0..L8.cpp`, `md_f_kern_ph_coplanar_L3..L7.cpp` | `gen_eri_kernels.py *_coplanar*` |
| `src/engine/generated/md_d_kern_ph_pairs_*.cpp`, `phmd_pair_dispatch.inc` | `gen_eri_kernels.py d_kern_ph_pairs_split DIR 16` |
| `src/engine/generated/md_d_kern_ph_pairs_coplanar_*.cpp` | `gen_eri_kernels.py d_kern_ph_pairs_coplanar_split DIR 16` |
| `src/engine/generated/phmd_{single,coplanar}_dispatch.inc`, `generated_sources.cmake` | `phmd_codegen/manifest.py` (emitted together from a single manifest by `regenerate.py`) |
| `src/engine/generated/boys_grid_cheb_data.cpp` | `gen_chebyshev_boys_grid.py --economize --order 7 --grid-step 0.125 --target-error 1e-17` |
| `src/engine/generated/fast_yukawa_tables.inc`, `simd_exp_poly.inc` | `gen_fast_yukawa_tables.py` |
| `src/engine/generated/rys_cheb_coeffs.cpp` | `rys/rys_chebyshev --codegen=cpp --Nmax=13 --Msub=154 --K=200` |

Every generator writes a libaoint translation unit that builds as it is (an SPDX line,
the `#include` lines, and `namespace libaoint::engine`). The shared layout is in
`codegen_common.py`.

## Getting basis set files (.g94)

libaoint itself does not include a full set of basis set data. With the
`basis_set_exchange` package installed, `fetch_basis.py` writes `.g94` files for libaoint
from the Basis Set Exchange. It normalizes the file names and leaves out elements that
need an ECP.

```bash
pip install basis_set_exchange
python3 tools/fetch_basis.py --preset standard          # write 17 common basis sets into basis/
python3 tools/fetch_basis.py --elements H,O cc-pvdz "6-31g*"
python3 tools/fetch_basis.py --list-presets
```

## Files

| File | Contents |
|---|---|
| `phmd_codegen/` | The PH+MD code generator: `algebra.py` (exact integer polynomial expansion and accumulator CSE), `verify.py` (polynomial reconstruction check, cross-check with SymPy, and diagnostic reports), `ir.py` (`VarSpace`-typed IR), `optimize.py` (Brayton–McMullen CSE, alias forwarding, TSP/2-opt, and multi-target TN-UV / execution-mode planning), `emit_common.py` (C++ formatting with normalized signs, templated Stage-1, and BM/TN-UV helpers), `emit_cxx.py` (unified pure emitter for single and raised+lowered pair kernels), `sharding.py` (parallel pair sharding I/O), `manifest.py` (the single manifest of the quartet table, the dispatch `.inc` files, `kPhmdMaxGeneratedQuartetSize`, and the CMake source list), and `cli.py` |
| `codegen_common.py` | Shared SPDX header formatting and atomic file writer `atomic_write_text()` used across all generators |
| `gen_eri_kernels.py` | Command-line entry point of `phmd_codegen.cli` |
| `gen_chebyshev_boys_grid.py` | Tables of piecewise interpolating polynomials for the Boys function F_m(T) (computed in multiple precision with mpmath) |
| `gen_fast_yukawa_tables.py` | Chebyshev polynomial tables of `erfcx` for Yukawa/Slater core integrals and `simd_exp_poly.inc` shared with `simd.hpp` (computed in multiple precision with mpmath) |
| `rys/rys_chebyshev.cpp`, `rys/rys_quad_quadmath.hpp` | Chebyshev interpolation tables of the roots and weights of the Rys polynomials (computed in quadruple precision) |
| `rys/rys_tmax.cpp` | Table of the T_MAX values at which the Hermite asymptotic formula takes over (`TMAX_TABLE.md`) |
| `rys/Makefile`, `rys/format_chebyshev.py`, `rys/chebyshev_table.txt` | Building the two programs above, and formatting the degree table (`CHEBYSHEV_TABLE.md`) |
| `rys/M154_REGENERATION.md` | Record of why the current coefficient tables with 154 subintervals were chosen, and of their verification |
| `fetch_basis.py` | Helper script that writes Gaussian94 (`.g94`) basis set files for libaoint from the MolSSI Basis Set Exchange (`basis_set_exchange`); it normalizes `*` to `s` and leaves out elements that need an ECP |
| `regenerate.py` | Entry point that runs the generators above together |
| `requirements.txt` | Packages required by the Python generators and the documentation scripts |
| `tests/` | Unit tests of the code generator (`phmd_codegen/`, `codegen_common.py`, and manifest consistency) and of `fetch_basis.py` |
| `doc_examples/` | Scripts that reproduce and check the numerical examples for the (dp\|ps) quartet: `dpps.py` (comparison of the ordinary MD method and the PH-rotated MD method), `dpps_reorder_check.py`, `dpps_generator_order.py`, and `rys_walkthrough.py`. They require numpy and scipy |

The PH+MD generator is an independent implementation based on the recurrence relations
(Eqs. 13, 14, 16, and 17) of K. Ishimura, S. Nagase, *Theor. Chem. Acc.* **120**, 185–189 (2008)
([DOI: 10.1007/s00214-007-0295-5](https://doi.org/10.1007/s00214-007-0295-5)). For details,
see [`../docs/en/phmd.html`](../docs/en/phmd.html) and [`../docs/en/phmd-codegen.html`](../docs/en/phmd-codegen.html).
