#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regenerate (or check) every generated source file of gtoint.

    python3 tools/regenerate.py             # PH+MD kernels, rotate-back, Boys table
    python3 tools/regenerate.py --rys       # also the Rys Chebyshev table (~10 min)
    python3 tools/regenerate.py --check     # regenerate into a temporary
                                            # directory and compare
    python3 tools/regenerate.py --only kernels|boys|rys

Requirements: Python 3 with sympy and mpmath (kernels, Boys table); a C++
compiler with libquadmath (Rys table; set CXX to choose it).

Generated files (paths relative to the repository root):
  src/engine/generated/md_d_kern_ph_L<0..8>.cpp     gen_eri_kernels.py d_kern_ph_L<N>
  src/engine/generated/md_f_kern_ph_L<3..7>.cpp     gen_eri_kernels.py f_kern_ph_L<N>
  src/engine/generated/md_f_kern_ph_L8_hot.cpp      gen_eri_kernels.py f_kern_ph_L8_hot
  src/engine/generated/md_f_kern_ph_3122.cpp        gen_eri_kernels.py quartet_3122
  src/engine/generated/md_f_kern_ph_3131.cpp        gen_eri_kernels.py quartet_3131
  src/engine/generated/md_f_kern_ph_3222_split_*.cpp gen_eri_kernels.py quartet_3222_split DIR 128
  src/engine/generated/md_d_kern_ph_pairs_*.cpp     gen_eri_kernels.py d_kern_ph_pairs_split DIR 16
  src/engine/generated/phmd_pair_dispatch.inc       gen_eri_kernels.py d_kern_ph_pairs_split DIR 16
  src/engine/generated/phmd_rotate_back_spd.cpp     gen_phmd_rotate_back_spd.py
  src/engine/boys_grid_cheb_data.inc                gen_chebyshev_boys_grid.py --economize
                                                      --order 6 --grid-step 0.25
  src/engine/generated/rys_cheb_coeffs.cpp          rys/rys_chebyshev --codegen=cpp
                                                      --Nmax=13 --Msub=154 --K=200
"""

from __future__ import annotations

import argparse
import filecmp
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
PY = sys.executable

KERNEL_MODES = (
    [(f"d_kern_ph_L{n}", f"md_d_kern_ph_L{n}.cpp") for n in range(0, 9)]
    + [(f"f_kern_ph_L{n}", f"md_f_kern_ph_L{n}.cpp") for n in range(3, 8)]
    + [("f_kern_ph_L8_hot", "md_f_kern_ph_L8_hot.cpp"),
       ("quartet_3122", "md_f_kern_ph_3122.cpp"),
       ("quartet_3131", "md_f_kern_ph_3131.cpp")]
)
PAIR_SHARDS = 16
SPLIT_QUARTET = "3222"
SPLIT_BLOCK = 128
BOYS_ARGS = ["--economize", "--order", "6", "--grid-step", "0.25"]
RYS_ARGS = ["--codegen=cpp", "--Nmax=13", "--Msub=154", "--K=200"]


def run(cmd, stdout=None):
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, stdout=stdout, cwd=ROOT)


def gen_kernels(out_engine: Path) -> list[Path]:
    gen = out_engine / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    written = []
    for mode, name in KERNEL_MODES:
        with open(gen / name, "w", encoding="utf-8") as f:
            run([PY, TOOLS / "gen_eri_kernels.py", mode], stdout=f)
        written.append(gen / name)
    with tempfile.TemporaryDirectory() as pair_dir:
        run([PY, TOOLS / "gen_eri_kernels.py", "d_kern_ph_pairs_split",
             pair_dir, str(PAIR_SHARDS)], stdout=subprocess.DEVNULL)
        for p in sorted(Path(pair_dir).iterdir()):
            if p.suffix in (".cpp", ".inc"):
                shutil.copy(p, gen / p.name)
                written.append(gen / p.name)
    with tempfile.TemporaryDirectory() as split_dir:
        run([PY, TOOLS / "gen_eri_kernels.py", f"quartet_{SPLIT_QUARTET}_split",
             split_dir, str(SPLIT_BLOCK)], stdout=subprocess.DEVNULL)
        for p in sorted(Path(split_dir).glob("*.cpp")):
            shutil.copy(p, gen / p.name)
            written.append(gen / p.name)
    target = gen / "phmd_rotate_back_spd.cpp"
    run([PY, TOOLS / "gen_phmd_rotate_back_spd.py", "--output", target])
    written.append(target)
    return written


def gen_boys(out_engine: Path) -> list[Path]:
    out_engine.mkdir(parents=True, exist_ok=True)
    target = out_engine / "boys_grid_cheb_data.inc"
    run([PY, TOOLS / "gen_chebyshev_boys_grid.py", *BOYS_ARGS, "--output", target])
    return [target]


def gen_rys(out_engine: Path) -> list[Path]:
    gen = out_engine / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    cxx = os.environ.get("CXX", "c++")
    with tempfile.TemporaryDirectory() as build:
        exe = Path(build) / "rys_chebyshev"
        run([cxx, "-O2", "-std=c++17", "-fext-numeric-literals",
             "-I", TOOLS / "rys", TOOLS / "rys" / "rys_chebyshev.cpp",
             "-o", exe, "-lquadmath"])
        target = gen / "rys_cheb_coeffs.cpp"
        with open(target, "w", encoding="utf-8") as f:
            run([exe, *RYS_ARGS], stdout=f)
    return [target]


GENERATORS = {"kernels": gen_kernels, "boys": gen_boys, "rys": gen_rys}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rys", action="store_true",
                    help="also regenerate the Rys Chebyshev table (slow)")
    ap.add_argument("--only", choices=sorted(GENERATORS), action="append",
                    help="regenerate only this group (repeatable)")
    ap.add_argument("--check", action="store_true",
                    help="generate into a temporary directory and compare with "
                         "the files in src/engine instead of overwriting them")
    args = ap.parse_args()

    groups = args.only or (["kernels", "boys"] + (["rys"] if args.rys else []))
    engine = ROOT / "src" / "engine"
    if not args.check:
        for g in groups:
            print(f"[regenerate] {g}")
            GENERATORS[g](engine)
        print("[regenerate] done")
        return 0

    differ = []
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "engine"
        for g in groups:
            print(f"[regenerate --check] {g}")
            for p in GENERATORS[g](out):
                rel = p.relative_to(out)
                ref = engine / rel
                same = ref.exists() and filecmp.cmp(p, ref, shallow=False)
                print(f"  {'same   ' if same else 'DIFFERS'} src/engine/{rel}")
                if not same:
                    differ.append(rel)
    if differ:
        print(f"[regenerate --check] {len(differ)} file(s) differ")
        return 1
    print("[regenerate --check] all generated files are up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
