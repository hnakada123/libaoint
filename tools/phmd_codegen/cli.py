# SPDX-License-Identifier: Apache-2.0
"""CLI dispatcher for the PH+MD ERI kernel code generator."""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from codegen_common import wrap_translation_unit

from .emit_common import gen_ph_header
from .emit_cxx import gen_kernel_ph
from .emit_pair import gen_kernel_ph_pair_batched
from .manifest import (
    ALL_TYPES,
    F_TYPES,
    build_pair_dedup_list,
    gen_cmake_manifest,
    gen_coplanar_dispatch_header,
    gen_pair_dispatch_header,
    gen_single_dispatch_header,
)
from .sharding import gen_kernel_ph_split_files, gen_pair_shard_files


def render_mode_text(mode: str) -> str | None:
    """Return unwrapped C++ body for stdout-emitting modes, or None if not a TU mode."""
    m = re.match(r"d_kern_ph_(coplanar_)?L(\d+)$", mode)
    if m:
        coplanar = m.group(1) is not None
        target_L = int(m.group(2))
        parts = [gen_ph_header(coplanar=coplanar)]
        for t in ALL_TYPES:
            if sum(t) == target_L:
                parts.append(gen_kernel_ph(*t, coplanar=coplanar))
                parts.append("")
        return "\n".join(parts)

    m = re.match(r"f_kern_ph_(coplanar_)?L(\d+)$", mode)
    if m:
        coplanar = m.group(1) is not None
        target_L = int(m.group(2))
        parts = [gen_ph_header(coplanar=coplanar)]
        for t in F_TYPES:
            if sum(t) == target_L:
                parts.append(gen_kernel_ph(*t, coplanar=coplanar))
                parts.append("")
        return "\n".join(parts)

    m = re.match(r"quartet_(\d)(\d)(\d)(\d)(_coplanar)?$", mode)
    if m:
        la, lb, lc, ld = (int(m.group(i)) for i in (1, 2, 3, 4))
        coplanar = m.group(5) is not None
        return "\n".join([
            gen_ph_header(coplanar=coplanar),
            gen_kernel_ph(la, lb, lc, ld, coplanar=coplanar),
            "",
        ])

    m = re.match(r"pair_(\d)(\d)(\d)(\d)_(\d)(\d)(\d)(\d)(_ket)?(_coplanar)?$", mode)
    if m:
        la1, lb1, lc1, ld1 = (int(m.group(i)) for i in (1, 2, 3, 4))
        la2, lb2, lc2, ld2 = (int(m.group(i)) for i in (5, 6, 7, 8))
        shift_on_bra = m.group(9) is None
        coplanar = m.group(10) is not None
        return "\n".join([
            gen_ph_header(coplanar=coplanar),
            gen_kernel_ph_pair_batched(
                la1, lb1, lc1, ld1, la2, lb2, lc2, ld2,
                shift_on_bra=shift_on_bra, coplanar=coplanar,
            ),
            "",
        ])

    if mode in ("d_kern_ph_pairs", "d_kern_ph_pairs_coplanar"):
        coplanar = mode.endswith("_coplanar")
        parts = [gen_ph_header(coplanar=coplanar)]
        for t1, slot, t2 in build_pair_dedup_list():
            parts.append(gen_kernel_ph_pair_batched(
                *t1, *t2, shift_on_bra=(slot < 2), slot=slot, coplanar=coplanar,
            ))
            parts.append("")
        return "\n".join(parts)

    return None


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    mode = args[0] if args else "d_kern_ph_L2"

    # Raw header / manifest modes (no namespace wrapper).
    if mode == "single_dispatch_header":
        sys.stdout.write(gen_single_dispatch_header())
        return
    if mode == "coplanar_dispatch_header":
        sys.stdout.write(gen_coplanar_dispatch_header())
        return
    if mode == "pair_dispatch_header":
        sys.stdout.write(gen_pair_dispatch_header())
        return
    if mode == "cmake_manifest":
        sys.stdout.write(gen_cmake_manifest())
        return

    # Multi-file split modes.
    if mode.startswith("quartet_") and mode.endswith("_split"):
        m = re.match(r"quartet_([0-3])([0-3])([0-3])([0-3])_split$", mode)
        if not m:
            print(f"Unknown mode: {mode}", file=sys.stderr)
            sys.exit(1)
        la, lb, lc, ld = (int(m.group(i)) for i in (1, 2, 3, 4))
        out_dir = args[1] if len(args) > 1 else "."
        block_size = int(args[2]) if len(args) > 2 else 128
        if block_size < 1:
            print(f"block_size must be >= 1, got {block_size}", file=sys.stderr)
            sys.exit(1)
        for path in gen_kernel_ph_split_files(la, lb, lc, ld, out_dir, block_size):
            print(path)
        return

    if mode == "d_kern_ph_pairs_split":
        out_dir = args[1] if len(args) > 1 else "."
        n_shards = int(args[2]) if len(args) > 2 else 16
        if n_shards < 1:
            print(f"n_shards must be >= 1, got {n_shards}", file=sys.stderr)
            sys.exit(1)
        for path in gen_pair_shard_files(out_dir, n_shards, coplanar=False):
            print(path)
        return

    if mode == "d_kern_ph_pairs_coplanar_split":
        out_dir = args[1] if len(args) > 1 else "."
        n_shards = int(args[2]) if len(args) > 2 else 16
        if n_shards < 1:
            print(f"n_shards must be >= 1, got {n_shards}", file=sys.stderr)
            sys.exit(1)
        for path in gen_pair_shard_files(out_dir, n_shards, coplanar=True):
            print(path)
        return

    # Standard stdout translation-unit modes.
    body = render_mode_text(mode)
    if body is None:
        print(f"Unknown mode: {mode}", file=sys.stderr)
        sys.exit(1)
    sys.stdout.write(wrap_translation_unit(body))
