# SPDX-License-Identifier: Apache-2.0
"""Parallel pair-shard generator (file I/O for batched pair kernel TUs)."""

from __future__ import annotations

import concurrent.futures
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from codegen_common import atomic_write_text, wrap_translation_unit

from .emit_common import gen_ph_header
from .emit_cxx import gen_kernel_ph_pair_batched
from .manifest import build_pair_dedup_list


def _pair_worker(args):
    t1, slot, t2, coplanar = args
    code = gen_kernel_ph_pair_batched(
        *t1, *t2, shift_on_bra=(slot < 2), slot=slot, coplanar=coplanar)
    return code.count("\n") + 1, code


def gen_pair_shard_files(out_dir: str, n_shards: int = 16, coplanar: bool = False) -> list[str]:
    """Write `n_shards` line-balanced batched-pair PH+MD kernel TUs into `out_dir`."""
    pairs = build_pair_dedup_list()
    if not (1 <= n_shards <= len(pairs)):
        raise ValueError(f"n_shards must be in [1, {len(pairs)}], got {n_shards}")
    os.makedirs(out_dir, exist_ok=True)
    written: list[str] = []

    tasks = [(t1, slot, t2, coplanar) for t1, slot, t2 in pairs]
    n_workers = min(8, os.cpu_count() or 1)
    if n_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            rendered = list(ex.map(_pair_worker, tasks))
    else:
        rendered = [_pair_worker(t) for t in tasks]

    rem_lines = sum(nl for nl, _ in rendered)
    idx = 0
    n_items = len(rendered)
    stem = "md_d_kern_ph_pairs_coplanar" if coplanar else "md_d_kern_ph_pairs"
    for shard in range(n_shards):
        rem_shards = n_shards - shard
        target = rem_lines / rem_shards if rem_shards > 0 else rem_lines
        max_take = n_items - (rem_shards - 1)
        body = [gen_ph_header(coplanar=coplanar)]
        cur_lines = 0
        while idx < max_take:
            nl, code = rendered[idx]
            if cur_lines > 0 and rem_shards > 1 and (cur_lines + nl > target * 1.15):
                break
            body.append(code)
            body.append("")
            cur_lines += nl
            rem_lines -= nl
            idx += 1
        shard_path = os.path.join(out_dir, f"{stem}_{shard:02d}.cpp")
        atomic_write_text(shard_path, wrap_translation_unit("\n".join(body)))
        written.append(shard_path)
    return written
