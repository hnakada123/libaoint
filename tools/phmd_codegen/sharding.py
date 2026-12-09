# SPDX-License-Identifier: Apache-2.0
"""Multi-file split-block writer and parallel pair-shard generator (file I/O)."""

from __future__ import annotations

import concurrent.futures
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from codegen_common import wrap_translation_unit

from .algebra import build_cse_plan
from .emit_common import gen_ph_header
from .emit_cxx import emit_single_or_split_kernel, gen_kernel_ph_split_block
from .emit_pair import gen_kernel_ph_pair_batched
from .manifest import (
    build_pair_dedup_list,
    gen_coplanar_dispatch_header,
    gen_pair_dispatch_header,
)
from .optimize import (
    build_stage2_single_plan,
    build_tn_uv_hybrid_plan,
    extract_ir_var_masks,
    partition_tour_dp_affinity,
    solve_tsp_greedy_2opt,
)


def _atomic_write_text(path: str, content: str) -> None:
    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def gen_kernel_ph_split_files(
    la: int, lb: int, lc: int, ld: int, out_dir: str, block_size: int = 128
) -> list[str]:
    """Write a split PH+MD kernel as one driver plus Exact-DP affinity Stage-2 block TUs."""
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    plan = build_cse_plan(la, lb, lc, ld, coplanar=False)
    nblocks = (plan['neri'] + block_size - 1) // block_size
    s2 = build_stage2_single_plan(plan, use_bm_cse=True, use_estrin=False)
    masks = extract_ir_var_masks(s2.rep_accums)
    tsp_tour = solve_tsp_greedy_2opt(masks)
    dp_blocks = partition_tour_dp_affinity(tsp_tour, masks, nblocks)
    uv_plan = build_tn_uv_hybrid_plan(plan)

    stem = f"md_f_kern_ph_{la}{lb}{lc}{ld}_split"
    os.makedirs(out_dir, exist_ok=True)
    written: list[str] = []

    driver_src = emit_single_or_split_kernel(
        plan, s2, s2.rep_accums, uv_plan, use_ket_simd=False, split_nblocks=nblocks,
    )
    driver_path = os.path.join(out_dir, f"{stem}_driver.cpp")
    _atomic_write_text(driver_path, wrap_translation_unit(driver_src))
    written.append(driver_path)

    for block in range(nblocks):
        block_accums = [s2.rep_accums[pos] for pos in dp_blocks[block]]
        block_path = os.path.join(out_dir, f"{stem}_block_{block:03d}.cpp")
        _atomic_write_text(
            block_path,
            wrap_translation_unit(gen_kernel_ph_split_block(la, lb, lc, ld, block, block_accums)),
        )
        written.append(block_path)
    return written


def _pair_worker(args):
    t1, slot, t2, coplanar = args
    code = gen_kernel_ph_pair_batched(
        *t1, *t2, shift_on_bra=(slot < 2), slot=slot, coplanar=coplanar)
    return code.count("\n") + 1, code


def gen_pair_shard_files(out_dir: str, n_shards: int = 16, coplanar: bool = False) -> list[str]:
    """Write dispatch `.inc` and `n_shards` line-balanced pair kernel TUs."""
    pairs = build_pair_dedup_list()
    if not (1 <= n_shards <= len(pairs)):
        raise ValueError(f"n_shards must be in [1, {len(pairs)}], got {n_shards}")
    os.makedirs(out_dir, exist_ok=True)
    written: list[str] = []

    if coplanar:
        inc_path = os.path.join(out_dir, "phmd_coplanar_dispatch.inc")
        _atomic_write_text(inc_path, gen_coplanar_dispatch_header())
        written.append(inc_path)
    else:
        inc_path = os.path.join(out_dir, "phmd_pair_dispatch.inc")
        _atomic_write_text(inc_path, gen_pair_dispatch_header())
        written.append(inc_path)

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
        _atomic_write_text(shard_path, wrap_translation_unit("\n".join(body)))
        written.append(shard_path)
    return written
