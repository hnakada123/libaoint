# SPDX-License-Identifier: Apache-2.0
"""Optimization passes operating on typed PH+MD IR.

Includes:
  * Canonical bucket extraction (shared by plain Stage-2, BM-CSE, and TN-UV).
  * Brayton-McMullen 2-literal cube rectangle extraction (`brayton_mcmullen_extract`).
  * Post-BM identity/sign alias forwarding (eliminates redundant `hb[i] = hc[j]`
    and `kh[i] = ±kc[j]` copies) and single-use TN-UV cube folding.
  * Multi-start Greedy + 2-Opt TSP output ordering (`solve_tsp_greedy_2opt`)
    using IR-derived bitmasks (zero regexes).
  * Unified single- and multi-target Bipartite Tensor-Network (`TN-UV-Hybrid`) planner.
  * Minimum-depth ket monomial DAG builder (`build_ket_monomial_dag`).
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product
from math import gcd

from .algebra import KET_ATOM_NAMES
from .ir import (
    CONST_ONE,
    AssignDef,
    BmStage2Plan,
    KernelExecPlan,
    KetDagOp,
    LinComb,
    OutputAccum,
    TnUvPlan,
    VarRef,
    VarSpace,
    make_prod_term,
)


# ---- Ket Monomial DAGs -----------------------------------------------------

def build_ket_monomial_dag(
    hoisted: list[tuple], ket_mono_indices: dict[tuple, int], min_depth: bool
) -> list[KetDagOp]:
    """Return typed DAG operations building each hoisted ket monomial."""
    atom_tuples: dict[tuple, str] = {}
    for a_i, aname in enumerate(KET_ATOM_NAMES):
        t = [0] * 7
        t[a_i] = 1
        atom_tuples[tuple(t)] = aname

    def _chain_op(kt: tuple, idx: int) -> KetDagOp:
        for i, p in enumerate(kt):
            if p == 0:
                continue
            sub = list(kt)
            sub[i] -= 1
            sub_t = tuple(sub)
            if any(sub_t) and sub_t in ket_mono_indices:
                return KetDagOp(
                    dst_idx=idx,
                    factors=(('slot', ket_mono_indices[sub_t]), ('atom', KET_ATOM_NAMES[i])),
                )
        atoms = tuple(
            ('atom', KET_ATOM_NAMES[i])
            for i, p in enumerate(kt)
            for _ in range(p)
        )
        return KetDagOp(dst_idx=idx, factors=atoms)

    if not min_depth:
        return [_chain_op(kt, ket_mono_indices[kt]) for kt in hoisted]

    depths: dict[tuple, int] = {}
    ops: list[KetDagOp] = []
    for kt in hoisted:
        idx = ket_mono_indices[kt]
        deg = sum(kt)
        if deg == 1:
            depths[kt] = 0
            ops.append(KetDagOp(dst_idx=idx, factors=(('atom', atom_tuples[kt]),)))
            continue
        best_depth = 999
        best_factors = None
        ranges = [range(p + 1) for p in kt]
        for sub1 in product(*ranges):
            d1 = sum(sub1)
            if d1 == 0 or d1 > deg // 2:
                continue
            sub2 = tuple(kt[j] - sub1[j] for j in range(7))
            if d1 == 1:
                f1, dp1 = ('atom', atom_tuples[sub1]), 0
            elif sub1 in ket_mono_indices:
                f1, dp1 = ('slot', ket_mono_indices[sub1]), depths[sub1]
            else:
                continue
            d2 = deg - d1
            if d2 == 1:
                f2, dp2 = ('atom', atom_tuples[sub2]), 0
            elif sub2 in ket_mono_indices:
                f2, dp2 = ('slot', ket_mono_indices[sub2]), depths[sub2]
            else:
                continue
            cand_d = max(dp1, dp2) + 1
            if cand_d < best_depth:
                best_depth = cand_d
                best_factors = (f2, f1)
                if cand_d == 1:
                    break
        if best_factors is None:
            op = _chain_op(kt, idx)
            depths[kt] = deg - 1
            ops.append(op)
        else:
            depths[kt] = best_depth
            ops.append(KetDagOp(dst_idx=idx, factors=best_factors))
    return ops


# ---- Canonical Bucket Extraction (Single Source of Truth) ------------------

def normalize_ket_factors(ket_factors: dict[tuple, int]) -> tuple[int, dict[tuple, int]]:
    """Extract `(scale, normalized_dict)` with canonical sign and unit GCD."""
    if not ket_factors:
        return 0, {}
    g = 0
    for c in ket_factors.values():
        g = gcd(g, abs(c))
    if g == 0:
        return 0, {}
    normed = {k: c // g for k, c in ket_factors.items()}
    lead_key = min(normed.keys(), key=lambda t: (sum(t), t))
    if normed[lead_key] < 0:
        g = -g
        normed = {k: -c for k, c in normed.items()}
    return g, normed


def extract_raw_rep_buckets(
    plan: dict, ket_mono_indices: dict[tuple, int], h_offset: int = 0
) -> list[tuple[int, list[tuple[int, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]]]]:
    """Return `[(rep_idx, [(gg, b_norm, k_norm), ...]), ...]` for all active reps.

    Accumulator indices in `b_norm` are shifted by `h_offset` so multi-target
    kernels share a single contiguous `h` array. In `k_norm`, slot `0` denotes
    constant `1` and slot `i + 1` denotes hoisted ket monomial `i`.
    """
    reduced_groups = plan['reduced_groups']
    representative_of = plan['representative_of']
    acc_index = plan['acc_index']

    active_reps = [
        idx for idx in sorted(reduced_groups.keys())
        if representative_of.get(idx) == idx and reduced_groups[idx]
    ]
    raw_rep_buckets = []
    for idx in active_reps:
        g = reduced_groups[idx]
        buckets = defaultdict(list)
        for acc_key in sorted(g.keys()):
            scale, normed = normalize_ket_factors(g[acc_key])
            if scale != 0:
                buckets[tuple(sorted(normed.items()))].append((scale, acc_index[acc_key] + h_offset))
        rb = []
        for sig, items in sorted(buckets.items(), key=lambda kv: (len(kv[0]), kv[0])):
            gg = 0
            for sc, _ in items:
                gg = gcd(gg, abs(sc))
            if items[0][0] < 0:
                gg = -gg
            b_norm = tuple((hi, sc // gg) for sc, hi in items)
            k_norm = tuple(
                (((ket_mono_indices[kt] + 1) if any(kt) else 0), int(c))
                for kt, c in sig
            )
            rb.append((gg, b_norm, k_norm))
        if rb:
            raw_rep_buckets.append((idx, rb))
    return raw_rep_buckets


# ---- Brayton-McMullen 2-Literal Cube Extraction ----------------------------

def brayton_mcmullen_extract(
    expr_dicts: list[dict[int, int]], next_var_start: int, max_passes: int = 6
):
    """SIS/ABC-style Brayton-McMullen 2-literal cube rectangle extraction."""
    cur_exprs = [dict(d) for d in expr_dicts]
    extracted: list[tuple[int, tuple[int, int, int, int]]] = []
    next_var = next_var_start

    for _pass in range(max_passes):
        cube_occs = defaultdict(list)
        for ei, d in enumerate(cur_exprs):
            if len(d) < 2 or len(d) > 20:
                continue
            vs = sorted(d.keys())
            n_v = len(vs)
            for a in range(n_v):
                v1 = vs[a]
                c1 = d[v1]
                for b in range(a + 1, n_v):
                    v2 = vs[b]
                    c2 = d[v2]
                    g = gcd(abs(c1), abs(c2))
                    if c1 < 0:
                        g = -g
                    cube = (v1, c1 // g, v2, c2 // g)
                    cube_occs[cube].append((ei, g))

        candidates = []
        for cube, occs in cube_occs.items():
            if len(occs) < 2:
                continue
            v1, u1, v2, u2 = cube
            cube_cost = 1 + (1 if u1 != 1 else 0) + (1 if abs(u2) != 1 else 0)
            gross = 0
            for _, g in occs:
                before = 1 + (1 if abs(g * u1) != 1 else 0) + (1 if abs(g * u2) != 1 else 0)
                after = 1 if abs(g) != 1 else 0
                gross += before - after
            net = gross - cube_cost
            if net >= 2:
                candidates.append((net, len(occs), cube, occs))

        if not candidates:
            break

        candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))

        applied_any = False
        for _, _, cube, occs in candidates:
            v1, u1, v2, u2 = cube
            valid = []
            for ei, g in occs:
                d = cur_exprs[ei]
                if d.get(v1) == g * u1 and d.get(v2) == g * u2:
                    valid.append((ei, g))
            if len(valid) < 2:
                continue
            cube_cost = 1 + (1 if u1 != 1 else 0) + (1 if abs(u2) != 1 else 0)
            gross = sum(
                1 + (1 if abs(g * u1) != 1 else 0) + (1 if abs(g * u2) != 1 else 0)
                - (1 if abs(g) != 1 else 0)
                for _, g in valid
            )
            if gross - cube_cost < 2:
                continue

            new_v = next_var
            next_var += 1
            extracted.append((new_v, cube))
            for ei, g in valid:
                d = cur_exprs[ei]
                del d[v1]
                del d[v2]
                d[new_v] = d.get(new_v, 0) + g
                if d[new_v] == 0:
                    del d[new_v]
            applied_any = True

        if not applied_any:
            break

    return extracted, cur_exprs


def _prune_single_use_alias_cubes(
    cubes: list[tuple[int, tuple[int, int, int, int]]],
    exprs: list[dict[int, int]],
    base_count: int,
):
    """Fold cubes referenced only by a single 1-term target expression and renumber."""
    if not cubes:
        return cubes, exprs

    cube_map = {nv: {v1: u1, v2: u2} for nv, (v1, u1, v2, u2) in cubes}
    cube_order = [nv for nv, _ in cubes]
    cur_exprs = [dict(d) for d in exprs]

    changed = True
    while changed:
        changed = False
        ref_count: dict[int, int] = defaultdict(int)
        for nv in cube_order:
            if nv not in cube_map:
                continue
            for v in cube_map[nv]:
                if v >= base_count:
                    ref_count[v] += 1
        for d in cur_exprs:
            for v in d:
                if v >= base_count:
                    ref_count[v] += 1

        # Remove dead cubes (0 uses) and fold single-use 1-term aliases.
        for ei, d in enumerate(cur_exprs):
            if len(d) == 1:
                v, c = next(iter(d.items()))
                if v >= base_count and v in cube_map and ref_count[v] == 1:
                    cur_exprs[ei] = {cv: cc * c for cv, cc in cube_map[v].items()}
                    del cube_map[v]
                    changed = True
        for nv in list(cube_map.keys()):
            if ref_count[nv] == 0:
                del cube_map[nv]
                changed = True

    live_order = [nv for nv in cube_order if nv in cube_map]
    if len(live_order) == len(cubes):
        return cubes, cur_exprs

    remap: dict[int, int] = {}
    new_cubes = []
    for new_idx, old_nv in enumerate(live_order):
        new_nv = base_count + new_idx
        remap[old_nv] = new_nv
        cd = cube_map[old_nv]
        items = sorted((remap.get(v, v), c) for v, c in cd.items())
        assert len(items) == 2
        new_cubes.append((new_nv, (items[0][0], items[0][1], items[1][0], items[1][1])))

    remapped_exprs = [
        {remap.get(v, v): c for v, c in d.items()}
        for d in cur_exprs
    ]
    return new_cubes, remapped_exprs


# ---- Stage-2 BM-CSE Factoring with Alias Forwarding ------------------------

def _factor_bra_side(
    raw_bucket_lists,
    n_h: int,
    h_space: VarSpace = VarSpace.H,
    hc_space: VarSpace = VarSpace.HC,
    hb_space: VarSpace = VarSpace.HB,
):
    bra_usage: dict[tuple, int] = defaultdict(int)
    for raw_rep_buckets in raw_bucket_lists:
        for _, rb in raw_rep_buckets:
            for _, b_norm, _ in rb:
                if len(b_norm) >= 2:
                    bra_usage[b_norm] += 1

    hoisted_bra_keys = [bn for bn, cnt in sorted(bra_usage.items()) if cnt >= 2]
    single_bra_keys = [bn for bn, cnt in sorted(bra_usage.items()) if cnt == 1]
    all_bra_dicts = [dict(bn) for bn in hoisted_bra_keys] + [dict(bn) for bn in single_bra_keys]
    bra_cubes, rewritten_bra = brayton_mcmullen_extract(all_bra_dicts, next_var_start=n_h)
    rewritten_hoisted = rewritten_bra[:len(hoisted_bra_keys)]
    single_rewritten_map = {
        bn: rewritten_bra[len(hoisted_bra_keys) + i]
        for i, bn in enumerate(single_bra_keys)
    }

    def b_var(vid: int) -> VarRef:
        return VarRef(h_space, vid) if vid < n_h else VarRef(hc_space, vid - n_h)

    cube_defs = [
        AssignDef(new_v - n_h, LinComb.from_dict({v1: u1, v2: u2}, b_var))
        for new_v, (v1, u1, v2, u2) in bra_cubes
    ]

    hoist_defs: list[AssignDef] = []
    hoisted_bra_id: dict[tuple, int] = {}
    alias_bra_map: dict[tuple, LinComb] = {}
    for bn, d in zip(hoisted_bra_keys, rewritten_hoisted):
        lc = LinComb.from_dict(d, b_var)
        if len(lc.terms) <= 1:
            alias_bra_map[bn] = lc
        else:
            uid = len(hoist_defs)
            hoisted_bra_id[bn] = uid
            hoist_defs.append(AssignDef(uid, lc))

    return cube_defs, hoist_defs, hoisted_bra_id, alias_bra_map, single_rewritten_map, b_var, hb_space


def _factor_ket_side(
    raw_bucket_lists,
    n_k: int,
    k_space: VarSpace = VarSpace.K,
    kc_space: VarSpace = VarSpace.KC,
    kh_space: VarSpace = VarSpace.KH,
):
    ket_usage: dict[tuple, int] = defaultdict(int)
    for raw_rep_buckets in raw_bucket_lists:
        for _, rb in raw_rep_buckets:
            for _, _, k_norm in rb:
                if len(k_norm) >= 2 or (
                    len(k_norm) == 1 and k_norm[0][0] != 0 and abs(k_norm[0][1]) != 1
                ):
                    ket_usage[k_norm] += 1

    hoisted_ket_keys = [kn for kn, cnt in sorted(ket_usage.items()) if cnt >= 2]
    single_ket_keys = [kn for kn, cnt in sorted(ket_usage.items()) if cnt == 1]
    all_ket_dicts = [dict(kn) for kn in hoisted_ket_keys] + [dict(kn) for kn in single_ket_keys]
    ket_cubes, rewritten_ket = brayton_mcmullen_extract(all_ket_dicts, next_var_start=n_k + 1)
    rewritten_hoisted = rewritten_ket[:len(hoisted_ket_keys)]
    single_rewritten_map = {
        kn: rewritten_ket[len(hoisted_ket_keys) + i]
        for i, kn in enumerate(single_ket_keys)
    }

    def k_var(vid: int) -> VarRef:
        if vid == 0:
            return CONST_ONE
        if vid <= n_k:
            return VarRef(k_space, vid - 1)
        return VarRef(kc_space, vid - (n_k + 1))

    cube_defs = [
        AssignDef(new_v - (n_k + 1), LinComb.from_dict({v1: u1, v2: u2}, k_var, const_slot=0))
        for new_v, (v1, u1, v2, u2) in ket_cubes
    ]

    hoist_defs: list[AssignDef] = []
    hoisted_ket_id: dict[tuple, int] = {}
    alias_ket_map: dict[tuple, LinComb] = {}
    for kn, d in zip(hoisted_ket_keys, rewritten_hoisted):
        lc = LinComb.from_dict(d, k_var, const_slot=0)
        if len(lc.terms) <= 1:
            alias_ket_map[kn] = lc
        else:
            vid = len(hoist_defs)
            hoisted_ket_id[kn] = vid
            hoist_defs.append(AssignDef(vid, lc))

    return cube_defs, hoist_defs, hoisted_ket_id, alias_ket_map, single_rewritten_map, k_var, kh_space


def _assemble_plain_rep_accums(
    raw_rep_buckets, h_space: VarSpace = VarSpace.H, k_space: VarSpace = VarSpace.K
) -> list[OutputAccum]:
    """Assemble typed OutputAccums for unfactored (no BM-CSE) Stage-2."""
    def b_var(vid: int) -> VarRef:
        return VarRef(h_space, vid)

    def k_var(vid: int) -> VarRef:
        return CONST_ONE if vid == 0 else VarRef(k_space, vid - 1)

    accums: list[OutputAccum] = []
    for idx, rb in raw_rep_buckets:
        terms = []
        for gg, b_norm, k_norm in rb:
            b_lc = LinComb(tuple((b_var(hi), sc) for hi, sc in b_norm))
            if k_norm == ((0, 1),):
                pt = make_prod_term(gg, b_lc, None)
            else:
                k_lc = LinComb.from_dict(dict(k_norm), k_var, const_slot=0)
                pt = make_prod_term(gg, b_lc, k_lc)
            if pt is not None:
                terms.append(pt)
        if terms:
            accums.append(OutputAccum(out_idx=idx, terms=tuple(terms)))
    return accums


def _assemble_bm_rep_accums(
    raw_rep_buckets,
    h_space: VarSpace,
    hb_space: VarSpace,
    hoisted_bra_id: dict[tuple, int],
    alias_bra_map: dict[tuple, LinComb],
    single_bra_map: dict[tuple, dict[int, int]],
    b_var,
    k_space: VarSpace,
    kh_space: VarSpace,
    hoisted_ket_id: dict[tuple, int],
    alias_ket_map: dict[tuple, LinComb],
    single_ket_map: dict[tuple, dict[int, int]],
    k_var,
) -> list[OutputAccum]:
    accums: list[OutputAccum] = []
    for idx, rb in raw_rep_buckets:
        terms = []
        for gg, b_norm, k_norm in rb:
            if len(b_norm) == 1:
                b_lc = LinComb.single(VarRef(h_space, b_norm[0][0]), b_norm[0][1])
            elif b_norm in hoisted_bra_id:
                b_lc = LinComb.single(VarRef(hb_space, hoisted_bra_id[b_norm]), 1)
            elif b_norm in alias_bra_map:
                b_lc = alias_bra_map[b_norm]
            else:
                b_lc = LinComb.from_dict(single_bra_map[b_norm], b_var)

            if k_norm == ((0, 1),):
                k_lc = None
            elif len(k_norm) == 1 and k_norm[0][0] != 0 and k_norm[0][1] == 1:
                k_lc = LinComb.single(VarRef(k_space, k_norm[0][0] - 1), 1)
            elif k_norm in hoisted_ket_id:
                k_lc = LinComb.single(VarRef(kh_space, hoisted_ket_id[k_norm]), 1)
            elif k_norm in alias_ket_map:
                k_lc = alias_ket_map[k_norm]
            else:
                d = single_ket_map.get(k_norm, dict(k_norm))
                k_lc = LinComb.from_dict(d, k_var, const_slot=0)

            pt = make_prod_term(gg, b_lc, k_lc)
            if pt is not None:
                terms.append(pt)
        if terms:
            accums.append(OutputAccum(out_idx=idx, terms=tuple(terms)))
    return accums


# ---- IR-Based TSP + 2-Opt Ordering -----------------------------------------

def extract_ir_var_masks(accums: list[OutputAccum]) -> list[tuple[int, int]]:
    """Map referenced Stage-2 VarRefs in `accums` directly to `(bra_mask, ket_mask)`."""
    bra_map: dict[VarRef, int] = {}
    ket_map: dict[VarRef, int] = {}
    masks: list[tuple[int, int]] = []
    for acc in accums:
        bm = 0
        km = 0
        for v in acc.used_vars():
            if v.space.is_bra_or_edge:
                bit = bra_map.setdefault(v, len(bra_map))
                bm |= 1 << bit
            else:
                bit = ket_map.setdefault(v, len(ket_map))
                km |= 1 << bit
        masks.append((bm, km))
    return masks


def solve_tsp_greedy_2opt(masks: list[tuple[int, int]]) -> list[int]:
    """Multi-start Greedy Nearest-Neighbor + 2-Opt maximizing `(bra, ket)` overlap."""
    n = len(masks)
    if n <= 2:
        return list(range(n))

    W = [[0] * n for _ in range(n)]
    sizes = [hm.bit_count() + km.bit_count() for hm, km in masks]
    for u in range(n):
        hu, ku = masks[u]
        row = W[u]
        su = sizes[u]
        for v in range(u + 1, n):
            hv, kv = masks[v]
            inter = (hu & hv).bit_count() + (ku & kv).bit_count()
            score = 22 * inter - (su + sizes[v])
            row[v] = score
            W[v][u] = score

    by_size = sorted(range(n), key=lambda i: (sizes[i], i))
    starts = sorted({
        0, n - 1, by_size[0], by_size[-1],
        by_size[n // 4], by_size[n // 2], by_size[(3 * n) // 4],
    })

    best_tour = None
    best_score = -10**18
    for st in starts:
        visited = [False] * n
        visited[st] = True
        tour = [st]
        cur = st
        tot = 0
        for _ in range(n - 1):
            w_cur = W[cur]
            nxt = -1
            best_w = -10**18
            for v in range(n):
                if not visited[v] and w_cur[v] > best_w:
                    best_w = w_cur[v]
                    nxt = v
            visited[nxt] = True
            tour.append(nxt)
            tot += best_w
            cur = nxt
        if tot > best_score:
            best_score = tot
            best_tour = tour

    tour = list(best_tour)
    improved = True
    passes = 0
    while improved and passes < 40:
        improved = False
        passes += 1
        for i in range(n - 2):
            a = tour[i]
            b = tour[i + 1]
            w_ab = W[a][b]
            w_a = W[a]
            w_b = W[b]
            for j in range(i + 2, n):
                c = tour[j]
                if j + 1 < n:
                    d = tour[j + 1]
                    gain = (w_a[c] + w_b[d]) - (w_ab + W[c][d])
                else:
                    gain = w_a[c] - w_ab
                if gain > 0:
                    tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                    b = tour[i + 1]
                    w_ab = W[a][b]
                    w_b = W[b]
                    improved = True
    return tour


def maybe_reorder_tsp(
    accums: list[OutputAccum], la: int, lb: int, lc: int, ld: int, coplanar: bool
) -> list[OutputAccum]:
    """Apply TSP + 2-opt ordering when `len(accums) >= 64` (skipping general 3221)."""
    if len(accums) < 64:
        return accums
    # Non-coplanar (fd|dp) (3, 2, 2, 1) exhibits lower live-range / register-spill
    # pressure in its natural CCA lexicographic output order than under 2-opt TSP.
    if not coplanar and (la, lb, lc, ld) == (3, 2, 2, 1):
        return accums
    masks = extract_ir_var_masks(accums)
    order = solve_tsp_greedy_2opt(masks)
    return [accums[u] for u in order]


def _compute_h_offsets(plans: list[dict]) -> tuple[list[int], int]:
    offsets: list[int] = []
    cur = 0
    for p in plans:
        offsets.append(cur)
        cur += len(p['acc_keys'])
    return offsets, cur


def build_stage2_multi_plan(
    plans: list[dict],
    union_ket_index: dict[tuple, int],
    n_union_ket: int,
    use_bm_cse: bool,
    use_estrin: bool,
) -> BmStage2Plan:
    """Build unified Stage-2 BM-CSE plan for 1 (single) or 2 (pair) targets."""
    h_offsets, n_h_tot = _compute_h_offsets(plans)
    raw_lists = [
        extract_raw_rep_buckets(p, union_ket_index, h_offset=off)
        for p, off in zip(plans, h_offsets)
    ]
    if not use_bm_cse:
        per_target = tuple(
            maybe_reorder_tsp(
                _assemble_plain_rep_accums(raw_t, VarSpace.H, VarSpace.K),
                p['la'], p['lb'], p['lc'], p['ld'], p['coplanar'],
            )
            for p, raw_t in zip(plans, raw_lists)
        )
        return BmStage2Plan(
            use_bm_cse=False,
            use_estrin=use_estrin,
            bra_cubes=[],
            bra_hoist=[],
            ket_cubes=[],
            ket_hoist=[],
            target_accums=per_target,
        )

    bra_cubes, bra_hoist, h_bra_id, a_bra_map, s_bra_map, b_var, hb_space = _factor_bra_side(
        raw_lists, n_h_tot)
    ket_cubes, ket_hoist, h_ket_id, a_ket_map, s_ket_map, k_var, kh_space = _factor_ket_side(
        raw_lists, n_union_ket)
    per_target = tuple(
        maybe_reorder_tsp(
            _assemble_bm_rep_accums(
                raw_t, VarSpace.H, hb_space, h_bra_id, a_bra_map, s_bra_map, b_var,
                VarSpace.K, kh_space, h_ket_id, a_ket_map, s_ket_map, k_var,
            ),
            p['la'], p['lb'], p['lc'], p['ld'], p['coplanar'],
        )
        for p, raw_t in zip(plans, raw_lists)
    )
    return BmStage2Plan(
        use_bm_cse=True,
        use_estrin=use_estrin,
        bra_cubes=bra_cubes,
        bra_hoist=bra_hoist,
        ket_cubes=ket_cubes,
        ket_hoist=ket_hoist,
        target_accums=per_target,
    )


# ---- Bipartite Tensor Network (`TN-UV-Hybrid`) Planner ---------------------

def build_tn_uv_hybrid_plan(
    plans: list[dict],
    union_ket_index: dict[tuple, int],
    n_union_ket: int,
) -> TnUvPlan:
    """Build typed integer bipartite `(U, V)` tensor-network plan for 1 or 2 targets."""
    h_offsets, n_h = _compute_h_offsets(plans)
    n_k1 = 1 + n_union_ket
    raw_lists = [
        extract_raw_rep_buckets(p, union_ket_index, h_offset=off)
        for p, off in zip(plans, h_offsets)
    ]

    bra_form_map: dict[tuple, int] = {}
    ket_poly_map: dict[tuple, int] = {}
    uv_edge_map: dict[tuple[int, int], int] = {}
    out_uv_dicts: list[dict[int, int]] = []
    out_target_reps: list[tuple[int, int]] = []

    for t_idx, raw_rb in enumerate(raw_lists):
        for idx, rb in raw_rb:
            row_edges: dict[int, int] = defaultdict(int)
            for gg, b_norm, k_norm in rb:
                u_id = bra_form_map.setdefault(b_norm, len(bra_form_map))
                v_id = ket_poly_map.setdefault(k_norm, len(ket_poly_map))
                e_id = uv_edge_map.setdefault((u_id, v_id), len(uv_edge_map))
                row_edges[e_id] += gg
            cleaned_row = {e: sc for e, sc in sorted(row_edges.items()) if sc != 0}
            if cleaned_row:
                out_target_reps.append((t_idx, idx))
                out_uv_dicts.append(cleaned_row)

    bra_dicts: list[dict[int, int]] = [None] * len(bra_form_map)
    for bf, uid in bra_form_map.items():
        bra_dicts[uid] = dict(bf)
    ket_dicts: list[dict[int, int]] = [None] * len(ket_poly_map)
    for kp, vid in ket_poly_map.items():
        ket_dicts[vid] = dict(kp)
    uv_edges: list[tuple[int, int]] = [None] * len(uv_edge_map)
    for uv, eid in uv_edge_map.items():
        uv_edges[eid] = uv

    n_u = len(bra_dicts)
    n_v = len(ket_dicts)
    n_e = len(uv_edges)
    if n_u >= 65536 or n_v >= 65536:
        raise RuntimeError(f"TN-UV index exceeds uint16_t: n_u={n_u}, n_v={n_v}")

    u_cubes, u_rewritten = brayton_mcmullen_extract(bra_dicts, next_var_start=n_h)
    u_cubes, u_rewritten = _prune_single_use_alias_cubes(u_cubes, u_rewritten, n_h)

    v_cubes, v_rewritten = brayton_mcmullen_extract(ket_dicts, next_var_start=n_k1)
    v_cubes, v_rewritten = _prune_single_use_alias_cubes(v_cubes, v_rewritten, n_k1)

    w_cubes, w_rewritten = brayton_mcmullen_extract(out_uv_dicts, next_var_start=n_e)
    w_cubes, w_rewritten = _prune_single_use_alias_cubes(w_cubes, w_rewritten, n_e)

    def u_var(vid: int) -> VarRef:
        return VarRef(VarSpace.H, vid) if vid < n_h else VarRef(VarSpace.UC, vid - n_h)

    def v_var(vid: int) -> VarRef:
        return VarRef(VarSpace.K1, vid) if vid < n_k1 else VarRef(VarSpace.VC, vid - n_k1)

    def w_var(vid: int) -> VarRef:
        return VarRef(VarSpace.W, vid) if vid < n_e else VarRef(VarSpace.WC, vid - n_e)

    u_cube_defs = [
        AssignDef(nv - n_h, LinComb.from_dict({v1: c1, v2: c2}, u_var))
        for nv, (v1, c1, v2, c2) in u_cubes
    ]
    u_stmt_defs = [AssignDef(uid, LinComb.from_dict(d, u_var)) for uid, d in enumerate(u_rewritten)]

    v_cube_defs = [
        AssignDef(nv - n_k1, LinComb.from_dict({v1: c1, v2: c2}, v_var))
        for nv, (v1, c1, v2, c2) in v_cubes
    ]
    v_stmt_defs = [AssignDef(vid, LinComb.from_dict(d, v_var)) for vid, d in enumerate(v_rewritten)]

    w_cube_defs = [
        AssignDef(nv - n_e, LinComb.from_dict({v1: c1, v2: c2}, w_var))
        for nv, (v1, c1, v2, c2) in w_cubes
    ]

    per_target_accums: list[list[OutputAccum]] = [[] for _ in plans]
    for (t_idx, idx), d in zip(out_target_reps, w_rewritten):
        terms = []
        for vid in sorted(d.keys()):
            c = d[vid]
            if c == 0:
                continue
            pt = make_prod_term(c, LinComb.single(w_var(vid), 1), None)
            if pt is not None:
                terms.append(pt)
        if terms:
            per_target_accums[t_idx].append(OutputAccum(out_idx=idx, terms=tuple(terms)))

    target_accums = tuple(
        maybe_reorder_tsp(acc_list, p['la'], p['lb'], p['lc'], p['ld'], p['coplanar'])
        for p, acc_list in zip(plans, per_target_accums)
    )

    return TnUvPlan(
        n_u=n_u,
        n_v=n_v,
        n_e=n_e,
        uv_edges=uv_edges,
        u_cubes=u_cube_defs,
        u_stmts=u_stmt_defs,
        v_cubes=v_cube_defs,
        v_stmts=v_stmt_defs,
        w_cubes=w_cube_defs,
        target_accums=target_accums,
    )


# ---- Top-Level Multi-Target Kernel Execution Strategy ----------------------

def build_kernel_exec_plan(plans: list[dict]) -> KernelExecPlan:
    """Select Stage-2 / TN-UV / SIMD / Estrin strategy and build all IR plans."""
    n_targets = len(plans)
    if n_targets not in (1, 2):
        raise ValueError(f"Expected 1 or 2 target plans, got {n_targets}")
    coplanar = plans[0]['coplanar']
    h_offsets, n_acc_tot = _compute_h_offsets(plans)

    L_total_max = max(p['L_total'] for p in plans)
    max_m = max(p['max_m'] for p in plans)
    max_j = max(p['max_j'] for p in plans)

    if n_targets == 1:
        p0 = plans[0]
        union_bra_tuples = p0['nontriv_bra']
        union_bra_index = p0['bra_mono_index']
        union_ket_tuples = p0['hoisted']
        union_ket_index = p0['ket_mono_indices']
        live_bra = p0['live_bra_atoms']
        live_ket = p0['live_ket_atoms']
    else:
        union_bra_tuples = sorted(set(plans[0]['nontriv_bra']) | set(plans[1]['nontriv_bra']))
        union_bra_index = {bt: i for i, bt in enumerate(union_bra_tuples)}
        union_ket_tuples = sorted(
            set(plans[0]['hoisted']) | set(plans[1]['hoisted']),
            key=lambda t: (sum(t), t),
        )
        union_ket_index = {kt: i for i, kt in enumerate(union_ket_tuples)}
        live_bra = plans[0]['live_bra_atoms'] | plans[1]['live_bra_atoms']
        live_ket = plans[0]['live_ket_atoms'] | plans[1]['live_ket_atoms']

    pass_pqy = (not coplanar) and ('PQy' in live_ket)

    raw_rep_counts = [
        sum(
            1 for idx in p['reduced_groups']
            if p['representative_of'].get(idx) == idx and p['reduced_groups'][idx]
        )
        for p in plans
    ]
    n_reps_tot = sum(raw_rep_counts)
    ket_simd_lim = 200 if n_targets == 1 else 220

    use_ket_simd = all(r > 0 for r in raw_rep_counts) and (n_reps_tot <= ket_simd_lim)
    use_bm_cse = (n_reps_tot >= 16)
    use_estrin = not use_ket_simd

    s2: BmStage2Plan | None = None
    uv_plan: TnUvPlan | None = None
    if use_ket_simd:
        s2 = build_stage2_multi_plan(
            plans, union_ket_index, len(union_ket_tuples),
            use_bm_cse=use_bm_cse, use_estrin=False,
        )
        active_reps_by_t = [[acc.out_idx for acc in accs] for accs in s2.target_accums]
    else:
        uv_plan = build_tn_uv_hybrid_plan(plans, union_ket_index, len(union_ket_tuples))
        active_reps_by_t = [[acc.out_idx for acc in accs] for accs in uv_plan.target_accums]

    n_reps_by_t = [len(r) for r in active_reps_by_t]
    ket_ops = build_ket_monomial_dag(union_ket_tuples, union_ket_index, min_depth=use_estrin)

    return KernelExecPlan(
        coplanar=coplanar,
        h_offsets=h_offsets,
        n_acc_tot=n_acc_tot,
        L_total_max=L_total_max,
        max_m=max_m,
        max_j=max_j,
        union_bra_tuples=union_bra_tuples,
        union_bra_index=union_bra_index,
        union_ket_tuples=union_ket_tuples,
        union_ket_index=union_ket_index,
        live_bra=live_bra,
        live_ket=live_ket,
        pass_pqy=pass_pqy,
        use_ket_simd=use_ket_simd,
        use_bm_cse=use_bm_cse,
        use_estrin=use_estrin,
        s2=s2,
        uv_plan=uv_plan,
        active_reps_by_t=active_reps_by_t,
        n_reps_by_t=n_reps_by_t,
        ket_ops=ket_ops,
    )
