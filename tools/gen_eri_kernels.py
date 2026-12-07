#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Generate compact SIMD PH+MD kernels for s/p/d/f ERI shell quartets.

Implements the Pople-Hehre + McMurchie-Davidson algorithm of

    K. Ishimura & S. Nagase,
    "A new algorithm of two-electron repulsion integral calculations:
     a combination of Pople-Hehre and McMurchie-Davidson methods"
    Theor Chem Account (2008) 120:185-189.
    DOI: 10.1007/s00214-007-0295-5.

In the rotated frame the bra has `PA_x = PA_y = PB_x = PB_y = 0` and the ket
has `QC_y = QD_y = 0`. When `PQy == 0` (C_s mirror-plane parity: all 3-center
DF quartets, planar systems, and coplanar 4-center quartets), coplanar-specialized
kernels (`_coplanar`) additionally eliminate `PQy` at polynomial construction
time and skip all odd total-y-angular-momentum components identically.

Unified code-generation optimizations:
  1. Cross-component CSE over shared `(m, PQz^j, bra_monomial)` accumulators.
  2. VLSI / Brayton-McMullen Multi-Cube & 2-Literal Rectangle CSE (`BM-Cube-CSE`)
     across Stage-2 bra linear forms and ket polynomials (`n_reps >= 16`), with
     selective post-CSE Estrin balanced binary trees (`200 < n_reps <= 1080`).
  3. Operations Research Greedy + 2-Opt TSP ordering of Stage-2 outputs
     maximizing `(bra, ket)` register/L1D overlap (`n_reps >= 64`), plus Exact
     Dynamic Programming affinity block partitioning for split kernels (`3222`).
  4. Condensed-Matter Bipartite Tensor-Network (`TN-UV-Hybrid`) 4-ket `PhmdSimd`
     contraction fast-path (`n_ket_prim >= 4`) on large non-`use_ket_simd`
     single kernels (`n_reps > 200`), assembling outputs once per quartet.
  5. Crystallographic C_s mirror-plane parity (`PQy == 0`) specialized single
     and raised/lowered pair kernels + unified dispatch headers.

Every generated C++ translation unit uses portable `PhmdSimd` types and helpers
from `md_eri_simd.hpp` so both native AVX2 and `GTOINT_NATIVE=OFF` scalar /
portable-SIMD builds compile cleanly.
"""

from __future__ import annotations

from collections import defaultdict
import concurrent.futures
from itertools import product
from math import gcd
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codegen_common import wrap_translation_unit
import phmd_cse_prototype as proto
from phmd_cse_prototype import (
    CART,
    NF,
    PolyCtx,
    decompose_monomial,
    eri_component_poly,
    poly_add,
    poly_mul,
    poly_scalar_mul,
)


# ---- Helpers & Caches ------------------------------------------------------

BRA_ATOM_NAMES = ('PAz', 'PBz', 'sigma_b')
KET_ATOM_NAMES = ('QCx', 'QDx', 'QCz', 'QDz', 'sigma_k', 'PQx', 'PQy')

PRUNABLE_LOCALS = (
    'sigma_k', 'QDx', 'QDz', 'sigma_b', 'PBz', 'inv_eta', 'inv_zeta', 'PQy',
)
_DECL_RE = re.compile(r"\s*const (?:double|PhmdSimd) (\w+)\s*=")

_R_CACHE: dict[tuple[int, bool], dict] = {}
_PLAN_CACHE: dict[tuple[int, int, int, int, bool], dict] = {}


def _drop_unused_locals(text: str) -> str:
    """Remove declarations of PRUNABLE_LOCALS unread in their declaring block."""
    lines = text.split("\n")
    while True:
        code = [ln.split("//", 1)[0] for ln in lines]
        drop = None
        for i, ln in enumerate(code):
            m = _DECL_RE.match(ln)
            if not m or m.group(1) not in PRUNABLE_LOCALS:
                continue
            name = re.compile(r"\b%s\b" % m.group(1))
            depth = 0
            used = False
            for later in code[i + 1:]:
                if name.search(later):
                    used = True
                    break
                depth += later.count("{") - later.count("}")
                if depth < 0:
                    break
            if not used:
                drop = i
                break
        if drop is None:
            return "\n".join(lines)
        del lines[drop]


def _ket_mono_cxx(ket_tuple) -> str:
    atoms = []
    for i, p in enumerate(ket_tuple):
        for _ in range(p):
            atoms.append(KET_ATOM_NAMES[i])
    return "*".join(atoms)


def _bra_mono_cxx(bra_tuple) -> str:
    atoms = []
    for i, p in enumerate(bra_tuple):
        for _ in range(p):
            atoms.append(BRA_ATOM_NAMES[i])
    return "*".join(atoms)


def _format_int_coef(n: int) -> str:
    return f"{n}.0"


def _ket_mono_name(ket_index: int) -> str:
    return f"k{ket_index}"


def _ket_mono_build_expr_with(ket_tuple, ket_mono_indices, ket_name) -> str:
    for i, p in enumerate(ket_tuple):
        if p == 0:
            continue
        sub = list(ket_tuple)
        sub[i] -= 1
        sub_t = tuple(sub)
        if any(sub_t) and sub_t in ket_mono_indices:
            return f"{ket_name(ket_mono_indices[sub_t])} * {KET_ATOM_NAMES[i]}"
    return _ket_mono_cxx(ket_tuple)


def _ket_factor_expr_with(ket_factors, ket_mono_indices, ket_name) -> str:
    terms = []
    for ket_tuple in sorted(ket_factors, key=lambda t: (sum(t), t)):
        coef = ket_factors[ket_tuple]
        if coef == 0:
            continue
        if any(ket_tuple) and ket_tuple in ket_mono_indices:
            mono = ket_name(ket_mono_indices[ket_tuple])
        else:
            mono = _ket_mono_cxx(ket_tuple)
        if not mono:
            terms.append(_format_int_coef(coef))
        elif coef == 1:
            terms.append(mono)
        elif coef == -1:
            terms.append(f"-{mono}")
        else:
            terms.append(f"{_format_int_coef(coef)} * {mono}")
    if not terms:
        return "0.0"
    return " + ".join(terms).replace("+ -", "- ")


def _normalize_ket_factors(ket_factors):
    """Extract (scale, normalized_dict) with canonical sign and unit-GCD."""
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


def _r_poly_cached(L_total: int, coplanar: bool):
    key = (L_total, coplanar)
    if key in _R_CACHE:
        return _R_CACHE[key]
    ctx = PolyCtx(L_total)
    if not coplanar:
        res = proto.r_poly_all(L_total, ctx)
        _R_CACHE[key] = res
        return res

    PQx = ctx.atom('PQx')
    PQz = ctx.atom('PQz')
    rho = ctx.atom('rho')
    n2_rho = poly_scalar_mul(rho, -2)

    seeds = [None] * (L_total + 1)
    seeds[0] = ctx.boys(0)
    fac = ctx.const(1)
    for m in range(1, L_total + 1):
        fac = poly_mul(fac, n2_rho)
        seeds[m] = poly_mul(fac, ctx.boys(m))

    R = {(m, 0, 0, 0): seeds[m] for m in range(L_total + 1)}
    for t in range(L_total):
        for m in range(L_total - t):
            total = poly_mul(PQx, R[(m + 1, t, 0, 0)])
            if t > 0:
                total = poly_add(total, poly_scalar_mul(R[(m + 1, t - 1, 0, 0)], t))
            R[(m, t + 1, 0, 0)] = total

    # Coplanar PQy == 0: R^(m)_{t, u+1, 0} = u * R^(m+1)_{t, u-1, 0} (zero for odd u+1).
    for u in range(L_total):
        for t in range(L_total - u):
            for m in range(L_total - t - u):
                if u > 0 and R[(m + 1, t, u - 1, 0)]:
                    R[(m, t, u + 1, 0)] = poly_scalar_mul(R[(m + 1, t, u - 1, 0)], u)
                else:
                    R[(m, t, u + 1, 0)] = ctx.zero()

    for v in range(L_total):
        for t in range(L_total - v):
            for u in range(L_total - t - v):
                for m in range(L_total - t - u - v):
                    total = ctx.zero()
                    if R[(m + 1, t, u, v)]:
                        total = poly_mul(PQz, R[(m + 1, t, u, v)])
                    if v > 0 and R[(m + 1, t, u, v - 1)]:
                        total = poly_add(
                            total, poly_scalar_mul(R[(m + 1, t, u, v - 1)], v))
                    R[(m, t, u, v + 1)] = total

    res = {(t, u, v): R[(0, t, u, v)] for (m, t, u, v) in R if m == 0}
    _R_CACHE[key] = res
    return res


def _build_accumulator_table(la: int, lb: int, lc: int, ld: int, coplanar: bool = False):
    L_total = la + lb + lc + ld
    ctx = PolyCtx(L_total)
    R_cache = _r_poly_cached(L_total, coplanar)

    na, nb, nc, nd = len(CART[la]), len(CART[lb]), len(CART[lc]), len(CART[ld])
    polys = {}
    groups = {}
    for ia in range(na):
        lya = CART[la][ia][1]
        for ib in range(nb):
            lyb = CART[lb][ib][1]
            for ic in range(nc):
                lyc = CART[lc][ic][1]
                for id_ in range(nd):
                    lyd = CART[ld][id_][1]
                    idx = ((ia * nb + ib) * nc + ic) * nd + id_
                    if coplanar and ((lya + lyb + lyc + lyd) & 1):
                        polys[idx] = {}
                        groups[idx] = {}
                        continue
                    poly = eri_component_poly(
                        la, lb, lc, ld, ia, ib, ic, id_, R_cache, ctx)
                    polys[idx] = poly
                    g = defaultdict(lambda: defaultdict(int))
                    for mono, coef in poly.items():
                        acc_key, ket_tuple = decompose_monomial(mono, L_total)
                        g[acc_key][ket_tuple] += coef
                    cleaned = {}
                    for acc_key, km in g.items():
                        km2 = {kt: c for kt, c in km.items() if c != 0}
                        if km2:
                            cleaned[acc_key] = km2
                    groups[idx] = cleaned

    all_keys = set()
    for g in groups.values():
        all_keys.update(g.keys())
    acc_keys = sorted(all_keys)
    acc_index = {k: i for i, k in enumerate(acc_keys)}
    return {
        'ctx': ctx,
        'L_total': L_total,
        'polys': polys,
        'groups': groups,
        'acc_keys': acc_keys,
        'acc_index': acc_index,
    }


def _build_ph_cse_plan(la: int, lb: int, lc: int, ld: int, coplanar: bool = False):
    """Build the symbolic CSE structures shared by monolithic, split, and pair PH kernels."""
    cache_key = (la, lb, lc, ld, coplanar)
    if cache_key in _PLAN_CACHE:
        return _PLAN_CACHE[cache_key]

    na, nb, nc, nd = len(CART[la]), len(CART[lb]), len(CART[lc]), len(CART[ld])
    neri = na * nb * nc * nd
    L_total = la + lb + lc + ld

    tbl = _build_accumulator_table(la, lb, lc, ld, coplanar=coplanar)
    acc_keys = tbl['acc_keys']
    groups = tbl['groups']

    mj_pairs = sorted({(m, j) for (m, j, _) in acc_keys})
    max_m = max((m for (m, _, _) in acc_keys), default=0)
    max_j = max((j for (_, j, _) in acc_keys), default=0)

    bra_tuples = sorted({bt for (_, _, bt) in acc_keys})
    nontriv_bra = [bt for bt in bra_tuples if any(bt)]
    bra_mono_index = {bt: i for i, bt in enumerate(nontriv_bra)}
    acc_index = {key: i for i, key in enumerate(acc_keys)}

    reduced_groups = {}
    for idx, g in groups.items():
        rg = {}
        for acc_key, ket_factors in g.items():
            m = acc_key[0]
            div = (-2) ** m
            rf = {}
            for kt, c in ket_factors.items():
                if c == 0:
                    continue
                if c % div != 0:
                    raise RuntimeError(
                        f"Ket coef {c} not divisible by (-2)^{m} in "
                        f"{acc_key} / idx={idx}")
                rf[kt] = c // div
            if rf:
                rg[acc_key] = rf
        reduced_groups[idx] = rg

    def _canonical_signature(g):
        if not g:
            return None
        return tuple(
            (acc_key, tuple(sorted(ket_factors.items())))
            for acc_key, ket_factors in sorted(g.items())
        )

    sig_to_idxs = defaultdict(list)
    for idx in sorted(reduced_groups):
        sig_to_idxs[_canonical_signature(reduced_groups[idx])].append(idx)
    representative_of = {}
    for sig, idxs in sig_to_idxs.items():
        rep = min(idxs)
        for idx in idxs:
            representative_of[idx] = rep

    ket_tuple_counts = {}
    for g in reduced_groups.values():
        for ket_factors in g.values():
            for kt, coef in ket_factors.items():
                if coef == 0 or not any(kt):
                    continue
                ket_tuple_counts[kt] = ket_tuple_counts.get(kt, 0) + 1

    hoisted = sorted(ket_tuple_counts, key=lambda t: (sum(t), t))
    ket_mono_indices = {kt: i for i, kt in enumerate(hoisted)}

    plan = {
        'la': la, 'lb': lb, 'lc': lc, 'ld': ld,
        'coplanar': coplanar,
        'na': na, 'nb': nb, 'nc': nc, 'nd': nd,
        'neri': neri, 'L_total': L_total,
        'acc_keys': acc_keys, 'mj_pairs': mj_pairs,
        'max_m': max_m, 'max_j': max_j,
        'nontriv_bra': nontriv_bra,
        'bra_mono_index': bra_mono_index,
        'acc_index': acc_index,
        'reduced_groups': reduced_groups,
        'representative_of': representative_of,
        'hoisted': hoisted,
        'ket_mono_indices': ket_mono_indices,
    }
    _PLAN_CACHE[cache_key] = plan
    return plan


# ---- Estrin Binary Trees & Brayton-McMullen Multi-Cube CSE (Item 4) --------

def estrin_sum(terms: list[str]) -> str:
    """Balanced binary tree parenthesization of a sum of C++ term strings."""
    if not terms:
        return "0.0"
    lvl = list(terms)
    while len(lvl) > 1:
        nxt = []
        for i in range(0, len(lvl), 2):
            if i + 1 < len(lvl):
                a, b = lvl[i], lvl[i + 1]
                if b.startswith("-") and " " not in b[1:]:
                    nxt.append(f"({a} - {b[1:]})")
                elif b.startswith("-(") and b.endswith(")"):
                    nxt.append(f"({a} - {b[1:]})")
                else:
                    nxt.append(f"({a} + {b})")
            else:
                nxt.append(lvl[i])
        lvl = nxt
    res = lvl[0]
    if res.startswith("(") and res.endswith(")"):
        depth = 0
        ok = True
        for idx, ch in enumerate(res):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx + 1 < len(res):
                    ok = False
                    break
        if ok:
            res = res[1:-1]
    return res


def emit_estrin_accum(
    W, indent: str, lhs: str, terms: list[str], real_type: str, chunk_size: int = 32
):
    """Emit `lhs += sum(terms)` as a balanced binary tree without huge line blowup."""
    if not terms:
        return
    if len(terms) <= chunk_size:
        W(f"{indent}{lhs} += {estrin_sum(terms)};")
        return
    W(f"{indent}{{")
    sub_vars = []
    for ci, off in enumerate(range(0, len(terms), chunk_size)):
        vname = f"_et{ci}"
        sub_vars.append(vname)
        W(f"{indent}  const {real_type} {vname} = {estrin_sum(terms[off:off + chunk_size])};")
    W(f"{indent}  {lhs} += {estrin_sum(sub_vars)};")
    W(f"{indent}}}")


def emit_estrin_powers(
    W, indent: str, arr_name: str, base_var: str, max_p: int, real_type: str, one_expr: str
):
    """Emit arr[0..max_p] = base_var^p using Estrin's binary power tree."""
    W(f"{indent}{real_type} {arr_name}[{max_p + 1}];")
    W(f"{indent}{arr_name}[0] = {one_expr}; {arr_name}[1] = {base_var};")
    for p in range(2, max_p + 1):
        if (p & (p - 1)) == 0:
            half = p >> 1
            W(f"{indent}{arr_name}[{p}] = {arr_name}[{half}] * {arr_name}[{half}];")
        else:
            hi = 1 << (p.bit_length() - 1)
            lo = p - hi
            W(f"{indent}{arr_name}[{p}] = {arr_name}[{hi}] * {arr_name}[{lo}];")


def emit_estrin_rf(W, indent: str, max_m: int, real_type: str):
    """Emit rF[0..max_m] = (-2*rho)^m * F[m] using Estrin binary powers."""
    if max_m < 1:
        return
    W(f"{indent}{real_type} rF[{max_m + 1}];")
    W(f"{indent}rF[0] = F[0];")
    W(f"{indent}{{ const {real_type} n2r = -2.0 * rho;")
    if max_m == 1:
        W(f"{indent}  rF[1] = n2r * F[1];")
    else:
        W(f"{indent}  {real_type} npw[{max_m + 1}];")
        W(f"{indent}  npw[1] = n2r;")
        for m in range(2, max_m + 1):
            if (m & (m - 1)) == 0:
                h = m >> 1
                W(f"{indent}  npw[{m}] = npw[{h}] * npw[{h}];")
            else:
                hi = 1 << (m.bit_length() - 1)
                lo = m - hi
                W(f"{indent}  npw[{m}] = npw[{hi}] * npw[{lo}];")
        for m in range(1, max_m + 1):
            W(f"{indent}  rF[{m}] = npw[{m}] * F[{m}];")
    W(f"{indent}}}")


def emit_min_depth_ket_monomials(hoisted, ket_mono_indices, k_name):
    """Build each hoisted ket monomial k[idx] using a minimum-depth binary split."""
    depths = {}
    exprs = []
    atom_tuples = {}
    for a_i, aname in enumerate(KET_ATOM_NAMES):
        t = [0] * 7
        t[a_i] = 1
        atom_tuples[tuple(t)] = aname

    for kt in hoisted:
        idx = ket_mono_indices[kt]
        deg = sum(kt)
        if deg == 1:
            depths[kt] = 0
            exprs.append((idx, atom_tuples[kt]))
            continue
        best_depth = 999
        best_expr = None
        ranges = [range(p + 1) for p in kt]
        for sub1 in product(*ranges):
            d1 = sum(sub1)
            if d1 == 0 or d1 > deg // 2:
                continue
            sub2 = tuple(kt[j] - sub1[j] for j in range(7))
            if d1 == 1:
                n1, dp1 = atom_tuples[sub1], 0
            elif sub1 in ket_mono_indices:
                n1, dp1 = k_name(ket_mono_indices[sub1]), depths[sub1]
            else:
                continue
            d2 = deg - d1
            if d2 == 1:
                n2, dp2 = atom_tuples[sub2], 0
            elif sub2 in ket_mono_indices:
                n2, dp2 = k_name(ket_mono_indices[sub2]), depths[sub2]
            else:
                continue
            cand_d = max(dp1, dp2) + 1
            if cand_d < best_depth:
                best_depth = cand_d
                best_expr = f"{n2} * {n1}"
                if cand_d == 1:
                    break
        if best_expr is None:
            best_expr = _ket_mono_build_expr_with(kt, ket_mono_indices, k_name)
            best_depth = deg - 1
        depths[kt] = best_depth
        exprs.append((idx, best_expr))
    return exprs


def brayton_mcmullen_extract(
    expr_dicts: list[dict[int, int]], next_var_start: int, max_passes: int = 6
):
    """SIS/ABC-style Brayton-McMullen 2-literal cube rectangle extraction."""
    cur_exprs = [dict(d) for d in expr_dicts]
    extracted = []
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

        # Deterministic ordering across Python runs regardless of hash seed.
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


def format_expr_dict(
    d: dict[int, int], var_name_fn, use_estrin: bool, const_slot: int | None = None
) -> str:
    """Format `{var_id: int_coef}` placing any constant slot last so `Real` leads."""
    terms = []
    keys = sorted(
        d.keys(),
        key=(lambda v: (v == const_slot, v)) if const_slot is not None else None,
    )
    for vid in keys:
        c = d[vid]
        if c == 0:
            continue
        vn = var_name_fn(vid)
        if not vn:
            terms.append(f"{float(c):.1f}")
        elif c == 1:
            terms.append(vn)
        elif c == -1:
            terms.append(f"-{vn}")
        else:
            terms.append(f"{float(c):.1f} * {vn}")
    if not terms:
        return "0.0"
    if use_estrin:
        return estrin_sum(terms)
    return " + ".join(terms).replace("+ -", "- ")


def _extract_raw_rep_buckets(plan, ket_mono_indices):
    """Return `[(idx, [(gg, b_norm, k_norm), ...]), ...]` for non-empty reps."""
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
            scale, normed = _normalize_ket_factors(g[acc_key])
            if scale != 0:
                buckets[tuple(sorted(normed.items()))].append((scale, acc_index[acc_key]))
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


def _factor_bra_side(raw_rep_buckets, n_h: int, use_estrin: bool, h_arr="h", hc_arr="hc", hb_arr="hb"):
    bra_usage = defaultdict(int)
    for _, rb in raw_rep_buckets:
        for _, b_norm, _ in rb:
            if len(b_norm) >= 2:
                bra_usage[b_norm] += 1

    hoisted_bra_keys = [bn for bn, cnt in sorted(bra_usage.items()) if cnt >= 2]
    hoisted_bra_id = {bn: i for i, bn in enumerate(hoisted_bra_keys)}
    single_bra_keys = [bn for bn, cnt in sorted(bra_usage.items()) if cnt == 1]
    all_bra_dicts = [dict(bn) for bn in hoisted_bra_keys] + [dict(bn) for bn in single_bra_keys]
    bra_cubes, rewritten_bra = brayton_mcmullen_extract(all_bra_dicts, next_var_start=n_h)
    rewritten_hoisted = rewritten_bra[:len(hoisted_bra_keys)]
    single_rewritten_map = {
        bn: rewritten_bra[len(hoisted_bra_keys) + i]
        for i, bn in enumerate(single_bra_keys)
    }

    def b_var(vid: int) -> str:
        return f"{h_arr}[{vid}]" if vid < n_h else f"{hc_arr}[{vid - n_h}]"

    cube_stmts = [
        (new_v - n_h, format_expr_dict({v1: u1, v2: u2}, b_var, False))
        for new_v, (v1, u1, v2, u2) in bra_cubes
    ]
    hoist_stmts = [
        (uid, format_expr_dict(d, b_var, use_estrin))
        for uid, d in enumerate(rewritten_hoisted)
    ]
    return cube_stmts, hoist_stmts, hoisted_bra_id, single_rewritten_map, b_var, hb_arr


def _factor_ket_side(raw_bucket_lists, n_k: int, use_estrin: bool, k_arr="k", kc_arr="kc", kh_arr="kh"):
    ket_usage = defaultdict(int)
    for raw_rep_buckets in raw_bucket_lists:
        for _, rb in raw_rep_buckets:
            for _, _, k_norm in rb:
                if len(k_norm) >= 2 or (
                    len(k_norm) == 1 and k_norm[0][0] != 0 and abs(k_norm[0][1]) != 1
                ):
                    ket_usage[k_norm] += 1

    hoisted_ket_keys = [kn for kn, cnt in sorted(ket_usage.items()) if cnt >= 2]
    hoisted_ket_id = {kn: i for i, kn in enumerate(hoisted_ket_keys)}
    single_ket_keys = [kn for kn, cnt in sorted(ket_usage.items()) if cnt == 1]
    all_ket_dicts = [dict(kn) for kn in hoisted_ket_keys] + [dict(kn) for kn in single_ket_keys]
    ket_cubes, rewritten_ket = brayton_mcmullen_extract(all_ket_dicts, next_var_start=n_k + 1)
    rewritten_hoisted = rewritten_ket[:len(hoisted_ket_keys)]
    single_rewritten_map = {
        kn: rewritten_ket[len(hoisted_ket_keys) + i]
        for i, kn in enumerate(single_ket_keys)
    }

    def k_var(vid: int) -> str:
        if vid == 0:
            return ""
        if vid <= n_k:
            return f"{k_arr}[{vid - 1}]"
        return f"{kc_arr}[{vid - (n_k + 1)}]"

    cube_stmts = [
        (new_v - (n_k + 1), format_expr_dict({v1: u1, v2: u2}, k_var, False, const_slot=0))
        for new_v, (v1, u1, v2, u2) in ket_cubes
    ]
    hoist_stmts = [
        (vid, format_expr_dict(d, k_var, use_estrin, const_slot=0))
        for vid, d in enumerate(rewritten_hoisted)
    ]
    return cube_stmts, hoist_stmts, hoisted_ket_id, single_rewritten_map, k_var, kh_arr


def _assemble_bm_rep_terms(
    raw_rep_buckets,
    h_arr: str,
    hb_arr: str,
    hoisted_bra_id,
    single_bra_map,
    b_var,
    k_arr: str,
    kh_arr: str,
    hoisted_ket_id,
    single_ket_map,
    k_var,
    use_estrin: bool,
):
    rep_terms = []
    for idx, rb in raw_rep_buckets:
        terms = []
        for gg, b_norm, k_norm in rb:
            if len(b_norm) == 1:
                b_expr = f"{h_arr}[{b_norm[0][0]}]"
                b_multi = False
            elif b_norm in hoisted_bra_id:
                b_expr = f"{hb_arr}[{hoisted_bra_id[b_norm]}]"
                b_multi = False
            else:
                d = single_bra_map[b_norm]
                b_expr = format_expr_dict(d, b_var, use_estrin)
                b_multi = len(d) > 1

            if k_norm == ((0, 1),):
                if gg == 1:
                    terms.append(b_expr)
                elif gg == -1:
                    terms.append(f"-({b_expr})" if b_multi else f"-{b_expr}")
                else:
                    bs = f"({b_expr})" if b_multi else b_expr
                    terms.append(f"{float(gg):.1f} * {bs}")
                continue

            if len(k_norm) == 1 and k_norm[0][0] != 0 and k_norm[0][1] == 1:
                k_expr = f"{k_arr}[{k_norm[0][0] - 1}]"
                k_multi = False
            elif k_norm in hoisted_ket_id:
                k_expr = f"{kh_arr}[{hoisted_ket_id[k_norm]}]"
                k_multi = False
            else:
                d = single_ket_map.get(k_norm, dict(k_norm))
                k_expr = format_expr_dict(d, k_var, use_estrin, const_slot=0)
                k_multi = len(d) > 1

            bs = f"({b_expr})" if b_multi else b_expr
            ks = f"({k_expr})" if k_multi else k_expr
            if gg == 1:
                terms.append(f"{bs} * {ks}")
            elif gg == -1:
                terms.append(f"-({bs} * {ks})")
            else:
                terms.append(f"{float(gg):.1f} * ({bs} * {ks})")
        if terms:
            rep_terms.append((idx, terms))
    return rep_terms


def _collect_stage2_rep_terms(plan, ket_mono_indices, h_name, k_name):
    """Collect plain (un-factored) `[(rep_idx, [term_expr, ...]), ...]`."""
    reduced_groups = plan['reduced_groups']
    representative_of = plan['representative_of']
    acc_index = plan['acc_index']
    rep_terms = []

    for idx in sorted(reduced_groups.keys()):
        if representative_of.get(idx) != idx:
            continue
        g = reduced_groups[idx]
        if not g:
            continue

        buckets = defaultdict(list)
        for acc_key in sorted(g.keys()):
            scale, normed = _normalize_ket_factors(g[acc_key])
            if scale == 0:
                continue
            sig = tuple(sorted(normed.items()))
            buckets[sig].append((scale, acc_key))
        if not buckets:
            continue

        terms = []
        for sig, items in sorted(buckets.items(), key=lambda kv: (len(kv[0]), kv[0])):
            sum_parts = []
            for scale, acc_key in items:
                h = h_name(acc_index[acc_key])
                if scale == 1:
                    sum_parts.append(h)
                elif scale == -1:
                    sum_parts.append(f"-{h}")
                else:
                    sum_parts.append(f"{scale}.0 * {h}")
            h_expr = " + ".join(sum_parts).replace("+ -", "- ")
            multi = len(sum_parts) > 1
            poly_dict = dict(sig)
            poly_expr = _ket_factor_expr_with(poly_dict, ket_mono_indices, k_name)
            if poly_expr == "0.0":
                continue
            if poly_expr == "1.0":
                terms.append(h_expr)
                continue
            if poly_expr == "-1.0":
                terms.append(f"-({h_expr})" if multi else f"-{h_expr}")
                continue
            poly_multi = (" + " in poly_expr) or (" - " in poly_expr)
            h_side = f"({h_expr})" if multi else h_expr
            p_side = f"({poly_expr})" if poly_multi else poly_expr
            terms.append(f"{h_side} * {p_side}")

        if terms:
            rep_terms.append((idx, terms))

    return rep_terms


def build_stage2_single_plan(plan, use_bm_cse: bool, use_estrin: bool):
    ket_mono_indices = plan['ket_mono_indices']
    if not use_bm_cse:
        rep_terms = _collect_stage2_rep_terms(
            plan, ket_mono_indices, lambda i: f"h[{i}]", lambda i: f"k[{i}]")
        return {
            'use_bm_cse': False,
            'use_estrin': use_estrin,
            'bra_cubes': [],
            'bra_hoist': [],
            'ket_cubes': [],
            'ket_hoist': [],
            'rep_terms': rep_terms,
        }

    n_h = len(plan['acc_keys'])
    n_k = len(plan['hoisted'])
    raw_rb = _extract_raw_rep_buckets(plan, ket_mono_indices)
    bra_cubes, bra_hoist, h_bra_id, s_bra_map, b_var, hb_arr = _factor_bra_side(
        raw_rb, n_h, use_estrin, h_arr="h", hc_arr="hc", hb_arr="hb")
    ket_cubes, ket_hoist, h_ket_id, s_ket_map, k_var, kh_arr = _factor_ket_side(
        [raw_rb], n_k, use_estrin, k_arr="k", kc_arr="kc", kh_arr="kh")
    rep_terms = _assemble_bm_rep_terms(
        raw_rb, "h", hb_arr, h_bra_id, s_bra_map, b_var,
        "k", kh_arr, h_ket_id, s_ket_map, k_var, use_estrin)
    return {
        'use_bm_cse': True,
        'use_estrin': use_estrin,
        'bra_cubes': bra_cubes,
        'bra_hoist': bra_hoist,
        'ket_cubes': ket_cubes,
        'ket_hoist': ket_hoist,
        'rep_terms': rep_terms,
    }


def build_stage2_pair_plan(
    plan1, plan2, union_ket_index, n_union_ket: int, use_bm_cse: bool, use_estrin: bool
):
    if not use_bm_cse:
        r1 = _collect_stage2_rep_terms(
            plan1, union_ket_index, lambda i: f"h1[{i}]", lambda i: f"k[{i}]")
        r2 = _collect_stage2_rep_terms(
            plan2, union_ket_index, lambda i: f"h2[{i}]", lambda i: f"k[{i}]")
        return {
            'use_bm_cse': False,
            'use_estrin': use_estrin,
            'bra_cubes_1': [], 'bra_hoist_1': [],
            'bra_cubes_2': [], 'bra_hoist_2': [],
            'ket_cubes': [], 'ket_hoist': [],
            'rep_terms_1': r1, 'rep_terms_2': r2,
        }

    raw1 = _extract_raw_rep_buckets(plan1, union_ket_index)
    raw2 = _extract_raw_rep_buckets(plan2, union_ket_index)
    bc1, bh1, hbid1, sbmap1, bvar1, hbarr1 = _factor_bra_side(
        raw1, len(plan1['acc_keys']), use_estrin, h_arr="h1", hc_arr="hc1", hb_arr="hb1")
    bc2, bh2, hbid2, sbmap2, bvar2, hbarr2 = _factor_bra_side(
        raw2, len(plan2['acc_keys']), use_estrin, h_arr="h2", hc_arr="hc2", hb_arr="hb2")
    kc, kh, hkid, skmap, kvar, kharr = _factor_ket_side(
        [raw1, raw2], n_union_ket, use_estrin, k_arr="k", kc_arr="kc", kh_arr="kh")
    r1 = _assemble_bm_rep_terms(
        raw1, "h1", hbarr1, hbid1, sbmap1, bvar1,
        "k", kharr, hkid, skmap, kvar, use_estrin)
    r2 = _assemble_bm_rep_terms(
        raw2, "h2", hbarr2, hbid2, sbmap2, bvar2,
        "k", kharr, hkid, skmap, kvar, use_estrin)
    return {
        'use_bm_cse': True,
        'use_estrin': use_estrin,
        'bra_cubes_1': bc1, 'bra_hoist_1': bh1,
        'bra_cubes_2': bc2, 'bra_hoist_2': bh2,
        'ket_cubes': kc, 'ket_hoist': kh,
        'rep_terms_1': r1, 'rep_terms_2': r2,
    }


# ---- Greedy + 2-Opt TSP Ordering & Exact DP Affinity Split (Item 8-C) -------

_STAGE2_VAR_RE = re.compile(r"\b(h1|h2|hc1|hc2|hb1|hb2|h|hc|hb|k|kc|kh|w|wc)\[(\d+)\]")


def extract_stage2_var_masks(rep_terms):
    """Map referenced Stage-2 array slots in `rep_terms` to `(bra_mask, ket_mask)`."""
    bra_map: dict[tuple[str, int], int] = {}
    ket_map: dict[tuple[str, int], int] = {}
    masks = []
    for _, terms in rep_terms:
        joined = " ".join(terms)
        bm = 0
        km = 0
        for m in _STAGE2_VAR_RE.finditer(joined):
            arr = m.group(1)
            slot = int(m.group(2))
            key = (arr, slot)
            if arr[0] in ("h", "w"):
                bit = bra_map.setdefault(key, len(bra_map))
                bm |= 1 << bit
            else:
                bit = ket_map.setdefault(key, len(ket_map))
                km |= 1 << bit
        masks.append((bm, km))
    return masks


def solve_tsp_greedy_2opt(masks) -> list[int]:
    """Multi-start Greedy Nearest-Neighbor + 2-Opt Local Search maximizing overlap."""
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


def maybe_reorder_tsp(rep_terms, la: int, lb: int, lc: int, ld: int, coplanar: bool):
    """Apply TSP + 2-opt ordering when `len(rep_terms) >= 64` (skipping general 3221)."""
    if len(rep_terms) < 64:
        return rep_terms
    if not coplanar and (la, lb, lc, ld) == (3, 2, 2, 1):
        return rep_terms
    masks = extract_stage2_var_masks(rep_terms)
    order = solve_tsp_greedy_2opt(masks)
    return [rep_terms[u] for u in order]


def partition_tour_dp_affinity(tour: list[int], masks, n_blocks: int) -> list[list[int]]:
    """Exact DP partitioning of `tour` into `n_blocks` contiguous affinity blocks."""
    n = len(tour)
    if n_blocks <= 1 or n == 0:
        return [list(tour)] + [[] for _ in range(max(0, n_blocks - 1))]
    avg = n / n_blocks
    min_sz = max(1, int(avg * 0.65))
    max_sz = max(min_sz + 1, int(avg * 1.35) + 2)
    ordered_masks = [masks[u] for u in tour]

    INF = 10**15
    dp = [[INF] * (n + 1) for _ in range(n_blocks + 1)]
    parent = [[-1] * (n + 1) for _ in range(n_blocks + 1)]
    dp[0][0] = 0

    for b in range(1, n_blocks + 1):
        lo_end = b * min_sz
        hi_end = min(n, b * max_sz)
        for end in range(lo_end, hi_end + 1):
            uh = 0
            uk = 0
            best_val = INF
            best_prv = -1
            for start in range(end - 1, max(-1, end - max_sz - 1), -1):
                hm, km = ordered_masks[start]
                uh |= hm
                uk |= km
                if (end - start) < min_sz:
                    continue
                prev_cost = dp[b - 1][start]
                if prev_cost == INF:
                    continue
                cand = prev_cost + uh.bit_count() + uk.bit_count()
                if cand < best_val:
                    best_val = cand
                    best_prv = start
            dp[b][end] = best_val
            parent[b][end] = best_prv

    if dp[n_blocks][n] >= INF:
        # Fallback to balanced contiguous slices along the TSP tour.
        return [tour[(b * n) // n_blocks:((b + 1) * n) // n_blocks] for b in range(n_blocks)]

    blocks = []
    cur = n
    for b in range(n_blocks, 0, -1):
        prv = parent[b][cur]
        blocks.append(tour[prv:cur])
        cur = prv
    blocks.reverse()
    return blocks


# ---- Bipartite Tensor Network `TN-UV-Hybrid` Fast-Path (Item 3-A) -----------

def build_tn_uv_hybrid_plan(plan):
    """Build exact integer bipartite `(U, V)` tensor-network plan for 4-ket SIMD."""
    reduced_groups = plan['reduced_groups']
    representative_of = plan['representative_of']
    acc_index = plan['acc_index']
    ket_mono_indices = plan['ket_mono_indices']
    n_h = len(plan['acc_keys'])
    n_k1 = 1 + len(plan['hoisted'])

    active_reps = [
        idx for idx in sorted(reduced_groups.keys())
        if representative_of.get(idx) == idx and reduced_groups[idx]
    ]

    bra_form_map: dict[tuple, int] = {}
    ket_poly_map: dict[tuple, int] = {}
    uv_edge_map: dict[tuple[int, int], int] = {}
    out_uv_dicts = []
    out_rep_ids = []

    for idx in active_reps:
        g = reduced_groups[idx]
        buckets = defaultdict(list)
        for acc_key in sorted(g.keys()):
            scale, normed = _normalize_ket_factors(g[acc_key])
            if scale != 0:
                buckets[tuple(sorted(normed.items()))].append((scale, acc_index[acc_key]))
        row_edges = defaultdict(int)
        for k_sig, b_items in sorted(buckets.items(), key=lambda kv: (len(kv[0]), kv[0])):
            gg = 0
            for sc, _ in b_items:
                gg = gcd(gg, abs(sc))
            if b_items[0][0] < 0:
                gg = -gg
            b_norm = tuple((hi, sc // gg) for sc, hi in b_items)
            u_id = bra_form_map.setdefault(b_norm, len(bra_form_map))

            k_terms = tuple(
                (((ket_mono_indices[kt] + 1) if any(kt) else 0), int(c))
                for kt, c in k_sig
            )
            v_id = ket_poly_map.setdefault(k_terms, len(ket_poly_map))
            e_id = uv_edge_map.setdefault((u_id, v_id), len(uv_edge_map))
            row_edges[e_id] += gg

        cleaned_row = {e: sc for e, sc in sorted(row_edges.items()) if sc != 0}
        if cleaned_row:
            out_rep_ids.append(idx)
            out_uv_dicts.append(cleaned_row)

    bra_dicts = [None] * len(bra_form_map)
    for bf, uid in bra_form_map.items():
        bra_dicts[uid] = dict(bf)
    ket_dicts = [None] * len(ket_poly_map)
    for kp, vid in ket_poly_map.items():
        ket_dicts[vid] = dict(kp)
    uv_edges = [None] * len(uv_edge_map)
    for uv, eid in uv_edge_map.items():
        uv_edges[eid] = uv

    # Apply Brayton-McMullen 2-literal cube extraction inside U, V, and Out!
    u_cubes, u_rewritten = brayton_mcmullen_extract(bra_dicts, next_var_start=n_h)
    v_cubes, v_rewritten = brayton_mcmullen_extract(ket_dicts, next_var_start=n_k1)
    n_e = len(uv_edges)
    w_cubes, w_rewritten = brayton_mcmullen_extract(out_uv_dicts, next_var_start=n_e)

    u_var = lambda vid: f"h[{vid}]" if vid < n_h else f"uc[{vid - n_h}]"
    v_var = lambda vid: f"k1[{vid}]" if vid < n_k1 else f"vc[{vid - n_k1}]"
    w_var = lambda vid: f"w[{vid}]" if vid < n_e else f"wc[{vid - n_e}]"

    u_cube_stmts = [
        (nv - n_h, format_expr_dict({v1: c1, v2: c2}, u_var, False))
        for nv, (v1, c1, v2, c2) in u_cubes
    ]
    u_stmts = [(uid, format_expr_dict(d, u_var, False)) for uid, d in enumerate(u_rewritten)]

    v_cube_stmts = [
        (nv - n_k1, format_expr_dict({v1: c1, v2: c2}, v_var, False))
        for nv, (v1, c1, v2, c2) in v_cubes
    ]
    v_stmts = [(vid, format_expr_dict(d, v_var, False)) for vid, d in enumerate(v_rewritten)]

    w_cube_stmts = [
        (nv - n_e, format_expr_dict({v1: c1, v2: c2}, w_var, False))
        for nv, (v1, c1, v2, c2) in w_cubes
    ]
    out_rep_terms = []
    for idx, d in zip(out_rep_ids, w_rewritten):
        terms = []
        for vid in sorted(d.keys()):
            c = d[vid]
            if c == 0:
                continue
            vn = w_var(vid)
            if c == 1:
                terms.append(vn)
            elif c == -1:
                terms.append(f"-{vn}")
            else:
                terms.append(f"{float(c):.1f} * {vn}")
        if terms:
            out_rep_terms.append((idx, terms))

    out_rep_terms = maybe_reorder_tsp(
        out_rep_terms,
        plan['la'], plan['lb'], plan['lc'], plan['ld'], plan['coplanar'],
    )

    return {
        'n_u': len(u_stmts),
        'n_v': len(v_stmts),
        'n_e': n_e,
        'uv_edges': uv_edges,
        'u_cubes': u_cube_stmts,
        'u_stmts': u_stmts,
        'v_cubes': v_cube_stmts,
        'v_stmts': v_stmts,
        'w_cubes': w_cube_stmts,
        'out_rep_terms': out_rep_terms,
    }


def _emit_bm_prep_blocks(
    W,
    fn_prefix: str,
    in_name: str,
    cube_name: str,
    hoist_name: str,
    cubes,
    hoists,
    chunk: int = 512,
):
    """Emit BM-CSE prep helper(s), chunked to <= `chunk` statements per function."""
    if len(cubes) + len(hoists) <= chunk:
        W(f"PHMD_NOINLINE static void {fn_prefix}("
          f"const double* __restrict__ {in_name}, "
          f"double* __restrict__ {cube_name}, "
          f"double* __restrict__ {hoist_name})")
        W("{")
        W(f"    (void){in_name}; (void){cube_name}; (void){hoist_name};")
        for cid, expr in cubes:
            W(f"    {cube_name}[{cid}] = {expr};")
        for uid, expr in hoists:
            W(f"    {hoist_name}[{uid}] = {expr};")
        W("}")
        W("")
        return

    n_c = (len(cubes) + chunk - 1) // chunk
    for b in range(n_c):
        W(f"PHMD_NOINLINE static void {fn_prefix}_c{b}("
          f"const double* __restrict__ {in_name}, double* __restrict__ {cube_name})")
        W("{")
        W(f"    (void){in_name}; (void){cube_name};")
        for cid, expr in cubes[b * chunk:(b + 1) * chunk]:
            W(f"    {cube_name}[{cid}] = {expr};")
        W("}")
        W("")

    n_h = (len(hoists) + chunk - 1) // chunk
    for b in range(n_h):
        W(f"PHMD_NOINLINE static void {fn_prefix}_h{b}("
          f"const double* __restrict__ {in_name}, "
          f"const double* __restrict__ {cube_name}, "
          f"double* __restrict__ {hoist_name})")
        W("{")
        W(f"    (void){in_name}; (void){cube_name}; (void){hoist_name};")
        for uid, expr in hoists[b * chunk:(b + 1) * chunk]:
            W(f"    {hoist_name}[{uid}] = {expr};")
        W("}")
        W("")

    W(f"static inline void {fn_prefix}("
      f"const double* __restrict__ {in_name}, "
      f"double* __restrict__ {cube_name}, "
      f"double* __restrict__ {hoist_name})")
    W("{")
    W(f"    (void){in_name}; (void){cube_name}; (void){hoist_name};")
    for b in range(n_c):
        W(f"    {fn_prefix}_c{b}({in_name}, {cube_name});")
    for b in range(n_h):
        W(f"    {fn_prefix}_h{b}({in_name}, {cube_name}, {hoist_name});")
    W("}")
    W("")


def _emit_tn_uv_hybrid_helpers(W, sfx: str, plan, uv_plan):
    """Emit portable `PhmdSimd` helpers for the `TN-UV-Hybrid` `n_ket_prim >= 4` fast-path."""
    coplanar = plan['coplanar']
    L_total = plan['L_total']
    max_m = plan['max_m']
    max_j = plan['max_j']
    nontriv_bra = plan['nontriv_bra']
    bra_mono_index = plan['bra_mono_index']
    mj_pairs = plan['mj_pairs']
    acc_keys = plan['acc_keys']
    acc_index = plan['acc_index']
    hoisted = plan['hoisted']
    ket_mono_indices = plan['ket_mono_indices']

    n_acc = len(acc_keys)
    n_k1 = 1 + len(hoisted)
    uv_edges = uv_plan['uv_edges']
    n_u = uv_plan['n_u']
    n_v = uv_plan['n_v']
    n_e = uv_plan['n_e']

    W(f"alignas(64) static constexpr uint16_t kHybEdgeU_{sfx}[{n_e}] = {{")
    for off in range(0, n_e, 24):
        W("    " + ", ".join(str(u) for u, _ in uv_edges[off:off + 24]) + ",")
    W("};")
    W(f"alignas(64) static constexpr uint16_t kHybEdgeV_{sfx}[{n_e}] = {{")
    for off in range(0, n_e, 24):
        W("    " + ", ".join(str(v) for _, v in uv_edges[off:off + 24]) + ",")
    W("};")
    W("")

    # Bra U evaluator (PhmdSimd), chunked into <= 512 statements per helper.
    u_stmts = uv_plan['u_stmts']
    u_cubes = uv_plan['u_cubes']
    u_chunk = 512
    if len(u_cubes) <= u_chunk and len(u_stmts) <= u_chunk:
        W(f"PHMD_NOINLINE static void eval_U_simd_{sfx}("
          "const PhmdSimd* __restrict__ h, PhmdSimd* __restrict__ u)")
        W("{")
        W("    (void)h; (void)u;")
        if u_cubes:
            if len(u_cubes) > 128:
                W(f"    PhmdSimd* __restrict__ uc = phmd_tn_scratch().uv_cube_buf({len(u_cubes)});")
            else:
                W(f"    PhmdSimd uc[{len(u_cubes)}];")
            for cid, expr in u_cubes:
                W(f"    uc[{cid}] = {expr};")
        for uid, expr in u_stmts:
            W(f"    u[{uid}] = {expr};")
        W("}")
        W("")
    else:
        if u_cubes:
            n_uc_blks = (len(u_cubes) + u_chunk - 1) // u_chunk
            for cb in range(n_uc_blks):
                sub_uc = u_cubes[cb * u_chunk:(cb + 1) * u_chunk]
                W(f"PHMD_NOINLINE static void prep_uc_simd_{sfx}_b{cb}("
                  "const PhmdSimd* __restrict__ h, PhmdSimd* __restrict__ uc)")
                W("{")
                W("    (void)h; (void)uc;")
                for cid, expr in sub_uc:
                    W(f"    uc[{cid}] = {expr};")
                W("}")
                W("")
        n_u_blks = (len(u_stmts) + u_chunk - 1) // u_chunk
        for ub in range(n_u_blks):
            sub_u = u_stmts[ub * u_chunk:(ub + 1) * u_chunk]
            uc_param = ", const PhmdSimd* __restrict__ uc" if u_cubes else ""
            W(f"PHMD_NOINLINE static void eval_U_simd_{sfx}_b{ub}("
              f"const PhmdSimd* __restrict__ h{uc_param}, PhmdSimd* __restrict__ u)")
            W("{")
            W("    (void)h; (void)u;")
            if u_cubes:
                W("    (void)uc;")
            for uid, expr in sub_u:
                W(f"    u[{uid}] = {expr};")
            W("}")
            W("")
        W(f"static inline void eval_U_simd_{sfx}("
          "const PhmdSimd* __restrict__ h, PhmdSimd* __restrict__ u)")
        W("{")
        if u_cubes:
            W(f"    PhmdSimd* __restrict__ uc = phmd_tn_scratch().uv_cube_buf({len(u_cubes)});")
            for cb in range(n_uc_blks):
                W(f"    prep_uc_simd_{sfx}_b{cb}(h, uc);")
            for ub in range(n_u_blks):
                W(f"    eval_U_simd_{sfx}_b{ub}(h, uc, u);")
        else:
            for ub in range(n_u_blks):
                W(f"    eval_U_simd_{sfx}_b{ub}(h, u);")
        W("}")
        W("")

    # Ket V evaluator (PhmdSimd), chunked into <= 512 statements per helper for fast compile.
    v_stmts = uv_plan['v_stmts']
    v_cubes = uv_plan['v_cubes']
    v_chunk = 512
    if len(v_cubes) <= v_chunk and len(v_stmts) <= v_chunk:
        W(f"PHMD_NOINLINE static void eval_V_simd_{sfx}("
          "const PhmdSimd* __restrict__ k1, PhmdSimd* __restrict__ v)")
        W("{")
        W("    (void)k1; (void)v;")
        if v_cubes:
            if len(v_cubes) > 128:
                W(f"    PhmdSimd* __restrict__ vc = phmd_tn_scratch().uv_cube_buf({len(v_cubes)});")
            else:
                W(f"    PhmdSimd vc[{len(v_cubes)}];")
            for cid, expr in v_cubes:
                W(f"    vc[{cid}] = {expr};")
        for vid, expr in v_stmts:
            W(f"    v[{vid}] = {expr};")
        W("}")
        W("")
    else:
        if v_cubes:
            n_vc_blks = (len(v_cubes) + v_chunk - 1) // v_chunk
            for cb in range(n_vc_blks):
                sub_vc = v_cubes[cb * v_chunk:(cb + 1) * v_chunk]
                W(f"PHMD_NOINLINE static void prep_vc_simd_{sfx}_b{cb}("
                  "const PhmdSimd* __restrict__ k1, PhmdSimd* __restrict__ vc)")
                W("{")
                W("    (void)k1; (void)vc;")
                for cid, expr in sub_vc:
                    W(f"    vc[{cid}] = {expr};")
                W("}")
                W("")
        n_v_blks = (len(v_stmts) + v_chunk - 1) // v_chunk
        for vb in range(n_v_blks):
            sub_v = v_stmts[vb * v_chunk:(vb + 1) * v_chunk]
            vc_param = ", const PhmdSimd* __restrict__ vc" if v_cubes else ""
            W(f"PHMD_NOINLINE static void eval_V_simd_{sfx}_b{vb}("
              f"const PhmdSimd* __restrict__ k1{vc_param}, PhmdSimd* __restrict__ v)")
            W("{")
            W("    (void)k1; (void)v;")
            if v_cubes:
                W("    (void)vc;")
            for vid, expr in sub_v:
                W(f"    v[{vid}] = {expr};")
            W("}")
            W("")
        W(f"static inline void eval_V_simd_{sfx}("
          "const PhmdSimd* __restrict__ k1, PhmdSimd* __restrict__ v)")
        W("{")
        if v_cubes:
            W(f"    PhmdSimd* __restrict__ vc = phmd_tn_scratch().uv_cube_buf({len(v_cubes)});")
            for cb in range(n_vc_blks):
                W(f"    prep_vc_simd_{sfx}_b{cb}(k1, vc);")
            for vb in range(n_v_blks):
                W(f"    eval_V_simd_{sfx}_b{vb}(k1, vc, v);")
        else:
            for vb in range(n_v_blks):
                W(f"    eval_V_simd_{sfx}_b{vb}(k1, v);")
        W("}")
        W("")

    # 4-ket PhmdSimd step accumulating into vw[n_e]
    W(f"PHMD_NOINLINE static void eval_ket4_uv_{sfx}(")
    W("    const PhmdSimdPairD& kp,")
    W("    const PrimPairD* __restrict__ bra_prims, int n_bra_prim,")
    if coplanar:
        W("    double rij, double ikx, double ikz, double klx, double klz,")
    else:
        W("    double rij, double ikx, double ikz, double klx, double klz,")
        W("    double PQy_s, double PQy2_s,")
    W("    const PhmdCoreParams& core,")
    W("    PhmdSimd* __restrict__ vw)")
    W("{")
    if not coplanar:
        W("    (void)PQy_s;")
    W("    const PhmdSimd eta      = kp.zeta;")
    W("    const PhmdSimd inv_eta  = kp.inv_zeta;")
    W("    const PhmdSimd sigma_k  = 0.5 * inv_eta;")
    W("    const PhmdSimd w        = kp.exj_over_zeta;")
    W("    const PhmdSimd QCx      = w * klx;")
    W("    const PhmdSimd QCz      = w * klz;")
    W("    const PhmdSimd QDx      = QCx - klx;")
    W("    const PhmdSimd QDz      = QCz - klz;")
    W("    const PhmdSimd Qx       = ikx + QCx;")
    W("    const PhmdSimd Qz       = ikz + QCz;")
    W("    const PhmdSimd PQx      = -Qx;")
    if coplanar:
        W("    const PhmdSimd PQxy2    = PQx * PQx;")
    else:
        W("    const PhmdSimd PQy      = phmd_broadcast(PQy_s);")
        W("    const PhmdSimd PQxy2    = PQx * PQx + PQy2_s;")
    W("    const PhmdSimd ket_pf   = kTwoPi52 * kp.scale_norm_over_zeta;")
    W(f"    PhmdSimd k1[{n_k1}];")
    W("    k1[0] = phmd_broadcast(1.0);")
    for kt in hoisted:
        idx = ket_mono_indices[kt]
        expr = _ket_mono_build_expr_with(kt, ket_mono_indices, lambda s: f"k1[{s + 1}]")
        W(f"    k1[{idx + 1}] = {expr};")
    W(f"    PhmdSimd h[{n_acc}] = {{}};")
    W("    for (int ibra = 0; ibra < n_bra_prim; ++ibra) {")
    W("      const auto& bp        = bra_prims[ibra];")
    W("      const double zeta     = bp.zeta;")
    W("      const double inv_zeta = bp.inv_zeta;")
    W("      const double sigma_b  = 0.5 * inv_zeta;")
    W("      const double PAz      = bp.exj_over_zeta * rij;")
    W("      const double PBz      = PAz - rij;")
    W("      const PhmdSimd ze         = zeta + eta;")
    W("      const PhmdSimd inv_ze     = 1.0 / ze;")
    W("      const PhmdSimd rho        = (zeta * eta) * inv_ze;")
    W("      const PhmdSimd inv_sqrtze = phmd_sqrt(inv_ze);")
    W("      const PhmdSimd PQz        = PAz - Qz;")
    W("      const PhmdSimd T          = rho * (PQxy2 + PQz * PQz);")
    W(f"      PhmdSimd F[{L_total + 1}];")
    W(f"      boys_func_maybe_lr_phmd(T, rho, {L_total}, F, core);")
    W("      const PhmdSimd pf         = (ket_pf * bp.scale_norm_over_zeta) * inv_sqrtze;")
    if max_m >= 1:
        W(f"      PhmdSimd rF[{max_m + 1}];")
        W("      rF[0] = F[0];")
        W("      { const PhmdSimd n2r = -2.0 * rho; PhmdSimd fac = n2r;")
        W("        rF[1] = fac * F[1];")
        for m in range(2, max_m + 1):
            W(f"        fac *= n2r; rF[{m}] = fac * F[{m}];")
        W("      }")
    if max_j >= 2:
        W(f"      PhmdSimd pqzp[{max_j + 1}];")
        W("      pqzp[0] = phmd_broadcast(1.0); pqzp[1] = PQz;")
        for j in range(2, max_j + 1):
            W(f"      pqzp[{j}] = pqzp[{j - 1}] * PQz;")
    for bt in nontriv_bra:
        bi = bra_mono_index[bt]
        W(f"      const double b{bi} = {_bra_mono_cxx(bt)};")
    mj_scale_name = {(m, j): f"s{m}{j}" for (m, j) in mj_pairs}
    for (m, j) in mj_pairs:
        parts = ["pf", "F[0]" if m == 0 else f"rF[{m}]"]
        if j == 1:
            parts.append("PQz")
        elif j >= 2:
            parts.append(f"pqzp[{j}]")
        W(f"      const PhmdSimd {mj_scale_name[(m, j)]} = {' * '.join(parts)};")
    for key in acc_keys:
        m, j, bt = key
        sc = mj_scale_name[(m, j)]
        hi = acc_index[key]
        if not any(bt):
            W(f"      h[{hi}] += {sc};")
        else:
            W(f"      h[{hi}] += {sc} * b{bra_mono_index[bt]};")
    W("    }")
    W("    auto& scr = phmd_tn_scratch();")
    W(f"    PhmdSimd* __restrict__ u = scr.u_buf({n_u});")
    W(f"    PhmdSimd* __restrict__ v = scr.v_buf({n_v});")
    W(f"    eval_U_simd_{sfx}(h, u);")
    W(f"    eval_V_simd_{sfx}(k1, v);")
    W(f"    for (int e = 0; e < {n_e}; ++e) {{")
    W(f"      vw[e] += u[kHybEdgeU_{sfx}[e]] * v[kHybEdgeV_{sfx}[e]];")
    W("    }")
    W("}")
    W("")

    # 1-pass scalar output assembly (called once per quartet after hsum)
    out_reps = uv_plan['out_rep_terms']
    w_cubes = uv_plan['w_cubes']
    if len(out_reps) <= 192 and len(w_cubes) <= 512:
        W(f"PHMD_NOINLINE static void assemble_uv_out_{sfx}("
          "const double* __restrict__ w, double* __restrict__ out)")
        W("{")
        W("    (void)w; (void)out;")
        if w_cubes:
            if len(w_cubes) > 256:
                W(f"    double* __restrict__ wc = phmd_tn_scratch().wc_buf({len(w_cubes)});")
            else:
                W(f"    double wc[{len(w_cubes)}];")
            for cid, expr in w_cubes:
                W(f"    wc[{cid}] = {expr};")
        for idx, terms in out_reps:
            _emit_packed_accum_lines(W, f"    out[{idx}] += ", terms)
        W("}")
        W("")
    else:
        if w_cubes:
            wc_chunk = 512
            n_wc_blks = (len(w_cubes) + wc_chunk - 1) // wc_chunk
            for wb in range(n_wc_blks):
                sub_wc = w_cubes[wb * wc_chunk:(wb + 1) * wc_chunk]
                W(f"PHMD_NOINLINE static void prep_wc_{sfx}_b{wb}("
                  "const double* __restrict__ w, double* __restrict__ wc)")
                W("{")
                W("    (void)w; (void)wc;")
                for cid, expr in sub_wc:
                    W(f"    wc[{cid}] = {expr};")
                W("}")
                W("")
        out_chunk = 128
        n_out_blks = (len(out_reps) + out_chunk - 1) // out_chunk
        for ob in range(n_out_blks):
            sub_out = out_reps[ob * out_chunk:(ob + 1) * out_chunk]
            wc_param = ", const double* __restrict__ wc" if w_cubes else ""
            W(f"PHMD_NOINLINE static void assemble_uv_out_{sfx}_b{ob}("
              f"const double* __restrict__ w{wc_param}, double* __restrict__ out)")
            W("{")
            W("    (void)w; (void)out;")
            if w_cubes:
                W("    (void)wc;")
            for idx, terms in sub_out:
                _emit_packed_accum_lines(W, f"    out[{idx}] += ", terms)
            W("}")
            W("")
        W(f"PHMD_NOINLINE static void assemble_uv_out_{sfx}("
          "const double* __restrict__ w, double* __restrict__ out)")
        W("{")
        if w_cubes:
            W(f"    double* __restrict__ wc = phmd_tn_scratch().wc_buf({len(w_cubes)});")
            for wb in range(n_wc_blks):
                W(f"    prep_wc_{sfx}_b{wb}(w, wc);")
            for ob in range(n_out_blks):
                W(f"    assemble_uv_out_{sfx}_b{ob}(w, wc, out);")
        else:
            for ob in range(n_out_blks):
                W(f"    assemble_uv_out_{sfx}_b{ob}(w, out);")
        W("}")
        W("")


# ---- Kernel Generators -----------------------------------------------------

def gen_ph_header(coplanar: bool = False) -> str:
    lines = []
    W = lines.append
    if coplanar:
        W("// Auto-generated C_s mirror-plane coplanar (PQy == 0) PH+MD ERI kernels.")
    else:
        W("// Auto-generated PH+MD ERI kernels (BM-Cube-CSE + TSP + TN-UV-Hybrid).")
    W("//")
    W("// Algorithm: Pople-Hehre axis rotation + McMurchie-Davidson Hermite")
    W("// expansion, per K. Ishimura & S. Nagase, Theor Chem Account (2008) 120:185-189.")
    W("// Generated by tools/gen_eri_kernels.py.")
    W('#include "md_eri_simd.hpp"')
    W("#include <cmath>")
    W("#include <cstdint>")
    W("")
    return "\n".join(lines)


def _emit_packed_accum_lines(W, prefix: str, terms: list[str], max_line: int = 1500):
    current = []
    current_len = len(prefix)
    for t in terms:
        add_len = len(t) + (3 if current else 0)
        if current and current_len + add_len > max_line:
            W((prefix + " + ".join(current) + ";").replace("+ -", "- "))
            current = [t]
            current_len = len(prefix) + len(t)
        else:
            current.append(t)
            current_len += add_len
    if current:
        W((prefix + " + ".join(current) + ";").replace("+ -", "- "))


def _emit_bra_simd_body_single(W, plan, use_estrin: bool = False, indent: str = "    "):
    """Emit the 4-lane PhmdSimd Stage-1 accumulator update body for `bp`."""
    L_total = plan['L_total']
    max_m = plan['max_m']
    max_j = plan['max_j']
    nontriv_bra = plan['nontriv_bra']
    bra_mono_index = plan['bra_mono_index']
    mj_pairs = plan['mj_pairs']
    acc_keys = plan['acc_keys']
    acc_index = plan['acc_index']

    W(f"{indent}const PhmdSimd zeta       = bp.zeta;")
    W(f"{indent}const PhmdSimd inv_zeta   = bp.inv_zeta;")
    W(f"{indent}const PhmdSimd sigma_b    = 0.5 * inv_zeta;")
    W(f"{indent}const PhmdSimd PAz        = bp.exj_over_zeta * rij;")
    W(f"{indent}const PhmdSimd PBz        = PAz - rij;")
    W(f"{indent}const PhmdSimd ze         = zeta + eta;")
    W(f"{indent}const PhmdSimd inv_ze     = 1.0 / ze;")
    W(f"{indent}const PhmdSimd rho        = (zeta * eta) * inv_ze;")
    W(f"{indent}const PhmdSimd inv_sqrtze = phmd_sqrt(inv_ze);")
    W(f"{indent}const PhmdSimd PQz        = PAz - Qz;")
    W(f"{indent}const PhmdSimd T          = rho * (PQxy2 + PQz * PQz);")
    W(f"{indent}PhmdSimd F[{L_total + 1}];")
    W(f"{indent}boys_func_maybe_lr_phmd(T, rho, {L_total}, F, core);")
    W(f"{indent}const PhmdSimd pf         = (ket_pf * bp.scale_norm_over_zeta) * inv_sqrtze;")
    if use_estrin:
        emit_estrin_rf(W, indent, max_m, "PhmdSimd")
        if max_j >= 2:
            emit_estrin_powers(W, indent, "pqzp", "PQz", max_j, "PhmdSimd", "phmd_broadcast(1.0)")
    else:
        if max_m >= 1:
            W(f"{indent}PhmdSimd rF[{max_m + 1}];")
            W(f"{indent}rF[0] = F[0];")
            W(f"{indent}{{ const PhmdSimd n2r = -2.0 * rho; PhmdSimd fac = n2r;")
            W(f"{indent}  rF[1] = fac * F[1];")
            for m in range(2, max_m + 1):
                W(f"{indent}  fac *= n2r; rF[{m}] = fac * F[{m}];")
            W(f"{indent}}}")
        if max_j >= 2:
            W(f"{indent}PhmdSimd pqzp[{max_j + 1}];")
            W(f"{indent}pqzp[0] = phmd_broadcast(1.0); pqzp[1] = PQz;")
            for j in range(2, max_j + 1):
                W(f"{indent}pqzp[{j}] = pqzp[{j - 1}] * PQz;")
    if nontriv_bra:
        for bt in nontriv_bra:
            i = bra_mono_index[bt]
            W(f"{indent}const PhmdSimd b{i} = {_bra_mono_cxx(bt)};")
    mj_scale_name = {(m, j): f"s{m}{j}" for (m, j) in mj_pairs}
    for (m, j) in mj_pairs:
        parts = ["pf", "F[0]" if m == 0 else f"rF[{m}]"]
        if j == 1:
            parts.append("PQz")
        elif j >= 2:
            parts.append(f"pqzp[{j}]")
        W(f"{indent}const PhmdSimd {mj_scale_name[(m, j)]} = {' * '.join(parts)};")
    for key in acc_keys:
        m, j, bt = key
        scale = mj_scale_name[(m, j)]
        hi = acc_index[key]
        if not any(bt):
            W(f"{indent}vh[{hi}] += {scale};")
        else:
            W(f"{indent}vh[{hi}] += {scale} * b{bra_mono_index[bt]};")


def gen_kernel_ph(la: int, lb: int, lc: int, ld: int, coplanar: bool = False) -> str:
    """Generate one SIMD-vectorized PH+MD kernel (general 3D or coplanar PQy==0)."""
    tag = f"{la}{lb}{lc}{ld}"
    sfx = f"{tag}_coplanar" if coplanar else tag
    name = f"compute_eri_{tag}_ph_coplanar" if coplanar else f"compute_eri_{tag}_ph"
    plan = _build_ph_cse_plan(la, lb, lc, ld, coplanar=coplanar)

    neri = plan['neri']
    L_total = plan['L_total']
    acc_keys = plan['acc_keys']
    mj_pairs = plan['mj_pairs']
    max_m = plan['max_m']
    max_j = plan['max_j']
    nontriv_bra = plan['nontriv_bra']
    bra_mono_index = plan['bra_mono_index']
    acc_index = plan['acc_index']
    representative_of = plan['representative_of']
    reduced_groups = plan['reduced_groups']
    hoisted = plan['hoisted']
    ket_mono_indices = plan['ket_mono_indices']
    n_acc = len(acc_keys)

    n_reps_raw = sum(
        1 for idx in reduced_groups
        if representative_of.get(idx) == idx and reduced_groups[idx]
    )
    use_ket_simd = (n_reps_raw > 0 and n_reps_raw <= 200)
    use_bm_cse = (n_reps_raw >= 16)
    use_estrin = (not use_ket_simd) and (200 < n_reps_raw <= 1080)
    use_tn_uv = (not use_ket_simd) and (n_reps_raw > 200)

    s2 = build_stage2_single_plan(plan, use_bm_cse=use_bm_cse, use_estrin=use_estrin)
    rep_terms = maybe_reorder_tsp(s2['rep_terms'], la, lb, lc, ld, coplanar)
    active_reps = [idx for idx, _ in rep_terms]
    n_reps = len(active_reps)

    s2_qual = "static inline" if n_reps <= 128 else "static"
    bra_qual = "static inline" if n_acc <= 64 else "static"

    lines = []
    W = lines.append

    mode_lbl = "Coplanar (PQy==0)" if coplanar else "General 3D"
    W(f"// ({la}{lb}|{lc}{ld}) {mode_lbl} PH+MD kernel:")
    W(f"//   {neri} integrals ({n_reps} reps), L_total={L_total}, {n_acc} accumulators.")

    # Emit TN-UV-Hybrid helpers for contracted n_ket_prim >= 4 on non-use_ket_simd kernels.
    uv_plan = None
    if use_tn_uv:
        uv_plan = build_tn_uv_hybrid_plan(plan)
        _emit_tn_uv_hybrid_helpers(W, sfx, plan, uv_plan)

    # Emit Stage-2 helper(s).
    if use_ket_simd:
        W("template <typename Real, bool CompactOut>")
        W(f"{s2_qual} void stage2_eri_{sfx}(")
        W("    const Real* __restrict__ h,")
        W("    const Real* __restrict__ k,")
        W("    Real* __restrict__ out)")
        W("{")
        W("    (void)h; (void)k; (void)out;")
        if use_bm_cse:
            if s2['bra_cubes']:
                W(f"    Real hc[{len(s2['bra_cubes'])}];")
                for cid, expr in s2['bra_cubes']:
                    W(f"    hc[{cid}] = {expr};")
            if s2['bra_hoist']:
                W(f"    Real hb[{len(s2['bra_hoist'])}];")
                for uid, expr in s2['bra_hoist']:
                    W(f"    hb[{uid}] = {expr};")
            if s2['ket_cubes']:
                W(f"    Real kc[{len(s2['ket_cubes'])}];")
                for cid, expr in s2['ket_cubes']:
                    W(f"    kc[{cid}] = {expr};")
            if s2['ket_hoist']:
                W(f"    Real kh[{len(s2['ket_hoist'])}];")
                for vid, expr in s2['ket_hoist']:
                    W(f"    kh[{vid}] = {expr};")
        for r_slot, (idx, terms) in enumerate(rep_terms):
            prefix = f"    out[CompactOut ? {r_slot} : {idx}] += "
            _emit_packed_accum_lines(W, prefix, terms)
        W("}")
        W("")
    else:
        block_reps = 192 if n_reps > 400 else max(n_reps, 1)
        n_blocks = max(1, (n_reps + block_reps - 1) // block_reps)
        if use_bm_cse:
            _emit_bm_prep_blocks(W, f"prep_bm_bra_{sfx}", "h", "hc", "hb",
                                 s2['bra_cubes'], s2['bra_hoist'])
            _emit_bm_prep_blocks(W, f"prep_bm_ket_{sfx}", "k", "kc", "kh",
                                 s2['ket_cubes'], s2['ket_hoist'])
        for blk in range(n_blocks):
            sub_reps = rep_terms[blk * block_reps:(blk + 1) * block_reps]
            W(f"PHMD_NOINLINE static void stage2_eri_{sfx}_b{blk}(")
            W("    const double* __restrict__ h,")
            W("    const double* __restrict__ k,")
            if use_bm_cse:
                W("    const double* __restrict__ hc,")
                W("    const double* __restrict__ hb,")
                W("    const double* __restrict__ kc,")
                W("    const double* __restrict__ kh,")
            W("    double* __restrict__ out)")
            W("{")
            W("    (void)h; (void)k; (void)out;")
            if use_bm_cse:
                W("    (void)hc; (void)hb; (void)kc; (void)kh;")
            for idx, terms in sub_reps:
                if use_estrin:
                    emit_estrin_accum(W, "    ", f"out[{idx}]", terms, "double", chunk_size=32)
                else:
                    _emit_packed_accum_lines(W, f"    out[{idx}] += ", terms)
            W("}")
            W("")

    # 4-lane outer iket-SIMD chunk helper (compact kernels <= 200 reps).
    if use_ket_simd:
        W(f"static inline void eval_ket_simd_{sfx}(")
        W("    const PhmdSimdPairD& kp,")
        W("    const PrimPairD* __restrict__ bra_prims, int n_bra_prim,")
        W("    double rij, double ikx, double ikz, double klx, double klz,")
        if not coplanar:
            W("    double PQy_s, double PQy2_s,")
        W("    const PhmdCoreParams& core,")
        W("    PhmdSimd* __restrict__ out_rep)")
        W("{")
        if not coplanar:
            W("    (void)PQy_s;")
        W("    const PhmdSimd eta      = kp.zeta;")
        W("    const PhmdSimd inv_eta  = kp.inv_zeta;")
        W("    const PhmdSimd sigma_k  = 0.5 * inv_eta;")
        W("    const PhmdSimd w        = kp.exj_over_zeta;")
        W("    const PhmdSimd QCx      = w * klx;")
        W("    const PhmdSimd QCz      = w * klz;")
        W("    const PhmdSimd QDx      = QCx - klx;")
        W("    const PhmdSimd QDz      = QCz - klz;")
        W("    const PhmdSimd Qx       = ikx + QCx;")
        W("    const PhmdSimd Qz       = ikz + QCz;")
        W("    const PhmdSimd PQx      = -Qx;")
        if coplanar:
            W("    const PhmdSimd PQxy2    = PQx * PQx;")
        else:
            W("    const PhmdSimd PQy      = phmd_broadcast(PQy_s);")
            W("    const PhmdSimd PQxy2    = PQx * PQx + PQy2_s;")
        W("    const PhmdSimd ket_pf   = kTwoPi52 * kp.scale_norm_over_zeta;")
        if hoisted:
            W(f"    PhmdSimd k[{len(hoisted)}];")
            for kt in hoisted:
                idx = ket_mono_indices[kt]
                expr = _ket_mono_build_expr_with(kt, ket_mono_indices, lambda i: f"k[{i}]")
                W(f"    k[{idx}] = {expr};")
            k_arg = "k"
        else:
            k_arg = "nullptr"
        W(f"    PhmdSimd h[{n_acc}] = {{}};")
        W("    for (int ibra = 0; ibra < n_bra_prim; ++ibra) {")
        W("      const auto& bp        = bra_prims[ibra];")
        W("      const double zeta     = bp.zeta;")
        W("      const double inv_zeta = bp.inv_zeta;")
        W("      const double sigma_b  = 0.5 * inv_zeta;")
        W("      const double PAz      = bp.exj_over_zeta * rij;")
        W("      const double PBz      = PAz - rij;")
        W("      const PhmdSimd ze         = zeta + eta;")
        W("      const PhmdSimd inv_ze     = 1.0 / ze;")
        W("      const PhmdSimd rho        = (zeta * eta) * inv_ze;")
        W("      const PhmdSimd inv_sqrtze = phmd_sqrt(inv_ze);")
        W("      const PhmdSimd PQz        = PAz - Qz;")
        W("      const PhmdSimd T          = rho * (PQxy2 + PQz * PQz);")
        W(f"      PhmdSimd F[{L_total + 1}];")
        W(f"      boys_func_maybe_lr_phmd(T, rho, {L_total}, F, core);")
        W("      const PhmdSimd pf         = (ket_pf * bp.scale_norm_over_zeta) * inv_sqrtze;")
        if max_m >= 1:
            W(f"      PhmdSimd rF[{max_m + 1}];")
            W("      rF[0] = F[0];")
            W("      { const PhmdSimd n2r = -2.0 * rho; PhmdSimd fac = n2r;")
            W("        rF[1] = fac * F[1];")
            for m in range(2, max_m + 1):
                W(f"        fac *= n2r; rF[{m}] = fac * F[{m}];")
            W("      }")
        if max_j >= 2:
            W(f"      PhmdSimd pqzp[{max_j + 1}];")
            W("      pqzp[0] = phmd_broadcast(1.0); pqzp[1] = PQz;")
            for j in range(2, max_j + 1):
                W(f"      pqzp[{j}] = pqzp[{j - 1}] * PQz;")
        if nontriv_bra:
            for bt in nontriv_bra:
                i = bra_mono_index[bt]
                W(f"      const double b{i} = {_bra_mono_cxx(bt)};")
        mj_scale_name = {(m, j): f"s{m}{j}" for (m, j) in mj_pairs}
        for (m, j) in mj_pairs:
            parts = ["pf", "F[0]" if m == 0 else f"rF[{m}]"]
            if j == 1:
                parts.append("PQz")
            elif j >= 2:
                parts.append(f"pqzp[{j}]")
            W(f"      const PhmdSimd {mj_scale_name[(m, j)]} = {' * '.join(parts)};")
        for key in acc_keys:
            m, j, bt = key
            scale = mj_scale_name[(m, j)]
            hi = acc_index[key]
            if not any(bt):
                W(f"      h[{hi}] += {scale};")
            else:
                W(f"      h[{hi}] += {scale} * b{bra_mono_index[bt]};")
        W("    }")
        W(f"    stage2_eri_{sfx}<PhmdSimd, true>(h, {k_arg}, out_rep);")
        W("}")
        W("")

    # 4-lane inner ibra-SIMD step helper.
    W(f"{bra_qual} void eval_bra_simd_step_{sfx}(")
    W("    const PhmdSimdPairD& bp,")
    W("    double eta, double Qz, double PQxy2, double ket_pf, double rij,")
    W("    const PhmdCoreParams& core,")
    W("    PhmdSimd* __restrict__ vh)")
    W("{")
    _emit_bra_simd_body_single(W, plan, use_estrin=use_estrin, indent="    ")
    W("}")
    W("")

    W(f"void {name}(")
    W("    const PrimPairD* bra_prims, int n_bra_prim,")
    W("    const PrimPairD* ket_prims, int n_ket_prim,")
    W("    const PhRotation& ph,")
    W("    double* __restrict__ result_rotated)")
    W("{")
    W(f"    for (int i = 0; i < {neri}; ++i) result_rotated[i] = 0.0;")
    W("")
    W("    const double rij  = ph.rij;")
    W("    const double ikx  = ph.xyzik[0];")
    if not coplanar:
        W("    const double iky  = ph.xyzik[1];")
    W("    const double ikz  = ph.xyzik[2];")
    W("    const double klx  = ph.xzkl[0];")
    W("    const double klz  = ph.xzkl[1];")
    if not coplanar:
        W("    const double PQy  = -iky;")
        W("    const double PQy2 = PQy * PQy;")
    W("")
    W("    int iket = 0;")
    if use_ket_simd:
        W("    if (n_ket_prim >= 2) {")
        W(f"      PhmdSimd v_out[{n_reps}] = {{}};")
        W("      for (; iket + 2 <= n_ket_prim; iket += 4) {")
        W("        const int rem = n_ket_prim - iket;")
        W(f"        eval_ket_simd_{sfx}(")
        W("            rem >= 4 ? load_prim_pair_d_phmd4(ket_prims + iket)")
        W("                     : load_prim_pair_d_phmd_tail(ket_prims + iket, rem),")
        if coplanar:
            W("            bra_prims, n_bra_prim, rij, ikx, ikz, klx, klz, ph.core, v_out);")
        else:
            W("            bra_prims, n_bra_prim, rij, ikx, ikz, klx, klz, PQy, PQy2, ph.core, v_out);")
        W("      }")
        if active_reps == list(range(n_reps)):
            W(f"      hsum_phmd_to_scalar_add(v_out, {n_reps}, nullptr, result_rotated);")
        else:
            rep_csv = ", ".join(str(r) for r in active_reps)
            W(f"      static constexpr int kRepMap[{n_reps}] = {{{rep_csv}}};")
            W(f"      hsum_phmd_to_scalar_add(v_out, {n_reps}, kRepMap, result_rotated);")
        W("    }")
    elif use_tn_uv and uv_plan is not None:
        n_e = uv_plan['n_e']
        W("    if (n_ket_prim >= 4) {")
        W("      auto& tn_scr = phmd_tn_scratch();")
        W(f"      PhmdSimd* __restrict__ vw = tn_scr.vw_zero({n_e});")
        W("      for (; iket + 2 <= n_ket_prim; iket += 4) {")
        W("        const int rem = n_ket_prim - iket;")
        W(f"        eval_ket4_uv_{sfx}(")
        W("            rem >= 4 ? load_prim_pair_d_phmd4(ket_prims + iket)")
        W("                     : load_prim_pair_d_phmd_tail(ket_prims + iket, rem),")
        if coplanar:
            W("            bra_prims, n_bra_prim, rij, ikx, ikz, klx, klz, ph.core, vw);")
        else:
            W("            bra_prims, n_bra_prim, rij, ikx, ikz, klx, klz, PQy, PQy2, ph.core, vw);")
        W("      }")
        W(f"      double* __restrict__ w_tot = tn_scr.w_tot_zero({n_e});")
        W(f"      hsum_phmd_to_scalar_add(vw, {n_e}, nullptr, w_tot);")
        W(f"      assemble_uv_out_{sfx}(w_tot, result_rotated);")
        W("    }")

    W("    for (; iket < n_ket_prim; ++iket) {")
    W("      const auto& kp        = ket_prims[iket];")
    W("      const double eta      = kp.zeta;")
    W("      const double inv_eta  = kp.inv_zeta;")
    W("      const double sigma_k  = 0.5 * inv_eta;")
    W("      const double w        = kp.exj_over_zeta;")
    W("      const double QCx      = w * klx;")
    W("      const double QCz      = w * klz;")
    W("      const double QDx      = QCx - klx;")
    W("      const double QDz      = QCz - klz;")
    W("      const double Qx       = ikx + QCx;")
    W("      const double Qz       = ikz + QCz;")
    W("      const double PQx      = -Qx;")
    if coplanar:
        W("      const double PQxy2    = PQx * PQx;")
    else:
        W("      const double PQxy2    = PQx * PQx + PQy2;")
    W("      const double ket_pf   = kTwoPi52 * kp.scale_norm_over_zeta;")
    if hoisted:
        W(f"      double k[{len(hoisted)}];")
        if use_estrin:
            for idx, expr in emit_min_depth_ket_monomials(
                hoisted, ket_mono_indices, lambda i: f"k[{i}]"
            ):
                W(f"      k[{idx}] = {expr};")
        else:
            for kt in hoisted:
                idx = ket_mono_indices[kt]
                expr = _ket_mono_build_expr_with(kt, ket_mono_indices, lambda i: f"k[{i}]")
                W(f"      k[{idx}] = {expr};")
        k_arg = "k"
    else:
        k_arg = "nullptr"

    W(f"      double h[{n_acc}] = {{}};")
    W("      int ibra = 0;")
    W("      if (n_bra_prim >= 2) {")
    W(f"        PhmdSimd vh[{n_acc}] = {{}};")
    W("        for (; ibra + 2 <= n_bra_prim; ibra += 4) {")
    W("          const int rem = n_bra_prim - ibra;")
    W(f"          eval_bra_simd_step_{sfx}(")
    W("              rem >= 4 ? load_prim_pair_d_phmd4(bra_prims + ibra)")
    W("                       : load_prim_pair_d_phmd_tail(bra_prims + ibra, rem),")
    W("              eta, Qz, PQxy2, ket_pf, rij, ph.core, vh);")
    W("        }")
    W(f"        hsum_phmd_to_scalar_add(vh, {n_acc}, nullptr, h);")
    W("      }")

    W("      for (; ibra < n_bra_prim; ++ibra) {")
    W("        const auto& bp        = bra_prims[ibra];")
    W("        const double zeta     = bp.zeta;")
    W("        const double inv_zeta = bp.inv_zeta;")
    W("        const double sigma_b  = 0.5 * inv_zeta;")
    W("        const double PAz      = bp.exj_over_zeta * rij;")
    W("        const double PBz      = PAz - rij;")
    W("        const double ze       = zeta + eta;")
    W("        const double inv_ze   = 1.0 / ze;")
    W("        const double rho      = zeta * eta * inv_ze;")
    W("        const double inv_sqrtze = std::sqrt(inv_ze);")
    W("        const double PQz      = PAz - Qz;")
    W("        const double T        = rho * (PQxy2 + PQz*PQz);")
    W(f"        double F[{L_total + 1}];")
    W(f"        boys_func_maybe_lr(T, rho, {L_total}, F, ph.core);")
    W("        const double pf = ket_pf * bp.scale_norm_over_zeta * inv_sqrtze;")
    if use_estrin:
        emit_estrin_rf(W, "        ", max_m, "double")
        if max_j >= 2:
            emit_estrin_powers(W, "        ", "pqzp", "PQz", max_j, "double", "1.0")
    else:
        if max_m >= 1:
            W(f"        double rF[{max_m + 1}];")
            W("        rF[0] = F[0];")
            W("        { const double n2r = -2.0 * rho; double fac = n2r;")
            W("          rF[1] = fac * F[1];")
            for m in range(2, max_m + 1):
                W(f"          fac *= n2r; rF[{m}] = fac * F[{m}];")
            W("        }")
        if max_j >= 2:
            W(f"        double pqzp[{max_j + 1}];")
            W("        pqzp[0] = 1.0; pqzp[1] = PQz;")
            for j in range(2, max_j + 1):
                W(f"        pqzp[{j}] = pqzp[{j - 1}] * PQz;")
    if nontriv_bra:
        for bt in nontriv_bra:
            i = bra_mono_index[bt]
            W(f"        const double b{i} = {_bra_mono_cxx(bt)};")
    mj_scale_name = {(m, j): f"s{m}{j}" for (m, j) in mj_pairs}
    for (m, j) in mj_pairs:
        parts = ["pf", "F[0]" if m == 0 else f"rF[{m}]"]
        if j == 1:
            parts.append("PQz")
        elif j >= 2:
            parts.append(f"pqzp[{j}]")
        W(f"        const double {mj_scale_name[(m, j)]} = {' * '.join(parts)};")
    for key in acc_keys:
        m, j, bt = key
        scale = mj_scale_name[(m, j)]
        hi = acc_index[key]
        if not any(bt):
            W(f"        h[{hi}] += {scale};")
        else:
            W(f"        h[{hi}] += {scale} * b{bra_mono_index[bt]};")
    W("      }  // bra")
    if use_ket_simd:
        W(f"      stage2_eri_{sfx}<double, false>(h, {k_arg}, result_rotated);")
    else:
        block_reps = 192 if n_reps > 400 else max(n_reps, 1)
        n_blocks = max(1, (n_reps + block_reps - 1) // block_reps)
        if use_bm_cse:
            n_hc = max(len(s2['bra_cubes']), 1)
            n_hb = max(len(s2['bra_hoist']), 1)
            n_kc = max(len(s2['ket_cubes']), 1)
            n_kh = max(len(s2['ket_hoist']), 1)
            n_bm_tot = n_hc + n_hb + n_kc + n_kh
            if n_bm_tot > 512:
                W(f"      double* bm_scr = phmd_tn_scratch().bm_buf({n_bm_tot});")
                W("      double* hc = bm_scr;")
                W(f"      double* hb = hc + {n_hc};")
                W(f"      double* kc = hb + {n_hb};")
                W(f"      double* kh = kc + {n_kc};")
            else:
                W(f"      double hc[{n_hc}], hb[{n_hb}], kc[{n_kc}], kh[{n_kh}];")
            W(f"      prep_bm_bra_{sfx}(h, hc, hb);")
            W(f"      prep_bm_ket_{sfx}({k_arg}, kc, kh);")
            for blk in range(n_blocks):
                W(f"      stage2_eri_{sfx}_b{blk}(h, {k_arg}, hc, hb, kc, kh, result_rotated);")
        else:
            for blk in range(n_blocks):
                W(f"      stage2_eri_{sfx}_b{blk}(h, {k_arg}, result_rotated);")
    W("    }  // ket")

    copy_pairs = [
        (idx, rep) for idx, rep in sorted(representative_of.items())
        if idx != rep and reduced_groups.get(rep)
    ]
    if copy_pairs:
        W("")
        for idx, rep in copy_pairs:
            W(f"    result_rotated[{idx}] = result_rotated[{rep}];")
    W("}")
    return _drop_unused_locals("\n".join(lines))


# ---- Batched (raised+lowered) Pair Kernel Generator -----------------------

def gen_kernel_ph_pair_batched(
    la1: int, lb1: int, lc1: int, ld1: int,
    la2: int, lb2: int, lc2: int, ld2: int,
    shift_on_bra: bool = True,
    slot: int | None = None,
    coplanar: bool = False,
) -> str:
    """Emit a batched C++ kernel computing raised + lowered quartets in one pass."""
    cop_sfx = "_coplanar" if coplanar else ""
    if slot is not None:
        ptag = f"{la1}{lb1}{lc1}{ld1}_s{slot}"
        name = f"compute_eri_pair_{ptag}_ph{cop_sfx}"
    else:
        ptag = f"{la1}{lb1}{lc1}{ld1}_{la2}{lb2}{lc2}{ld2}" + ("" if shift_on_bra else "_ket")
        name = f"compute_eri_pair_{ptag[:9]}_ph" + ("" if shift_on_bra else "_ket") + cop_sfx
    psfx = f"{ptag}{cop_sfx}"

    plan1 = _build_ph_cse_plan(la1, lb1, lc1, ld1, coplanar=coplanar)
    plan2 = _build_ph_cse_plan(la2, lb2, lc2, ld2, coplanar=coplanar)
    L_total_max = max(plan1['L_total'], plan2['L_total'])
    max_m = max(plan1['max_m'], plan2['max_m'])
    max_j = max(plan1['max_j'], plan2['max_j'])
    n_acc1 = len(plan1['acc_keys'])
    n_acc2 = len(plan2['acc_keys'])

    union_bra_tuples = sorted(set(plan1['nontriv_bra']) | set(plan2['nontriv_bra']))
    union_bra_index = {bt: i for i, bt in enumerate(union_bra_tuples)}

    union_ket_tuples = sorted(
        set(plan1['hoisted']) | set(plan2['hoisted']), key=lambda t: (sum(t), t)
    )
    union_ket_index = {kt: i for i, kt in enumerate(union_ket_tuples)}

    n_reps_1_raw = sum(
        1 for idx in plan1['reduced_groups']
        if plan1['representative_of'].get(idx) == idx and plan1['reduced_groups'][idx]
    )
    n_reps_2_raw = sum(
        1 for idx in plan2['reduced_groups']
        if plan2['representative_of'].get(idx) == idx and plan2['reduced_groups'][idx]
    )
    n_reps_tot = n_reps_1_raw + n_reps_2_raw
    use_ket_simd = (n_reps_1_raw > 0 and n_reps_2_raw > 0 and n_reps_tot <= 220)
    use_bm_cse = (n_reps_tot >= 16)
    use_estrin = (not use_ket_simd) and (220 < n_reps_tot <= 1200)

    s2p = build_stage2_pair_plan(
        plan1, plan2, union_ket_index, len(union_ket_tuples),
        use_bm_cse=use_bm_cse, use_estrin=use_estrin,
    )
    rep_terms_1 = maybe_reorder_tsp(s2p['rep_terms_1'], la1, lb1, lc1, ld1, coplanar)
    rep_terms_2 = maybe_reorder_tsp(s2p['rep_terms_2'], la2, lb2, lc2, ld2, coplanar)
    active_reps_1 = [idx for idx, _ in rep_terms_1]
    active_reps_2 = [idx for idx, _ in rep_terms_2]
    n_reps_1 = len(active_reps_1)
    n_reps_2 = len(active_reps_2)

    pair_s2_qual = "static inline" if (n_reps_1 + n_reps_2) <= 128 else "static"
    pair_bra_qual = "static inline" if (n_acc1 + n_acc2) <= 64 else "static"

    lines = []
    W = lines.append

    W(f"// Batched ({la1}{lb1}|{lc1}{ld1}) + ({la2}{lb2}|{lc2}{ld2})"
      f" {'coplanar ' if coplanar else ''}PH+MD pair kernel.")

    if use_ket_simd:
        W("template <typename Real, bool CompactOut>")
        W(f"{pair_s2_qual} void stage2_pair_{psfx}(")
        W("    const Real* __restrict__ h1, const Real* __restrict__ h2,")
        W("    const Real* __restrict__ k,")
        W("    Real* __restrict__ out1, Real* __restrict__ out2)")
        W("{")
        W("    (void)h1; (void)h2; (void)k; (void)out1; (void)out2;")
        if use_bm_cse:
            if s2p['bra_cubes_1']:
                W(f"    Real hc1[{len(s2p['bra_cubes_1'])}];")
                for cid, expr in s2p['bra_cubes_1']:
                    W(f"    hc1[{cid}] = {expr};")
            if s2p['bra_hoist_1']:
                W(f"    Real hb1[{len(s2p['bra_hoist_1'])}];")
                for uid, expr in s2p['bra_hoist_1']:
                    W(f"    hb1[{uid}] = {expr};")
            if s2p['bra_cubes_2']:
                W(f"    Real hc2[{len(s2p['bra_cubes_2'])}];")
                for cid, expr in s2p['bra_cubes_2']:
                    W(f"    hc2[{cid}] = {expr};")
            if s2p['bra_hoist_2']:
                W(f"    Real hb2[{len(s2p['bra_hoist_2'])}];")
                for uid, expr in s2p['bra_hoist_2']:
                    W(f"    hb2[{uid}] = {expr};")
            if s2p['ket_cubes']:
                W(f"    Real kc[{len(s2p['ket_cubes'])}];")
                for cid, expr in s2p['ket_cubes']:
                    W(f"    kc[{cid}] = {expr};")
            if s2p['ket_hoist']:
                W(f"    Real kh[{len(s2p['ket_hoist'])}];")
                for vid, expr in s2p['ket_hoist']:
                    W(f"    kh[{vid}] = {expr};")
        for r_slot, (idx, terms) in enumerate(rep_terms_1):
            _emit_packed_accum_lines(W, f"    out1[CompactOut ? {r_slot} : {idx}] += ", terms)
        for r_slot, (idx, terms) in enumerate(rep_terms_2):
            _emit_packed_accum_lines(W, f"    out2[CompactOut ? {r_slot} : {idx}] += ", terms)
        W("}")
        W("")
    else:
        if use_bm_cse:
            n_pair_prep = (len(s2p['bra_cubes_1']) + len(s2p['bra_hoist_1']) +
                           len(s2p['bra_cubes_2']) + len(s2p['bra_hoist_2']) +
                           len(s2p['ket_cubes']) + len(s2p['ket_hoist']))
            if n_pair_prep <= 512:
                W(f"PHMD_NOINLINE static void prep_bm_pair_{psfx}(")
                W("    const double* __restrict__ h1, const double* __restrict__ h2,")
                W("    const double* __restrict__ k,")
                W("    double* __restrict__ hc1, double* __restrict__ hb1,")
                W("    double* __restrict__ hc2, double* __restrict__ hb2,")
                W("    double* __restrict__ kc, double* __restrict__ kh)")
                W("{")
                W("    (void)h1; (void)h2; (void)k; (void)hc1; (void)hb1; (void)hc2; (void)hb2; (void)kc; (void)kh;")
                for cid, expr in s2p['bra_cubes_1']:
                    W(f"    hc1[{cid}] = {expr};")
                for uid, expr in s2p['bra_hoist_1']:
                    W(f"    hb1[{uid}] = {expr};")
                for cid, expr in s2p['bra_cubes_2']:
                    W(f"    hc2[{cid}] = {expr};")
                for uid, expr in s2p['bra_hoist_2']:
                    W(f"    hb2[{uid}] = {expr};")
                for cid, expr in s2p['ket_cubes']:
                    W(f"    kc[{cid}] = {expr};")
                for vid, expr in s2p['ket_hoist']:
                    W(f"    kh[{vid}] = {expr};")
                W("}")
                W("")
            else:
                _emit_bm_prep_blocks(W, f"prep_bm_pair_b1_{psfx}", "h1", "hc1", "hb1",
                                     s2p['bra_cubes_1'], s2p['bra_hoist_1'])
                _emit_bm_prep_blocks(W, f"prep_bm_pair_b2_{psfx}", "h2", "hc2", "hb2",
                                     s2p['bra_cubes_2'], s2p['bra_hoist_2'])
                _emit_bm_prep_blocks(W, f"prep_bm_pair_k_{psfx}", "k", "kc", "kh",
                                     s2p['ket_cubes'], s2p['ket_hoist'])
                W(f"static inline void prep_bm_pair_{psfx}(")
                W("    const double* __restrict__ h1, const double* __restrict__ h2,")
                W("    const double* __restrict__ k,")
                W("    double* __restrict__ hc1, double* __restrict__ hb1,")
                W("    double* __restrict__ hc2, double* __restrict__ hb2,")
                W("    double* __restrict__ kc, double* __restrict__ kh)")
                W("{")
                W(f"    prep_bm_pair_b1_{psfx}(h1, hc1, hb1);")
                W(f"    prep_bm_pair_b2_{psfx}(h2, hc2, hb2);")
                W(f"    prep_bm_pair_k_{psfx}(k, kc, kh);")
                W("}")
                W("")

        blk_sz = 192
        n_b1 = max(1, (n_reps_1 + blk_sz - 1) // blk_sz)
        n_b2 = max(1, (n_reps_2 + blk_sz - 1) // blk_sz)
        for b in range(n_b1):
            sub = rep_terms_1[b * blk_sz:(b + 1) * blk_sz]
            W(f"PHMD_NOINLINE static void stage2_pair1_{psfx}_b{b}(")
            W("    const double* __restrict__ h1, const double* __restrict__ k,")
            if use_bm_cse:
                W("    const double* __restrict__ hc1, const double* __restrict__ hb1,")
                W("    const double* __restrict__ kc, const double* __restrict__ kh,")
            W("    double* __restrict__ out1)")
            W("{")
            W("    (void)h1; (void)k; (void)out1;")
            if use_bm_cse:
                W("    (void)hc1; (void)hb1; (void)kc; (void)kh;")
            for idx, terms in sub:
                if use_estrin:
                    emit_estrin_accum(W, "    ", f"out1[{idx}]", terms, "double", chunk_size=32)
                else:
                    _emit_packed_accum_lines(W, f"    out1[{idx}] += ", terms)
            W("}")
            W("")
        for b in range(n_b2):
            sub = rep_terms_2[b * blk_sz:(b + 1) * blk_sz]
            W(f"PHMD_NOINLINE static void stage2_pair2_{psfx}_b{b}(")
            W("    const double* __restrict__ h2, const double* __restrict__ k,")
            if use_bm_cse:
                W("    const double* __restrict__ hc2, const double* __restrict__ hb2,")
                W("    const double* __restrict__ kc, const double* __restrict__ kh,")
            W("    double* __restrict__ out2)")
            W("{")
            W("    (void)h2; (void)k; (void)out2;")
            if use_bm_cse:
                W("    (void)hc2; (void)hb2; (void)kc; (void)kh;")
            for idx, terms in sub:
                if use_estrin:
                    emit_estrin_accum(W, "    ", f"out2[{idx}]", terms, "double", chunk_size=32)
                else:
                    _emit_packed_accum_lines(W, f"    out2[{idx}] += ", terms)
            W("}")
            W("")

    mj_scale_name_1 = {(m, j): f"s1_{m}{j}" for (m, j) in plan1['mj_pairs']}
    mj_scale_name_2 = {(m, j): f"s2_{m}{j}" for (m, j) in plan2['mj_pairs']}

    if use_ket_simd:
        W(f"static inline void eval_ket_simd_pair_{psfx}(")
        if shift_on_bra:
            W("    const PhmdSimdPairD& kp,")
            W("    const PrimPairD* __restrict__ bra_prims_1,")
            W("    const PrimPairD* __restrict__ bra_prims_2, int n_bra_prim,")
        else:
            W("    const PhmdSimdPairD& kp, PhmdSimd ket_sn2,")
            W("    const PrimPairD* __restrict__ bra_prims, int n_bra_prim,")
        W("    double rij, double ikx, double ikz, double klx, double klz,")
        if not coplanar:
            W("    double PQy_s, double PQy2_s,")
        W("    const PhmdCoreParams& core,")
        W("    PhmdSimd* __restrict__ out1, PhmdSimd* __restrict__ out2)")
        W("{")
        if not coplanar:
            W("    (void)PQy_s;")
        W("    const PhmdSimd eta     = kp.zeta;")
        W("    const PhmdSimd inv_eta = kp.inv_zeta;")
        W("    const PhmdSimd sigma_k = 0.5 * inv_eta;")
        W("    const PhmdSimd w       = kp.exj_over_zeta;")
        W("    const PhmdSimd QCx     = w * klx;")
        W("    const PhmdSimd QCz     = w * klz;")
        W("    const PhmdSimd QDx     = QCx - klx;")
        W("    const PhmdSimd QDz     = QCz - klz;")
        W("    const PhmdSimd Qx      = ikx + QCx;")
        W("    const PhmdSimd Qz      = ikz + QCz;")
        W("    const PhmdSimd PQx     = -Qx;")
        if coplanar:
            W("    const PhmdSimd PQxy2   = PQx * PQx;")
        else:
            W("    const PhmdSimd PQy     = phmd_broadcast(PQy_s);")
            W("    const PhmdSimd PQxy2   = PQx * PQx + PQy2_s;")
        if shift_on_bra:
            W("    const PhmdSimd ket_pf   = kTwoPi52 * kp.scale_norm_over_zeta;")
        else:
            W("    const PhmdSimd ket_pf_1 = kTwoPi52 * kp.scale_norm_over_zeta;")
            W("    const PhmdSimd ket_pf_2 = kTwoPi52 * ket_sn2;")
        if union_ket_tuples:
            W(f"    PhmdSimd k[{len(union_ket_tuples)}];")
            for kt in union_ket_tuples:
                idx = union_ket_index[kt]
                expr = _ket_mono_build_expr_with(kt, union_ket_index, lambda i: f"k[{i}]")
                W(f"    k[{idx}] = {expr};")
            k_arg = "k"
        else:
            k_arg = "nullptr"
        W(f"    PhmdSimd h1[{n_acc1}] = {{}};")
        W(f"    PhmdSimd h2[{n_acc2}] = {{}};")
        W("    for (int ibra = 0; ibra < n_bra_prim; ++ibra) {")
        W("      const auto& bp        = " + ("bra_prims_1[ibra];" if shift_on_bra else "bra_prims[ibra];"))
        W("      const double zeta     = bp.zeta;")
        W("      const double inv_zeta = bp.inv_zeta;")
        W("      const double sigma_b  = 0.5 * inv_zeta;")
        W("      const double PAz      = bp.exj_over_zeta * rij;")
        W("      const double PBz      = PAz - rij;")
        W("      const PhmdSimd ze         = zeta + eta;")
        W("      const PhmdSimd inv_ze     = 1.0 / ze;")
        W("      const PhmdSimd rho        = (zeta * eta) * inv_ze;")
        W("      const PhmdSimd inv_sqrtze = phmd_sqrt(inv_ze);")
        W("      const PhmdSimd PQz        = PAz - Qz;")
        W("      const PhmdSimd T          = rho * (PQxy2 + PQz * PQz);")
        W(f"      PhmdSimd F[{L_total_max + 1}];")
        W(f"      boys_func_maybe_lr_phmd(T, rho, {L_total_max}, F, core);")
        if shift_on_bra:
            W("      const PhmdSimd pf_1 = (ket_pf * bra_prims_1[ibra].scale_norm_over_zeta) * inv_sqrtze;")
            W("      const PhmdSimd pf_2 = (ket_pf * bra_prims_2[ibra].scale_norm_over_zeta) * inv_sqrtze;")
        else:
            W("      const PhmdSimd pf_1 = (ket_pf_1 * bp.scale_norm_over_zeta) * inv_sqrtze;")
            W("      const PhmdSimd pf_2 = (ket_pf_2 * bp.scale_norm_over_zeta) * inv_sqrtze;")
        if max_m >= 1:
            W(f"      PhmdSimd rF[{max_m + 1}];")
            W("      rF[0] = F[0];")
            W("      { const PhmdSimd n2r = -2.0 * rho; PhmdSimd fac = n2r;")
            W("        rF[1] = fac * F[1];")
            for m in range(2, max_m + 1):
                W(f"        fac *= n2r; rF[{m}] = fac * F[{m}];")
            W("      }")
        if max_j >= 2:
            W(f"      PhmdSimd pqzp[{max_j + 1}];")
            W("      pqzp[0] = phmd_broadcast(1.0); pqzp[1] = PQz;")
            for j in range(2, max_j + 1):
                W(f"      pqzp[{j}] = pqzp[{j - 1}] * PQz;")
        for bt in union_bra_tuples:
            i = union_bra_index[bt]
            W(f"      const double b{i} = {_bra_mono_cxx(bt)};")
        for (m, j) in plan1['mj_pairs']:
            parts = ["pf_1", "F[0]" if m == 0 else f"rF[{m}]"]
            if j == 1:
                parts.append("PQz")
            elif j >= 2:
                parts.append(f"pqzp[{j}]")
            W(f"      const PhmdSimd {mj_scale_name_1[(m, j)]} = {' * '.join(parts)};")
        for (m, j) in plan2['mj_pairs']:
            parts = ["pf_2", "F[0]" if m == 0 else f"rF[{m}]"]
            if j == 1:
                parts.append("PQz")
            elif j >= 2:
                parts.append(f"pqzp[{j}]")
            W(f"      const PhmdSimd {mj_scale_name_2[(m, j)]} = {' * '.join(parts)};")
        for key in plan1['acc_keys']:
            m, j, bt = key
            sc = mj_scale_name_1[(m, j)]
            hi = plan1['acc_index'][key]
            W(f"      h1[{hi}] += {sc};" if not any(bt) else f"      h1[{hi}] += {sc} * b{union_bra_index[bt]};")
        for key in plan2['acc_keys']:
            m, j, bt = key
            sc = mj_scale_name_2[(m, j)]
            hi = plan2['acc_index'][key]
            W(f"      h2[{hi}] += {sc};" if not any(bt) else f"      h2[{hi}] += {sc} * b{union_bra_index[bt]};")
        W("    }")
        W(f"    stage2_pair_{psfx}<PhmdSimd, true>(h1, h2, {k_arg}, out1, out2);")
        W("}")
        W("")

    # 4-lane inner ibra-SIMD step helper for pair kernels.
    W(f"{pair_bra_qual} void eval_bra_simd_pair_{psfx}(")
    if shift_on_bra:
        W("    const PhmdSimdPairD& bp, PhmdSimd bra_sn2,")
        W("    double eta, double Qz, double PQxy2, double ket_pf, double rij,")
    else:
        W("    const PhmdSimdPairD& bp,")
        W("    double eta, double Qz, double PQxy2, double ket_pf_1, double ket_pf_2, double rij,")
    W("    const PhmdCoreParams& core,")
    W("    PhmdSimd* __restrict__ vh1, PhmdSimd* __restrict__ vh2)")
    W("{")
    W("    const PhmdSimd zeta       = bp.zeta;")
    W("    const PhmdSimd inv_zeta   = bp.inv_zeta;")
    W("    const PhmdSimd sigma_b    = 0.5 * inv_zeta;")
    W("    const PhmdSimd PAz        = bp.exj_over_zeta * rij;")
    W("    const PhmdSimd PBz        = PAz - rij;")
    W("    const PhmdSimd ze         = zeta + eta;")
    W("    const PhmdSimd inv_ze     = 1.0 / ze;")
    W("    const PhmdSimd rho        = (zeta * eta) * inv_ze;")
    W("    const PhmdSimd inv_sqrtze = phmd_sqrt(inv_ze);")
    W("    const PhmdSimd PQz        = PAz - Qz;")
    W("    const PhmdSimd T          = rho * (PQxy2 + PQz * PQz);")
    W(f"    PhmdSimd F[{L_total_max + 1}];")
    W(f"    boys_func_maybe_lr_phmd(T, rho, {L_total_max}, F, core);")
    if shift_on_bra:
        W("    const PhmdSimd pf_1 = (ket_pf * bp.scale_norm_over_zeta) * inv_sqrtze;")
        W("    const PhmdSimd pf_2 = (ket_pf * bra_sn2) * inv_sqrtze;")
    else:
        W("    const PhmdSimd pf_1 = (ket_pf_1 * bp.scale_norm_over_zeta) * inv_sqrtze;")
        W("    const PhmdSimd pf_2 = (ket_pf_2 * bp.scale_norm_over_zeta) * inv_sqrtze;")
    if use_estrin:
        emit_estrin_rf(W, "    ", max_m, "PhmdSimd")
        if max_j >= 2:
            emit_estrin_powers(W, "    ", "pqzp", "PQz", max_j, "PhmdSimd", "phmd_broadcast(1.0)")
    else:
        if max_m >= 1:
            W(f"    PhmdSimd rF[{max_m + 1}];")
            W("    rF[0] = F[0];")
            W("    { const PhmdSimd n2r = -2.0 * rho; PhmdSimd fac = n2r;")
            W("      rF[1] = fac * F[1];")
            for m in range(2, max_m + 1):
                W(f"      fac *= n2r; rF[{m}] = fac * F[{m}];")
            W("    }")
        if max_j >= 2:
            W(f"    PhmdSimd pqzp[{max_j + 1}];")
            W("    pqzp[0] = phmd_broadcast(1.0); pqzp[1] = PQz;")
            for j in range(2, max_j + 1):
                W(f"    pqzp[{j}] = pqzp[{j - 1}] * PQz;")
    for bt in union_bra_tuples:
        i = union_bra_index[bt]
        W(f"    const PhmdSimd b{i} = {_bra_mono_cxx(bt)};")
    for (m, j) in plan1['mj_pairs']:
        parts = ["pf_1", "F[0]" if m == 0 else f"rF[{m}]"]
        if j == 1:
            parts.append("PQz")
        elif j >= 2:
            parts.append(f"pqzp[{j}]")
        W(f"    const PhmdSimd {mj_scale_name_1[(m, j)]} = {' * '.join(parts)};")
    for (m, j) in plan2['mj_pairs']:
        parts = ["pf_2", "F[0]" if m == 0 else f"rF[{m}]"]
        if j == 1:
            parts.append("PQz")
        elif j >= 2:
            parts.append(f"pqzp[{j}]")
        W(f"    const PhmdSimd {mj_scale_name_2[(m, j)]} = {' * '.join(parts)};")
    for key in plan1['acc_keys']:
        m, j, bt = key
        sc = mj_scale_name_1[(m, j)]
        hi = plan1['acc_index'][key]
        W(f"    vh1[{hi}] += {sc};" if not any(bt) else f"    vh1[{hi}] += {sc} * b{union_bra_index[bt]};")
    for key in plan2['acc_keys']:
        m, j, bt = key
        sc = mj_scale_name_2[(m, j)]
        hi = plan2['acc_index'][key]
        W(f"    vh2[{hi}] += {sc};" if not any(bt) else f"    vh2[{hi}] += {sc} * b{union_bra_index[bt]};")
    W("}")
    W("")

    W(f"void {name}(")
    if shift_on_bra:
        W("    const PrimPairD* bra_prims_1, const PrimPairD* bra_prims_2, int n_bra_prim,")
        W("    const PrimPairD* ket_prims, int n_ket_prim,")
    else:
        W("    const PrimPairD* bra_prims, int n_bra_prim,")
        W("    const PrimPairD* ket_prims_1, const PrimPairD* ket_prims_2, int n_ket_prim,")
    W("    const PhRotation& ph,")
    W("    double* __restrict__ result_rotated_1,")
    W("    double* __restrict__ result_rotated_2)")
    W("{")
    W(f"    for (int i = 0; i < {plan1['neri']}; ++i) result_rotated_1[i] = 0.0;")
    W(f"    for (int i = 0; i < {plan2['neri']}; ++i) result_rotated_2[i] = 0.0;")
    W("")
    W("    const double rij  = ph.rij;")
    W("    const double ikx  = ph.xyzik[0];")
    if not coplanar:
        W("    const double iky  = ph.xyzik[1];")
    W("    const double ikz  = ph.xyzik[2];")
    W("    const double klx  = ph.xzkl[0];")
    W("    const double klz  = ph.xzkl[1];")
    if not coplanar:
        W("    const double PQy  = -iky;")
        W("    const double PQy2 = PQy * PQy;")
    W("")

    W("    int iket = 0;")
    if use_ket_simd:
        W("    if (n_ket_prim >= 2) {")
        W(f"      PhmdSimd v_out1[{n_reps_1}] = {{}};")
        W(f"      PhmdSimd v_out2[{n_reps_2}] = {{}};")
        W("      for (; iket + 2 <= n_ket_prim; iket += 4) {")
        W("        const int rem = n_ket_prim - iket;")
        pqy_args = "" if coplanar else "PQy, PQy2, "
        if shift_on_bra:
            W(f"        eval_ket_simd_pair_{psfx}(")
            W("            rem >= 4 ? load_prim_pair_d_phmd4(ket_prims + iket)")
            W("                     : load_prim_pair_d_phmd_tail(ket_prims + iket, rem),")
            W(f"            bra_prims_1, bra_prims_2, n_bra_prim, rij, ikx, ikz, klx, klz, {pqy_args}ph.core, v_out1, v_out2);")
        else:
            W(f"        eval_ket_simd_pair_{psfx}(")
            W("            rem >= 4 ? load_prim_pair_d_phmd4(ket_prims_1 + iket)")
            W("                     : load_prim_pair_d_phmd_tail(ket_prims_1 + iket, rem),")
            W("            rem >= 4 ? load_scale_norm_phmd4(ket_prims_2 + iket)")
            W("                     : load_scale_norm_phmd_tail(ket_prims_2 + iket, rem),")
            W(f"            bra_prims, n_bra_prim, rij, ikx, ikz, klx, klz, {pqy_args}ph.core, v_out1, v_out2);")
        W("      }")
        if active_reps_1 == list(range(n_reps_1)):
            W(f"      hsum_phmd_to_scalar_add(v_out1, {n_reps_1}, nullptr, result_rotated_1);")
        else:
            csv1 = ", ".join(str(r) for r in active_reps_1)
            W(f"      static constexpr int kRepMap1[{n_reps_1}] = {{{csv1}}};")
            W(f"      hsum_phmd_to_scalar_add(v_out1, {n_reps_1}, kRepMap1, result_rotated_1);")
        if active_reps_2 == list(range(n_reps_2)):
            W(f"      hsum_phmd_to_scalar_add(v_out2, {n_reps_2}, nullptr, result_rotated_2);")
        else:
            csv2 = ", ".join(str(r) for r in active_reps_2)
            W(f"      static constexpr int kRepMap2[{n_reps_2}] = {{{csv2}}};")
            W(f"      hsum_phmd_to_scalar_add(v_out2, {n_reps_2}, kRepMap2, result_rotated_2);")
        W("    }")

    W("    for (; iket < n_ket_prim; ++iket) {")
    W("      const auto& kp        = " + ("ket_prims[iket];" if shift_on_bra else "ket_prims_1[iket];"))
    W("      const double eta      = kp.zeta;")
    W("      const double inv_eta  = kp.inv_zeta;")
    W("      const double sigma_k  = 0.5 * inv_eta;")
    W("      const double w        = kp.exj_over_zeta;")
    W("      const double QCx      = w * klx;")
    W("      const double QCz      = w * klz;")
    W("      const double QDx      = QCx - klx;")
    W("      const double QDz      = QCz - klz;")
    W("      const double Qx       = ikx + QCx;")
    W("      const double Qz       = ikz + QCz;")
    W("      const double PQx      = -Qx;")
    if coplanar:
        W("      const double PQxy2    = PQx * PQx;")
    else:
        W("      const double PQxy2    = PQx * PQx + PQy2;")
    if shift_on_bra:
        W("      const double ket_pf   = kTwoPi52 * kp.scale_norm_over_zeta;")
    else:
        W("      const double ket_pf_1 = kTwoPi52 * ket_prims_1[iket].scale_norm_over_zeta;")
        W("      const double ket_pf_2 = kTwoPi52 * ket_prims_2[iket].scale_norm_over_zeta;")

    if union_ket_tuples:
        W(f"      double k[{len(union_ket_tuples)}];")
        if use_estrin:
            for idx, expr in emit_min_depth_ket_monomials(
                union_ket_tuples, union_ket_index, lambda i: f"k[{i}]"
            ):
                W(f"      k[{idx}] = {expr};")
        else:
            for kt in union_ket_tuples:
                idx = union_ket_index[kt]
                expr = _ket_mono_build_expr_with(kt, union_ket_index, lambda i: f"k[{i}]")
                W(f"      k[{idx}] = {expr};")
        k_arg = "k"
    else:
        k_arg = "nullptr"

    W(f"      double h1[{n_acc1}] = {{}};")
    W(f"      double h2[{n_acc2}] = {{}};")
    W("      int ibra = 0;")
    W("      if (n_bra_prim >= 2) {")
    W(f"        PhmdSimd vh1[{n_acc1}] = {{}};")
    W(f"        PhmdSimd vh2[{n_acc2}] = {{}};")
    W("        for (; ibra + 2 <= n_bra_prim; ibra += 4) {")
    W("          const int rem = n_bra_prim - ibra;")
    if shift_on_bra:
        W(f"          eval_bra_simd_pair_{psfx}(")
        W("              rem >= 4 ? load_prim_pair_d_phmd4(bra_prims_1 + ibra)")
        W("                       : load_prim_pair_d_phmd_tail(bra_prims_1 + ibra, rem),")
        W("              rem >= 4 ? load_scale_norm_phmd4(bra_prims_2 + ibra)")
        W("                       : load_scale_norm_phmd_tail(bra_prims_2 + ibra, rem),")
        W("              eta, Qz, PQxy2, ket_pf, rij, ph.core, vh1, vh2);")
    else:
        W(f"          eval_bra_simd_pair_{psfx}(")
        W("              rem >= 4 ? load_prim_pair_d_phmd4(bra_prims + ibra)")
        W("                       : load_prim_pair_d_phmd_tail(bra_prims + ibra, rem),")
        W("              eta, Qz, PQxy2, ket_pf_1, ket_pf_2, rij, ph.core, vh1, vh2);")
    W("        }")
    W(f"        hsum_phmd_to_scalar_add(vh1, {n_acc1}, nullptr, h1);")
    W(f"        hsum_phmd_to_scalar_add(vh2, {n_acc2}, nullptr, h2);")
    W("      }")

    W("      for (; ibra < n_bra_prim; ++ibra) {")
    W("        const auto& bp        = " + ("bra_prims_1[ibra];" if shift_on_bra else "bra_prims[ibra];"))
    W("        const double zeta     = bp.zeta;")
    W("        const double inv_zeta = bp.inv_zeta;")
    W("        const double sigma_b  = 0.5 * inv_zeta;")
    W("        const double PAz      = bp.exj_over_zeta * rij;")
    W("        const double PBz      = PAz - rij;")
    W("        const double ze       = zeta + eta;")
    W("        const double inv_ze   = 1.0 / ze;")
    W("        const double rho      = zeta * eta * inv_ze;")
    W("        const double inv_sqrtze = std::sqrt(inv_ze);")
    W("        const double PQz      = PAz - Qz;")
    W("        const double T        = rho * (PQxy2 + PQz*PQz);")
    W(f"        double F[{L_total_max + 1}];")
    W(f"        boys_func_maybe_lr(T, rho, {L_total_max}, F, ph.core);")
    if shift_on_bra:
        W("        const double pf_1 = ket_pf * bra_prims_1[ibra].scale_norm_over_zeta * inv_sqrtze;")
        W("        const double pf_2 = ket_pf * bra_prims_2[ibra].scale_norm_over_zeta * inv_sqrtze;")
    else:
        W("        const double pf_1 = ket_pf_1 * bp.scale_norm_over_zeta * inv_sqrtze;")
        W("        const double pf_2 = ket_pf_2 * bp.scale_norm_over_zeta * inv_sqrtze;")
    if use_estrin:
        emit_estrin_rf(W, "        ", max_m, "double")
        if max_j >= 2:
            emit_estrin_powers(W, "        ", "pqzp", "PQz", max_j, "double", "1.0")
    else:
        if max_m >= 1:
            W(f"        double rF[{max_m + 1}];")
            W("        rF[0] = F[0];")
            W("        { const double n2r = -2.0 * rho; double fac = n2r;")
            W("          rF[1] = fac * F[1];")
            for m in range(2, max_m + 1):
                W(f"          fac *= n2r; rF[{m}] = fac * F[{m}];")
            W("        }")
        if max_j >= 2:
            W(f"        double pqzp[{max_j + 1}];")
            W("        pqzp[0] = 1.0; pqzp[1] = PQz;")
            for j in range(2, max_j + 1):
                W(f"        pqzp[{j}] = pqzp[{j - 1}] * PQz;")
    for bt in union_bra_tuples:
        i = union_bra_index[bt]
        W(f"        const double b{i} = {_bra_mono_cxx(bt)};")
    for (m, j) in plan1['mj_pairs']:
        parts = ["pf_1", "F[0]" if m == 0 else f"rF[{m}]"]
        if j == 1:
            parts.append("PQz")
        elif j >= 2:
            parts.append(f"pqzp[{j}]")
        W(f"        const double {mj_scale_name_1[(m, j)]} = {' * '.join(parts)};")
    for (m, j) in plan2['mj_pairs']:
        parts = ["pf_2", "F[0]" if m == 0 else f"rF[{m}]"]
        if j == 1:
            parts.append("PQz")
        elif j >= 2:
            parts.append(f"pqzp[{j}]")
        W(f"        const double {mj_scale_name_2[(m, j)]} = {' * '.join(parts)};")
    for key in plan1['acc_keys']:
        m, j, bt = key
        sc = mj_scale_name_1[(m, j)]
        hi = plan1['acc_index'][key]
        W(f"        h1[{hi}] += {sc};" if not any(bt) else f"        h1[{hi}] += {sc} * b{union_bra_index[bt]};")
    for key in plan2['acc_keys']:
        m, j, bt = key
        sc = mj_scale_name_2[(m, j)]
        hi = plan2['acc_index'][key]
        W(f"        h2[{hi}] += {sc};" if not any(bt) else f"        h2[{hi}] += {sc} * b{union_bra_index[bt]};")
    W("      }  // bra")

    if use_ket_simd:
        W(f"      stage2_pair_{psfx}<double, false>(h1, h2, {k_arg}, result_rotated_1, result_rotated_2);")
    else:
        blk_sz = 192
        n_b1 = max(1, (n_reps_1 + blk_sz - 1) // blk_sz)
        n_b2 = max(1, (n_reps_2 + blk_sz - 1) // blk_sz)
        if use_bm_cse:
            n_hc1 = max(len(s2p['bra_cubes_1']), 1)
            n_hb1 = max(len(s2p['bra_hoist_1']), 1)
            n_hc2 = max(len(s2p['bra_cubes_2']), 1)
            n_hb2 = max(len(s2p['bra_hoist_2']), 1)
            n_kc = max(len(s2p['ket_cubes']), 1)
            n_kh = max(len(s2p['ket_hoist']), 1)
            n_bm_tot = n_hc1 + n_hb1 + n_hc2 + n_hb2 + n_kc + n_kh
            if n_bm_tot > 512:
                W(f"      double* bm_scr = phmd_tn_scratch().bm_buf({n_bm_tot});")
                W("      double* hc1 = bm_scr;")
                W(f"      double* hb1 = hc1 + {n_hc1};")
                W(f"      double* hc2 = hb1 + {n_hb1};")
                W(f"      double* hb2 = hc2 + {n_hc2};")
                W(f"      double* kc  = hb2 + {n_hb2};")
                W(f"      double* kh  = kc  + {n_kc};")
            else:
                W(f"      double hc1[{n_hc1}], hb1[{n_hb1}], hc2[{n_hc2}], hb2[{n_hb2}], kc[{n_kc}], kh[{n_kh}];")
            W(f"      prep_bm_pair_{psfx}(h1, h2, {k_arg}, hc1, hb1, hc2, hb2, kc, kh);")
            for b in range(n_b1):
                W(f"      stage2_pair1_{psfx}_b{b}(h1, {k_arg}, hc1, hb1, kc, kh, result_rotated_1);")
            for b in range(n_b2):
                W(f"      stage2_pair2_{psfx}_b{b}(h2, {k_arg}, hc2, hb2, kc, kh, result_rotated_2);")
        else:
            for b in range(n_b1):
                W(f"      stage2_pair1_{psfx}_b{b}(h1, {k_arg}, result_rotated_1);")
            for b in range(n_b2):
                W(f"      stage2_pair2_{psfx}_b{b}(h2, {k_arg}, result_rotated_2);")
    W("    }  // ket")

    copy1 = [
        (idx, rep) for idx, rep in sorted(plan1['representative_of'].items())
        if idx != rep and plan1['reduced_groups'].get(rep)
    ]
    if copy1:
        W("")
        for idx, rep in copy1:
            W(f"    result_rotated_1[{idx}] = result_rotated_1[{rep}];")
    copy2 = [
        (idx, rep) for idx, rep in sorted(plan2['representative_of'].items())
        if idx != rep and plan2['reduced_groups'].get(rep)
    ]
    if copy2:
        W("")
        for idx, rep in copy2:
            W(f"    result_rotated_2[{idx}] = result_rotated_2[{rep}];")
    W("}")
    return _drop_unused_locals("\n".join(lines))


# ---- Split Kernel Generator (`3222_split`: BM-CSE + TSP + DP + TN-UV) -------

def _split_block_name(la: int, lb: int, lc: int, ld: int, block: int) -> str:
    return f"compute_eri_{la}{lb}{lc}{ld}_ph_block_{block:03d}"


def _split_signature(name: str) -> str:
    return (
        f"void {name}(\n"
        f"    const double* __restrict__ h,\n"
        f"    const double* __restrict__ k,\n"
        f"    const double* __restrict__ hc,\n"
        f"    const double* __restrict__ hb,\n"
        f"    const double* __restrict__ kc,\n"
        f"    const double* __restrict__ kh,\n"
        f"    double* __restrict__ result_rotated)"
    )


def gen_kernel_ph_split_block(la: int, lb: int, lc: int, ld: int, block: int, block_rep_terms) -> str:
    name = _split_block_name(la, lb, lc, ld, block)
    lines = [
        "// Auto-generated BM-Cube-CSE + TSP + DP-Affinity PH+MD split Stage-2 block.",
        f"// ({la}{lb}|{lc}{ld}) affinity block {block:03d} ({len(block_rep_terms)} active reps).",
        _split_signature(name),
        "{",
        "    (void)h; (void)k; (void)hc; (void)hb; (void)kc; (void)kh; (void)result_rotated;",
    ]
    W = lines.append
    for idx, terms in block_rep_terms:
        _emit_packed_accum_lines(W, f"    result_rotated[{idx}] += ", terms)
    W("}")
    W("")
    return "\n".join(lines)


def gen_kernel_ph_split_driver(plan, s2_plan, nblocks: int, uv_plan) -> str:
    la, lb, lc, ld = plan['la'], plan['lb'], plan['lc'], plan['ld']
    tag = f"{la}{lb}{lc}{ld}"
    neri = plan['neri']
    L_total = plan['L_total']
    acc_keys = plan['acc_keys']
    mj_pairs = plan['mj_pairs']
    max_m = plan['max_m']
    max_j = plan['max_j']
    nontriv_bra = plan['nontriv_bra']
    bra_mono_index = plan['bra_mono_index']
    acc_index = plan['acc_index']
    representative_of = plan['representative_of']
    reduced_groups = plan['reduced_groups']
    hoisted = plan['hoisted']
    ket_mono_indices = plan['ket_mono_indices']
    n_acc = len(acc_keys)

    lines = [gen_ph_header()]
    W = lines.append
    W(f"// Split driver for ({la}{lb}|{lc}{ld}) PH+MD kernel:")
    W(f"//   {neri} integrals, L_total={L_total}, {n_acc} accumulators, {len(hoisted)} ket monomials,")
    W(f"//   TN-UV-Hybrid 4-ket SIMD fast-path (n_ket_prim >= 4) +")
    W(f"//   BM-Cube-CSE + TSP + Exact DP {nblocks}-block Stage-2 assembly.")
    for block in range(nblocks):
        W(_split_signature(_split_block_name(la, lb, lc, ld, block)) + ";")
    W("")

    if uv_plan is not None:
        _emit_tn_uv_hybrid_helpers(W, f"{tag}_split", plan, uv_plan)

    _emit_bm_prep_blocks(W, f"prep_bm_bra_{tag}_split", "h", "hc", "hb",
                         s2_plan['bra_cubes'], s2_plan['bra_hoist'])
    _emit_bm_prep_blocks(W, f"prep_bm_ket_{tag}_split", "k", "kc", "kh",
                         s2_plan['ket_cubes'], s2_plan['ket_hoist'])

    W(f"static void eval_bra_simd_step_{tag}_split(")
    W("    const PhmdSimdPairD& bp,")
    W("    double eta, double Qz, double PQxy2, double ket_pf, double rij,")
    W("    const PhmdCoreParams& core,")
    W("    PhmdSimd* __restrict__ vh)")
    W("{")
    _emit_bra_simd_body_single(W, plan, use_estrin=False, indent="    ")
    W("}")
    W("")

    W(f"void compute_eri_{tag}_ph(")
    W("    const PrimPairD* bra_prims, int n_bra_prim,")
    W("    const PrimPairD* ket_prims, int n_ket_prim,")
    W("    const PhRotation& ph,")
    W("    double* __restrict__ result_rotated)")
    W("{")
    W(f"    for (int i = 0; i < {neri}; ++i) result_rotated[i] = 0.0;")
    W("")
    W("    const double rij  = ph.rij;")
    W("    const double ikx  = ph.xyzik[0];")
    W("    const double iky  = ph.xyzik[1];")
    W("    const double ikz  = ph.xyzik[2];")
    W("    const double klx  = ph.xzkl[0];")
    W("    const double klz  = ph.xzkl[1];")
    W("    const double PQy  = -iky;")
    W("    const double PQy2 = PQy * PQy;")
    W("")
    W("    int iket = 0;")
    if uv_plan is not None:
        n_e = uv_plan['n_e']
        W("    if (n_ket_prim >= 4) {")
        W("      auto& tn_scr = phmd_tn_scratch();")
        W(f"      PhmdSimd* __restrict__ vw = tn_scr.vw_zero({n_e});")
        W("      for (; iket + 2 <= n_ket_prim; iket += 4) {")
        W("        const int rem = n_ket_prim - iket;")
        W(f"        eval_ket4_uv_{tag}_split(")
        W("            rem >= 4 ? load_prim_pair_d_phmd4(ket_prims + iket)")
        W("                     : load_prim_pair_d_phmd_tail(ket_prims + iket, rem),")
        W("            bra_prims, n_bra_prim, rij, ikx, ikz, klx, klz, PQy, PQy2, ph.core, vw);")
        W("      }")
        W(f"      double* __restrict__ w_tot = tn_scr.w_tot_zero({n_e});")
        W(f"      hsum_phmd_to_scalar_add(vw, {n_e}, nullptr, w_tot);")
        W(f"      assemble_uv_out_{tag}_split(w_tot, result_rotated);")
        W("    }")

    W("    for (; iket < n_ket_prim; ++iket) {")
    W("      const auto& kp        = ket_prims[iket];")
    W("      const double eta      = kp.zeta;")
    W("      const double inv_eta  = kp.inv_zeta;")
    W("      const double sigma_k  = 0.5 * inv_eta;")
    W("      const double w        = kp.exj_over_zeta;")
    W("      const double QCx      = w * klx;")
    W("      const double QCz      = w * klz;")
    W("      const double QDx      = QCx - klx;")
    W("      const double QDz      = QCz - klz;")
    W("      const double Qx       = ikx + QCx;")
    W("      const double Qz       = ikz + QCz;")
    W("      const double PQx      = -Qx;")
    W("      const double PQxy2    = PQx * PQx + PQy2;")
    W("      const double ket_pf   = kTwoPi52 * kp.scale_norm_over_zeta;")
    W("")
    if hoisted:
        W(f"      double k[{len(hoisted)}];")
        for kt in hoisted:
            idx = ket_mono_indices[kt]
            expr = _ket_mono_build_expr_with(kt, ket_mono_indices, lambda i: f"k[{i}]")
            W(f"      k[{idx}] = {expr};")
        k_arg = "k"
    else:
        k_arg = "nullptr"

    W(f"      double h[{n_acc}] = {{}};")
    W("      int ibra = 0;")
    W("      if (n_bra_prim >= 2) {")
    W(f"        PhmdSimd vh[{n_acc}] = {{}};")
    W("        for (; ibra + 2 <= n_bra_prim; ibra += 4) {")
    W("          const int rem = n_bra_prim - ibra;")
    W(f"          eval_bra_simd_step_{tag}_split(")
    W("              rem >= 4 ? load_prim_pair_d_phmd4(bra_prims + ibra)")
    W("                       : load_prim_pair_d_phmd_tail(bra_prims + ibra, rem),")
    W("              eta, Qz, PQxy2, ket_pf, rij, ph.core, vh);")
    W("        }")
    W(f"        hsum_phmd_to_scalar_add(vh, {n_acc}, nullptr, h);")
    W("      }")

    W("      for (; ibra < n_bra_prim; ++ibra) {")
    W("        const auto& bp        = bra_prims[ibra];")
    W("        const double zeta     = bp.zeta;")
    W("        const double inv_zeta = bp.inv_zeta;")
    W("        const double sigma_b  = 0.5 * inv_zeta;")
    W("        const double PAz      = bp.exj_over_zeta * rij;")
    W("        const double PBz      = PAz - rij;")
    W("        const double ze       = zeta + eta;")
    W("        const double inv_ze   = 1.0 / ze;")
    W("        const double rho      = zeta * eta * inv_ze;")
    W("        const double inv_sqrtze = std::sqrt(inv_ze);")
    W("        const double PQz      = PAz - Qz;")
    W("        const double T        = rho * (PQxy2 + PQz*PQz);")
    W(f"        double F[{L_total + 1}];")
    W(f"        boys_func_maybe_lr(T, rho, {L_total}, F, ph.core);")
    W("        const double pf = ket_pf * bp.scale_norm_over_zeta * inv_sqrtze;")
    if max_m >= 1:
        W(f"        double rF[{max_m + 1}];")
        W("        rF[0] = F[0];")
        W("        { const double n2r = -2.0 * rho; double fac = n2r;")
        W("          rF[1] = fac * F[1];")
        for m in range(2, max_m + 1):
            W(f"          fac *= n2r; rF[{m}] = fac * F[{m}];")
        W("        }")
    if max_j >= 2:
        W(f"        double pqzp[{max_j + 1}];")
        W("        pqzp[0] = 1.0; pqzp[1] = PQz;")
        for j in range(2, max_j + 1):
            W(f"        pqzp[{j}] = pqzp[{j - 1}] * PQz;")
    if nontriv_bra:
        for bt in nontriv_bra:
            i = bra_mono_index[bt]
            W(f"        const double b{i} = {_bra_mono_cxx(bt)};")
    mj_scale_name = {(m, j): f"s{m}{j}" for (m, j) in mj_pairs}
    for (m, j) in mj_pairs:
        parts = ["pf", "F[0]" if m == 0 else f"rF[{m}]"]
        if j == 1:
            parts.append("PQz")
        elif j >= 2:
            parts.append(f"pqzp[{j}]")
        W(f"        const double {mj_scale_name[(m, j)]} = {' * '.join(parts)};")
    for key in acc_keys:
        m, j, bt = key
        scale = mj_scale_name[(m, j)]
        h = f"h[{acc_index[key]}]"
        if not any(bt):
            W(f"        {h} += {scale};")
        else:
            W(f"        {h} += {scale} * b{bra_mono_index[bt]};")
    W("      }  // bra")
    n_hc = max(len(s2_plan['bra_cubes']), 1)
    n_hb = max(len(s2_plan['bra_hoist']), 1)
    n_kc = max(len(s2_plan['ket_cubes']), 1)
    n_kh = max(len(s2_plan['ket_hoist']), 1)
    n_bm_tot = n_hc + n_hb + n_kc + n_kh
    if n_bm_tot > 512:
        W(f"      double* bm_scr = phmd_tn_scratch().bm_buf({n_bm_tot});")
        W("      double* hc = bm_scr;")
        W(f"      double* hb = hc + {n_hc};")
        W(f"      double* kc = hb + {n_hb};")
        W(f"      double* kh = kc + {n_kc};")
    else:
        W(f"      double hc[{n_hc}], hb[{n_hb}], kc[{n_kc}], kh[{n_kh}];")
    W(f"      prep_bm_bra_{tag}_split(h, hc, hb);")
    W(f"      prep_bm_ket_{tag}_split({k_arg}, kc, kh);")
    for block in range(nblocks):
        W(f"      {_split_block_name(la, lb, lc, ld, block)}(h, {k_arg}, hc, hb, kc, kh, result_rotated);")
    W("    }  // ket")

    copy_pairs = [
        (idx, rep) for idx, rep in sorted(representative_of.items())
        if idx != rep and reduced_groups.get(rep)
    ]
    if copy_pairs:
        W("")
        for idx, rep in copy_pairs:
            W(f"    result_rotated[{idx}] = result_rotated[{rep}];")
    W("}")
    W("")
    return _drop_unused_locals("\n".join(lines))


def gen_kernel_ph_split_files(la: int, lb: int, lc: int, ld: int, out_dir: str, block_size: int = 128):
    """Write a split PH+MD kernel as one driver plus Exact-DP affinity Stage-2 block TUs."""
    plan = _build_ph_cse_plan(la, lb, lc, ld, coplanar=False)
    nblocks = (plan['neri'] + block_size - 1) // block_size
    s2_plan = build_stage2_single_plan(plan, use_bm_cse=True, use_estrin=False)
    rep_terms = s2_plan['rep_terms']
    masks = extract_stage2_var_masks(rep_terms)
    tsp_tour = solve_tsp_greedy_2opt(masks)
    dp_blocks = partition_tour_dp_affinity(tsp_tour, masks, nblocks)
    uv_plan = build_tn_uv_hybrid_plan(plan)

    stem = f"md_f_kern_ph_{la}{lb}{lc}{ld}_split"
    os.makedirs(out_dir, exist_ok=True)
    written = []

    driver_path = os.path.join(out_dir, f"{stem}_driver.cpp")
    with open(driver_path, "w", encoding="utf-8") as f:
        f.write(wrap_translation_unit(gen_kernel_ph_split_driver(plan, s2_plan, nblocks, uv_plan)))
    written.append(driver_path)

    for block in range(nblocks):
        block_reps = [rep_terms[pos] for pos in dp_blocks[block]]
        block_path = os.path.join(out_dir, f"{stem}_block_{block:03d}.cpp")
        with open(block_path, "w", encoding="utf-8") as f:
            f.write(wrap_translation_unit(
                gen_kernel_ph_split_block(la, lb, lc, ld, block, block_reps)))
        written.append(block_path)
    return written


# ---- Canonical Quartet Tables & Dispatch Headers --------------------------

D_TYPES = [
    (2, 0, 0, 0), (2, 0, 1, 0), (2, 0, 1, 1), (2, 0, 2, 0),
    (2, 1, 0, 0), (2, 1, 1, 0), (2, 1, 1, 1), (2, 1, 2, 0), (2, 1, 2, 1),
    (2, 2, 0, 0), (2, 2, 1, 0), (2, 2, 1, 1), (2, 2, 2, 0), (2, 2, 2, 1), (2, 2, 2, 2),
]

SP_TYPES = [
    (0, 0, 0, 0),
    (1, 0, 0, 0),
    (1, 0, 1, 0), (1, 1, 0, 0),
    (1, 1, 1, 0),
    (1, 1, 1, 1),
]

ALL_TYPES = SP_TYPES + D_TYPES

F_TYPES = [
    (3, 0, 0, 0),                                                     # L=3
    (3, 0, 1, 0), (3, 1, 0, 0),                                       # L=4
    (3, 0, 1, 1), (3, 0, 2, 0), (3, 1, 1, 0), (3, 2, 0, 0),           # L=5
    (3, 0, 2, 1), (3, 0, 3, 0), (3, 1, 1, 1), (3, 1, 2, 0),           # L=6
    (3, 2, 1, 0), (3, 3, 0, 0),                                       # L=6
    (2, 2, 3, 0), (3, 1, 2, 1), (3, 1, 3, 0), (3, 2, 1, 1),           # L=7
    (3, 2, 2, 0), (3, 3, 1, 0),                                       # L=7
    (3, 1, 2, 2), (3, 1, 3, 1), (3, 2, 2, 1), (3, 2, 3, 0),           # L=8
    (3, 3, 1, 1), (3, 3, 2, 0),                                       # L=8
    (3, 2, 2, 2), (3, 2, 3, 1), (3, 3, 2, 1), (3, 3, 3, 0),           # L=9
    (3, 2, 3, 2), (3, 3, 2, 2), (3, 3, 3, 1),                         # L=10
    (3, 3, 3, 2),                                                     # L=11
]

F_L8_HOT_TYPES = [
    (3, 2, 2, 1),
    (3, 2, 3, 0),
    (3, 3, 1, 1),
    (3, 3, 2, 0),
]

ALL_SINGLE_PHMD_TYPES = (
    ALL_TYPES
    + [t for t in F_TYPES if sum(t) <= 7]
    + F_L8_HOT_TYPES
    + [(3, 1, 2, 2), (3, 1, 3, 1), (3, 2, 2, 2)]
)


def build_pair_dedup_list():
    """Return all 60 symmetry-deduplicated `(t1, slot, t2)` PH+MD derivative pairs."""
    can_types = sorted(
        [t for t in (ALL_TYPES + F_TYPES) if sum(t) <= 8],
        key=lambda x: (sum(x), x),
    )
    out = []
    for t1 in can_types:
        la, lb, lc, ld = t1
        for slot in range(4):
            if t1[slot] < 2:
                continue
            if slot >= 2 and la == lc and lb == ld:
                continue
            if slot == 1 and la == lb:
                continue
            if slot == 3 and lc == ld:
                continue
            t2 = list(t1)
            t2[slot] -= 2
            out.append((t1, slot, tuple(t2)))
    return out


def gen_coplanar_dispatch_header() -> str:
    """Emit `src/engine/generated/phmd_coplanar_dispatch.inc`."""
    lines = [
        "// SPDX-License-Identifier: Apache-2.0",
        "",
        "// Auto-generated C_s mirror-plane coplanar (PQy == 0) PH+MD declarations",
        "// and unified dispatcher (generated by tools/gen_eri_kernels.py).",
        "",
    ]
    W = lines.append
    for la, lb, lc, ld in ALL_SINGLE_PHMD_TYPES:
        tag = f"{la}{lb}{lc}{ld}"
        W(f"void compute_eri_{tag}_ph_coplanar("
          "const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);")
    W("")
    W("inline void dispatch_kernel_d_ph_coplanar(")
    W("    const PrimPairD* bra, int n_bra,")
    W("    const PrimPairD* ket, int n_ket,")
    W("    int la, int lb, int lc, int ld,")
    W("    const PhRotation& ph,")
    W("    double* result_rotated)")
    W("{")
    W("    const int type = ((la*4+lb)*4+lc)*4+ld;")
    W("    switch (type) {")
    for la, lb, lc, ld in ALL_SINGLE_PHMD_TYPES:
        tp = ((la * 4 + lb) * 4 + lc) * 4 + ld
        tag = f"{la}{lb}{lc}{ld}"
        W(f"      case {tp}: compute_eri_{tag}_ph_coplanar(bra, n_bra, ket, n_ket, ph, result_rotated); break;")
    W("      default: break;")
    W("    }")
    W("}")
    W("")
    return "\n".join(lines)


def gen_pair_dispatch_header() -> str:
    """Emit `src/engine/generated/phmd_pair_dispatch.inc` (general + coplanar dispatch)."""
    pairs = build_pair_dedup_list()
    lines = [
        "// SPDX-License-Identifier: Apache-2.0",
        "",
        "// Auto-generated PH+MD batched (raised+lowered) pair declarations and",
        "// unified dispatcher (generated by tools/gen_eri_kernels.py).",
        "",
    ]
    W = lines.append
    for t1, slot, _ in pairs:
        tag = f"{t1[0]}{t1[1]}{t1[2]}{t1[3]}_s{slot}"
        if slot < 2:
            W(f"void compute_eri_pair_{tag}_ph("
              "const PrimPairD*, const PrimPairD*, int, "
              "const PrimPairD*, int, const PhRotation&, double*, double*);")
        else:
            W(f"void compute_eri_pair_{tag}_ph("
              "const PrimPairD*, int, "
              "const PrimPairD*, const PrimPairD*, int, const PhRotation&, double*, double*);")
    W("")
    for t1, slot, _ in pairs:
        tag = f"{t1[0]}{t1[1]}{t1[2]}{t1[3]}_s{slot}"
        if slot < 2:
            W(f"void compute_eri_pair_{tag}_ph_coplanar("
              "const PrimPairD*, const PrimPairD*, int, "
              "const PrimPairD*, int, const PhRotation&, double*, double*);")
        else:
            W(f"void compute_eri_pair_{tag}_ph_coplanar("
              "const PrimPairD*, int, "
              "const PrimPairD*, const PrimPairD*, int, const PhRotation&, double*, double*);")
    W("")
    W("inline constexpr int phmd_pair_key(int la1, int lb1, int lc1, int ld1, int slot) noexcept")
    W("{")
    W("    return ((((la1 * 4 + lb1) * 4 + lc1) * 4 + ld1) * 4) + slot;")
    W("}")
    W("")
    W("inline bool phmd_has_pair_kernel(int la1, int lb1, int lc1, int ld1, int slot) noexcept")
    W("{")
    W("    if ((la1 | lb1 | lc1 | ld1 | slot) < 0 ||")
    W("        la1 > 3 || lb1 > 3 || lc1 > 3 || ld1 > 3 || slot > 3) {")
    W("        return false;")
    W("    }")
    W("    switch (phmd_pair_key(la1, lb1, lc1, ld1, slot)) {")
    keys = [
        ((((t1[0] * 4 + t1[1]) * 4 + t1[2]) * 4 + t1[3]) * 4 + slot)
        for t1, slot, _ in pairs
    ]
    for i in range(0, len(keys), 8):
        chunk = " ".join(f"case {k}:" for k in keys[i:i + 8])
        W(f"      {chunk}")
    W("        return true;")
    W("      default:")
    W("        return false;")
    W("    }")
    W("}")
    W("")
    W("inline void dispatch_kernel_d_ph_pair_coplanar(")
    W("    const PrimPairD* shifted1, const PrimPairD* shifted2, int n_shifted,")
    W("    const PrimPairD* other, int n_other,")
    W("    int la1, int lb1, int lc1, int ld1, int slot,")
    W("    const PhRotation& ph,")
    W("    double* out_raised, double* out_lowered)")
    W("{")
    W("    switch (phmd_pair_key(la1, lb1, lc1, ld1, slot)) {")
    for t1, slot, _ in pairs:
        k = ((((t1[0] * 4 + t1[1]) * 4 + t1[2]) * 4 + t1[3]) * 4 + slot)
        fn = f"compute_eri_pair_{t1[0]}{t1[1]}{t1[2]}{t1[3]}_s{slot}_ph_coplanar"
        if slot < 2:
            W(f"      case {k}: {fn}(shifted1, shifted2, n_shifted, other, n_other, ph, out_raised, out_lowered); break;")
        else:
            W(f"      case {k}: {fn}(other, n_other, shifted1, shifted2, n_shifted, ph, out_raised, out_lowered); break;")
    W("      default: break;")
    W("    }")
    W("}")
    W("")
    W("inline void dispatch_kernel_d_ph_pair(")
    W("    const PrimPairD* shifted1, const PrimPairD* shifted2, int n_shifted,")
    W("    const PrimPairD* other, int n_other,")
    W("    int la1, int lb1, int lc1, int ld1, int slot,")
    W("    const PhRotation& ph,")
    W("    double* out_raised, double* out_lowered)")
    W("{")
    W("    if (ph_is_coplanar(ph)) {")
    W("        dispatch_kernel_d_ph_pair_coplanar(")
    W("            shifted1, shifted2, n_shifted, other, n_other,")
    W("            la1, lb1, lc1, ld1, slot, ph, out_raised, out_lowered);")
    W("        return;")
    W("    }")
    W("    switch (phmd_pair_key(la1, lb1, lc1, ld1, slot)) {")
    for t1, slot, _ in pairs:
        k = ((((t1[0] * 4 + t1[1]) * 4 + t1[2]) * 4 + t1[3]) * 4 + slot)
        fn = f"compute_eri_pair_{t1[0]}{t1[1]}{t1[2]}{t1[3]}_s{slot}_ph"
        if slot < 2:
            W(f"      case {k}: {fn}(shifted1, shifted2, n_shifted, other, n_other, ph, out_raised, out_lowered); break;")
        else:
            W(f"      case {k}: {fn}(other, n_other, shifted1, shifted2, n_shifted, ph, out_raised, out_lowered); break;")
    W("      default: break;")
    W("    }")
    W("}")
    W("")
    return "\n".join(lines)


def _pair_worker(args):
    t1, slot, t2, coplanar = args
    code = gen_kernel_ph_pair_batched(
        *t1, *t2, shift_on_bra=(slot < 2), slot=slot, coplanar=coplanar)
    return code.count("\n") + 1, code


def gen_pair_shard_files(out_dir: str, n_shards: int = 16, coplanar: bool = False):
    """Write dispatch `.inc` and `n_shards` balanced pair kernel translation units."""
    os.makedirs(out_dir, exist_ok=True)
    written = []

    if coplanar:
        inc_path = os.path.join(out_dir, "phmd_coplanar_dispatch.inc")
        with open(inc_path, "w", encoding="utf-8") as f:
            f.write(gen_coplanar_dispatch_header())
        written.append(inc_path)
    else:
        inc_path = os.path.join(out_dir, "phmd_pair_dispatch.inc")
        with open(inc_path, "w", encoding="utf-8") as f:
            f.write(gen_pair_dispatch_header())
        written.append(inc_path)

    pairs = build_pair_dedup_list()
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
        with open(shard_path, "w", encoding="utf-8") as f:
            f.write(wrap_translation_unit("\n".join(body)))
        written.append(shard_path)
    return written


def _emit(mode: str):
    """Print the translation unit for `mode` (split modes write files)."""
    if re.match(r"d_kern_ph_(coplanar_)?L(\d+)$", mode):
        m = re.match(r"d_kern_ph_(coplanar_)?L(\d+)$", mode)
        coplanar = m.group(1) is not None
        target_L = int(m.group(2))
        print(gen_ph_header(coplanar=coplanar))
        for t in ALL_TYPES:
            if sum(t) != target_L:
                continue
            print(gen_kernel_ph(*t, coplanar=coplanar))
            print("")

    elif mode in ("f_kern_ph_L8_hot", "f_kern_ph_coplanar_L8_hot"):
        coplanar = "coplanar" in mode
        print(gen_ph_header(coplanar=coplanar))
        for t in F_L8_HOT_TYPES:
            print(gen_kernel_ph(*t, coplanar=coplanar))
            print("")

    elif re.match(r"f_kern_ph_(coplanar_)?L(\d+)$", mode):
        m = re.match(r"f_kern_ph_(coplanar_)?L(\d+)$", mode)
        coplanar = m.group(1) is not None
        target_L = int(m.group(2))
        print(gen_ph_header(coplanar=coplanar))
        for t in F_TYPES:
            if sum(t) != target_L:
                continue
            print(gen_kernel_ph(*t, coplanar=coplanar))
            print("")

    elif mode.startswith("quartet_") and mode.endswith("_split"):
        m = re.match(r"quartet_(\d)(\d)(\d)(\d)_split$", mode)
        if not m:
            print(f"Unknown mode: {mode}", file=sys.stderr)
            sys.exit(1)
        la, lb, lc, ld = (int(m.group(i)) for i in (1, 2, 3, 4))
        out_dir = sys.argv[2] if len(sys.argv) > 2 else "."
        block_size = int(sys.argv[3]) if len(sys.argv) > 3 else 128
        for path in gen_kernel_ph_split_files(la, lb, lc, ld, out_dir, block_size):
            print(path)

    elif re.match(r"quartet_(\d)(\d)(\d)(\d)(_coplanar)?$", mode):
        m = re.match(r"quartet_(\d)(\d)(\d)(\d)(_coplanar)?$", mode)
        la, lb, lc, ld = (int(m.group(i)) for i in (1, 2, 3, 4))
        coplanar = m.group(5) is not None
        print(gen_ph_header(coplanar=coplanar))
        print(gen_kernel_ph(la, lb, lc, ld, coplanar=coplanar))
        print("")

    elif re.match(r"pair_(\d)(\d)(\d)(\d)_(\d)(\d)(\d)(\d)(_ket)?(_coplanar)?$", mode):
        m = re.match(r"pair_(\d)(\d)(\d)(\d)_(\d)(\d)(\d)(\d)(_ket)?(_coplanar)?$", mode)
        la1, lb1, lc1, ld1 = (int(m.group(i)) for i in (1, 2, 3, 4))
        la2, lb2, lc2, ld2 = (int(m.group(i)) for i in (5, 6, 7, 8))
        shift_on_bra = m.group(9) is None
        coplanar = m.group(10) is not None
        print(gen_ph_header(coplanar=coplanar))
        print(gen_kernel_ph_pair_batched(
            la1, lb1, lc1, ld1, la2, lb2, lc2, ld2,
            shift_on_bra=shift_on_bra, coplanar=coplanar))
        print("")

    elif mode == "pair_dispatch_header":
        sys.stdout.write(gen_pair_dispatch_header())

    elif mode == "coplanar_dispatch_header":
        sys.stdout.write(gen_coplanar_dispatch_header())

    elif mode == "d_kern_ph_pairs_split":
        out_dir = sys.argv[2] if len(sys.argv) > 2 else "."
        n_shards = int(sys.argv[3]) if len(sys.argv) > 3 else 16
        for path in gen_pair_shard_files(out_dir, n_shards, coplanar=False):
            print(path)

    elif mode == "d_kern_ph_pairs_coplanar_split":
        out_dir = sys.argv[2] if len(sys.argv) > 2 else "."
        n_shards = int(sys.argv[3]) if len(sys.argv) > 3 else 16
        for path in gen_pair_shard_files(out_dir, n_shards, coplanar=True):
            print(path)

    elif mode in ("d_kern_ph_pairs", "d_kern_ph_pairs_coplanar"):
        coplanar = mode.endswith("_coplanar")
        print(gen_ph_header(coplanar=coplanar))
        for t1, slot, t2 in build_pair_dedup_list():
            print(gen_kernel_ph_pair_batched(
                *t1, *t2, shift_on_bra=(slot < 2), slot=slot, coplanar=coplanar))
            print("")

    else:
        print(f"Unknown mode: {mode}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    import contextlib
    import io

    mode = sys.argv[1] if len(sys.argv) > 1 else "d_kern_ph_L2"
    if (mode.startswith("quartet_") and mode.endswith("_split")) or mode in (
        "d_kern_ph_pairs_split",
        "d_kern_ph_pairs_coplanar_split",
        "pair_dispatch_header",
        "coplanar_dispatch_header",
    ):
        _emit(mode)
    else:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _emit(mode)
        sys.stdout.write(wrap_translation_unit(buf.getvalue()))
