# SPDX-License-Identifier: Apache-2.0
"""Exact integer polynomial algebra and cross-component CSE for PH+MD ERI kernels.

Derives the ERI polynomial from Ishimura-Nagase (2008) Eq. (13)/(14)
(E-coefficient recurrences) and Eq. (16)/(17) (Hermite vertex recurrence),
supporting both general 3D frames and C_s mirror-plane coplanar (`PQy == 0`)
frames in a single unified implementation.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

# Cartesian components for l in {0, 1, 2, 3} in decreasing-(lx, ly) canonical
# order matching `md_eri::cartesian_components` in src/engine/md_eri_helpers.cpp.
CART = {
    0: [(0, 0, 0)],
    1: [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    2: [(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)],
    3: [(3, 0, 0), (2, 1, 0), (2, 0, 1), (1, 2, 0), (1, 1, 1), (1, 0, 2),
        (0, 3, 0), (0, 2, 1), (0, 1, 2), (0, 0, 3)],
}

BRA_ATOM_NAMES = ('PAz', 'PBz', 'sigma_b')
KET_ATOM_NAMES = ('QCx', 'QDx', 'QCz', 'QDz', 'sigma_k', 'PQx', 'PQy')

ATOMS = (
    'PAz', 'PBz', 'sigma_b',
    'QCx', 'QDx', 'QCz', 'QDz', 'sigma_k',
    'PQx', 'PQy', 'PQz', 'rho',
)
NF = len(ATOMS)
_ATOM_IDX = {name: i for i, name in enumerate(ATOMS)}

_R_CACHE: dict[tuple[int, bool], dict] = {}
_PLAN_CACHE: dict[tuple[int, int, int, int, bool], dict] = {}


class PolyCtx:
    """Context pinning the monomial tuple width for a given Boys cutoff L_total."""

    __slots__ = ('L_total', 'width')

    def __init__(self, L_total: int):
        self.L_total = L_total
        self.width = NF + L_total + 1

    def zero(self):
        return {}

    def const(self, c: int):
        if c == 0:
            return {}
        return {(0,) * self.width: c}

    def atom(self, name: str):
        mono = [0] * self.width
        mono[_ATOM_IDX[name]] = 1
        return {tuple(mono): 1}

    def boys(self, m: int):
        mono = [0] * self.width
        mono[NF + m] = 1
        return {tuple(mono): 1}

    def is_zero(self, p):
        return not p


def poly_add(p1, p2):
    if not p1:
        return dict(p2)
    if not p2:
        return dict(p1)
    out = dict(p1)
    for k, v in p2.items():
        nv = out.get(k, 0) + v
        if nv == 0:
            if k in out:
                del out[k]
        else:
            out[k] = nv
    return out


def poly_scalar_mul(p, c: int):
    if c == 0 or not p:
        return {}
    if c == 1:
        return dict(p)
    return {k: v * c for k, v in p.items()}


def poly_mul(p1, p2):
    if not p1 or not p2:
        return {}
    out = {}
    for k1, v1 in p1.items():
        for k2, v2 in p2.items():
            k = tuple(a + b for a, b in zip(k1, k2))
            nv = out.get(k, 0) + v1 * v2
            if nv == 0:
                if k in out:
                    del out[k]
            else:
                out[k] = nv
    return out


# ---- E-coefficient recurrence (Ishimura-Nagase Eq. 13/14) ------------------

def e1d_poly(li: int, lj: int, PA_name: str | None, PB_name: str | None,
             sig_name: str, ctx: PolyCtx):
    """Return list[t] of E^{li,lj}_t as PolyCtx polynomials."""
    PA = ctx.atom(PA_name) if PA_name else ctx.zero()
    PB = ctx.atom(PB_name) if PB_name else ctx.zero()
    sig = ctx.atom(sig_name)
    one = ctx.const(1)

    coef = {(0, 0, 0): one}

    for a in range(li):
        for t in range(a + 2):
            total = ctx.zero()
            if (a, 0, t - 1) in coef:
                total = poly_add(total, poly_mul(sig, coef[(a, 0, t - 1)]))
            if (a, 0, t) in coef and PA:
                total = poly_add(total, poly_mul(PA, coef[(a, 0, t)]))
            if (a, 0, t + 1) in coef:
                total = poly_add(
                    total, poly_scalar_mul(coef[(a, 0, t + 1)], t + 1))
            if total:
                coef[(a + 1, 0, t)] = total

    for b in range(lj):
        for t in range(li + b + 2):
            total = ctx.zero()
            if (li, b, t - 1) in coef:
                total = poly_add(total, poly_mul(sig, coef[(li, b, t - 1)]))
            if (li, b, t) in coef and PB:
                total = poly_add(total, poly_mul(PB, coef[(li, b, t)]))
            if (li, b, t + 1) in coef:
                total = poly_add(
                    total, poly_scalar_mul(coef[(li, b, t + 1)], t + 1))
            if total:
                coef[(li, b + 1, t)] = total

    return [coef.get((li, lj, t), ctx.zero()) for t in range(li + lj + 1)]


# ---- Hermite vertex R^(0)_{t,u,v} (Ishimura-Nagase Eq. 16/17) --------------

def r_poly_all(L_total: int, ctx: PolyCtx, coplanar: bool = False):
    """Return dict[(t,u,v), Poly] of R^(0)_{t,u,v} for 0 <= t+u+v <= L_total.

    When `coplanar=True`, sets `PQy == 0`, so `R^(m)_{t, u+1, 0} = u * R^(m+1)_{t, u-1, 0}`
    (identically zero for odd u+1).
    """
    PQx = ctx.atom('PQx')
    PQy = ctx.zero() if coplanar else ctx.atom('PQy')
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

    for u in range(L_total):
        for t in range(L_total - u):
            for m in range(L_total - t - u):
                total = ctx.zero()
                if PQy and R[(m + 1, t, u, 0)]:
                    total = poly_mul(PQy, R[(m + 1, t, u, 0)])
                if u > 0 and R[(m + 1, t, u - 1, 0)]:
                    total = poly_add(total, poly_scalar_mul(R[(m + 1, t, u - 1, 0)], u))
                R[(m, t, u + 1, 0)] = total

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

    return {(t, u, v): R[(0, t, u, v)] for (m, t, u, v) in R if m == 0}


def r_poly_cached(L_total: int, coplanar: bool = False):
    key = (L_total, coplanar)
    if key not in _R_CACHE:
        _R_CACHE[key] = r_poly_all(L_total, PolyCtx(L_total), coplanar=coplanar)
    return _R_CACHE[key]


# ---- Per-component ERI polynomial & Accumulator CSE ------------------------

def eri_component_poly(la, lb, lc, ld, ia, ib, ic, id_, R_cache, ctx):
    """Build the expanded polynomial for one Cartesian ERI component."""
    lxa, lya, lza = CART[la][ia]
    lxb, lyb, lzb = CART[lb][ib]
    lxc, lyc, lzc = CART[lc][ic]
    lxd, lyd, lzd = CART[ld][id_]

    bEx = e1d_poly(lxa, lxb, None, None, 'sigma_b', ctx)
    bEy = e1d_poly(lya, lyb, None, None, 'sigma_b', ctx)
    bEz = e1d_poly(lza, lzb, 'PAz', 'PBz', 'sigma_b', ctx)
    kEx = e1d_poly(lxc, lxd, 'QCx', 'QDx', 'sigma_k', ctx)
    kEy = e1d_poly(lyc, lyd, None, None, 'sigma_k', ctx)
    kEz = e1d_poly(lzc, lzd, 'QCz', 'QDz', 'sigma_k', ctx)

    total = ctx.zero()
    for t in range(lxa + lxb + 1):
        if not bEx[t]:
            continue
        bx = bEx[t]
        for u in range(lya + lyb + 1):
            if not bEy[u]:
                continue
            bxy = poly_mul(bx, bEy[u])
            for v in range(lza + lzb + 1):
                if not bEz[v]:
                    continue
                b_part = poly_mul(bxy, bEz[v])
                for tau in range(lxc + lxd + 1):
                    if not kEx[tau]:
                        continue
                    for mu in range(lyc + lyd + 1):
                        if not kEy[mu]:
                            continue
                        for nu in range(lzc + lzd + 1):
                            if not kEz[nu]:
                                continue
                            sign = -1 if (tau + mu + nu) & 1 else 1
                            r_term = R_cache[(t + tau, u + mu, v + nu)]
                            if not r_term:
                                continue
                            k_part = poly_mul(poly_mul(kEx[tau], kEy[mu]), kEz[nu])
                            term = poly_mul(poly_mul(b_part, k_part), r_term)
                            if sign < 0:
                                term = poly_scalar_mul(term, -1)
                            total = poly_add(total, term)
    return total


def decompose_monomial(mono_key: tuple, L_total: int):
    """Split a monomial into `(accumulator_key, ket_tuple)`."""
    m = None
    for i in range(NF, NF + L_total + 1):
        if mono_key[i] > 0:
            if mono_key[i] != 1:
                raise RuntimeError("Each term must carry exactly one F_m")
            m = i - NF
            break
    if m is None:
        raise RuntimeError("Term is missing F_m Boys slot")

    pqz_pow = mono_key[10]
    rho_pow = mono_key[11]
    if rho_pow != m:
        raise RuntimeError(
            f"rho power {rho_pow} should match Boys order {m}: key={mono_key}")

    bra_tuple = (mono_key[0], mono_key[1], mono_key[2])
    ket_tuple = (mono_key[3], mono_key[4], mono_key[5], mono_key[6],
                 mono_key[7], mono_key[8], mono_key[9])
    return (m, pqz_pow, bra_tuple), ket_tuple


def build_accumulator_table(la: int, lb: int, lc: int, ld: int, coplanar: bool = False):
    """Build the cross-component accumulator table for one `(la lb|lc ld)` quartet."""
    L_total = la + lb + lc + ld
    ctx = PolyCtx(L_total)
    R_cache = r_poly_cached(L_total, coplanar=coplanar)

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


def build_cse_plan(la: int, lb: int, lc: int, ld: int, coplanar: bool = False) -> dict:
    """Build the cached symbolic CSE plan shared by single, pair, and split kernels."""
    cache_key = (la, lb, lc, ld, coplanar)
    if cache_key in _PLAN_CACHE:
        return _PLAN_CACHE[cache_key]

    na, nb, nc, nd = len(CART[la]), len(CART[lb]), len(CART[lc]), len(CART[ld])
    neri = na * nb * nc * nd
    L_total = la + lb + lc + ld

    tbl = build_accumulator_table(la, lb, lc, ld, coplanar=coplanar)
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
    for _sig, idxs in sig_to_idxs.items():
        rep = min(idxs)
        for idx in idxs:
            representative_of[idx] = rep

    ket_tuple_counts: dict[tuple, int] = {}
    for g in reduced_groups.values():
        for ket_factors in g.values():
            for kt, coef in ket_factors.items():
                if coef == 0 or not any(kt):
                    continue
                ket_tuple_counts[kt] = ket_tuple_counts.get(kt, 0) + 1

    hoisted = sorted(ket_tuple_counts, key=lambda t: (sum(t), t))
    ket_mono_indices = {kt: i for i, kt in enumerate(hoisted)}

    # Exact live-atom sets (replaces text-level regex pruning of unused locals).
    live_bra_atoms = frozenset(
        BRA_ATOM_NAMES[i]
        for bt in nontriv_bra
        for i, p in enumerate(bt)
        if p > 0
    )
    live_ket_atoms = frozenset(
        KET_ATOM_NAMES[i]
        for kt in hoisted
        for i, p in enumerate(kt)
        if p > 0
    )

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
        'live_bra_atoms': live_bra_atoms,
        'live_ket_atoms': live_ket_atoms,
    }
    _PLAN_CACHE[cache_key] = plan
    return plan


# ---- Verification & Optional SymPy Cross-Check -----------------------------

def verify_reconstruction(table):
    """Verify component polynomials reconstruct identically from accumulator groups."""
    L_total = table['L_total']
    for idx, g in table['groups'].items():
        original = table['polys'][idx]
        recon = {}
        for (m, j, bra_tuple), ket_factors in g.items():
            for ket_tuple, coef in ket_factors.items():
                mono = [0] * (NF + L_total + 1)
                mono[0], mono[1], mono[2] = bra_tuple
                (mono[3], mono[4], mono[5], mono[6],
                 mono[7], mono[8], mono[9]) = ket_tuple
                mono[10] = j
                mono[11] = m
                mono[NF + m] = 1
                key = tuple(mono)
                recon[key] = recon.get(key, 0) + coef
        if {k: v for k, v in recon.items() if v != 0} != \
           {k: v for k, v in original.items() if v != 0}:
            diff = {
                k: recon.get(k, 0) - original.get(k, 0)
                for k in set(recon) | set(original)
                if recon.get(k, 0) != original.get(k, 0)
            }
            raise AssertionError(
                f"Reconstruction mismatch for idx {idx}: {len(diff)} terms differ")


def sympy_component(la, lb, lc, ld, ia, ib, ic, id_):
    """Recompute one component's polynomial through SymPy for cross-checking."""
    import sympy as sp
    syms = {n: sp.Symbol(n) for n in ATOMS}

    def F(m):
        return sp.Symbol(f'F_{m}')

    def sp_e1d(li, lj, PA, PB, sig):
        coef = {(0, 0, 0): sp.S.One}
        for a in range(li):
            for t in range(a + 2):
                total = sp.S.Zero
                if (a, 0, t - 1) in coef:
                    total += sig * coef[(a, 0, t - 1)]
                if (a, 0, t) in coef:
                    total += PA * coef[(a, 0, t)]
                if (a, 0, t + 1) in coef:
                    total += (t + 1) * coef[(a, 0, t + 1)]
                total = sp.expand(total)
                if not total.is_zero:
                    coef[(a + 1, 0, t)] = total
        for b in range(lj):
            for t in range(li + b + 2):
                total = sp.S.Zero
                if (li, b, t - 1) in coef:
                    total += sig * coef[(li, b, t - 1)]
                if (li, b, t) in coef:
                    total += PB * coef[(li, b, t)]
                if (li, b, t + 1) in coef:
                    total += (t + 1) * coef[(li, b, t + 1)]
                total = sp.expand(total)
                if not total.is_zero:
                    coef[(li, b + 1, t)] = total
        return [coef.get((li, lj, t), sp.S.Zero) for t in range(li + lj + 1)]

    L_total = la + lb + lc + ld
    R = {(m, 0, 0, 0): (-2 * syms['rho']) ** m * F(m) for m in range(L_total + 1)}
    for t in range(L_total):
        for m in range(L_total - t):
            total = syms['PQx'] * R[(m + 1, t, 0, 0)]
            if t > 0:
                total += t * R[(m + 1, t - 1, 0, 0)]
            R[(m, t + 1, 0, 0)] = sp.expand(total)
    for u in range(L_total):
        for t in range(L_total - u):
            for m in range(L_total - t - u):
                total = syms['PQy'] * R[(m + 1, t, u, 0)]
                if u > 0:
                    total += u * R[(m + 1, t, u - 1, 0)]
                R[(m, t, u + 1, 0)] = sp.expand(total)
    for v in range(L_total):
        for t in range(L_total - v):
            for u in range(L_total - t - v):
                for m in range(L_total - t - u - v):
                    total = syms['PQz'] * R[(m + 1, t, u, v)]
                    if v > 0:
                        total += v * R[(m + 1, t, u, v - 1)]
                    R[(m, t, u, v + 1)] = sp.expand(total)

    lxa, lya, lza = CART[la][ia]
    lxb, lyb, lzb = CART[lb][ib]
    lxc, lyc, lzc = CART[lc][ic]
    lxd, lyd, lzd = CART[ld][id_]

    bEx = sp_e1d(lxa, lxb, sp.S.Zero, sp.S.Zero, syms['sigma_b'])
    bEy = sp_e1d(lya, lyb, sp.S.Zero, sp.S.Zero, syms['sigma_b'])
    bEz = sp_e1d(lza, lzb, syms['PAz'], syms['PBz'], syms['sigma_b'])
    kEx = sp_e1d(lxc, lxd, syms['QCx'], syms['QDx'], syms['sigma_k'])
    kEy = sp_e1d(lyc, lyd, sp.S.Zero, sp.S.Zero, syms['sigma_k'])
    kEz = sp_e1d(lzc, lzd, syms['QCz'], syms['QDz'], syms['sigma_k'])

    expr = sp.S.Zero
    for t in range(lxa + lxb + 1):
        if bEx[t].is_zero:
            continue
        for u in range(lya + lyb + 1):
            if bEy[u].is_zero:
                continue
            for v in range(lza + lzb + 1):
                if bEz[v].is_zero:
                    continue
                for tau in range(lxc + lxd + 1):
                    if kEx[tau].is_zero:
                        continue
                    for mu in range(lyc + lyd + 1):
                        if kEy[mu].is_zero:
                            continue
                        for nu in range(lzc + lzd + 1):
                            if kEz[nu].is_zero:
                                continue
                            sign = (-1) ** (tau + mu + nu)
                            expr += (sign * bEx[t] * bEy[u] * bEz[v]
                                     * kEx[tau] * kEy[mu] * kEz[nu]
                                     * R[(0, t + tau, u + mu, v + nu)])
    return sp.expand(expr)


def sympy_cross_check(la, lb, lc, ld, table):
    """Cross-check custom integer polynomials against SymPy (low-L)."""
    import sympy as sp
    syms = {n: sp.Symbol(n) for n in ATOMS}

    def F(m):
        return sp.Symbol(f'F_{m}')

    L_total = table['L_total']

    def poly_to_sympy(p):
        e = sp.S.Zero
        for mono, coef in p.items():
            term = sp.Integer(coef)
            for i, name in enumerate(ATOMS):
                if mono[i]:
                    term *= syms[name] ** mono[i]
            for m in range(L_total + 1):
                if mono[NF + m]:
                    term *= F(m) ** mono[NF + m]
            e += term
        return sp.expand(e)

    na, nb, nc, nd = len(CART[la]), len(CART[lb]), len(CART[lc]), len(CART[ld])
    for ia in range(na):
        for ib in range(nb):
            for ic in range(nc):
                for id_ in range(nd):
                    idx = ((ia * nb + ib) * nc + ic) * nd + id_
                    our = poly_to_sympy(table['polys'][idx])
                    ref = sympy_component(la, lb, lc, ld, ia, ib, ic, id_)
                    diff = sp.expand(our - ref)
                    if diff != 0:
                        raise AssertionError(f"SymPy mismatch for idx {idx}: {diff}")


_L_CHAR = 'spdf'


def _format_monomial(mono_tuple, atom_names):
    parts = [
        atom_names[i] if p == 1 else f"{atom_names[i]}^{p}"
        for i, p in enumerate(mono_tuple) if p > 0
    ]
    return ' * '.join(parts) if parts else '1'


def report(la, lb, lc, ld, verify_sympy=False):
    label = f"({_L_CHAR[la]}{_L_CHAR[lb]}|{_L_CHAR[lc]}{_L_CHAR[ld]})"
    print(f"=== {label} cross-component CSE ===")
    t0 = time.time()
    tbl = build_accumulator_table(la, lb, lc, ld)
    dt = time.time() - t0
    n_comp = len(tbl['polys'])
    raw_terms = sum(len(p) for p in tbl['polys'].values())
    print(f"  components:           {n_comp}")
    print(f"  raw monomial sum:     {raw_terms}")
    print(f"  unique accumulators:  {len(tbl['acc_keys'])}")
    print(f"  reduction:            "
          f"{(1.0 - len(tbl['acc_keys']) / max(raw_terms, 1)) * 100:.1f}%")
    print(f"  expansion time:       {dt:.2f}s")

    t0 = time.time()
    verify_reconstruction(tbl)
    print(f"  reconstruction OK     ({time.time() - t0:.2f}s)")

    if verify_sympy:
        t0 = time.time()
        sympy_cross_check(la, lb, lc, ld, tbl)
        print(f"  SymPy cross-check OK  ({time.time() - t0:.2f}s)")

    if n_comp <= 9:
        print("  accumulator keys:")
        for (m, j, bra_tuple) in tbl['acc_keys']:
            mono = _format_monomial(bra_tuple, BRA_ATOM_NAMES)
            print(f"    m={m} j={j}  bra_mono = {mono}")
    print()
    return tbl


def main():
    p = argparse.ArgumentParser()
    p.add_argument('quartets', nargs='*',
                   help="Space-separated quartets e.g. '1100 1111 2222'")
    p.add_argument('--verify-sympy', action='store_true',
                   help="Cross-check expansion against SymPy (slow for L>=6)")
    args = p.parse_args()
    for q in (args.quartets or ['1100', '1111']):
        report(int(q[0]), int(q[1]), int(q[2]), int(q[3]), verify_sympy=args.verify_sympy)
