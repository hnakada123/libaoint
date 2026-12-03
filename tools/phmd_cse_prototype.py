#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Cross-component CSE prototype for PH+MD ERI kernels.

Derives the ERI polynomial from Ishimura-Nagase (2008) Eq. (13)/(14)
(E-coefficient recurrences) and Eq. (16)/(17) (Hermite vertex
recurrence), then partitions each Cartesian component into a minimal
accumulator set: the unique `(m, PQz^j, bra_monomial)` triples that
appear across all components share accumulator variables, giving the
cross-component CSE the paper does not describe but the codegen needs.

Implementation uses a dict-of-tuples multivariate polynomial with
integer coefficients so the expansion of a (dd|dd) quartet finishes
in seconds rather than the minutes required by `sympy.expand`. A
SymPy-based reference is kept behind `--verify-sympy` for low-L quartets
to sanity-check the algebra.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict


# Cartesian components for l in {0,1,2}; matches `cart_comps` in src/engine/eri_quartet.cpp.
# l=3 (f-shell) extends the same decreasing-(x,y) canonical ordering.
CART = {
    0: [(0, 0, 0)],
    1: [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    2: [(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)],
    3: [(3, 0, 0), (2, 1, 0), (2, 0, 1), (1, 2, 0), (1, 1, 1), (1, 0, 2),
        (0, 3, 0), (0, 2, 1), (0, 1, 2), (0, 0, 3)],
}


# Sparse polynomial with integer coefficients.
#
# Atom layout: every monomial is a tuple of non-negative integer powers.
# Slots 0..NF-1 cover the fixed atoms below; slots NF..NF+L_total cover
# F_0..F_{L_total} (Boys function symbols). The caller fixes L_total
# when constructing the PolyCtx.
ATOMS = ('PAz', 'PBz', 'sigma_b',
         'QCx', 'QDx', 'QCz', 'QDz', 'sigma_k',
         'PQx', 'PQy', 'PQz', 'rho')
NF = len(ATOMS)

# Atom -> slot. Kept as module-level for speed.
_ATOM_IDX = {name: i for i, name in enumerate(ATOMS)}


class PolyCtx:
    """Context that pins the total slot count given L_total (Boys cutoff)."""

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


# ---- E-coefficient recurrence (paper Eq. 13/14) ---------------------------

def e1d_poly(li: int, lj: int, PA_name: str | None, PB_name: str | None,
             sig_name: str, ctx: PolyCtx):
    """Return list[t] of E^{li,lj}_t as PolyCtx polynomials.

    `PA_name`/`PB_name` may be None to encode the PH-rotation zeros
    (PA = 0 or PB = 0 on the non-principal bra/ket axes)."""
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


# ---- Hermite vertex R^(0)_{t,u,v} (paper Eq. 16/17) ------------------------

def r_poly_all(L_total: int, ctx: PolyCtx):
    """Return dict[(t,u,v), Poly] of R^(0)_{t,u,v} for 0 <= t+u+v <= L_total.

    Seed: R^(m)_{0,0,0} = (-2 rho)^m F_m (paper Eq. 17). Sweep order:
    x, y, z (paper Eq. 16)."""
    PQx = ctx.atom('PQx')
    PQy = ctx.atom('PQy')
    PQz = ctx.atom('PQz')
    rho = ctx.atom('rho')

    # Build (-2 rho)^m by successive multiplication.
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
                total = poly_mul(PQy, R[(m + 1, t, u, 0)])
                if u > 0:
                    total = poly_add(total, poly_scalar_mul(R[(m + 1, t, u - 1, 0)], u))
                R[(m, t, u + 1, 0)] = total

    for v in range(L_total):
        for t in range(L_total - v):
            for u in range(L_total - t - v):
                for m in range(L_total - t - u - v):
                    total = poly_mul(PQz, R[(m + 1, t, u, v)])
                    if v > 0:
                        total = poly_add(total, poly_scalar_mul(R[(m + 1, t, u, v - 1)], v))
                    R[(m, t, u, v + 1)] = total

    return {(t, u, v): R[(0, t, u, v)]
            for (m, t, u, v) in R if m == 0}


# ---- Per-component ERI polynomial ------------------------------------------

def eri_component_poly(la, lb, lc, ld, ia, ib, ic, id_, R_cache, ctx):
    """Build the expanded polynomial for one Cartesian ERI component."""
    lxa, lya, lza = CART[la][ia]
    lxb, lyb, lzb = CART[lb][ib]
    lxc, lyc, lzc = CART[lc][ic]
    lxd, lyd, lzd = CART[ld][id_]

    bEx = e1d_poly(lxa, lxb, None, None, 'sigma_b', ctx)          # PH zero
    bEy = e1d_poly(lya, lyb, None, None, 'sigma_b', ctx)          # PH zero
    bEz = e1d_poly(lza, lzb, 'PAz', 'PBz', 'sigma_b', ctx)
    kEx = e1d_poly(lxc, lxd, 'QCx', 'QDx', 'sigma_k', ctx)
    kEy = e1d_poly(lyc, lyd, None, None, 'sigma_k', ctx)          # PH zero
    kEz = e1d_poly(lzc, lzd, 'QCz', 'QDz', 'sigma_k', ctx)

    tmax = lxa + lxb
    umax = lya + lyb
    vmax = lza + lzb
    taumax = lxc + lxd
    mumax = lyc + lyd
    numax = lzc + lzd

    total = ctx.zero()
    for t in range(tmax + 1):
        if not bEx[t]:
            continue
        bx = bEx[t]
        for u in range(umax + 1):
            if not bEy[u]:
                continue
            by = bEy[u]
            bxy = poly_mul(bx, by)
            for v in range(vmax + 1):
                if not bEz[v]:
                    continue
                b_part = poly_mul(bxy, bEz[v])
                for tau in range(taumax + 1):
                    if not kEx[tau]:
                        continue
                    for mu in range(mumax + 1):
                        if not kEy[mu]:
                            continue
                        for nu in range(numax + 1):
                            if not kEz[nu]:
                                continue
                            sign = -1 if (tau + mu + nu) & 1 else 1
                            ri = t + tau
                            rj = u + mu
                            rk = v + nu
                            k_part = poly_mul(poly_mul(kEx[tau], kEy[mu]),
                                              kEz[nu])
                            bk_part = poly_mul(b_part, k_part)
                            term = poly_mul(bk_part, R_cache[(ri, rj, rk)])
                            if sign < 0:
                                term = poly_scalar_mul(term, -1)
                            total = poly_add(total, term)
    return total


# ---- Accumulator key extraction -------------------------------------------

def decompose_monomial(mono_key: tuple, L_total: int):
    """Split a monomial into (accumulator_key, ket_key).

    accumulator_key captures bra-only atoms plus PQz^j, rho^m and the
    single Boys slot that appears in this term. ket_key captures the
    ket-only atoms (QCx/QDx/QCz/QDz/sigma_k/PQx/PQy) with their powers.

    The caller groups ket_key powers together across terms so the
    Stage-2 assembly becomes a linear combination of ket-only products.
    """
    # Indices:
    #   0: PAz, 1: PBz, 2: sigma_b,
    #   3: QCx, 4: QDx, 5: QCz, 6: QDz, 7: sigma_k,
    #   8: PQx, 9: PQy, 10: PQz, 11: rho,
    #   12 + m: F_m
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

    bra_tuple = (mono_key[0], mono_key[1], mono_key[2])   # (PAz, PBz, sigma_b)
    ket_tuple = (mono_key[3], mono_key[4], mono_key[5], mono_key[6],
                 mono_key[7], mono_key[8], mono_key[9])   # (QCx,QDx,QCz,QDz,sigma_k,PQx,PQy)
    acc_key = (m, pqz_pow, bra_tuple)
    return acc_key, ket_tuple


def build_accumulator_table(la, lb, lc, ld):
    """Build the accumulator table for one (la lb|lc ld) quartet.

    Returns a dict with:
        ctx       : PolyCtx
        L_total   : la+lb+lc+ld
        polys     : {component_idx: polynomial}
        groups    : {component_idx: {acc_key: {ket_tuple: coef}}}
        acc_keys  : sorted list of unique accumulator keys
        acc_index : {acc_key: sequential_index}  (stable enumeration)
    """
    L_total = la + lb + lc + ld
    ctx = PolyCtx(L_total)
    R_cache = r_poly_all(L_total, ctx)

    na = len(CART[la])
    nb = len(CART[lb])
    nc = len(CART[lc])
    nd = len(CART[ld])

    polys = {}
    groups = {}
    for ia in range(na):
        for ib in range(nb):
            for ic in range(nc):
                for id_ in range(nd):
                    idx = ((ia * nb + ib) * nc + ic) * nd + id_
                    poly = eri_component_poly(la, lb, lc, ld,
                                              ia, ib, ic, id_,
                                              R_cache, ctx)
                    polys[idx] = poly
                    g = defaultdict(lambda: defaultdict(int))
                    for mono, coef in poly.items():
                        acc_key, ket_tuple = decompose_monomial(mono, L_total)
                        g[acc_key][ket_tuple] += coef
                    # Drop zero-coef terms.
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


# ---- Verification ----------------------------------------------------------

def verify_reconstruction(table):
    """Reconstruct each component from its {acc_key: ket_factor} groups
    and check the result is equal (as a polynomial dict) to the original."""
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
        # Equality test.
        if {k: v for k, v in recon.items() if v != 0} != \
           {k: v for k, v in original.items() if v != 0}:
            diff = {}
            for k in set(recon) | set(original):
                d = recon.get(k, 0) - original.get(k, 0)
                if d != 0:
                    diff[k] = d
            raise AssertionError(
                f"Reconstruction mismatch for idx {idx}: {len(diff)} terms differ")


# ---- SymPy cross-check (low-L only) ---------------------------------------

def sympy_component(la, lb, lc, ld, ia, ib, ic, id_):
    """Recompute one component's polynomial through SymPy for cross-check."""
    import sympy as sp
    syms = {n: sp.Symbol(n) for n in ATOMS}

    def F(m): return sp.Symbol(f'F_{m}')

    def sp_e1d(li, lj, PA, PB, sig):
        coef = {(0, 0, 0): sp.S.One}
        for a in range(li):
            for t in range(a + 2):
                total = sp.S.Zero
                if (a, 0, t - 1) in coef: total += sig * coef[(a, 0, t - 1)]
                if (a, 0, t) in coef: total += PA * coef[(a, 0, t)]
                if (a, 0, t + 1) in coef: total += (t + 1) * coef[(a, 0, t + 1)]
                total = sp.expand(total)
                if not total.is_zero: coef[(a + 1, 0, t)] = total
        for b in range(lj):
            for t in range(li + b + 2):
                total = sp.S.Zero
                if (li, b, t - 1) in coef: total += sig * coef[(li, b, t - 1)]
                if (li, b, t) in coef: total += PB * coef[(li, b, t)]
                if (li, b, t + 1) in coef: total += (t + 1) * coef[(li, b, t + 1)]
                total = sp.expand(total)
                if not total.is_zero: coef[(li, b + 1, t)] = total
        return [coef.get((li, lj, t), sp.S.Zero) for t in range(li + lj + 1)]

    L_total = la + lb + lc + ld
    R = {}
    for m in range(L_total + 1):
        R[(m, 0, 0, 0)] = (-2 * syms['rho']) ** m * F(m)
    for t in range(L_total):
        for m in range(L_total - t):
            total = syms['PQx'] * R[(m + 1, t, 0, 0)]
            if t > 0: total += t * R[(m + 1, t - 1, 0, 0)]
            R[(m, t + 1, 0, 0)] = sp.expand(total)
    for u in range(L_total):
        for t in range(L_total - u):
            for m in range(L_total - t - u):
                total = syms['PQy'] * R[(m + 1, t, u, 0)]
                if u > 0: total += u * R[(m + 1, t, u - 1, 0)]
                R[(m, t, u + 1, 0)] = sp.expand(total)
    for v in range(L_total):
        for t in range(L_total - v):
            for u in range(L_total - t - v):
                for m in range(L_total - t - u - v):
                    total = syms['PQz'] * R[(m + 1, t, u, v)]
                    if v > 0: total += v * R[(m + 1, t, u, v - 1)]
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

    tmax = lxa + lxb; umax = lya + lyb; vmax = lza + lzb
    taumax = lxc + lxd; mumax = lyc + lyd; numax = lzc + lzd

    expr = sp.S.Zero
    for t in range(tmax + 1):
        if bEx[t].is_zero: continue
        for u in range(umax + 1):
            if bEy[u].is_zero: continue
            for v in range(vmax + 1):
                if bEz[v].is_zero: continue
                for tau in range(taumax + 1):
                    if kEx[tau].is_zero: continue
                    for mu in range(mumax + 1):
                        if kEy[mu].is_zero: continue
                        for nu in range(numax + 1):
                            if kEz[nu].is_zero: continue
                            sign = (-1) ** (tau + mu + nu)
                            ri = t + tau; rj = u + mu; rk = v + nu
                            expr += (sign * bEx[t] * bEy[u] * bEz[v]
                                     * kEx[tau] * kEy[mu] * kEz[nu]
                                     * R[(0, ri, rj, rk)])
    return sp.expand(expr)


def sympy_cross_check(la, lb, lc, ld, table):
    """For low-L quartets, verify that our custom polynomial agrees with SymPy."""
    import sympy as sp
    syms = {n: sp.Symbol(n) for n in ATOMS}

    def F(m): return sp.Symbol(f'F_{m}')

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

    na = len(CART[la]); nb = len(CART[lb])
    nc = len(CART[lc]); nd = len(CART[ld])
    for ia in range(na):
        for ib in range(nb):
            for ic in range(nc):
                for id_ in range(nd):
                    idx = ((ia * nb + ib) * nc + ic) * nd + id_
                    our = poly_to_sympy(table['polys'][idx])
                    ref = sympy_component(la, lb, lc, ld, ia, ib, ic, id_)
                    diff = sp.expand(our - ref)
                    if diff != 0:
                        raise AssertionError(
                            f"SymPy mismatch for idx {idx}: {diff}")


# ---- Reporting -------------------------------------------------------------

_L_CHAR = 'spd'

def _format_monomial(mono_tuple, atom_names):
    parts = []
    for i, p in enumerate(mono_tuple):
        if p > 0:
            parts.append(atom_names[i] if p == 1 else f"{atom_names[i]}^{p}")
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

    # Verify self-consistency of reconstruction.
    t0 = time.time()
    verify_reconstruction(tbl)
    dt = time.time() - t0
    print(f"  reconstruction OK     ({dt:.2f}s)")

    # Optional: SymPy cross-check.
    if verify_sympy:
        t0 = time.time()
        sympy_cross_check(la, lb, lc, ld, tbl)
        dt = time.time() - t0
        print(f"  SymPy cross-check OK  ({dt:.2f}s)")

    if n_comp <= 9:
        print("  accumulator keys:")
        for (m, j, bra_tuple) in tbl['acc_keys']:
            mono = _format_monomial(bra_tuple, ('PAz', 'PBz', 'sigma_b'))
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
    if not args.quartets:
        args.quartets = ['1100', '1111']
    for q in args.quartets:
        la, lb, lc, ld = int(q[0]), int(q[1]), int(q[2]), int(q[3])
        report(la, lb, lc, ld, verify_sympy=args.verify_sympy)


if __name__ == '__main__':
    main()
