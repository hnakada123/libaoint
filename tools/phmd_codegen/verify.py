# SPDX-License-Identifier: Apache-2.0
"""Algebraic reconstruction verifier, optional SymPy cross-check, and CLI report."""

from __future__ import annotations

import argparse
import re
import time

from .algebra import (
    ATOMS,
    BRA_ATOM_NAMES,
    CART,
    NF,
    build_accumulator_table,
)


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


def sympy_component(la, lb, lc, ld, ia, ib, ic, id_, coplanar=False):
    """Recompute one component's polynomial through SymPy for cross-checking."""
    import sympy as sp
    syms = {n: sp.Symbol(n) for n in ATOMS}
    pqy_sym = sp.S.Zero if coplanar else syms['PQy']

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
                total = pqy_sym * R[(m + 1, t, u, 0)]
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


def sympy_cross_check(la, lb, lc, ld, table, coplanar=False):
    """Cross-check custom integer polynomials against SymPy (general 3D or coplanar)."""
    import sympy as sp
    syms = {n: sp.Symbol(n) for n in ATOMS}
    if coplanar:
        syms['PQy'] = sp.S.Zero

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
                    ref = sympy_component(la, lb, lc, ld, ia, ib, ic, id_, coplanar=coplanar)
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
        if not re.fullmatch(r"[0-3]{4}", q):
            p.error(f"invalid quartet '{q}': expected four digits in 0..3 (e.g. '1100')")
        report(int(q[0]), int(q[1]), int(q[2]), int(q[3]), verify_sympy=args.verify_sympy)
