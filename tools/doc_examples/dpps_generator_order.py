# SPDX-License-Identifier: Apache-2.0

"""Evaluate (dp|ps) the GENERATOR's way (accumulator table from
phmd_codegen.algebra.build_accumulator_table) and compare with the
ladder-order computation shown in dpps_example.html."""

from math import exp, pi, sqrt
import os
import sys
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_here))  # tools/ (phmd_codegen)
if _here not in sys.path:
    sys.path.insert(0, _here)
from phmd_codegen.algebra import build_accumulator_table, CART
from dpps import boys, eri_block, ph_frame


def main():
    # --- same quartet as the page ---
    A = np.array([0.0, 0.0, 0.0]); aA = 1.8
    B = np.array([0.5, -0.3, 1.1]); aB = 1.1
    C = np.array([1.4, 0.9, -0.4]); aC = 1.2
    D = np.array([2.1, -0.6, 0.7]); aD = 0.7
    lA, lB, lC, lD = 2, 1, 1, 0
    Rm = ph_frame(A, B, C, D)
    Ar, Br, Cr, Dr = (Rm @ v for v in (A, B, C, D))
    rot, _ = eri_block(Ar, Br, Cr, Dr, aA, aB, aC, aD, lA, lB, lC, lD)

    # --- atoms in the PH frame ---
    p = aA + aB; q = aC + aD; rho = p * q / (p + q)
    P = (aA * Ar + aB * Br) / p; Q = (aC * Cr + aD * Dr) / q; PQ = P - Q
    T = rho * (PQ @ PQ)
    vals = {
        'PAz': (P - Ar)[2], 'PBz': (P - Br)[2], 'sigma_b': 1 / (2 * p),
        'QCx': (Q - Cr)[0], 'QDx': (Q - Dr)[0], 'QCz': (Q - Cr)[2], 'QDz': (Q - Dr)[2],
        'sigma_k': 1 / (2 * q), 'PQx': PQ[0], 'PQy': PQ[1], 'PQz': PQ[2], 'rho': rho,
    }
    KAB = exp(-aA * aB / p * ((Ar - Br) @ (Ar - Br)))
    KCD = exp(-aC * aD / q * ((Cr - Dr) @ (Cr - Dr)))
    pref = 2 * pi ** 2.5 / (p * q * sqrt(p + q))
    scale = pref * KAB * KCD
    F = [boys(m, T) for m in range(lA + lB + lC + lD + 1)]

    # --- generator's table ---
    tab = build_accumulator_table(lA, lB, lC, lD)
    acc_keys = tab['acc_keys']; groups = tab['groups']

    def bra_mono(bt):
        return vals['PAz'] ** bt[0] * vals['PBz'] ** bt[1] * vals['sigma_b'] ** bt[2]

    h = {}
    for (m, j, bt) in acc_keys:
        h[(m, j, bt)] = (rho ** m) * F[m] * (vals['PQz'] ** j) * bra_mono(bt)

    def ket_mono(kt):
        names = ('QCx', 'QDx', 'QCz', 'QDz', 'sigma_k', 'PQx', 'PQy')
        v = 1.0
        for nm, pw in zip(names, kt):
            v *= vals[nm] ** pw
        return v

    na, nb, nc, nd = len(CART[lA]), len(CART[lB]), len(CART[lC]), len(CART[lD])
    gen = np.zeros((na, nb, nc, nd))
    n_products = 0
    for ia in range(na):
        for ib in range(nb):
            for ic in range(nc):
                for id_ in range(nd):
                    idx = ((ia * nb + ib) * nc + ic) * nd + id_
                    s = 0.0
                    for acc_key, km in groups[idx].items():
                        kpoly = sum(cf * ket_mono(kt) for kt, cf in km.items())
                        n_products += len(km)
                        s += h[acc_key] * kpoly
                    gen[ia, ib, ic, id_] = scale * s

    err = np.abs(gen - rot).max()
    print('=== Agreement check: generator order vs ladder order (dpps_example.html) ===')
    print(f'  max |diff| = {err:.3e}   (max|value| = {np.abs(rot).max():.3e}, relative {err/np.abs(rot).max():.1e})')
    print()
    print('=== Comparison of the operation structure ===')
    print(f'  shared accumulators h (each computed once in Stage 1): {len(acc_keys)}')
    per_comp = [len(groups[i]) for i in range(54)]
    print(f'  h references per component: min {min(per_comp)} / max {max(per_comp)} / total {sum(per_comp)}')
    print(f'  without sharing h: {sum(per_comp)} (m,j,bra) evaluations would be needed -> {len(acc_keys)} with sharing')
    print(f'  total ket coefficient products (Stage 2): {n_products}')
    print()
    print('  counting as in B-5 (number of E-product x E-product x R terms): 250')
    print('  counting as the generator does: h', len(acc_keys), '+ ket-polynomial products', n_products,
          '(the real kernels also hoist and reuse the k monomials)')
    print()
    print('=== Stage-2 breakdown of component 0 (d_xx p_x|p_x s) ===')
    for acc_key, km in sorted(groups[0].items()):
        m, j, bt = acc_key
        terms = ' + '.join(
            f'{cf}*{"*".join([n for n, pw in zip(("QCx", "QDx", "QCz", "QDz", "sk", "PQx", "PQy"), kt) for _ in range(pw)]) or "1"}'
            for kt, cf in sorted(km.items())
        )
        print(f'  h(m={m},PQz^{j},bra={bt}) * ({terms})')


if __name__ == "__main__":
    main()
