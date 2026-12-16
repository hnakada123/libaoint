# SPDX-License-Identifier: Apache-2.0

from math import exp, pi, sqrt
import os
import sys
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)
from dpps import boys, ph_frame


def main():
    A = np.array([0.0, 0.0, 0.0]); aA = 1.8
    B = np.array([0.5, -0.3, 1.1]); aB = 1.1
    C = np.array([1.4, 0.9, -0.4]); aC = 1.2
    D = np.array([2.1, -0.6, 0.7]); aD = 0.7
    Rm = ph_frame(A, B, C, D)
    Ar, Br, Cr, Dr = (Rm @ v for v in (A, B, C, D))
    p = aA + aB; q = aC + aD; rho = p * q / (p + q)
    P = (aA * Ar + aB * Br) / p; Q = (aC * Cr + aD * Dr) / q; PQ = P - Q
    sb = 1 / (2 * p); sk = 1 / (2 * q); QCx = (Q - Cr)[0]; PQx = PQ[0]
    T = rho * (PQ @ PQ)
    F = [boys(m, T) for m in range(5)]
    KAB = exp(-aA * aB / p * ((Ar - Br) @ (Ar - Br)))
    KCD = exp(-aC * aD / q * ((Cr - Dr) @ (Cr - Dr)))
    pref = 2 * pi ** 2.5 / (p * q * sqrt(p + q))
    scale = pref * KAB * KCD

    print("=== STEP2: E symbolically (PH frame, seed = 1 convention) ===")
    print(f"  sb = 1/(2p) = {sb:.8f}")
    print(f"  E21_1 = 3*sb^2 = {3*sb**2:.8f}   (matches 0.08917955 in B-3, because K^x_AB=1)")
    print(f"  E21_3 = sb^3   = {sb**3:.8f}   (0.00512526 in B-3)")
    print(f"  ket: E10_0 = QCx = {QCx:.8f},  E10_1 = sk = {sk:.8f}")
    print(f"  (the ket values in B-3 include the seed K^x_CD={exp(-aC*aD/q*((Cr-Dr)[0])**2):.6f}: QCx*K = {QCx*exp(-aC*aD/q*((Cr-Dr)[0])**2):.8f})")

    print("\n=== STEP3: R symbolically (in terms of rho^m F_m and PQx) ===")
    R100 = -2 * rho * PQx * F[1]
    R200 = 4 * rho ** 2 * PQx ** 2 * F[2] - 2 * rho * F[1]
    R300 = -8 * rho ** 3 * PQx ** 3 * F[3] + 12 * rho ** 2 * PQx * F[2]
    R400 = 16 * rho ** 4 * PQx ** 4 * F[4] - 48 * rho ** 3 * PQx ** 2 * F[3] + 12 * rho ** 2 * F[2]
    print(f"  R100 = -2rho*PQx*F1                          = {R100:+.8f}  (B-4: -0.04689463)")
    print(f"  R200 = 4rho^2PQx^2*F2 - 2rho*F1              = {R200:+.8f}  (B-4: -0.16883471)")
    print(f"  R300 = -8rho^3PQx^3*F3 + 12rho^2PQx*F2       = {R300:+.8f}  (B-4: +0.12418863)")
    print(f"  R400 = 16rho^4PQx^4*F4 - 48rho^3PQx^2*F3 + 12rho^2*F2 = {R400:+.8f}  (B-4: +0.40685642)")

    print("\n=== STEP4: substitute into the 4 surviving terms and expand -> 7 monomials ===")
    monos = [
        ("-6 sb^2 QCx PQx * rhoF1",     -6 * sb ** 2 * QCx * PQx      * rho * F[1]),
        ("+6 sb^2 sk      * rhoF1",      6 * sb ** 2 * sk             * rho * F[1]),
        ("-12 sb^2 sk PQx^2 * rho2F2", -12 * sb ** 2 * sk * PQx ** 2  * rho ** 2 * F[2]),
        ("+12 sb^3 QCx PQx * rho2F2",   12 * sb ** 3 * QCx * PQx      * rho ** 2 * F[2]),
        ("-12 sb^3 sk      * rho2F2",  -12 * sb ** 3 * sk             * rho ** 2 * F[2]),
        ("-8 sb^3 QCx PQx^3 * rho3F3",  -8 * sb ** 3 * QCx * PQx ** 3 * rho ** 3 * F[3]),
        ("+48 sb^3 sk PQx^2 * rho3F3",  48 * sb ** 3 * sk * PQx ** 2  * rho ** 3 * F[3]),
        ("-16 sb^3 sk PQx^4 * rho4F4", -16 * sb ** 3 * sk * PQx ** 4  * rho ** 4 * F[4]),
    ]
    tot = 0
    for nm, v in monos:
        tot += v
        print(f"  {nm:36s} = {v:+.10e}")
    print(f"  sum of 8 monomials = {tot:+.10e}")
    lad = 3 * sb ** 2 * (QCx * R100 - sk * R200) + sb ** 3 * (QCx * R300 - sk * R400)
    print(f"  ladder-order sum   = {lad:+.10e}   diff={abs(tot-lad):.2e}")

    print("\n=== STEP5: group by (rho^m F_m, bra) -> 5 products h x ket polynomial ===")
    hs = [
        ("h1 = rho F1 * sb^2",   rho * F[1] * sb ** 2,     "6 sk - 6 QCx PQx",          6 * sk - 6 * QCx * PQx),
        ("h2 = rho^2 F2 * sb^2", rho ** 2 * F[2] * sb ** 2, "-12 sk PQx^2",            -12 * sk * PQx ** 2),
        ("h3 = rho^2 F2 * sb^3", rho ** 2 * F[2] * sb ** 3, "-12 sk + 12 QCx PQx",     -12 * sk + 12 * QCx * PQx),
        ("h4 = rho^3 F3 * sb^3", rho ** 3 * F[3] * sb ** 3, "48 sk PQx^2 - 8 QCx PQx^3", 48 * sk * PQx ** 2 - 8 * QCx * PQx ** 3),
        ("h5 = rho^4 F4 * sb^3", rho ** 4 * F[4] * sb ** 3, "-16 sk PQx^4",            -16 * sk * PQx ** 4),
    ]
    tot2 = 0
    for nm, h, knm, k in hs:
        tot2 += h * k
        print(f"  {nm:22s} = {h:+.8e}   x  ({knm}) = {k:+.8e}   -> {h*k:+.10e}")
    print(f"  sum of the 5 = {tot2:+.10e}   diff vs expansion = {abs(tot2-tot):.2e}")

    print("\n=== STEP6: multiply by the scale and compare with B-5 ===")
    print(f"  scale = pref*K_AB*K_CD = {pref:.8f} * {KAB:.8f} * {KCD:.8f} = {scale:.8f}")
    print(f"  scale * sum  = {scale*tot2:.12e}")
    print("  value in B-5 = 3.332288276130e-04")


if __name__ == "__main__":
    main()
