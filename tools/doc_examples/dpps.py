# SPDX-License-Identifier: Apache-2.0

"""(dp|ps) ERI computed two ways: plain MD (no rotation) vs PH-rotated MD.

Verifies the two agree after back-rotation, and counts the recurrence work.
Single primitives (K=1), unnormalized.
"""
import numpy as np
from itertools import product
from math import gamma, sqrt, pi, exp
from scipy.special import gammainc

# ---------------------------------------------------------------- Boys
def boys(n, T):
    if T < 1e-12:
        return 1.0 / (2 * n + 1)
    a = n + 0.5
    return 0.5 * T ** (-a) * gamma(a) * gammainc(a, T)

# ------------------------------------------------- Hermite E coefficients
def Etab(la, lb, p, PA, PB, KAB):
    """E[i][j][t] for one Cartesian direction."""
    E = np.zeros((la + 2, lb + 2, la + lb + 2))
    E[0, 0, 0] = KAB
    for i in range(la + 1):
        for j in range(lb + 1):
            if i == 0 and j == 0:
                continue
            for t in range(i + j + 1):
                if i > 0:
                    v = (1 / (2 * p)) * E[i - 1, j, t - 1] if t > 0 else 0.0
                    v += PA * E[i - 1, j, t]
                    v += (t + 1) * E[i - 1, j, t + 1]
                else:
                    v = (1 / (2 * p)) * E[i, j - 1, t - 1] if t > 0 else 0.0
                    v += PB * E[i, j - 1, t]
                    v += (t + 1) * E[i, j - 1, t + 1]
                E[i, j, t] = v
    return E

# ------------------------------------------------------- Hermite Coulomb R
def Rtab(Lmax, p, q, P, Q):
    rho = p * q / (p + q)
    PQ = P - Q
    T = rho * PQ @ PQ
    n = Lmax + 1
    R = np.zeros((n + 1, n + 1, n + 1, n + 1))  # [t,u,v,order]
    for m in range(Lmax + 1):
        R[0, 0, 0, m] = (-2 * rho) ** m * boys(m, T)
    for t, u, v in sorted(product(range(n + 1), repeat=3), key=sum):
        if t + u + v == 0:
            continue
        for m in range(Lmax - (t + u + v) + 1):
            if t > 0:
                val = PQ[0] * R[t - 1, u, v, m + 1]
                if t > 1:
                    val += (t - 1) * R[t - 2, u, v, m + 1]
            elif u > 0:
                val = PQ[1] * R[t, u - 1, v, m + 1]
                if u > 1:
                    val += (u - 1) * R[t, u - 2, v, m + 1]
            else:
                val = PQ[2] * R[t, u, v - 1, m + 1]
                if v > 1:
                    val += (v - 1) * R[t, u, v - 2, m + 1]
            R[t, u, v, m] = val
    return R[:, :, :, 0]

def shell(l):
    """Cartesian components (i,j,k) of a shell, in the usual lexicographic order."""
    return [(i, j, l - i - j) for i in range(l, -1, -1) for j in range(l - i, -1, -1)]

def eri_block(A, B, C, D, aA, aB, aC, aD, lA, lB, lC, lD):
    p, q = aA + aB, aC + aD
    P = (aA * A + aB * B) / p
    Q = (aC * C + aD * D) / q
    KAB = exp(-aA * aB / p * ((A - B) @ (A - B)))
    KCD = exp(-aC * aD / q * ((C - D) @ (C - D)))
    Eb = [Etab(lA, lB, p, (P - A)[d], (P - B)[d], KAB if d == 0 else 1.0) for d in range(3)]
    Ek = [Etab(lC, lD, q, (Q - C)[d], (Q - D)[d], KCD if d == 0 else 1.0) for d in range(3)]
    R = Rtab(lA + lB + lC + lD, p, q, P, Q)
    pref = 2 * pi ** 2.5 / (p * q * sqrt(p + q))
    out = np.zeros((len(shell(lA)), len(shell(lB)), len(shell(lC)), len(shell(lD))))
    for ia, a in enumerate(shell(lA)):
        for ib, b in enumerate(shell(lB)):
            for ic, c in enumerate(shell(lC)):
                for id_, d in enumerate(shell(lD)):
                    s = 0.0
                    for t in range(a[0] + b[0] + 1):
                        for u in range(a[1] + b[1] + 1):
                            for v in range(a[2] + b[2] + 1):
                                eb = Eb[0][a[0], b[0], t] * Eb[1][a[1], b[1], u] * Eb[2][a[2], b[2], v]
                                if eb == 0.0:
                                    continue
                                for tt in range(c[0] + d[0] + 1):
                                    for uu in range(c[1] + d[1] + 1):
                                        for vv in range(c[2] + d[2] + 1):
                                            ek = Ek[0][c[0], d[0], tt] * Ek[1][c[1], d[1], uu] * Ek[2][c[2], d[2], vv]
                                            if ek == 0.0:
                                                continue
                                            s += eb * ek * (-1) ** (tt + uu + vv) * R[t + tt, u + uu, v + vv]
                    out[ia, ib, ic, id_] = pref * s
    return out, (Eb, Ek, R, P, Q, p, q)

# ------------------------------------------------------------ PH rotation
def ph_frame(A, B, C, D):
    z = B - A
    z = z / np.linalg.norm(z)
    kl = D - C
    kl = kl / np.linalg.norm(kl)
    y = np.cross(z, kl)
    ny = np.linalg.norm(y)
    y = y / ny
    x = np.cross(y, z)
    return np.array([x, y, z])          # rows = new axes

def transmat(l, R):
    """original monomial (deg l) expressed in rotated monomials: T[m][n]."""
    comps = shell(l)
    idx = {c: n for n, c in enumerate(comps)}
    T = np.zeros((len(comps), len(comps)))
    for m, (i, j, k) in enumerate(comps):
        poly = {(0, 0, 0): 1.0}
        for axis, power in enumerate((i, j, k)):
            for _ in range(power):
                new = {}
                for mono, co in poly.items():
                    for b in range(3):                # u_axis = sum_b R[b][axis] u'_b
                        key = list(mono)
                        key[b] += 1
                        key = tuple(key)
                        new[key] = new.get(key, 0.0) + co * R[b][axis]
                poly = new
        for mono, co in poly.items():
            T[m][idx[mono]] += co
    return T

# ------------------------------------------------------------------ counts
def count_E(la, lb, PA_zero):
    """(all triples, exact zeros, independent values) for ONE direction."""
    tri = [(i, j, t) for i in range(la + 1) for j in range(lb + 1) for t in range(i + j + 1)]
    if not PA_zero:
        return len(tri), 0, len(tri)
    nz = [x for x in tri if (x[0] + x[1] - x[2]) % 2 == 0]
    return len(tri), len(tri) - len(nz), len({(i + j, t) for i, j, t in nz})

# =============================================================== run
def main():
    np.set_printoptions(precision=10, suppress=False)
    A = np.array([0.0, 0.0, 0.0]); aA = 1.8      # d
    B = np.array([0.5, -0.3, 1.1]); aB = 1.1     # p
    C = np.array([1.4, 0.9, -0.4]); aC = 1.2     # p
    D = np.array([2.1, -0.6, 0.7]); aD = 0.7     # s
    lA, lB, lC, lD = 2, 1, 1, 0

    ref, meta = eri_block(A, B, C, D, aA, aB, aC, aD, lA, lB, lC, lD)
    print("=== (dp|ps): no rotation ===")
    print("components:", ref.shape, "=", ref.size)
    print("sample (d_xx p_x | p_x s) =", ref[0, 0, 0, 0])

    Rm = ph_frame(A, B, C, D)
    Ar, Br, Cr, Dr = (Rm @ v for v in (A, B, C, D))
    print("\n=== PH frame coordinates ===")
    for nm, v in (("A", Ar), ("B", Br), ("C", Cr), ("D", Dr)):
        print(f"  {nm} = ({v[0]: .6f}, {v[1]: .6f}, {v[2]: .6f})")
    p_, q_ = aA + aB, aC + aD
    Pr = (aA * Ar + aB * Br) / p_
    Qr = (aC * Cr + aD * Dr) / q_
    print(f"  P = ({Pr[0]: .6f}, {Pr[1]: .6f}, {Pr[2]: .6f})   <- P_x=P_y=0 ?")
    print(f"  Q = ({Qr[0]: .6f}, {Qr[1]: .6f}, {Qr[2]: .6f})")
    print("  PA =", Pr - Ar, "\n  PB =", Pr - Br)
    print("  QC =", Qr - Cr, "\n  QD =", Qr - Dr)
    print("  PQ =", Pr - Qr)

    rot, _ = eri_block(Ar, Br, Cr, Dr, aA, aB, aC, aD, lA, lB, lC, lD)
    Ta, Tb, Tc, Td = (transmat(l, Rm) for l in (lA, lB, lC, lD))
    back = np.einsum('An,Bm,Ck,Dl,nmkl->ABCD', Ta, Tb, Tc, Td, rot)
    err = np.abs(back - ref).max()
    print("\n=== Agreement check ===")
    print("max |rotated+back-rotated  -  direct| =", err)
    print("max |value| =", np.abs(ref).max(), " -> relative:", err / np.abs(ref).max())

    print("\n=== Counting E coefficients (bra: d,p) ===")
    for d, nm in enumerate("xyz"):
        zero = (nm in "xy")
        print(f"  {nm} direction: no rotation {count_E(lA,lB,False)}  ->  PH {count_E(lA,lB,zero)}   (PA_{nm}=PB_{nm}=0? {zero})")
    print("\n=== Counting E coefficients (ket: p,s) ===")
    for d, nm in enumerate("xyz"):
        zero = (nm == "y")
        print(f"  {nm} direction: no rotation {count_E(lC,lD,False)}  ->  PH {count_E(lC,lD,zero)}   (QC_{nm}=QD_{nm}=0? {zero})")

    # actual zero counts in the computed tables
    Eb_r = [Etab(lA, lB, p_, (Pr - Ar)[d], (Pr - Br)[d], 1.0) for d in range(3)]
    Eb_o = [Etab(lA, lB, p_, (meta[3] * 0 + (aA * A + aB * B) / p_ - A)[d], ((aA * A + aB * B) / p_ - B)[d], 1.0) for d in range(3)]
    print("\n=== Nonzeros in the tables actually computed (bra) ===")
    for d, nm in enumerate("xyz"):
        tri = [(i, j, t) for i in range(lA + 1) for j in range(lB + 1) for t in range(i + j + 1)]
        nz_o = sum(1 for i, j, t in tri if abs(Eb_o[d][i, j, t]) > 1e-13)
        nz_r = sum(1 for i, j, t in tri if abs(Eb_r[d][i, j, t]) > 1e-13)
        print(f"  {nm}: no rotation {nz_o}/{len(tri)} nonzero  ->  PH {nz_r}/{len(tri)} nonzero")

    # ================= term counting in the final contraction =================
    def count_terms(A,B,C,D,aA,aB,aC,aD,lA,lB,lC,lD,tag):
        p,q = aA+aB, aC+aD
        P=(aA*A+aB*B)/p; Q=(aC*C+aD*D)/q
        Eb=[Etab(lA,lB,p,(P-A)[d],(P-B)[d],1.0) for d in range(3)]
        Ek=[Etab(lC,lD,q,(Q-C)[d],(Q-D)[d],1.0) for d in range(3)]
        terms=0; Rneed=set(); ebnz=set(); eknz=set()
        for a in shell(lA):
         for b in shell(lB):
          for c in shell(lC):
           for d in shell(lD):
            for t in range(a[0]+b[0]+1):
             for u in range(a[1]+b[1]+1):
              for v in range(a[2]+b[2]+1):
               eb=Eb[0][a[0],b[0],t]*Eb[1][a[1],b[1],u]*Eb[2][a[2],b[2],v]
               if abs(eb)<1e-13: continue
               ebnz.add((a,b,t,u,v))
               for tt in range(c[0]+d[0]+1):
                for uu in range(c[1]+d[1]+1):
                 for vv in range(c[2]+d[2]+1):
                  ek=Ek[0][c[0],d[0],tt]*Ek[1][c[1],d[1],uu]*Ek[2][c[2],d[2],vv]
                  if abs(ek)<1e-13: continue
                  eknz.add((c,d,tt,uu,vv))
                  terms+=1; Rneed.add((t+tt,u+uu,v+vv))
        print(f"{tag:14s} contraction terms={terms:5d}   distinct R={len(Rneed):3d}   "
              f"bra E-products={len(ebnz):4d}  ket E-products={len(eknz):3d}")
        return terms,len(Rneed)

    print("\n=== Terms in the final contraction (total over all 54 components) ===")
    t0,r0=count_terms(A,B,C,D,aA,aB,aC,aD,lA,lB,lC,lD,"no rotation")
    t1,r1=count_terms(Ar,Br,Cr,Dr,aA,aB,aC,aD,lA,lB,lC,lD,"PH rotated")
    print(f"  -> terms {t0} -> {t1}  ({t0/t1:.2f}x fewer),  R integrals {r0} -> {r1}")


if __name__ == "__main__":
    main()
