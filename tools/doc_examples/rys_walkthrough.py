# SPDX-License-Identifier: Apache-2.0

"""Rys quadrature ERI walkthrough — numeric companion to docs/html/rys_method.html.

Follows libaoint's Rys engine (src/engine/rys_eri.cpp) step by step on
the SAME primitive quartet as tools/doc_examples/dpps.py ((dp|ps), single primitives,
unnormalized), and cross-checks every number against a plain
McMurchie-Davidson reference:

  1. rho, T, prefactor — shared skeleton with PH+MD.
  2. Rys roots x_a = t_a^2 and weights W_a for N = L/2 + 1 (roots/weights are
     treated as GIVEN here; production evaluation via Chebyshev tables /
     Hermite asymptotics is covered on a separate page.  This script obtains
     them by Golub-Welsch on the moments mu_m = F_m(T)).
  3. Exactness: sum_a W_a x_a^m = F_m(T) for m <= 2N-1, and the first failure
     at m = 2N.
  4. Per-root 1D transfer recurrences I~(n, m) on each axis (rys_eri.cpp
     build_I_axis), including a polynomial-degree check: I~(n, m; x) is a
     polynomial of degree n+m in x.
  5. HGP ladder [a0|c0] = pref * sum_a W_a Ix*Iy*Iz, then HRR on bra and ket.
  6. Full (dp|ps) block (54 components) vs the MD reference.
  7. Bonus: primitive (ss|ss) with the rys_demo.cpp geometry, N = 1.

Run:  python3 tools/rys_walkthrough.py
"""
import numpy as np
from itertools import product
from math import gamma, sqrt, pi, exp
from scipy.special import gammainc

np.set_printoptions(precision=12, suppress=False)


# ---------------------------------------------------------------- Boys
def boys(n, T):
    if T < 1e-12:
        return 1.0 / (2 * n + 1)
    a = n + 0.5
    return 0.5 * T ** (-a) * gamma(a) * gammainc(a, T)


# =====================================================================
# MD reference (copied from tools/doc_examples/dpps.py, unchanged)
# =====================================================================
def Etab(la, lb, p, PA, PB, KAB):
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


def Rtab(Lmax, p, q, P, Q):
    rho = p * q / (p + q)
    PQ = P - Q
    T = rho * PQ @ PQ
    n = Lmax + 1
    R = np.zeros((n + 1, n + 1, n + 1, n + 1))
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
    return [(i, j, l - i - j) for i in range(l, -1, -1) for j in range(l - i, -1, -1)]


def eri_block_md(A, B, C, D, aA, aB, aC, aD, lA, lB, lC, lD):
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
    return out


# =====================================================================
# Rys roots and weights (GIVEN — production uses Chebyshev tables;
# here: Golub-Welsch on the Hankel matrix of moments mu_m = F_m(T))
# =====================================================================
def rys_roots_weights(N, T):
    """Nodes x_a = t_a^2 and weights W_a of the N-point Gauss rule for
    integral_0^1 f(t^2) exp(-T t^2) dt  (variable x = t^2)."""
    mu = np.array([boys(m, T) for m in range(2 * N + 1)])
    H = np.array([[mu[i + j] for j in range(N + 1)] for i in range(N + 1)])
    R = np.linalg.cholesky(H).T           # H = R^T R, R upper triangular
    # Recurrence coefficients (Golub-Welsch):
    alpha = np.zeros(N)
    beta = np.zeros(N - 1) if N > 1 else np.zeros(0)
    for k in range(N):
        alpha[k] = R[k, k + 1] / R[k, k] - (R[k - 1, k] / R[k - 1, k - 1] if k > 0 else 0.0)
    for k in range(N - 1):
        beta[k] = R[k + 1, k + 1] / R[k, k]
    J = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
    x, V = np.linalg.eigh(J)
    W = mu[0] * V[0, :] ** 2
    return x, W


# =====================================================================
# Rys engine (HGP scheme), following rys_eri.cpp
# =====================================================================
def build_I_axis(n_max, m_max, PA, QC, PQ, zeta, eta, rho_x):
    """1D transfer recurrence I~(n, m) (rys_eri.cpp build_I_axis)."""
    I = np.zeros((n_max + 1, m_max + 1))
    c00 = PA + (rho_x / zeta) * (-PQ)
    cp0 = QC + (rho_x / eta) * (PQ)
    b10 = 0.5 / zeta * (1.0 - rho_x / zeta)
    b01 = 0.5 / eta * (1.0 - rho_x / eta)
    b00 = rho_x / (2.0 * zeta * eta)
    I[0, 0] = 1.0
    if n_max >= 1:
        I[1, 0] = c00
    for n in range(1, n_max):
        I[n + 1, 0] = c00 * I[n, 0] + n * b10 * I[n - 1, 0]
    for m in range(m_max):
        for n in range(n_max + 1):
            v = cp0 * I[n, m]
            if m >= 1:
                v += m * b01 * I[n, m - 1]
            if n >= 1:
                v += n * b00 * I[n - 1, m]
            I[n, m + 1] = v
    return I


def eri_block_rys(A, B, C, D, aA, aB, aC, aD, lA, lB, lC, lD, report=False):
    zeta, eta = aA + aB, aC + aD
    P = (aA * A + aB * B) / zeta
    Q = (aC * C + aD * D) / eta
    KAB = exp(-aA * aB / zeta * ((A - B) @ (A - B)))
    KCD = exp(-aC * aD / eta * ((C - D) @ (C - D)))
    PQ = P - Q
    rho = zeta * eta / (zeta + eta)
    T = rho * (PQ @ PQ)
    pref = 2 * pi ** 2.5 / (zeta * eta * sqrt(zeta + eta)) * KAB * KCD

    Lp, Lq = lA + lB, lC + lD
    L = Lp + Lq
    N = L // 2 + 1
    x, W = rys_roots_weights(N, T)

    # Per-root 2D integral tables, one per axis.
    Ix = [build_I_axis(Lp, Lq, (P - A)[0], (Q - C)[0], PQ[0], zeta, eta, rho * x[a]) for a in range(N)]
    Iy = [build_I_axis(Lp, Lq, (P - A)[1], (Q - C)[1], PQ[1], zeta, eta, rho * x[a]) for a in range(N)]
    Iz = [build_I_axis(Lp, Lq, (P - A)[2], (Q - C)[2], PQ[2], zeta, eta, rho * x[a]) for a in range(N)]

    if report:
        print(f"  zeta={zeta}  eta={eta}  rho={rho:.15g}")
        print(f"  P={P}\n  Q={Q}\n  PQ={PQ}")
        print(f"  K_AB={KAB:.15g}  K_CD={KCD:.15g}")
        print(f"  T = rho*|PQ|^2 = {T:.15g}")
        print(f"  pref = 2*pi^2.5/(zeta*eta*sqrt(zeta+eta))*K_AB*K_CD = {pref:.15g}")
        print(f"  L = {L}  ->  N = L//2+1 = {N}")
        print("  Rys nodes x_a = t_a^2 and weights W_a (Golub-Welsch):")
        for a in range(N):
            print(f"    a={a+1}:  x = {x[a]:.15f}   W = {W[a]:.15f}")
        print("\n  --- exactness check: sum_a W_a x_a^m  vs  F_m(T) ---")
        for m in range(2 * N + 1):
            qsum = sum(W[a] * x[a] ** m for a in range(N))
            fm = boys(m, T)
            tag = "exact" if m <= 2 * N - 1 else "NOT exact (m > 2N-1)"
            print(f"    m={m}:  quad = {qsum:.15e}   F_m = {fm:.15e}   "
                  f"rel = {abs(qsum - fm) / abs(fm):.2e}   [{tag}]")
        # Polynomial-degree check: I~(n, m; x) is a polynomial of degree n+m in x.
        print("\n  --- I~(n,m;x) polynomial degree check (z axis, n=Lp, m=Lq) ---")
        xs = np.linspace(0.0, 1.0, Lp + Lq + 3)
        vals = [build_I_axis(Lp, Lq, (P - A)[2], (Q - C)[2], PQ[2], zeta, eta, rho * xv)[Lp, Lq]
                for xv in xs]
        for deg in (Lp + Lq - 1, Lp + Lq):
            coef = np.polynomial.polynomial.polyfit(xs, vals, deg)
            resid = max(abs(np.polynomial.polynomial.polyval(xs, coef) - vals))
            print(f"    fit degree {deg}: max residual = {resid:.3e}")
        print(f"\n  --- 2D integral table I~_z(n, m) at root a=1 (x={x[0]:.9f}) ---")
        print("      c00={:.15g}  cp0={:.15g}".format(
            (P - A)[2] + (rho * x[0] / zeta) * (-(PQ)[2]),
            (Q - C)[2] + (rho * x[0] / eta) * ((PQ)[2])))
        print("      b10={:.15g}  b01={:.15g}  b00={:.15g}".format(
            0.5 / zeta * (1 - rho * x[0] / zeta),
            0.5 / eta * (1 - rho * x[0] / eta),
            rho * x[0] / (2 * zeta * eta)))
        for n in range(Lp + 1):
            print("      " + "  ".join(f"I({n},{m})={Iz[0][n, m]: .12e}" for m in range(Lq + 1)))

    # HGP ladder: [a0|c0] for ALL cartesian a with sum in [0, Lp], c in [0, Lq].
    ladder = {}
    for sa in range(Lp + 1):
        for sc in range(Lq + 1):
            for ai in shell(sa):
                for ci in shell(sc):
                    s = sum(W[a] * Ix[a][ai[0], ci[0]] * Iy[a][ai[1], ci[1]] * Iz[a][ai[2], ci[2]]
                            for a in range(N))
                    ladder[(ai, ci)] = pref * s
    if report:
        print("\n  --- HGP ladder samples [a,0|c,0] ---")
        for ai, ci in (((2, 0, 0), (1, 0, 0)), ((3, 0, 0), (1, 0, 0)), ((1, 1, 1), (0, 0, 1))):
            print(f"    [{ai}|{ci}] = {ladder[(ai, ci)]:.15e}")

    # HRR: shift bra to (lA, lB) with AB = A-B, then ket to (lC, lD) with CD = C-D.
    AB, CD = A - B, C - D
    from functools import lru_cache

    def dec(t, i):
        u = list(t)
        u[i] -= 1
        return tuple(u)

    def inc(t, i):
        u = list(t)
        u[i] += 1
        return tuple(u)

    @lru_cache(maxsize=None)
    def hrr(a, b, c, d):
        for i in range(3):
            if b[i] > 0:
                return hrr(inc(a, i), dec(b, i), c, d) + AB[i] * hrr(a, dec(b, i), c, d)
        for i in range(3):
            if d[i] > 0:
                return hrr(a, b, inc(c, i), dec(d, i)) + CD[i] * hrr(a, b, dec(c, i), d)
        return ladder[(a, c)]

    out = np.zeros((len(shell(lA)), len(shell(lB)), len(shell(lC)), len(shell(lD))))
    for ia, a in enumerate(shell(lA)):
        for ib, b in enumerate(shell(lB)):
            for ic, c in enumerate(shell(lC)):
                for id_, d in enumerate(shell(lD)):
                    out[ia, ib, ic, id_] = hrr(a, b, c, d)
    return out


# =====================================================================
# run
# =====================================================================
print("=" * 74)
print("(dp|ps) quartet — same primitives as tools/doc_examples/dpps.py")
print("=" * 74)
A = np.array([0.0, 0.0, 0.0]); aA = 1.8      # d
B = np.array([0.5, -0.3, 1.1]); aB = 1.1     # p
C = np.array([1.4, 0.9, -0.4]); aC = 1.2     # p
D = np.array([2.1, -0.6, 0.7]); aD = 0.7     # s
lA, lB, lC, lD = 2, 1, 1, 0

rys = eri_block_rys(A, B, C, D, aA, aB, aC, aD, lA, lB, lC, lD, report=True)
ref = eri_block_md(A, B, C, D, aA, aB, aC, aD, lA, lB, lC, lD)

print("\n  --- final (dp|ps) block: Rys vs MD reference ---")
print(f"    sample (d_xx p_x | p_x s):  Rys = {rys[0,0,0,0]:.15e}")
print(f"                                MD  = {ref[0,0,0,0]:.15e}")
print(f"    sample (d_yz p_z | p_y s):  Rys = {rys[4,2,1,0]:.15e}")
print(f"                                MD  = {ref[4,2,1,0]:.15e}")
denom = np.max(np.abs(ref))
diff = np.abs(rys - ref)
rel = diff / np.where(np.abs(ref) > 0, np.abs(ref), 1.0)
print(f"    all 54 components: max abs diff = {diff.max():.3e}, "
      f"max rel diff = {rel.max():.3e}")
assert diff.max() / denom < 1e-12, "Rys vs MD mismatch"

print()
print("=" * 74)
print("primitive (ss|ss) — rys_demo.cpp test geometry, N = 1")
print("=" * 74)
As = np.array([0.0, 0.0, 0.0]); aAs = 1.0
Bs = np.array([0.5, 0.0, 0.0]); aBs = 1.0
Cs = np.array([0.0, 0.5, 0.0]); aCs = 1.0
Ds = np.array([0.0, 0.0, 0.5]); aDs = 1.0
zeta, eta = aAs + aBs, aCs + aDs
P = (aAs * As + aBs * Bs) / zeta
Q = (aCs * Cs + aDs * Ds) / eta
KAB = exp(-aAs * aBs / zeta * ((As - Bs) @ (As - Bs)))
KCD = exp(-aCs * aDs / eta * ((Cs - Ds) @ (Cs - Ds)))
rho = zeta * eta / (zeta + eta)
T = rho * ((P - Q) @ (P - Q))
pref = 2 * pi ** 2.5 / (zeta * eta * sqrt(zeta + eta)) * KAB * KCD
x1, W1 = rys_roots_weights(1, T)
print(f"  zeta = eta = {zeta},  rho = {rho},  K_AB = K_CD = {KAB:.15g}")
print(f"  T = {T:.15g}")
print(f"  N = 1:  x_1 = t_1^2 = {x1[0]:.15f}   W_1 = {W1[0]:.15f}")
print(f"  F_0(T)              = {boys(0, T):.15f}   (= W_1: 1-point rule integrates")
print("                                              degree-0 polynomials exactly)")
ssss_rys = pref * W1[0]
ssss_ref = pref * boys(0, T)
print(f"  (ss|ss) = pref * W_1     = {ssss_rys:.15e}")
print(f"  closed form pref * F_0   = {ssss_ref:.15e}")
print(f"  rel diff = {abs(ssss_rys - ssss_ref) / abs(ssss_ref):.2e}")
via_rys_block = eri_block_rys(As, Bs, Cs, Ds, aAs, aBs, aCs, aDs, 0, 0, 0, 0)
print(f"  full engine path         = {via_rys_block[0,0,0,0]:.15e}")

print("\nAll checks passed.")
