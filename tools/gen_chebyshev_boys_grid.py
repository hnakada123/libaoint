#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""
Generate the Boys-function interpolation table used by the PH+MD kernels
(boys_func_scalar in src/engine/boys_eval.hpp).

The small-T region T in [0, 40) is covered by a uniform grid of step h; on
each grid interval F_m(T) is a polynomial of degree `order` in the reduced
variable u = T/h - ig in [0, 1):

    ig = int(T / h); u = T / h - ig
    F_m(T) = sum_{k=0..order} boys_grid_cheb[ig][m][k] * u^k

Option A (default): truncated Taylor expansion around each grid point.
Option B (--economize): Chebyshev economization on [0, 1), which minimizes
    the maximum error for the given degree.

libaoint's table is produced with
    python3 tools/gen_chebyshev_boys_grid.py --economize --order 7 \
        --grid-step 0.125 --target-error 1e-17 \
        --output src/engine/generated/boys_grid_cheb_data.cpp
(tools/regenerate.py runs exactly this).
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

from mpmath import mp, mpf, exp, sqrt, pi, factorial, cos

mp.dps = 40  # 40 decimal digits is plenty (target err 1e-13, double has 16 digits)

GRID_STEP = 1.0    # grid spacing h (T0 = 0, h, 2h, ...); overridable via --grid-step
TMAX = 40.0        # small-T region upper bound
N_GRID = 40        # number of grid points = TMAX / GRID_STEP
N_ORDER = 10       # polynomial order; overridable via --order
MAX_M = 15         # kBoysMaxM: m dimension of coeff table
# Need F_{m+k} for k=0..N_ORDER+1 (Option B uses k=11 term too), m=0..MAX_M
# => boys m range = 0..(MAX_M + N_ORDER + 1)
MAX_BOYS_M = MAX_M + N_ORDER + 1


def boys_series(T, max_m):
    """Compute F_m(T) for m = 0..max_m using the series expansion.

    F_m(T) = exp(-T) * sum_{k=0..inf} (2T)^k / [(2m+1)(2m+3)...(2m+2k+1)]

    Accurate for all T > 0 provided mp.dps is high enough.
    """
    T = mpf(T)
    if T == 0:
        return [mpf(1) / mpf(2 * m + 1) for m in range(max_m + 1)]

    two_T = 2 * T
    exp_mT = exp(-T)
    F = []
    for m in range(max_m + 1):
        denom = mpf(2 * m + 1)
        term = mpf(1) / denom
        s = term
        for k in range(1, 400):
            denom += 2
            term *= two_T / denom
            s += term
            if abs(term) < mpf(10) ** (-mp.dps - 2) * abs(s):
                break
        F.append(exp_mT * s)
    return F


def boys_one(T, m):
    """Compute a single F_m(T). Faster than boys_series when only one m needed."""
    T = mpf(T)
    if T == 0:
        return mpf(1) / mpf(2 * m + 1)
    two_T = 2 * T
    denom = mpf(2 * m + 1)
    term = mpf(1) / denom
    s = term
    for k in range(1, 400):
        denom += 2
        term *= two_T / denom
        s += term
        if abs(term) < mpf(10) ** (-mp.dps - 2) * abs(s):
            break
    return exp(-T) * s


def boys_high_precision(T, max_m):
    """F_m(T) with automatic branch selection.

    For very large T we could use the asymptotic expansion, but the series
    with mp.dps=40 handles the full range [0, 40) comfortably.
    """
    return boys_series(T, max_m)


def taylor_coeffs(ig, m, F_at_ig, step=1.0):
    """Taylor coefficients of F_m(T0 + u * step) around T0 = ig * step, up to order N_ORDER.

    F_m(T0 + u * step) = sum_{k=0..inf} (-u * step)^k / k! * F_{m+k}(T0)
                       = sum_{k=0..inf} [(-step)^k / k! * F_{m+k}(T0)] * u^k
    """
    h = mpf(step)
    return [((-h) ** k) * F_at_ig[m + k] / factorial(k) for k in range(N_ORDER + 1)]


def chebyshev_interp(T0, m, n_order=N_ORDER, step=1.0):
    """Near-minimax 10th-order polynomial approximation of F_m(T0+t) on [0,1].

    Method: Chebyshev interpolation at the (n_order+1) Chebyshev nodes,
    using mpmath for full-precision sampling of F_m. The result is the
    polynomial that interpolates F_m exactly at those nodes; for analytic
    functions (Boys is analytic) this is within a small constant of the
    true minimax (the discrete Chebyshev coefficients converge spectrally).

    Returns coefficients [c_0, ..., c_n_order] for p(t) = Σ c_k * t^k.
    """
    N = n_order + 1  # number of nodes / Chebyshev terms
    # Chebyshev nodes on [-1, 1] and the corresponding t in [0, 1]:
    #   s_k = cos(pi * (k + 0.5) / N), t_k = (s_k + 1) / 2
    s_nodes = []
    f_at = []
    for k in range(N):
        s_k = cos(mp.pi * (k + mpf(1) / 2) / N)
        s_nodes.append(s_k)
        t_k = (s_k + 1) / 2  # normalized u in [0,1]
        # Sample F over the physical interval [T0, T0+step]; coefficients are
        # returned in the normalized variable u = (T-T0)/step in [0,1].
        f_at.append(boys_one(T0 + t_k * mpf(step), m))

    # Discrete Chebyshev coefficients:
    #   c_n = (2/N) Σ f_k T_n(s_k);   c_0 has factor 1/N.
    cheb = [mpf(0)] * N
    for n in range(N):
        s = mpf(0)
        for k in range(N):
            s += f_at[k] * cos(mp.pi * n * (k + mpf(1) / 2) / N)
        cheb[n] = s / N if n == 0 else 2 * s / N

    # Convert {c_0,..,c_{N-1}} (Chebyshev T_n(s) basis) → power basis in s.
    cheb_to_pow_s = [[mpf(0)] * N for _ in range(N)]
    cheb_to_pow_s[0][0] = mpf(1)
    if N > 1:
        cheb_to_pow_s[1][1] = mpf(1)
    for n in range(2, N):
        a = cheb_to_pow_s[n - 1]
        b = cheb_to_pow_s[n - 2]
        new = [mpf(0)] * N
        for j in range(N - 1):
            new[j + 1] += 2 * a[j]
        for j in range(N):
            new[j] -= b[j]
        cheb_to_pow_s[n] = new

    s_poly = [mpf(0)] * N
    for n in range(N):
        for j in range(N):
            s_poly[j] += cheb[n] * cheb_to_pow_s[n][j]

    # Substitute s = 2t - 1: s^j = Σ_{k=0..j} C(j,k) (2t)^k (-1)^(j-k)
    t_poly = [mpf(0)] * N
    for j in range(N):
        if s_poly[j] == 0:
            continue
        binom = mpf(1)
        for k in range(j + 1):
            if k > 0:
                binom = binom * (j - k + 1) / k
            t_poly[k] += s_poly[j] * (mpf(2) ** k) * ((-1) ** (j - k)) * binom
    return t_poly


def max_abs_err(coeffs, T0, m, n_samples=21, step=1.0):
    """Measure |p(u) - F_m(T0 + u*step)| on u in [0, 1]."""
    T0 = mpf(T0)
    step = mpf(step)
    worst = mpf(0)
    for i in range(n_samples + 1):
        u = mpf(i) / mpf(n_samples)
        F_exact = boys_one(T0 + u * step, m)
        F_poly = mpf(0)
        for k in range(len(coeffs) - 1, -1, -1):
            F_poly = coeffs[k] + u * F_poly
        worst = max(worst, abs(F_poly - F_exact))
    return worst


def generate(use_cheb: bool, output_path: str, verify_only: bool = False,
             test_samples: int = 0):
    needed_max_m = MAX_M + N_ORDER

    print(f"[gen_chebyshev_boys_grid] mode = "
          f"{'Chebyshev economization' if use_cheb else f'Taylor {N_ORDER}th-order'}")
    print(f"[gen_chebyshev_boys_grid] mp.dps = {mp.dps}, "
          f"grid = {N_GRID} x [0, {TMAX}) step {GRID_STEP}, order = {N_ORDER}")

    F_at = []  # Only needed by Taylor mode: F_at[ig][m] = F_m(ig*GRID_STEP)
    if not use_cheb:
        for ig in range(N_GRID):
            F_at.append(boys_high_precision(mpf(ig) * mpf(GRID_STEP), needed_max_m))

    # Step 2: build coefficient table
    all_coeffs = [[None] * (MAX_M + 1) for _ in range(N_GRID)]
    max_err_global = mpf(0)
    err_by_m = [mpf(0)] * (MAX_M + 1)
    err_by_ig = [mpf(0)] * N_GRID

    if use_cheb:
        N = N_ORDER + 1
        t_nodes = []
        cos_mat = [[mpf(0)] * N for _ in range(N)]
        for k in range(N):
            s_k = cos(mp.pi * (k + mpf(1) / 2) / N)
            t_nodes.append((s_k + 1) / 2)
        for n in range(N):
            for k in range(N):
                cos_mat[n][k] = cos(mp.pi * n * (k + mpf(1) / 2) / N)

        cheb_to_pow_s = [[mpf(0)] * N for _ in range(N)]
        cheb_to_pow_s[0][0] = mpf(1)
        if N > 1:
            cheb_to_pow_s[1][1] = mpf(1)
        for n in range(2, N):
            a = cheb_to_pow_s[n - 1]
            b = cheb_to_pow_s[n - 2]
            new = [mpf(0)] * N
            for j in range(N - 1):
                new[j + 1] += 2 * a[j]
            for j in range(N):
                new[j] -= b[j]
            cheb_to_pow_s[n] = new

        n_samples = 21
        u_samples = [mpf(i) / mpf(n_samples) for i in range(n_samples + 1)]
        step_mp = mpf(GRID_STEP)

        for ig in range(N_GRID):
            T0 = mpf(ig) * step_mp
            f_nodes_by_k = [boys_high_precision(T0 + t_k * step_mp, MAX_M) for t_k in t_nodes]
            f_samp_by_i = [boys_high_precision(T0 + u * step_mp, MAX_M) for u in u_samples]

            for m in range(MAX_M + 1):
                cheb = [mpf(0)] * N
                for n in range(N):
                    s = mpf(0)
                    for k in range(N):
                        s += f_nodes_by_k[k][m] * cos_mat[n][k]
                    cheb[n] = s / N if n == 0 else 2 * s / N

                s_poly = [mpf(0)] * N
                for n in range(N):
                    for j in range(N):
                        s_poly[j] += cheb[n] * cheb_to_pow_s[n][j]

                t_poly = [mpf(0)] * N
                for j in range(N):
                    if s_poly[j] == 0:
                        continue
                    binom = mpf(1)
                    for k in range(j + 1):
                        if k > 0:
                            binom = binom * (j - k + 1) / k
                        t_poly[k] += s_poly[j] * (mpf(2) ** k) * ((-1) ** (j - k)) * binom

                all_coeffs[ig][m] = t_poly
                err = mpf(0)
                for idx_u, u in enumerate(u_samples):
                    F_poly = mpf(0)
                    for k in range(N - 1, -1, -1):
                        F_poly = t_poly[k] + u * F_poly
                    err = max(err, abs(F_poly - f_samp_by_i[idx_u][m]))

                if err > max_err_global:
                    max_err_global = err
                if err > err_by_m[m]:
                    err_by_m[m] = err
                if err > err_by_ig[ig]:
                    err_by_ig[ig] = err
    else:
        for ig in range(N_GRID):
            for m in range(MAX_M + 1):
                coeffs = taylor_coeffs(ig, m, F_at[ig], step=GRID_STEP)
                all_coeffs[ig][m] = coeffs
                err = max_abs_err(coeffs, mpf(ig) * mpf(GRID_STEP), m, step=GRID_STEP)
                if err > max_err_global:
                    max_err_global = err
                if err > err_by_m[m]:
                    err_by_m[m] = err
                if err > err_by_ig[ig]:
                    err_by_ig[ig] = err

    print(f"[gen_chebyshev_boys_grid] max abs error (all m, all ig): "
          f"{mp.nstr(max_err_global, 4)}")
    print(f"[gen_chebyshev_boys_grid] worst ig: "
          f"{max(range(N_GRID), key=lambda i: err_by_ig[i])} "
          f"(err {mp.nstr(max(err_by_ig), 4)})")
    print(f"[gen_chebyshev_boys_grid] worst m : "
          f"{max(range(MAX_M + 1), key=lambda i: err_by_m[i])} "
          f"(err {mp.nstr(max(err_by_m), 4)})")

    # Extra: random-T stress test
    if test_samples > 0:
        import random
        rng = random.Random(1234)
        worst = mpf(0)
        inv_step = mpf(1) / mpf(GRID_STEP)
        for _ in range(test_samples):
            T = mpf(rng.uniform(0.0, float(TMAX) - 1e-6))
            scaled = T * inv_step
            ig = int(scaled)
            if ig > N_GRID - 1:
                ig = N_GRID - 1
            u = scaled - ig  # normalized variable, matches runtime
            m = rng.randint(0, MAX_M)
            F_exact = boys_one(T, m)
            c = all_coeffs[ig][m]
            F_poly = mpf(0)
            for k in range(len(c) - 1, -1, -1):
                F_poly = c[k] + u * F_poly
            worst = max(worst, abs(F_poly - F_exact))
        print(f"[gen_chebyshev_boys_grid] random-T stress "
              f"(n={test_samples}) max abs err = {mp.nstr(worst, 4)}")

    # Per-m error report (useful for debugging)
    for m in range(MAX_M + 1):
        print(f"    m={m:2d}  max abs err = {mp.nstr(err_by_m[m], 4)}")

    if verify_only:
        return max_err_global

    # Step 3: emit C++ translation unit atomically
    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(output_path)}.", suffix=".tmp", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("// SPDX-License-Identifier: Apache-2.0\n\n")
            f.write("// Auto-generated by tools/gen_chebyshev_boys_grid.py.\n")
            f.write("// DO NOT EDIT BY HAND.\n")
            f.write(f"// Mode: {'Chebyshev economization' if use_cheb else f'Taylor {N_ORDER}th-order'}\n")
            f.write(f"// Grid: T in [0, {TMAX}), step = {GRID_STEP}, {N_GRID} points\n")
            f.write("// Runtime index: scaled = T/step; ig = (int)scaled; "
                    "u = scaled - ig (normalized in [0,1)).\n")
            f.write(f"// Polynomial order: {N_ORDER}  ({N_ORDER + 1} coefficients per (ig, m))\n")
            f.write(f"// m range: 0 .. {MAX_M}\n")
            f.write(f"// Max abs error over [0, {TMAX}) x [0, {MAX_M}]: "
                    f"{mp.nstr(max_err_global, 4)}\n")
            f.write("//\n")
            f.write("// Layout: boys_grid_cheb[ig][m][k] = coefficient of u^k\n")
            f.write("//         where u = T/step - ig, T in [ig*step, (ig+1)*step).\n")
            f.write("\n")
            f.write('#include "boys_eval.hpp"\n\n')
            f.write("namespace libaoint::engine {\n\n")
            f.write(f"static_assert(kBoysNGrid == {N_GRID}, \"boys_grid_cheb N_GRID mismatch\");\n")
            f.write(f"static_assert(kBoysMaxM == {MAX_M}, \"boys_grid_cheb MAX_M mismatch\");\n")
            f.write(f"static_assert(kBoysOrder == {N_ORDER}, \"boys_grid_cheb ORDER mismatch\");\n")
            f.write(f"static_assert(kBoysDelta == {GRID_STEP}, \"boys_grid_cheb DELTA mismatch\");\n")
            f.write(f"static_assert(kBoysTMax == {TMAX}, \"boys_grid_cheb TMAX mismatch\");\n\n")
            f.write(f"alignas(64) const double boys_grid_cheb[{N_GRID}][{MAX_M + 1}][{N_ORDER + 1}] = {{\n")
            for ig in range(N_GRID):
                f.write(f"    // ig = {ig}  (T0 = {ig * GRID_STEP:g})\n")
                f.write("    {\n")
                for m in range(MAX_M + 1):
                    f.write(f"        // m = {m}\n")
                    f.write("        { ")
                    parts = []
                    for k in range(N_ORDER + 1):
                        c = all_coeffs[ig][m][k]
                        # mp.nstr with 18 sig digits is enough (double has ~15.95)
                        s = mp.nstr(c, 18, strip_zeros=False, show_zero_exponent=True)
                        parts.append(s)
                    f.write(", ".join(parts))
                    f.write(" },\n")
                f.write("    },\n")
            f.write("};\n\n")
            f.write("}  // namespace libaoint::engine\n")
        os.replace(tmp_path, output_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

    print(f"[gen_chebyshev_boys_grid] wrote {output_path}")
    return max_err_global


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="src/engine/generated/boys_grid_cheb_data.cpp")
    ap.add_argument("--economize", action="store_true",
                    help="Use Chebyshev economization (Option B)")
    ap.add_argument("--verify-only", action="store_true",
                    help="Compute accuracy report only; do not write output")
    ap.add_argument("--test-samples", type=int, default=0,
                    help="Random-T stress test samples (default 0)")
    ap.add_argument("--target-error", default="1e-13")
    ap.add_argument("--order", type=int, default=None,
                    help="Polynomial order (default 10)")
    ap.add_argument("--grid-step", type=float, default=None,
                    help="Grid spacing h (default 1.0); finer grid allows lower order")
    args = ap.parse_args()

    global N_ORDER, GRID_STEP, N_GRID, MAX_BOYS_M
    if args.order is not None:
        N_ORDER = args.order
    if args.grid_step is not None:
        GRID_STEP = args.grid_step
    N_GRID = int(round(TMAX / GRID_STEP))
    MAX_BOYS_M = MAX_M + N_ORDER + 1

    err = generate(use_cheb=args.economize, output_path=args.output,
                   verify_only=args.verify_only,
                   test_samples=args.test_samples)

    target = mpf(args.target_error)
    if err > target:
        print(f"[gen_chebyshev_boys_grid] WARNING: max abs err "
              f"{mp.nstr(err, 4)} exceeds target {args.target_error}")
        if not args.economize:
            print("[gen_chebyshev_boys_grid] consider re-running with "
                  "--economize")
        sys.exit(1)
    print(f"[gen_chebyshev_boys_grid] max abs err "
          f"{mp.nstr(err, 4)} <= target {args.target_error} OK")


if __name__ == "__main__":
    main()
