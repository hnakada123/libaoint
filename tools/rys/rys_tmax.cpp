// SPDX-License-Identifier: Apache-2.0

// rys_tmax.cpp
//
// Compute T_MAX for Rys quadrature of order N = 1..13, reproducing and
// extending Table 4 of the internal reference note "Rys Polynomials".
//
// Method (sec. 4.2.2 of the reference):
//   - For T >= T_MAX, R_N(t,T) tends to the 2N-th Hermite polynomial.
//     Rys roots and weights from Hermite roots r_alpha follow eqs.
//     (130), (124), (140), (141).
//   - The reference values come from the direct Newton method on the
//     u-polynomial derived from the Cholesky factorization of the moment
//     matrix F_{kl}(T) = Boys F_{k+l}(T) (eqs. 119, 120, 122, 127).
//
// Both methods are evaluated in IEEE-quad (~34 digits) so the measurable
// residual is the Hermite asymptotic truncation error itself.  T_MAX is
// the smallest natural T for which the truncation error is at most the
// double-precision machine epsilon (DBL_EPSILON).

#include "rys_quad_quadmath.hpp"

// Print r_alpha^2 and w_alpha (Table 3 sanity check).
static void print_hermite_table(int Nmax) {
    std::printf("\n# Reference values (Hermite roots r_alpha^2 and weights w_alpha, eq. 141):\n");
    std::printf("%3s %3s  %28s  %28s\n", "N", "a", "r_alpha^2", "w_alpha");
    char b1[64], b2[64];
    for (int N = 1; N <= Nmax; ++N) {
        vector<quad> r;
        hermite_pos_roots_q(N, r);
        for (int a = 0; a < N; ++a) {
            quad wh = hermite_rys_weight_q(N, r[a]);
            fmt_quad(b1, sizeof(b1), r[a] * r[a], 18);
            fmt_quad(b2, sizeof(b2), wh, 18);
            std::printf("%3d %3d  %28s  %28s\n", N, a + 1, b1, b2);
        }
    }
    std::printf("\n");
}

// Per-T relative-error dump for a (N, alpha) pair.
static void dump_errors(int N, int alpha_idx,
                        const vector<quad>& r_all,
                        const vector<quad>& wh_all,
                        int T_lo_user, int T_hi_user) {
    quad r  = r_all[alpha_idx];
    quad r2 = r * r;
    quad wh = wh_all[alpha_idx];
    int T_lo = std::max(T_lo_user, (int)((double)r2) + 1);
    char br[64], bw[64];
    fmt_quad(br, sizeof(br), r2, 18);
    fmt_quad(bw, sizeof(bw), wh, 18);
    std::printf("# N=%d alpha=%d  r^2=%s  w=%s\n", N, alpha_idx + 1, br, bw);
    std::printf("%5s %16s %16s %16s\n", "T", "err_u", "err_t2", "err_W");
    for (int T = T_lo; T <= T_hi_user; ++T) {
        quad Tq = (quad)T;
        if (Tq <= r2) continue;
        quad u_h  = r2 / (Tq - r2);
        quad t2_h = u_h / (1.0Q + u_h);
        quad W_h  = wh / sqrtq(Tq);
        RysDirectQ rd;
        if (!build_rys_direct_q(N, Tq, rd)) { std::printf("%5d  build failed\n", T); continue; }
        quad u_d  = newton_refine_u_q(rd.Ctil, N, u_h);
        quad t2_d = u_d / (1.0Q + u_d);
        quad W_d  = compute_W_direct_q(rd.Cmat, N, t2_d);
        quad err_u  = fabsq(u_h  - u_d ) / fabsq(u_d );
        quad err_t2 = fabsq(t2_h - t2_d) / fabsq(t2_d);
        quad err_W  = fabsq(W_h  - W_d ) / fabsq(W_d );
        char bu[64], bt[64], bW[64];
        fmt_quad(bu, sizeof(bu), err_u , 6);
        fmt_quad(bt, sizeof(bt), err_t2, 6);
        fmt_quad(bW, sizeof(bW), err_W , 6);
        std::printf("%5d  %16s  %16s  %16s\n", T, bu, bt, bW);
    }
}

int main(int argc, char** argv) {
    int Nmax = 13;
    bool verbose = false;
    bool both = false;
    int dump_N = 0, dump_alpha = 1, dump_lo = 1, dump_hi = 200;
    double user_tol = -1.0;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "-v") == 0 || std::strcmp(a, "--verbose") == 0) verbose = true;
        else if (std::strcmp(a, "--both") == 0) both = true;
        else if (std::strncmp(a, "--Nmax=", 7) == 0) Nmax = std::atoi(a + 7);
        else if (std::strncmp(a, "--tol=",  6) == 0) user_tol = std::atof(a + 6);
        else if (std::strncmp(a, "--dump=", 7) == 0) {
            const char* s = a + 7;
            dump_N = std::atoi(s);
            s = std::strchr(s, ',');
            if (s) { dump_alpha = std::atoi(++s); s = std::strchr(s, ','); }
            if (s) { dump_lo    = std::atoi(++s); s = std::strchr(s, ','); }
            if (s) { dump_hi    = std::atoi(++s); }
        }
    }

    if (Nmax < 1 || Nmax > 20) {
        std::fprintf(stderr, "error: --Nmax must be in [1, 20] (got %d)\n", Nmax);
        return 1;
    }
    if (dump_N < 0 || dump_N > 20) {
        std::fprintf(stderr, "error: --dump N must be in [1, 20] (got %d)\n", dump_N);
        return 1;
    }

    if (dump_N > 0) {
        if (dump_alpha < 1 || dump_alpha > dump_N || dump_lo > dump_hi) {
            std::fprintf(stderr,
                         "error: invalid --dump=%d,%d,%d,%d (require 1 <= alpha <= N and lo <= hi)\n",
                         dump_N, dump_alpha, dump_lo, dump_hi);
            return 1;
        }
        vector<quad> r;
        hermite_pos_roots_q(dump_N, r);
        vector<quad> wh(dump_N);
        for (int a = 0; a < dump_N; ++a) wh[a] = hermite_rys_weight_q(dump_N, r[a]);
        dump_errors(dump_N, dump_alpha - 1, r, wh, dump_lo, dump_hi);
        return 0;
    }

    if (verbose) print_hermite_table(std::min(Nmax, 6));

    quad tol_machine = (quad)DBL_EPSILON;
    quad tol_user    = (user_tol > 0.0) ? (quad)user_tol : tol_machine;

    vector< vector<quad> > rr(Nmax + 1), ww(Nmax + 1);
    for (int N = 1; N <= Nmax; ++N) {
        hermite_pos_roots_q(N, rr[N]);
        ww[N].resize(N);
        for (int a = 0; a < N; ++a) ww[N][a] = hermite_rys_weight_q(N, rr[N][a]);
    }

    auto print_table = [&](quad tol, const char* title, const char* desc) {
        std::printf("# ========================================================\n");
        std::printf("# %s\n", title);
        std::printf("# %s\n", desc);
        char tbuf[64];
        fmt_quad(tbuf, sizeof(tbuf), tol, 6);
        std::printf("# Threshold = %s\n", tbuf);
        std::printf("# ========================================================\n\n");
        std::printf("%5s %5s %8s\n", "N", "alpha", "T_MAX");
        std::printf("----- ----- --------\n");
        for (int N = 1; N <= Nmax; ++N) {
            for (int a = 0; a < N; ++a) {
                int tmax = find_tmax(N, a, rr[N], ww[N], tol, 500);
                if (tmax < 0) std::printf("%5d %5d %8s\n", N, a + 1, "N/A");
                else          std::printf("%5d %5d %8d\n", N, a + 1, tmax);
            }
        }
        std::printf("\n");
    };

    print_table(tol_user,
        "Table 4: T_MAX at double-precision machine epsilon (DBL_EPSILON).",
        "Both methods evaluated in IEEE quadruple precision so that the\n"
        "#          residual equals the Hermite asymptotic truncation error;\n"
        "#          T_MAX is the smallest natural T at which the truncation\n"
        "#          error is <= the target double-precision machine epsilon.");

    if (both) {
        print_table((quad)1e-15Q,
            "Reference: T_MAX at the reference note's threshold (10^-15).",
            "Same computation with threshold 10^-15, for direct comparison\n"
            "#          with Table 4 (N = 1..6) in the reference note.");
    }
    return 0;
}
