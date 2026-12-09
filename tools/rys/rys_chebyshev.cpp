// SPDX-License-Identifier: Apache-2.0

// rys_chebyshev.cpp
//
// Reproduce and extend the reference note's Tables 6..16 (Chebyshev-interpolation
// degree P required to recover u_alpha and W_alpha to machine precision
// over [0, T_MAX] divided into M sub-intervals).
//
// Algorithm (sec. 4.2.2 of the reference note, eqs. 142..162):
//
//   For each natural M and sub-interval index i = 1..M, the sub-interval is
//       [A, B] = [T_MAX (i-1)/M,  T_MAX i/M]
//   We want the minimum natural P such that the P-th degree Chebyshev
//   interpolant g_alpha(T) of the function f_alpha(T) (= u_alpha(T) or
//   W_alpha(T)) on [A, B] satisfies, for every T in K+1 uniform test
//   points across [A, B],
//       |g_alpha(T) - f_alpha(T)| / |f_alpha(T)|  <=  tol .
//   The Chebyshev sample sites are the P+1 zeros of T_{P+1}(Y) mapped
//   into [A, B], and tol is the double-precision machine epsilon.
//
//   The function f_alpha(T) (= u_alpha or W_alpha) at any required T is
//   evaluated by the direct Newton method (the same procedure that gives
//   the T_MAX reference values), in IEEE quad precision.  Newton is
//   warm-started from a precomputed dense reference grid so that the
//   left edge T=0 of the i=1 sub-interval is reached without trouble
//   (for very small T the Hermite-based initial guess fails because it
//   would put u outside (0, infty)).
//
// As in the reference note, P decreases monotonically with M (smaller sub-intervals
// allow lower-degree interpolation).  We report, per (N, alpha) pair, the
// transition table P(M) -- compact run-length form -- using the i=1
// sub-interval, which is always the worst case because that is where
// f_alpha(T) varies most rapidly.

#include "rys_quad_quadmath.hpp"

// ==========================================================================
// Truth oracle: dense pre-computed grid of u_alpha(T) and W_alpha(T) over
// [0, T_MAX], used to seed Newton at any required T.
// ==========================================================================
struct TruthOracle {
    int N;
    int alpha;     // 0-indexed
    quad T_max;
    int n_grid;
    vector<quad> T_grid;
    vector<quad> u_grid;
    vector<quad> W_grid;

    bool build(int N_, int alpha_, quad T_max_, const vector<quad>& r_all,
               int n_grid_ = 4001) {
        N      = N_;
        alpha  = alpha_;
        T_max  = T_max_;
        n_grid = n_grid_;
        T_grid.assign(n_grid, (quad)0);
        u_grid.assign(n_grid, (quad)0);
        W_grid.assign(n_grid, (quad)0);
        quad r2 = r_all[alpha] * r_all[alpha];
        bool ok = true;

        // Walk from largest T down to 0 with warm-started Newton.
        quad u_prev = (T_max > r2) ? r2 / (T_max - r2) : (quad)0.5Q;
        for (int i = n_grid - 1; i >= 0; --i) {
            quad T = T_max * (quad)i / (quad)(n_grid - 1);
            T_grid[i] = T;
            RysDirectQ rd;
            if (!build_rys_direct_q(N, T, rd)) {
                ok = false;
                // numerically degenerate (e.g. extremely ill-conditioned at T->0
                // with high N); reuse previous as best-effort
                u_grid[i] = u_prev;
                W_grid[i] = W_grid[std::min(i + 1, n_grid - 1)];
                continue;
            }
            quad u  = newton_refine_u_q(rd.Ctil, N, u_prev);
            quad t2 = u / (1.0Q + u);
            quad W  = compute_W_direct_q(rd.Cmat, N, t2);
            u_grid[i] = u;
            W_grid[i] = W;
            u_prev = u;
        }
        return ok;
    }

    // Find nearest grid index for T (uniform grid -> direct index).
    int nearest(quad T) const {
        long double frac = (long double)T / (long double)T_max;
        int idx = (int)std::round((double)frac * (double)(n_grid - 1));
        if (idx < 0) idx = 0;
        if (idx >= n_grid) idx = n_grid - 1;
        return idx;
    }

    // Compute exact u_alpha(T), W_alpha(T) using nearest-grid initial guess.
    bool eval(quad T, quad& u_out, quad& W_out) const {
        int idx = nearest(T);
        quad u_init = u_grid[idx];
        RysDirectQ rd;
        if (!build_rys_direct_q(N, T, rd)) {
            u_out = u_init;
            W_out = W_grid[idx];
            return false;
        }
        quad u  = newton_refine_u_q(rd.Ctil, N, u_init);
        quad t2 = u / (1.0Q + u);
        quad W  = compute_W_direct_q(rd.Cmat, N, t2);
        u_out = u;
        W_out = W;
        return true;
    }
};

// ==========================================================================
// Chebyshev interpolation utilities (eqs. 142..146, plus Clenshaw eval).
// ==========================================================================
// Chebyshev zeros Y_j = cos((2j-1)*pi / (2*(P+1))), j = 1..P+1.
// Map to [A, B]: T_j = ((B-A) Y_j + (A+B)) / 2 (eq. 152).
inline quad cheb_node_Y(int j, int P) {
    return cosq(((quad)(2 * j - 1) * QPI) / (quad)(2 * (P + 1)));
}
inline quad cheb_node_T(int j, int P, quad A, quad B) {
    return ((B - A) * cheb_node_Y(j, P) + (A + B)) * 0.5Q;
}

// Coefficients C_k = (2/(P+1)) sum_{j=1..P+1} T_k(Y_j) f(T_j)   (eq. 145)
// using T_k(Y_j) = cos(k * (2j-1) pi / (2(P+1))).
static void cheb_coeffs(int P, const vector<quad>& f_at_nodes, vector<quad>& C) {
    int n = P + 1;
    C.assign(n, (quad)0);
    quad denom = (quad)(2 * n);
    for (int k = 0; k < n; ++k) {
        quad sum = 0;
        for (int j = 1; j <= n; ++j) {
            quad theta = ((quad)k * (quad)(2 * j - 1) * QPI) / denom;
            sum += cosq(theta) * f_at_nodes[j - 1];
        }
        C[k] = 2.0Q * sum / (quad)n;
    }
}

// g(T) on [A,B] = (1/2) C_0 + sum_{k=1..P} C_k T_k(Y(T))      (eq. 142)
// evaluated by Clenshaw recurrence in Y = (2T - A - B)/(B - A).
static quad cheb_eval(const vector<quad>& C, int P, quad Y) {
    if (P == 0) return 0.5Q * C[0];
    quad b_kp1 = 0, b_kp2 = 0;
    for (int k = P; k >= 1; --k) {
        quad b_k = 2.0Q * Y * b_kp1 - b_kp2 + C[k];
        b_kp2 = b_kp1;
        b_kp1 = b_k;
    }
    return Y * b_kp1 - b_kp2 + 0.5Q * C[0];
}

// ==========================================================================
// Find the minimum natural P such that the Chebyshev interpolant of u_alpha
// AND W_alpha on the i-th sub-interval matches the direct Newton reference
// to within `tol` at every one of K+1 uniform test points in [A, B].
// Returns -1 if no P in [1, P_max] achieves it.
// ==========================================================================
static int find_min_P(const TruthOracle& oracle,
                      int M, int i,
                      int K,
                      quad tol,
                      int P_max = 60) {
    int N = oracle.N;
    quad T_max = oracle.T_max;
    quad A = T_max * (quad)(i - 1) / (quad)M;
    quad B = T_max * (quad)i       / (quad)M;
    if (!(B > A)) return -1;

    // Truth at K+1 uniform test points across [A, B].
    vector<quad> T_test(K + 1), u_truth(K + 1), W_truth(K + 1);
    for (int k = 0; k <= K; ++k) {
        T_test[k] = A + (B - A) * (quad)k / (quad)K;
    }
    // walk from largest T downward for Newton stability
    {
        // we already have a dense grid in oracle; just call eval on each
        for (int k = K; k >= 0; --k) {
            oracle.eval(T_test[k], u_truth[k], W_truth[k]);
        }
    }

    // Skip a test point only if its truth value is exactly zero (would make
    // a relative error undefined); for Rys u/W this never happens, but we
    // guard against it anyway.
    auto bad = [](quad x) { return !(fabsq(x) > (quad)0); };

    (void)N;  // build_rys_direct_q used inside oracle.eval already needs N
    for (int P = 1; P <= P_max; ++P) {
        int n = P + 1;
        // Sample u, W at Chebyshev nodes
        vector<quad> u_node(n), W_node(n);
        for (int j = 1; j <= n; ++j) {
            quad Tj = cheb_node_T(j, P, A, B);
            oracle.eval(Tj, u_node[j - 1], W_node[j - 1]);
        }
        vector<quad> Cu, CW;
        cheb_coeffs(P, u_node, Cu);
        cheb_coeffs(P, W_node, CW);

        // Check all K+1 test points
        bool ok = true;
        for (int k = 0; k <= K; ++k) {
            quad Y = (2.0Q * T_test[k] - A - B) / (B - A);
            quad u_app = cheb_eval(Cu, P, Y);
            quad W_app = cheb_eval(CW, P, Y);
            if (bad(u_truth[k]) || bad(W_truth[k])) continue;
            quad eu = fabsq(u_app - u_truth[k]) / fabsq(u_truth[k]);
            quad eW = fabsq(W_app - W_truth[k]) / fabsq(W_truth[k]);
            if (eu > tol || eW > tol) { ok = false; break; }
        }
        if (ok) return P;
    }
    return -1;
}

// Like find_min_P, but also returns the Chebyshev coefficients for the
// minimum-P fit (in u and W).  Used by the codegen path.
static int find_min_P_with_coeffs(const TruthOracle& oracle,
                                   int M, int i, int K,
                                   quad tol,
                                   vector<quad>& Cu_out,
                                   vector<quad>& CW_out,
                                   int P_max = 60) {
    quad T_max = oracle.T_max;
    quad A = T_max * (quad)(i - 1) / (quad)M;
    quad B = T_max * (quad)i       / (quad)M;
    if (!(B > A)) return -1;

    vector<quad> T_test(K + 1), u_truth(K + 1), W_truth(K + 1);
    for (int k = 0; k <= K; ++k) T_test[k] = A + (B - A) * (quad)k / (quad)K;
    for (int k = K; k >= 0; --k) {
        if (!oracle.eval(T_test[k], u_truth[k], W_truth[k])) return -1;
        if (!finiteq(u_truth[k]) || !finiteq(W_truth[k]) ||
            !(u_truth[k] > 0) || !(W_truth[k] > 0)) return -1;
    }

    for (int P = 1; P <= P_max; ++P) {
        int n = P + 1;
        vector<quad> u_node(n), W_node(n);
        for (int j = 1; j <= n; ++j) {
            quad Tj = cheb_node_T(j, P, A, B);
            if (!oracle.eval(Tj, u_node[j - 1], W_node[j - 1])) return -1;
            if (!finiteq(u_node[j - 1]) || !finiteq(W_node[j - 1]) ||
                !(u_node[j - 1] > 0) || !(W_node[j - 1] > 0)) return -1;
        }
        vector<quad> Cu, CW;
        cheb_coeffs(P, u_node, Cu);
        cheb_coeffs(P, W_node, CW);

        bool ok = true;
        for (int k = 0; k <= K; ++k) {
            quad Y = (2.0Q * T_test[k] - A - B) / (B - A);
            quad u_app = cheb_eval(Cu, P, Y);
            quad W_app = cheb_eval(CW, P, Y);
            quad eu = fabsq(u_app - u_truth[k]) / fabsq(u_truth[k]);
            quad eW = fabsq(W_app - W_truth[k]) / fabsq(W_truth[k]);
            if (!finiteq(eu) || !finiteq(eW) || eu > tol || eW > tol) {
                ok = false;
                break;
            }
        }
        if (ok) {
            Cu_out = std::move(Cu);
            CW_out = std::move(CW);
            return P;
        }
    }
    return -1;
}

// ==========================================================================
// Codegen: generate src/engine/generated/rys_cheb_coeffs.cpp embedding the entire
// coefficient table as a flat double array plus a 3D offset table for
// variable-length P.
// Output goes to stdout (caller redirects to a file).
// Layout of the offset arrays:
//   OFF_U[(N * N_MAX + (alpha-1)) * (M_SUB+1) + i] = start index in DAT_U
//   OFF_U[(N * N_MAX + (alpha-1)) * (M_SUB+1) + M_SUB] = end (= start of next)
// Same for OFF_W / DAT_W.
// ==========================================================================
static void emit_cpp(int Nmax, int M_SUB, int K, quad tol) {
    std::printf("// SPDX-License-Identifier: Apache-2.0\n\n");
    std::printf("// rys_cheb_coeffs.cpp -- AUTO-GENERATED.  DO NOT EDIT.\n");
    std::printf("// Generated by tools/rys/rys_chebyshev --codegen=cpp --Nmax=%d --Msub=%d --K=%d\n",
                Nmax, M_SUB, K);
    std::printf("//\n");
    std::printf("// Chebyshev interpolation coefficients (u_alpha and W_alpha) for the\n");
    std::printf("// Rys quadrature, on [0, T_MAX] split into M_SUB sub-intervals.\n");
    char tolbuf[64];
    fmt_quad(tolbuf, sizeof(tolbuf), tol, 18);
    std::printf("// Relative-error threshold = %s (computed in IEEE-quad).\n", tolbuf);
    std::printf("// Each sub-interval checked at %d uniformly spaced points, including endpoints.\n", K + 1);
    std::printf("\n");
    std::printf("#include \"rys_cheb_coeffs.hpp\"\n\n");
    std::printf("namespace libaoint::engine::rys::cheb {\n\n");
    std::printf("static_assert(N_MAX == %d, \"Regenerate Rys coefficients after changing N_MAX\");\n", Nmax);
    std::printf("static_assert(M_SUB == %d, \"Regenerate Rys coefficients after changing M_SUB\");\n\n", M_SUB);
    std::printf("// Helpful row size for the OFF_* prefix-sum arrays\n");
    std::printf("// (N_MAX = %d, M_SUB = %d).  Indexing:\n", Nmax, M_SUB);
    std::printf("//   OFF_*[(N * N_MAX + (alpha-1)) * (M_SUB+1) + i]\n\n");

    // First, emit T_MAX, R2_HERMITE, W_HERMITE
    std::fflush(stdout);

    // Precompute T_MAX, Hermite data per N
    vector< vector<quad> > rr(Nmax + 1), ww(Nmax + 1);
    vector< vector<int>  > tmax(Nmax + 1);
    for (int N = 1; N <= Nmax; ++N) {
        hermite_pos_roots_q(N, rr[N]);
        ww[N].resize(N);
        for (int a = 0; a < N; ++a) ww[N][a] = hermite_rys_weight_q(N, rr[N][a]);
        tmax[N].assign(N, -1);
        for (int a = 0; a < N; ++a)
            tmax[N][a] = find_tmax(N, a, rr[N], ww[N], tol, 500);
    }

    // T_MAX[N][alpha-1]
    std::printf("const int T_MAX_TABLE[(%d+1) * %d] = {\n", Nmax, Nmax);
    for (int N = 0; N <= Nmax; ++N) {
        std::printf("    ");
        for (int a = 0; a < Nmax; ++a) {
            int v = (N >= 1 && a < N) ? tmax[N][a] : 0;
            std::printf("%d,%s", v, (a + 1 < Nmax) ? " " : "");
        }
        std::printf(" // N=%d\n", N);
    }
    std::printf("};\n\n");

    // R2_HERMITE[N][alpha-1] and W_HERMITE[N][alpha-1]
    char dbuf[64];
    std::printf("const double R2_HERMITE[(%d+1) * %d] = {\n", Nmax, Nmax);
    for (int N = 0; N <= Nmax; ++N) {
        std::printf("    ");
        for (int a = 0; a < Nmax; ++a) {
            double v = (N >= 1 && a < N) ? (double)(rr[N][a] * rr[N][a]) : 0.0;
            std::snprintf(dbuf, sizeof(dbuf), "%.17e", v);
            std::printf("%s,%s", dbuf, (a + 1 < Nmax) ? " " : "");
        }
        std::printf(" // N=%d\n", N);
    }
    std::printf("};\n\n");

    std::printf("const double W_HERMITE[(%d+1) * %d] = {\n", Nmax, Nmax);
    for (int N = 0; N <= Nmax; ++N) {
        std::printf("    ");
        for (int a = 0; a < Nmax; ++a) {
            double v = (N >= 1 && a < N) ? (double)ww[N][a] : 0.0;
            std::snprintf(dbuf, sizeof(dbuf), "%.17e", v);
            std::printf("%s,%s", dbuf, (a + 1 < Nmax) ? " " : "");
        }
        std::printf(" // N=%d\n", N);
    }
    std::printf("};\n\n");

    // Now scan all (N, alpha, i): compute coefficients, build flat data + offsets.
    // We do it in two passes: first compute all coefficients into memory (this is
    // the slow step), then emit in source order.
    //
    // off_u[(N * Nmax + a) * (M_SUB+1) + i] -- prefix sum
    int OFF_ROW = M_SUB + 1;
    int OFF_LEN = (Nmax + 1) * Nmax * OFF_ROW;

    vector<int> off_u(OFF_LEN, 0), off_w(OFF_LEN, 0);
    vector<double> dat_u, dat_w;
    dat_u.reserve(2 * 1000 * 1000);
    dat_w.reserve(2 * 1000 * 1000);

    for (int N = 1; N <= Nmax; ++N) {
        std::fprintf(stderr, "[codegen] N=%d ...\n", N);
        for (int a = 0; a < N; ++a) {
            int Tm = tmax[N][a];
            if (Tm < 0) {
                std::fprintf(stderr, "[codegen] ERROR N=%d a=%d: T_MAX not found\n", N, a + 1);
                std::exit(EXIT_FAILURE);
            }
            // Build truth oracle once per (N, a)
            int n_grid = std::max(2001, Tm * 100 + 1);
            TruthOracle oracle;
            if (!oracle.build(N, a, (quad)Tm, rr[N], n_grid)) {
                std::fprintf(stderr, "[codegen] ERROR N=%d a=%d: reference grid failed\n", N, a + 1);
                std::exit(EXIT_FAILURE);
            }

            int row = (N * Nmax + a) * OFF_ROW;
            for (int i = 1; i <= M_SUB; ++i) {
                vector<quad> Cu, CW;
                int P = find_min_P_with_coeffs(oracle, M_SUB, i, K, tol, Cu, CW);
                // Record offsets BEFORE appending (this is index of start)
                off_u[row + (i - 1)] = (int)dat_u.size();
                off_w[row + (i - 1)] = (int)dat_w.size();
                if (P < 0) {
                    std::fprintf(stderr,
                        "[codegen] ERROR N=%d a=%d i=%d: reference or degree search failed\n",
                        N, a + 1, i);
                    std::exit(EXIT_FAILURE);
                }
                for (auto& c : Cu) dat_u.push_back((double)c);
                for (auto& c : CW) dat_w.push_back((double)c);
            }
            // Sentinel: end pointer for this (N, a)
            off_u[row + M_SUB] = (int)dat_u.size();
            off_w[row + M_SUB] = (int)dat_w.size();
            std::fprintf(stderr, "[codegen] N=%d a=%d: %d intervals complete\n", N, a + 1, M_SUB);
        }
    }

    // Emit OFF_U, OFF_W
    auto emit_int_array = [&](const char* name, const vector<int>& v) {
        std::printf("const int %s[%zu] = {\n", name, v.size());
        for (size_t k = 0; k < v.size(); ++k) {
            if (k % 16 == 0) std::printf("    ");
            std::printf("%d,", v[k]);
            if (k % 16 == 15 || k + 1 == v.size()) std::printf("\n");
            else              std::printf(" ");
        }
        std::printf("};\n\n");
    };
    emit_int_array("OFF_U", off_u);
    emit_int_array("OFF_W", off_w);

    auto emit_double_array = [&](const char* name, const vector<double>& v) {
        std::printf("const std::size_t %s_LEN = %zu;\n", name, v.size());
        std::printf("const double %s[%zu] = {\n", name, v.size());
        for (size_t k = 0; k < v.size(); ++k) {
            if (k % 4 == 0) std::printf("    ");
            std::snprintf(dbuf, sizeof(dbuf), "%.17e", v[k]);
            std::printf("%s,", dbuf);
            if (k % 4 == 3 || k + 1 == v.size()) std::printf("\n");
            else            std::printf(" ");
        }
        std::printf("};\n\n");
    };
    emit_double_array("DAT_U", dat_u);
    emit_double_array("DAT_W", dat_w);

    std::printf("} // namespace libaoint::engine::rys::cheb\n");
    std::fprintf(stderr, "[codegen] done. DAT_U=%zu doubles, DAT_W=%zu doubles\n",
                  dat_u.size(), dat_w.size());
}

// ==========================================================================
// CLI driver: compute Tables 6..16 (reference note) and extend to N = 1..13.
// ==========================================================================
int main(int argc, char** argv) {
    int Nmax = 13;
    int Nonly = -1, Aonly = -1;       // restrict to one (N, alpha) for debugging
    int K = 200;                       // verification points per sub-interval
    int M_lo = 50, M_hi = 200;         // M sweep range
    int P_max = 60;
    double user_tol = -1.0;            // -1 -> DBL_EPSILON
    int M_codegen = 154;               // fixed M for --codegen=cpp output
    bool codegen = false;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if      (std::strncmp(a, "--Nmax=", 7) == 0) Nmax     = std::atoi(a + 7);
        else if (std::strncmp(a, "--N=",    4) == 0) Nonly    = std::atoi(a + 4);
        else if (std::strncmp(a, "--a=",    4) == 0) Aonly    = std::atoi(a + 4);
        else if (std::strncmp(a, "--K=",    4) == 0) K        = std::atoi(a + 4);
        else if (std::strncmp(a, "--Mlo=",  6) == 0) M_lo     = std::atoi(a + 6);
        else if (std::strncmp(a, "--Mhi=",  6) == 0) M_hi     = std::atoi(a + 6);
        else if (std::strncmp(a, "--Pmax=", 7) == 0) P_max    = std::atoi(a + 7);
        else if (std::strncmp(a, "--tol=",  6) == 0) user_tol = std::atof(a + 6);
        else if (std::strncmp(a, "--Msub=", 7) == 0) M_codegen= std::atoi(a + 7);
        else if (std::strcmp(a, "--codegen=cpp") == 0) codegen = true;
    }
    if (Nmax < 1 || Nmax > 20) {
        std::fprintf(stderr, "error: --Nmax must be in [1, 20] (got %d)\n", Nmax);
        return 1;
    }
    if (K < 1 || K > 100000) {
        std::fprintf(stderr, "error: --K must be in [1, 100000] (got %d)\n", K);
        return 1;
    }
    if (M_codegen < 1 || M_codegen > 100000) {
        std::fprintf(stderr, "error: --Msub must be in [1, 100000] (got %d)\n", M_codegen);
        return 1;
    }
    if (M_lo < 1 || M_hi < M_lo || M_hi > 100000) {
        std::fprintf(stderr, "error: invalid M sweep [%d, %d]\n", M_lo, M_hi);
        return 1;
    }
    if (P_max < 1 || P_max > 200) {
        std::fprintf(stderr, "error: --Pmax must be in [1, 200] (got %d)\n", P_max);
        return 1;
    }
    quad tol = (user_tol > 0.0) ? (quad)user_tol : (quad)DBL_EPSILON;

    if (codegen) {
        emit_cpp(Nmax, M_codegen, K, tol);
        return 0;
    }

    char tbuf[64];
    fmt_quad(tbuf, sizeof(tbuf), tol, 6);
    std::printf("# Chebyshev-interpolation degree P (i = 1 sub-interval, "
                "the maximum-P case across i = 1..M)\n");
    std::printf("# Threshold (relative error for u_alpha and W_alpha) = %s\n", tbuf);
    std::printf("# K (verification points per sub-interval) = %d\n", K);
    std::printf("# M sweep: %d .. %d\n", M_lo, M_hi);
    std::printf("# All arithmetic in IEEE quadruple precision (~34 digits).\n\n");

    // Precompute Hermite data once per N and the full T_MAX table
    vector< vector<quad> > rr(Nmax + 1), ww(Nmax + 1);
    vector< vector<int>  > tmax(Nmax + 1);
    for (int N = 1; N <= Nmax; ++N) {
        hermite_pos_roots_q(N, rr[N]);
        ww[N].resize(N);
        for (int a = 0; a < N; ++a) ww[N][a] = hermite_rys_weight_q(N, rr[N][a]);
        tmax[N].assign(N, -1);
        for (int a = 0; a < N; ++a)
            tmax[N][a] = find_tmax(N, a, rr[N], ww[N], tol, 500);
    }

    // Iterate (N, alpha)
    for (int N = 1; N <= Nmax; ++N) {
        if (Nonly > 0 && N != Nonly) continue;
        for (int a = 0; a < N; ++a) {
            if (Aonly > 0 && a + 1 != Aonly) continue;
            int Tm = tmax[N][a];
            if (Tm < 0) {
                std::printf("# N=%d alpha=%d  T_MAX not found, skipping\n", N, a + 1);
                continue;
            }
            // Build truth oracle for this (N, alpha), grid resolution
            // proportional to T_MAX so that nearest-grid spacing is ~1/100.
            int n_grid = std::max(2001, Tm * 100 + 1);
            TruthOracle oracle;
            oracle.build(N, a, (quad)Tm, rr[N], n_grid);

            // Sweep M and find min P
            std::printf("# Table for N=%d, alpha=%d, T_MAX=%d\n", N, a + 1, Tm);
            std::printf("%5s %5s\n", "M", "P");
            for (int M = M_lo; M <= M_hi; ++M) {
                int P = find_min_P(oracle, M, /*i=*/1, K, tol, P_max);
                std::printf("%5d %5d\n", M, P);
            }
            std::printf("# end (N=%d alpha=%d)\n\n", N, a + 1);
            std::fflush(stdout);
        }
    }
    return 0;
}
