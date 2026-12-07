// SPDX-License-Identifier: Apache-2.0
//
// libint2 API conformance tests: Boys function evaluators, solid harmonic
// transforms, two-body core-integral evaluators, and utility headers
// (DIIS, SOAD, DFBS generator, Molden export, pivoted Cholesky, Tensor,
// DerivMap, STO-3G atomic density).

#include "test_libint2_api_common.hpp"

// Utility headers are included in this translation unit only: real libint2's
// <libint2/soad_fock.h> defines non-inline free functions, so including it from
// more than one TU causes multiple-definition link errors against libint2.
#include <libint2/chemistry/sto3g_atomic_density.h>
#include <libint2/deriv_map.h>
#include <libint2/tensor.h>
#if __has_include(<Eigen/Dense>)
#define HAVE_EIGEN 1
#include <Eigen/Dense>
#include <libint2/dfbs_generator.h>
#include <libint2/diis.h>
#include <libint2/lcao/molden.h>
#include <libint2/pivoted_cholesky.h>
#include <libint2/soad_fock.h>
#else
#define HAVE_EIGEN 0
#endif

// Reopening namespace libint2 for client helpers and customizing
// libint2::diis::traits for a user-defined type must work both with the real
// libint2 and with libaoint's compatibility shim.
namespace libint2 {
struct client_namespace_probe {
    int value = 7;
};
}  // namespace libint2

#if HAVE_EIGEN
namespace custom_diis_ns {
struct Scalar2 {
    double a = 0.0;
    double b = 0.0;
};
inline double dot_product(const Scalar2& x, const Scalar2& y) { return x.a * y.a + x.b * y.b; }
inline void zero(Scalar2& x)
{
    x.a = 0.0;
    x.b = 0.0;
}
inline void axpy(Scalar2& y, double alpha, const Scalar2& x)
{
    y.a += alpha * x.a;
    y.b += alpha * x.b;
}
}  // namespace custom_diis_ns

namespace libint2 {
namespace diis {
template <>
struct traits<custom_diis_ns::Scalar2> {
    typedef double element_type;
};
}  // namespace diis
}  // namespace libint2
#endif

namespace libint2_api_test {

// ---------------------------------------------------------------------------
void check_boys()
{
    section("Boys function");
    // F_m(T) = int_0^1 t^(2m) exp(-T t^2) dt; references: F_m(0) = 1/(2m+1),
    // F_0 by erf and the upward recursion F_(m+1) = ((2m+1) F_m - exp(-T)) / (2T)
    // where it is stable (T >= m).
    const int mmax = 12;
    auto reference = [&](double T, std::vector<double>& F) {
        F.assign(mmax + 1, 0.0);
        if (T == 0.0) {
            for (int m = 0; m <= mmax; ++m) F[m] = 1.0 / (2 * m + 1);
            return true;
        }
        F[0] = 0.5 * std::sqrt(kPi / T) * std::erf(std::sqrt(T));
        for (int m = 0; m < mmax; ++m) F[m + 1] = ((2 * m + 1) * F[m] - std::exp(-T)) / (2 * T);
        return T >= 30.0;
    };
    const auto cheb = libint2::FmEval_Chebyshev7<double>::instance(mmax);
    const libint2::FmEval_Taylor<double, 7> taylor(mmax);
    bool ok = cheb->max_m() >= mmax && taylor.max_m() >= mmax;
    // FmEval_Taylor promises an absolute precision, the others are compared
    // relative to the (possibly tiny) value
    double worst = 0, worst_taylor = 0;
    for (const double T : {0.0, 30.0, 47.5, 99.0, 150.0, 1.0e3, 2.5e4}) {
        std::vector<double> ref;
        const bool all_m = reference(T, ref);
        double c[mmax + 1], t[mmax + 1], r[mmax + 1], r2[mmax + 1];
        cheb->eval(c, T, mmax);
        taylor.eval(t, T, mmax);
        libint2::FmEval_Reference2<double>::eval(r2, T, mmax);
        // the series of FmEval_Reference is limited to T where exp(-T) is a
        // normal number (libint2 throws std::overflow_error beyond)
        if (T < 700.0) {
            libint2::FmEval_Reference<double>::eval(r, T, mmax);
        } else {
            std::copy(r2, r2 + mmax + 1, r);
        }
        for (int m = 0; m <= (all_m || T == 0.0 ? mmax : 0); ++m) {
            for (const double v : {c[m], r[m], r2[m]}) {
                worst = std::max(worst, std::abs(v - ref[m]) / ref[m]);
            }
            worst_taylor = std::max(worst_taylor, std::abs(t[m] - ref[m]));
        }
    }
    expect(ok && worst < 1e-12 && worst_taylor < 2e-15,
           "FmEval_Chebyshev7, FmEval_Taylor, FmEval_Reference, FmEval_Reference2");
    {
        // values from libint2 2.13.1
        double c[mmax + 1], r[mmax + 1];
        cheb->eval(c, 1.5, mmax);
        libint2::FmEval_Reference<double>::eval(r, 1.5, mmax);
        expect(close(c[0], 6.6335094584033483e-01, 1e-14) && close(c[12], 1.0030399205215548e-02, 1e-13) &&
                   close(r[12] / 1.0030399205215548e-02, 1.0, 1e-13) &&
                   close(libint2::FmEval_Reference<double>::eval(1.5, 3) / 4.6229183030231803e-02, 1.0, 1e-13),
               "Boys function at T = 1.5 (m = 0, 3, 12)");
        cheb->eval(c, 25.0, mmax);
        libint2::FmEval_Reference<double>::eval(r, 1e-3, mmax);
        expect(close(c[12] / 2.2909578939562183e-10, 1.0, 1e-12) &&
                   close(r[12] / 3.9962980198967192e-02, 1.0, 1e-13),
               "Boys function at T = 25 and T = 0.001 (m = 12)");
    }
}

// ---------------------------------------------------------------------------
void check_solidharmonics()
{
    section("solid harmonics");
    namespace sh = libint2::solidharmonics;
    using Coefs = sh::SolidHarmonicsCoefficients<double>;
    {
        const Coefs& c2 = Coefs::instance(2);
        // rows m = -2..2 over (xx, xy, xz, yy, yz, zz), Cartesians normalized like xx
        const double r3 = std::sqrt(3.0);
        bool ok = c2.nnz(0) == 1 && c2.row_idx(0)[0] == 1 && close(c2.row_values(0)[0], r3) &&
                  c2.nnz(1) == 1 && c2.row_idx(1)[0] == 4 && close(c2.row_values(1)[0], r3) &&
                  c2.nnz(2) == 3 && c2.row_idx(2)[0] == 0 && c2.row_idx(2)[1] == 3 &&
                  c2.row_idx(2)[2] == 5 && close(c2.row_values(2)[0], -0.5) &&
                  close(c2.row_values(2)[1], -0.5) && close(c2.row_values(2)[2], 1.0) &&
                  c2.nnz(3) == 1 && c2.row_idx(3)[0] == 2 && close(c2.row_values(3)[0], r3) &&
                  c2.nnz(4) == 2 && c2.row_idx(4)[0] == 0 && c2.row_idx(4)[1] == 3 &&
                  close(c2.row_values(4)[0], 0.5 * r3) && close(c2.row_values(4)[1], -0.5 * r3);
        expect(ok, "SolidHarmonicsCoefficients<double>::instance(2): sparse rows");
        const Coefs c1 = Coefs::make_instance(1);
        Coefs c3;
        c3.init(3);
        expect(c1.nnz(0) == 1 && c1.row_idx(0)[0] == 1 && c1.row_idx(1)[0] == 2 && c1.row_idx(2)[0] == 0 &&
                   c3.nnz(0) == 2 && c3.row_idx(0)[0] == 1 && c3.row_idx(0)[1] == 6 &&
                   close(c3.row_values(0)[0], 2.371708245126, 1e-11) &&
                   close(c3.row_values(0)[1], -0.790569415042, 1e-11) && c3.nnz(3) == 3 &&
                   close(c3.row_values(3)[2], 1.0),
               "make_instance(), init(); l = 1 is (y, z, x); l = 3 rows");
        expect(close(Coefs::coeff(2, 0, 0, 0, 2), 1.0) && close(Coefs::coeff(2, 0, 2, 0, 0), -0.5) &&
                   close(Coefs::coeff(2, -2, 1, 1, 0), r3) &&
                   close(Coefs::coeff(3, 3, 3, 0, 0), 0.790569415042, 1e-11) &&
                   Coefs::coeff(2, 1, 2, 0, 0) == 0.0,
               "SolidHarmonicsCoefficients::coeff(l, m, lx, ly, lz)");
    }
    {
        // every transform agrees with the dense coefficient matrix
        auto dense = [](int l) {
            const Coefs& c = Coefs::instance(static_cast<unsigned>(l));
            const int nc = (l + 1) * (l + 2) / 2, np = 2 * l + 1;
            std::vector<double> m(static_cast<std::size_t>(np * nc), 0.0);
            for (int r = 0; r < np; ++r)
                for (unsigned k = 0; k < c.nnz(static_cast<std::size_t>(r)); ++k)
                    m[static_cast<std::size_t>(r * nc) + c.row_idx(static_cast<std::size_t>(r))[k]] =
                        c.row_values(static_cast<std::size_t>(r))[k];
            return m;
        };
        const int l1 = 2, l2 = 3, n = 4;
        const int nc1 = 6, np1 = 5, nc2 = 10, np2 = 7;
        const auto C1 = dense(l1), C2 = dense(l2);
        auto fill = [](std::size_t size) {
            std::vector<double> v(size);
            for (std::size_t i = 0; i < size; ++i) v[i] = std::sin(0.37 * static_cast<double>(i + 1));
            return v;
        };
        auto max_diff = [](const std::vector<double>& x, const std::vector<double>& y) {
            double d = x.size() == y.size() ? 0.0 : 1.0;
            for (std::size_t i = 0; i < x.size() && i < y.size(); ++i) d = std::max(d, std::abs(x[i] - y[i]));
            return d;
        };
        double worst = 0;
        {
            // rows: (nc1, n) -> (np1, n)
            const auto src = fill(static_cast<std::size_t>(nc1 * n));
            std::vector<double> ref(static_cast<std::size_t>(np1 * n), 0.0), a(ref.size()), b(ref.size());
            for (int r = 0; r < np1; ++r)
                for (int c = 0; c < nc1; ++c)
                    for (int i = 0; i < n; ++i) ref[r * n + i] += C1[r * nc1 + c] * src[c * n + i];
            sh::tform_rows(l1, static_cast<std::size_t>(n), src.data(), a.data());
            sh::transform_first(static_cast<std::size_t>(l1), static_cast<std::size_t>(n), src.data(), b.data());
            worst = std::max({worst, max_diff(a, ref), max_diff(b, ref)});
        }
        {
            // columns: (n, nc2) -> (n, np2)
            const auto src = fill(static_cast<std::size_t>(n * nc2));
            std::vector<double> ref(static_cast<std::size_t>(n * np2), 0.0), a(ref.size()), b(ref.size());
            for (int i = 0; i < n; ++i)
                for (int r = 0; r < np2; ++r)
                    for (int c = 0; c < nc2; ++c) ref[i * np2 + r] += C2[r * nc2 + c] * src[i * nc2 + c];
            sh::tform_cols(static_cast<std::size_t>(n), l2, src.data(), a.data());
            sh::transform_last(static_cast<std::size_t>(n), static_cast<std::size_t>(l2), src.data(), b.data());
            worst = std::max({worst, max_diff(a, ref), max_diff(b, ref)});
        }
        {
            // middle index: (n, nc1, n) -> (n, np1, n)
            const auto src = fill(static_cast<std::size_t>(n * nc1 * n));
            std::vector<double> ref(static_cast<std::size_t>(n * np1 * n), 0.0), a(ref.size());
            for (int i = 0; i < n; ++i)
                for (int r = 0; r < np1; ++r)
                    for (int c = 0; c < nc1; ++c)
                        for (int k = 0; k < n; ++k)
                            ref[(i * np1 + r) * n + k] += C1[r * nc1 + c] * src[(i * nc1 + c) * n + k];
            sh::transform_inner(static_cast<std::size_t>(n), static_cast<std::size_t>(l1),
                                static_cast<std::size_t>(n), src.data(), a.data());
            worst = std::max(worst, max_diff(a, ref));
        }
        {
            // both indices of a matrix, and the first / last two of a rank-3 block
            const auto src = fill(static_cast<std::size_t>(nc1 * nc2));
            std::vector<double> ref(static_cast<std::size_t>(np1 * np2), 0.0), a(ref.size()), b(ref.size());
            for (int r1 = 0; r1 < np1; ++r1)
                for (int r2 = 0; r2 < np2; ++r2)
                    for (int c1 = 0; c1 < nc1; ++c1)
                        for (int c2 = 0; c2 < nc2; ++c2)
                            ref[r1 * np2 + r2] += C1[r1 * nc1 + c1] * C2[r2 * nc2 + c2] * src[c1 * nc2 + c2];
            sh::tform(l1, l2, src.data(), a.data());
            const libint2::Shell::Contraction row{l1, true, {1.0}}, col{l2, true, {1.0}};
            sh::tform(row, col, src.data(), b.data());
            worst = std::max({worst, max_diff(a, ref), max_diff(b, ref)});

            const auto src3 = fill(static_cast<std::size_t>(nc1 * nc2 * n));
            std::vector<double> ref3(static_cast<std::size_t>(np1 * np2 * n), 0.0), a3(ref3.size());
            for (int r1 = 0; r1 < np1; ++r1)
                for (int r2 = 0; r2 < np2; ++r2)
                    for (int c1 = 0; c1 < nc1; ++c1)
                        for (int c2 = 0; c2 < nc2; ++c2)
                            for (int k = 0; k < n; ++k)
                                ref3[(r1 * np2 + r2) * n + k] += C1[r1 * nc1 + c1] * C2[r2 * nc2 + c2] *
                                                                 src3[(c1 * nc2 + c2) * n + k];
            sh::transform_first2(l1, l2, static_cast<std::size_t>(n), src3.data(), a3.data());
            worst = std::max(worst, max_diff(a3, ref3));

            const auto src4 = fill(static_cast<std::size_t>(n * nc1 * nc2));
            std::vector<double> ref4(static_cast<std::size_t>(n * np1 * np2), 0.0), a4(ref4.size());
            for (int i = 0; i < n; ++i)
                for (int r1 = 0; r1 < np1; ++r1)
                    for (int r2 = 0; r2 < np2; ++r2)
                        for (int c1 = 0; c1 < nc1; ++c1)
                            for (int c2 = 0; c2 < nc2; ++c2)
                                ref4[(i * np1 + r1) * np2 + r2] += C1[r1 * nc1 + c1] * C2[r2 * nc2 + c2] *
                                                                   src4[(i * nc1 + c1) * nc2 + c2];
            sh::tform_last2(static_cast<std::size_t>(n), l1, l2, src4.data(), a4.data());
            worst = std::max(worst, max_diff(a4, ref4));
        }
        {
            // mixed Cartesian / pure contractions transform only the pure index
            const auto src = fill(static_cast<std::size_t>(nc1 * nc2));
            const libint2::Shell::Contraction pure_row{l1, true, {1.0}}, cart_col{l2, false, {1.0}};
            const libint2::Shell::Contraction cart_row{l1, false, {1.0}}, pure_col{l2, true, {1.0}};
            std::vector<double> a(static_cast<std::size_t>(np1 * nc2)), b(a.size());
            sh::tform(pure_row, cart_col, src.data(), a.data());
            sh::tform_rows(l1, static_cast<std::size_t>(nc2), src.data(), b.data());
            worst = std::max(worst, max_diff(a, b));
            std::vector<double> c(static_cast<std::size_t>(nc1 * np2)), d(c.size());
            sh::tform(cart_row, pure_col, src.data(), c.data());
            sh::tform_cols(static_cast<std::size_t>(nc1), l2, src.data(), d.data());
            worst = std::max(worst, max_diff(c, d));
        }
        expect(worst < 1e-13,
               "tform, tform_rows, tform_cols, tform_last2, transform_first / first2 / inner / last");
    }
    {
        // the engine's pure shells are these transforms of its Cartesian shells
        using libint2::Engine;
        using libint2::Operator;
        using libint2::Shell;
        const std::array<double, 3> A{{0.1, -0.3, 0.2}}, B{{0.4, 0.5, -0.6}};
        const Shell fc{{0.7, 0.2}, {{3, false, {0.4, 0.8}}}, A}, fp{{0.7, 0.2}, {{3, true, {0.4, 0.8}}}, A};
        const Shell dc{{0.9}, {{2, false, {1.0}}}, B}, dp{{0.9}, {{2, true, {1.0}}}, B};
        Engine S(Operator::overlap, 2, 3);
        const std::vector<double> cart(S.compute(fc, dc)[0], S.compute(fc, dc)[0] + 60);
        std::vector<double> tformed(35);
        sh::tform(3, 2, cart.data(), tformed.data());
        const auto& pure = S.compute(fp, dp);
        double dev = 0;
        for (std::size_t i = 0; i < 35; ++i) dev = std::max(dev, std::abs(pure[0][i] - tformed[i]));
        expect(dev < 1e-14, "Engine: pure shells = solidharmonics::tform of Cartesian shells");
    }
}


// ---------------------------------------------------------------------------
// The core-integral evaluators of <libint2/boys.h>.  For two spherical
// Gaussian charge distributions (exponents p, q, rho = p q / (p + q),
// T = rho |PQ|^2) the integral over the kernel is
// 2 pi^(5/2) / (p q sqrt(p + q)) G_0(rho, T), and G_m = (-d/dT)^m G_0.
void check_core_integral_evaluators()
{
    section("core-integral evaluators");
    const int mmax = 6;
    const double rho = 0.9, T = 1.7;
    double F[16];
    libint2::FmEval_Chebyshev7<double>::instance(mmax + 2)->eval(F, T, mmax + 1);

    {
        // Yukawa exp(-zeta r)/r and Slater exp(-zeta r): G_m(T, U),
        // U = zeta^2 / (4 rho), obeys
        //   2T G_(m+1) = (2m + 1) G_m + 2U G_(m-1) - exp(-T),
        // and d/dzeta of the Yukawa integral is minus the Slater integral
        const double zeta = 1.3, U = zeta * zeta / (4.0 * rho);
        const libint2::TennoGmEval<double> tenno(mmax);
        double Y[16], S[16];
        tenno.eval_yukawa(Y, 1.0 / rho, T, mmax, zeta);
        tenno.eval_slater(S, 1.0 / rho, T, mmax, zeta);
        bool recurrence = true, slater = true;
        for (int m = 1; m < mmax; ++m) {
            recurrence = recurrence && close(2.0 * T * Y[m + 1],
                                             (2 * m + 1) * Y[m] + 2.0 * U * Y[m - 1] - std::exp(-T),
                                             1e-11);
        }
        for (int m = 1; m <= mmax; ++m) {
            slater = slater && close(S[m], zeta / (2.0 * rho) * (Y[m - 1] - Y[m]), 1e-11);
        }
        expect(recurrence, "TennoGmEval::eval_yukawa: the recurrence of G_m(T, U)");
        expect(slater, "TennoGmEval::eval_slater: (zeta / 2 rho) (G_(m-1) - G_m)");
        // against central differences in zeta of the Yukawa core integral
        const double h = 1e-4;
        double Yp[16], Ym[16];
        tenno.eval_yukawa(Yp, 1.0 / rho, T, mmax, zeta + h);
        tenno.eval_yukawa(Ym, 1.0 / rho, T, mmax, zeta - h);
        expect(close(S[0], -(Yp[0] - Ym[0]) / (2.0 * h), 1e-7) &&
                   close(S[2], -(Yp[2] - Ym[2]) / (2.0 * h), 1e-7),
               "Slater core integral = -d/dzeta of the Yukawa core integral");
        // a small zeta (U = 1.1e-8): close to the Boys function
        double Y0[16];
        tenno.eval_yukawa(Y0, 1.0 / rho, T, mmax, 2e-4);
        expect(close(Y0[0], F[0], 1e-3) && close(Y0[3], F[3], 1e-3) && Y0[0] < F[0],
               "Yukawa core integrals tend to the Boys function for zeta -> 0");
        expect(tenno.max_m() == static_cast<unsigned int>(mmax) && tenno.precision() == 1.4e-14 &&
                   libint2::TennoGmEval<double>::instance(4)->max_m() >= 4u,
               "TennoGmEval: max_m(), precision(), instance()");
        expect(throws<std::invalid_argument>([] { libint2::TennoGmEval<double> t(4, 1e-20); }) &&
                   throws<std::invalid_argument>([] { libint2::TennoGmEval<double> t(200); }),
               "TennoGmEval: std::invalid_argument for a precision or an m out of reach");

        // exp(-zeta r) as a sum of Gaussians (exponent, coefficient)
        const auto fit = libint2::TennoGmEval<double>::fit_slater(zeta, 1e-3, 5.0, 1e-9);
        double worst = 0.0;
        for (double r = 1e-3; r <= 5.0; r *= 1.07) {
            double value = 0.0;
            for (const auto& g : fit) value += g.second * std::exp(-g.first * r * r);
            worst = std::max(worst, std::abs(value - std::exp(-zeta * r)));
        }
        expect(!fit.empty() && worst < 1e-9, "TennoGmEval::fit_slater: accurate to eps on [lo, hi]");
    }
    {
        // Gaussian geminals r^k exp(-gamma r^2), with x = gamma / (rho + gamma):
        //   k =  0: sqrt(pi)/2 rho / (rho + gamma)^(3/2) x^m exp(-T x)
        //   k = -1 and gamma = 0: the Boys function
        //   k =  2: m = 0: sqrt(pi)/2 rho / (rho + gamma)^(5/2) (3/2 + T rho / (rho + gamma)) exp(-T x)
        const double gamma = 0.6, c = 0.8;
        const std::vector<std::pair<double, double>> geminal{{gamma, c}};
        const double sum = rho + gamma, x = gamma / sum;
        double G[16];
        libint2::GaussianGmEval<double, 0> g0(mmax, 1e-14);
        g0.eval(G, rho, T, mmax, geminal);
        const double base = c * 0.5 * std::sqrt(kPi) * rho / (sum * std::sqrt(sum)) * std::exp(-T * x);
        expect(close(G[0], base) && close(G[1], base * x) && close(G[5], base * std::pow(x, 5)),
               "GaussianGmEval<Real, 0>: closed form");
        libint2::GaussianGmEval<double, -1> gm1(mmax, 1e-14);
        const std::vector<std::pair<double, double>> coulomb{{0.0, 1.0}};
        gm1.eval(G, rho, T, mmax, coulomb);
        expect(close(G[0], F[0], 1e-11) && close(G[4], F[4], 1e-11),
               "GaussianGmEval<Real, -1>: the Boys function for a zero exponent");
        libint2::detail::CoreEvalScratch<libint2::GaussianGmEval<double, -1>> scratch(mmax);
        double G2[16];
        gm1.eval(G, rho, T, mmax, geminal);
        gm1.eval(G2, rho, T, mmax, geminal, &scratch);
        expect(G[0] == G2[0] && G[3] == G2[3] && G[0] < c * F[0] && G[0] > 0.0,
               "GaussianGmEval<Real, -1>: with a caller's scratch object");
        libint2::GaussianGmEval<double, 2> g2(mmax, 1e-14);
        g2.eval(G, rho, T, mmax, geminal);
        expect(close(G[0], c * 0.5 * std::sqrt(kPi) * rho / (sum * sum * std::sqrt(sum)) *
                               (1.5 + T * rho / sum) * std::exp(-T * x)),
               "GaussianGmEval<Real, 2>: closed form");
        // two geminals: the sum
        const std::vector<std::pair<double, double>> two{{gamma, c}, {2.2, -0.3}};
        const std::vector<std::pair<double, double>> second{{2.2, -0.3}};
        double Ga[16], Gb[16];
        g0.eval(G, rho, T, mmax, two);
        g0.eval(Ga, rho, T, mmax, geminal);
        g0.eval(Gb, rho, T, mmax, second);
        expect(close(G[0], Ga[0] + Gb[0]) && close(G[3], Ga[3] + Gb[3]),
               "GaussianGmEval: a contracted geminal");
        const auto shared = libint2::GaussianGmEval<double, 0>::instance(5, 1e-10);
        expect(shared->max_m() >= 5 && shared->precision() <= 1e-10 && g0.max_m() == mmax,
               "GaussianGmEval: instance(), max_m(), precision()");
    }
    {
        using namespace libint2::os_core_ints;
        double G[16];
        const auto delta = libint2::GenericGmEval<delta_gm_eval<double>>::instance(mmax, 1e-14);
        delta->eval(G, rho, T, mmax);
        expect(close(G[0], rho / (2.0 * kPi) * std::exp(-T)) && close(G[4], G[0]) &&
                   delta->max_m() == mmax && delta->precision() == 1e-14,
               "GenericGmEval<delta_gm_eval>: rho / (2 pi) exp(-T)");
        // erf(omega r)/r: theta^(2m+1) F_m(theta^2 T), theta^2 = omega^2 / (omega^2 + rho)
        const double omega = 0.7, theta2 = omega * omega / (omega * omega + rho);
        double Ft[16];
        libint2::FmEval_Chebyshev7<double>::instance(mmax + 2)->eval(Ft, theta2 * T, mmax);
        const auto erf = libint2::GenericGmEval<erf_coulomb_gm_eval<double>>::instance(mmax, 1e-14);
        erf->eval(G, rho, T, mmax, omega);
        expect(close(G[0], std::sqrt(theta2) * Ft[0], 1e-11) &&
                   close(G[3], std::pow(theta2, 3.5) * Ft[3], 1e-11),
               "GenericGmEval<erf_coulomb_gm_eval>: theta^(2m+1) F_m(theta^2 T)");
        double Gx[16];
        const auto erfx = libint2::GenericGmEval<erfx_coulomb_gm_eval<double>>::instance(mmax, 1e-14);
        const double lambda = 0.4, sigma = -1.1;
        erfx->eval(Gx, rho, T, mmax, omega, lambda, sigma);
        expect(close(Gx[0], lambda * G[0] + sigma * (F[0] - G[0]), 1e-11) &&
                   close(Gx[3], lambda * G[3] + sigma * (F[3] - G[3]), 1e-11),
               "GenericGmEval<erfx_coulomb_gm_eval>: lambda erf + sigma erfc");
        // r12: G_0 = [exp(-T) + (2T + 1) F_0] / (2 rho), G_m = (F_m - F_(m-1)) / (2 rho).
        // libint2 2.13.1 returns rho times these (as its Operator::r12
        // integrals are rho times the integrals of r12).
        const auto r12 = libint2::GenericGmEval<r12_xx_K_gm_eval<double, 1>>::instance(mmax, 1e-14);
        r12->eval(G, rho, T, mmax);
        const double scale = SHIM ? 1.0 : rho;
        expect(close(G[0], scale * (std::exp(-T) + (2.0 * T + 1.0) * F[0]) / (2.0 * rho), 1e-11) &&
                   close(G[2], scale * (F[2] - F[1]) / (2.0 * rho), 1e-11),
               "GenericGmEval<r12_xx_K_gm_eval<Real, 1>>");
    }
#if SHIM
    {
        // libint2 declares stg_ng_fit only if HAVE_LAPACK is set (and that
        // declaration is not accepted by GCC); the numbers are those of
        // libint2 2.13.1 built with -fpermissive and LAPACK.
        std::vector<std::pair<double, double>> fit;
        libint2::stg_ng_fit(3u, 1.0, fit);
        expect(fit.size() == 3 && close(fit[0].first, 0.270026299747, 2e-6) &&
                   close(fit[0].second, -0.405020376045, 2e-6) &&
                   close(fit[1].first, 1.94219649779, 2e-6) &&
                   close(fit[1].second, -0.377605574037, 2e-6) &&
                   close(fit[2].first, 24.9382321394, 2e-6) &&
                   close(fit[2].second, -0.184905274609, 2e-6),
               "stg_ng_fit(3, 1.0): the fit of libint2");
        std::vector<std::pair<double, double>> scaled(2);
        libint2::stg_ng_fit(2u, 0.5, scaled, 0.0, 10.0, 1001u);
        expect(scaled.size() == 2 && scaled[0].first < scaled[1].first && scaled[0].second < 0.0,
               "stg_ng_fit with all arguments");
    }
#endif
}

// ---------------------------------------------------------------------------
void check_utilities()
{
    section("utility headers");
    {
        // occupations of the STO-3G functions in the spherically averaged
        // atoms: 1s, 2s 2p, 3s 3p, 4s 4p, 5s 5p, 3d, 4d
        expect(libint2::sto3g_num_ao(1) == 1 && libint2::sto3g_num_ao(8) == 5 &&
                   libint2::sto3g_num_ao(17) == 9 && libint2::sto3g_num_ao(20) == 13 &&
                   libint2::sto3g_num_ao(26) == 18 && libint2::sto3g_num_ao(38) == 22 &&
                   libint2::sto3g_num_ao(53) == 27,
               "sto3g_num_ao");
        const std::vector<double> oxygen = libint2::sto3g_ao_occupation_vector<double>(8);
        expect(oxygen.size() == 5 && oxygen[0] == 2.0 && oxygen[1] == 2.0 &&
                   close(oxygen[2], 4.0 / 3.0) && close(oxygen[4], 4.0 / 3.0),
               "sto3g_ao_occupation_vector: O is 1s2 2s2 2p4");
        const std::vector<double> chromium = libint2::sto3g_ao_occupation_vector<double>(24);
        expect(chromium.size() == 18 && chromium[9] == 1.0 && chromium[10] == 0.0 &&
                   close(chromium[13], 1.0) && close(chromium[17], 1.0),
               "sto3g_ao_occupation_vector: Cr is 4s1 3d5");
        bool sums = true;
        for (std::size_t Z = 1; Z <= 53; ++Z) {
            const auto& occ = libint2::sto3g_ao_occupation_vector<double>(Z);
            double sum = 0.0;
            for (const double o : occ) sum += o;
            sums = sums && occ.size() == libint2::sto3g_num_ao(Z) && close(sum, static_cast<double>(Z));
        }
        expect(sums, "sto3g_ao_occupation_vector: Z electrons for Z = 1..53");
        expect(throws<std::logic_error>([] { libint2::sto3g_ao_occupation_vector<double>(54); }),
               "sto3g_ao_occupation_vector: std::logic_error beyond Z = 53");
        const auto& first = libint2::sto3g_ao_occupation_vector<double>(1);
        const auto& second = libint2::sto3g_ao_occupation_vector<double>(2);
        expect(&first == &second && second.size() == 1 && second[0] == 2.0,
               "sto3g_ao_occupation_vector returns a reference to one vector, overwritten by the next call");
        std::vector<double> shell(3, -1.0);
        double* position = shell.data();
        std::size_t electrons = 4;
        libint2::detail::subshell_occvec(position, 3, electrons);
        expect(position == shell.data() + 3 && electrons == 0 && close(shell[0], 4.0 / 3.0) &&
                   close(shell[2], 4.0 / 3.0),
               "detail::subshell_occvec");
    }
    {
        // Tensor: row-major storage
        libint2::Tensor<int> t(2, 3, 4);
        expect(t.data(0, 0, 1) - t.data() == 1 && t.data(0, 1, 0) - t.data() == 4 &&
                   t.data(1, 0, 0) - t.data() == 12 && t.data(1, 2, 3) - t.data() == 23,
               "Tensor: the last index runs fastest");
        *t.data(1, 2, 3) = 7;
        // (libint2's operator() is a non-const member)
        expect(t(1, 2, 3) == 7 && t(0, 0, 0) == 0, "Tensor: operator(), zero-initialized");

        // Derivative maps: map(swap_braket, swap_bra, swap_ket, i) is the
        // number, among the derivatives of the permuted integral, of
        // derivative i of the original one
        auto& map = libint2::DerivMapGenerator::instance(1, libint2::BraKet::xx_xx);
        bool identity = true, braket = true, bra = true, ket = true, both = true;
        for (int i = 0; i < 12; ++i) {
            const int centre = i / 3, xyz = i % 3;
            identity = identity && map(0, 0, 0, i) == static_cast<std::size_t>(i);
            braket = braket && map(1, 0, 0, i) == static_cast<std::size_t>(((centre + 2) % 4) * 3 + xyz);
            const int in_bra[4] = {1, 0, 2, 3}, in_ket[4] = {0, 1, 3, 2};
            bra = bra && map(0, 1, 0, i) == static_cast<std::size_t>(in_bra[centre] * 3 + xyz);
            ket = ket && map(0, 0, 1, i) == static_cast<std::size_t>(in_ket[centre] * 3 + xyz);
            both = both &&
                   map(0, 1, 1, i) == static_cast<std::size_t>(in_ket[in_bra[centre]] * 3 + xyz);
        }
        expect(identity && braket && bra && ket && both,
               "DerivMapGenerator, xx_xx, first derivatives");
        auto& map3 = libint2::DerivMapGenerator::instance(1, libint2::BraKet::xs_xx);
        bool three = true;
        for (int i = 0; i < 9; ++i) {
            const int centre = i / 3, xyz = i % 3;
            const int in_ket[3] = {0, 2, 1};
            three = three && map3(0, 0, 0, i) == static_cast<std::size_t>(i) &&
                    map3(0, 0, 1, i) == static_cast<std::size_t>(in_ket[centre] * 3 + xyz);
        }
        expect(three, "DerivMapGenerator, xs_xx, first derivatives");
        expect(!libint2::DerivMapGenerator::braket_xx_xx().empty() &&
                   !libint2::DerivMapGenerator::braket_xs_xx().empty(),
               "DerivMapGenerator::braket_xx_xx(), braket_xs_xx()");

        // ... applied: d(ab|cd)/dR_i = d(cd|ab)/dR_map(i), with the pairs of
        // function indices exchanged
        const libint2::Shell a{{1.1}, {{1, false, {1.0}}}, {{0.1, -0.3, 0.2}}};
        const libint2::Shell b{{0.7}, {{0, false, {1.0}}}, {{0.5, 0.4, -0.6}}};
        const libint2::Shell c{{0.9}, {{1, false, {1.0}}}, {{-0.4, 0.2, 0.7}}};
        const libint2::Shell d{{1.4}, {{0, false, {1.0}}}, {{0.3, -0.5, -0.2}}};
        libint2::Engine engine(libint2::Operator::coulomb, 1, 1, 1);
        const auto& results = engine.results();
        engine.compute(a, b, c, d);
        std::vector<std::vector<double>> abcd;
        for (int i = 0; i < 12; ++i) abcd.emplace_back(results[i], results[i] + 9);
        engine.compute(c, d, a, b);
        bool applied = true;
        for (int i = 0; i < 12; ++i) {
            const double* cdab = results[map(1, 0, 0, i)];
            for (int fa = 0; fa < 3; ++fa) {
                for (int fc = 0; fc < 3; ++fc) {
                    applied = applied &&
                              close(abcd[static_cast<std::size_t>(i)][static_cast<std::size_t>(fa * 3 + fc)],
                                    cdab[fc * 3 + fa], 1e-11);
                }
            }
        }
        expect(applied, "DerivMapGenerator: maps the derivatives of (ab|cd) to those of (cd|ab)");
    }
#if HAVE_EIGEN
    {
        // pivoted Cholesky: the pivots in the order of selection, until the
        // largest remaining diagonal element is not above the tolerance;
        // among equal ones the order of `pivot` decides
        Eigen::MatrixXd D = Eigen::MatrixXd::Zero(4, 4);
        D.diagonal() << 4.0, 1.0, 9.0, 0.01;
        using Pivots = std::vector<size_t>;
        expect(libint2::pivoted_cholesky(D, 0.1, Pivots{0, 1, 2, 3}) == Pivots({2, 0, 1}) &&
                   libint2::pivoted_cholesky(D, 1e-6, Pivots{0, 1, 2, 3}) == Pivots({2, 0, 1, 3}) &&
                   libint2::pivoted_cholesky(D, 100.0, Pivots{0, 1, 2, 3}).empty(),
               "pivoted_cholesky: by decreasing diagonal, down to the tolerance");
        Eigen::MatrixXd E = Eigen::MatrixXd::Identity(3, 3) * 2.0;
        expect(libint2::pivoted_cholesky(E, 0.1, Pivots{2, 0, 1}) == Pivots({2, 0, 1}) &&
                   libint2::pivoted_cholesky(E, 0.1, Pivots{1, 2, 0}) == Pivots({1, 2, 0}),
               "pivoted_cholesky: ties follow the order of the pivot argument");
        // v2 = v0 + 2 v1: the Gram matrix has rank 2
        Eigen::MatrixXd V(3, 3);
        V << 1.0, 0.0, 1.0,
             0.0, 1.0, 2.0,
             0.5, 0.0, 0.5;
        const Eigen::MatrixXd G = V.transpose() * V;
        const auto selected = libint2::pivoted_cholesky(G, 1e-9, Pivots{0, 1, 2});
        expect(selected.size() == 2 && selected[0] == 2, "pivoted_cholesky: a rank-deficient matrix");
    }
    {
        // DIIS on x = M x + v: after as many extrapolations as there are
        // unknowns the solution of the linear problem is reproduced
        using Matrix = Eigen::MatrixXd;
        Matrix M(3, 3), v(3, 1);
        M << 0.2, -0.1, 0.05,
             0.1, 0.3, -0.2,
             -0.15, 0.1, 0.25;
        v << 1.0, -0.5, 0.3;
        const Matrix exact = (Matrix::Identity(3, 3) - M).fullPivLu().solve(v);
        libint2::DIIS<Matrix> diis;  // start 1, 5 vectors, no damping, no mixing
        Matrix x = Matrix::Zero(3, 1), plain = x;
        bool first_unchanged = false;
        for (int call = 0; call < 6; ++call) {
            Matrix next = M * x + v;
            Matrix error = next - x;
            const Matrix before = next;
            diis.extrapolate(next, error);
            if (call == 0) {
                first_unchanged = (next - before).norm() == 0.0 && (error - (before - x)).norm() == 0.0;
            }
            x = next;
            plain = M * plain + v;
        }
        expect(first_unchanged, "DIIS: the first call does not extrapolate (start = 1)");
        expect((x - exact).norm() < 1e-9 && (plain - exact).norm() > 1e-4,
               "DIIS: converges where the plain iteration has not");
        // the other parameters, reinitialize()
        libint2::DIIS<Matrix> late(4, 3, 0.05, 2, 1);
        Matrix y = Matrix::Zero(3, 1);
        int changed = 0;
        for (int call = 0; call < 12; ++call) {
            if (call == 6) late.reinitialize();
            Matrix next = M * y + v;
            Matrix error = next - y;
            const Matrix before = next;
            late.extrapolate(next, error);
            if ((call < 4 || (call >= 6 && call < 10)) && (next - before).norm() != 0.0) ++changed;
            y = next;
        }
        expect(changed == 0 && (y - exact).norm() < 1e-3,
               "DIIS(start, ndiis, damping, ngroup, ngroupdiis), reinitialize(): "
               "no extrapolation in the first `start` calls");
        libint2::DIIS<Matrix> started(10);
        started.start_extrapolation();
        Matrix z = Matrix::Zero(3, 1);
        for (int call = 0; call < 6; ++call) {
            Matrix next = M * z + v;
            Matrix error = next - z;
            started.extrapolate(next, error);
            z = next;
        }
        expect((z - exact).norm() < 1e-7, "DIIS::start_extrapolation()");

        // Custom type with libint2::diis::traits specialization + ADL ops,
        // plus reopening namespace libint2 for client helpers
        libint2::client_namespace_probe probe;
        libint2::DIIS<custom_diis_ns::Scalar2> custom_diis(1, 4);
        custom_diis_ns::Scalar2 cx{0.0, 0.0};
        for (int call = 0; call < 6; ++call) {
            custom_diis_ns::Scalar2 next{0.2 * cx.a - 0.1 * cx.b + 1.0,
                                         0.1 * cx.a + 0.3 * cx.b - 0.5};
            custom_diis_ns::Scalar2 err{next.a - cx.a, next.b - cx.b};
            custom_diis.extrapolate(next, err);
            cx = next;
        }
        expect(probe.value == 7 && close(cx.a, 0.75 / 0.57, 1e-9) &&
                   close(cx.b, -0.3 / 0.57, 1e-9),
               "namespace libint2 reopening & DIIS<CustomType> via libint2::diis::traits");
    }
    {
        // SOAD: the density matrix of the neutral atoms in a minimal basis
        // (one function per STO-3G function), and its Fock matrix
        //   F_ab = sum_c D_cc [2 (ab|cc) - (ac|bc)]
        const std::vector<libint2::Atom> atoms{{8, 0.0, 0.0, 0.2}, {1, 0.0, 1.4, -0.9}};
        const Eigen::MatrixXd D = libint2::compute_soad(atoms);
        bool density = D.rows() == 6 && D.cols() == 6 && close(D.trace(), 4.5);
        for (int i = 0; density && i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                const double expected = i != j ? 0.0 : (i < 2 ? 1.0 : (i < 5 ? 2.0 / 3.0 : 0.5));
                density = density && close(D(i, j), expected);
            }
        }
        expect(density, "compute_soad: diagonal, half the occupations, trace N/2");

        const std::array<double, 3> O{{0.0, 0.0, 0.2}}, H{{0.0, 1.4, -0.9}};
        const std::vector<libint2::Shell> minimal{
            libint2::Shell{{7.6}, {{0, false, {1.0}}}, O}, libint2::Shell{{0.4}, {{0, false, {1.0}}}, O},
            libint2::Shell{{0.6}, {{1, false, {1.0}}}, O}, libint2::Shell{{0.5}, {{0, false, {1.0}}}, H}};
        const std::vector<libint2::Shell> orbital{
            libint2::Shell{{1.2, 0.3}, {{0, false, {0.6, 0.5}}}, O},
            libint2::Shell{{0.9}, {{1, false, {1.0}}}, O},
            libint2::Shell{{1.1}, {{2, true, {1.0}}}, O},
            libint2::Shell{{0.8, 0.2}, {{0, false, {0.4, 0.7}}}, H}};
        const libint2::BasisSet minbs(minimal), obs(orbital);
        const Eigen::MatrixXd Fock = libint2::compute_soad_fock(obs, minbs, atoms);
        libint2::Engine engine(libint2::Operator::coulomb, 2, 2);
        const auto& results = engine.results();
        const auto obs_first = obs.shell2bf();
        const auto min_first = minbs.shell2bf();
        Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(obs.nbf(), obs.nbf());
        const auto Dcc = [&](size_t s3, size_t f3) {
            const auto i = static_cast<Eigen::Index>(min_first[s3] + f3);
            return D(i, i);
        };
        for (size_t s1 = 0; s1 < obs.size(); ++s1) {
            for (size_t s2 = 0; s2 < obs.size(); ++s2) {
                for (size_t s3 = 0; s3 < minbs.size(); ++s3) {
                    const size_t n1 = obs[s1].size(), n2 = obs[s2].size(), n3 = minbs[s3].size();
                    engine.compute(obs[s1], obs[s2], minbs[s3], minbs[s3]);
                    for (size_t f1 = 0; f1 < n1; ++f1) {
                        for (size_t f2 = 0; f2 < n2; ++f2) {
                            for (size_t f3 = 0; f3 < n3; ++f3) {
                                expected(static_cast<Eigen::Index>(obs_first[s1] + f1),
                                         static_cast<Eigen::Index>(obs_first[s2] + f2)) +=
                                    2.0 * Dcc(s3, f3) * results[0][((f1 * n2 + f2) * n3 + f3) * n3 + f3];
                            }
                        }
                    }
                    engine.compute(obs[s1], minbs[s3], obs[s2], minbs[s3]);
                    for (size_t f1 = 0; f1 < n1; ++f1) {
                        for (size_t f2 = 0; f2 < n2; ++f2) {
                            for (size_t f3 = 0; f3 < n3; ++f3) {
                                expected(static_cast<Eigen::Index>(obs_first[s1] + f1),
                                         static_cast<Eigen::Index>(obs_first[s2] + f2)) -=
                                    Dcc(s3, f3) * results[0][((f1 * n3 + f3) * n2 + f2) * n3 + f3];
                            }
                        }
                    }
                }
            }
        }
        expect(Fock.rows() == obs.nbf() && Fock.cols() == obs.nbf() &&
                   (Fock - expected).cwiseAbs().maxCoeff() < 1e-10 && Fock.norm() > 1.0 &&
                   (Fock - Fock.transpose()).cwiseAbs().maxCoeff() < 1e-10,
               "compute_soad_fock: 2J - K of the SOAD density");
    }
    {
        // Density-fitting basis from the products of the primitives of an
        // orbital basis.  Candidates: for each pair and each L it couples
        // to, one solid-harmonic primitive with the exponent
        //   [G(L+2) G(l1+l2+3/2) / (G(L+3/2) G(l1+l2+2))]^2 (a1 + a2)
        const std::array<double, 3> O{{0.3, -0.1, 0.2}};
        const std::vector<libint2::Shell> shells{
            libint2::Shell{{1.0, 0.3}, {{0, false, {0.6, 0.5}}}, O},
            libint2::Shell{{0.8}, {{1, false, {1.0}}}, O}};
        const auto primitives = libint2::detail::uncontract(shells);
        expect(primitives.size() == 3 && primitives[0].nprim() == 1 && primitives[0].alpha[0] == 1.0 &&
                   primitives[1].alpha[0] == 0.3 && primitives[2].contr[0].l == 1,
               "detail::uncontract");
        expect(close(libint2::detail::alpha_eff(primitives[2], primitives[2], 0), 0.625) &&
                   close(libint2::detail::alpha_eff(primitives[2], primitives[2], 1), 1.6 * 25.0 / 36.0) &&
                   close(libint2::detail::alpha_eff(primitives[2], primitives[2], 2), 1.6) &&
                   close(libint2::detail::alpha_eff(primitives[2], primitives[0], 1), 1.8) &&
                   close(libint2::detail::gamma_function(3.5), 15.0 / 8.0 * std::sqrt(kPi)),
               "detail::alpha_eff, detail::gamma_function");
        libint2::DFBasisSetGenerator generator(shells);
        const auto candidates = generator.candidate_shells();
        const double exponents[8] = {2.0, 1.3, 0.6, 1.8, 1.1, 0.625, 1.6 * 25.0 / 36.0, 1.6};
        const int momenta[8] = {0, 0, 0, 1, 1, 0, 1, 2};
        bool as_expected = candidates.size() == 8;
        for (size_t i = 0; as_expected && i < 8; ++i) {
            as_expected = candidates[i].nprim() == 1 && candidates[i].contr[0].pure &&
                          candidates[i].contr[0].l == momenta[i] &&
                          close(candidates[i].alpha[0], exponents[i]) && candidates[i].O == O;
        }
        expect(as_expected, "DFBasisSetGenerator::candidate_shells");
        const auto by_L = libint2::detail::split_by_L(candidates);
        expect(by_L.size() == 3 && by_L[0].size() == 4 && by_L[1].size() == 3 && by_L[2].size() == 1,
               "detail::split_by_L");
        expect(libint2::detail::map_shell_to_basis_function(candidates) ==
                   std::vector<size_t>({0, 1, 2, 3, 6, 9, 10, 13}),
               "detail::map_shell_to_basis_function");
        const Eigen::MatrixXd metric = libint2::detail::compute_coulomb_matrix(by_L[0]);
        // (a|b) of normalized s Gaussians: 2 pi^(5/2) / (a b sqrt(a + b)) N_a N_b
        const double ab = 2.0 * std::pow(kPi, 2.5) / (2.0 * 1.3 * std::sqrt(3.3)) *
                          std::pow(4.0 / kPi, 0.75) * std::pow(2.6 / kPi, 0.75);
        expect(metric.rows() == 4 && close(metric(0, 1), ab, 1e-11) && close(metric(1, 0), ab, 1e-11),
               "detail::compute_coulomb_matrix");
        // the reduced set: by L, within one L in the order of selection
        const auto reduced = generator.reduced_shells();
        bool sorted = !reduced.empty() && reduced.size() <= candidates.size();
        for (size_t i = 1; sorted && i < reduced.size(); ++i) {
            sorted = reduced[i - 1].contr[0].l <= reduced[i].contr[0].l;
        }
        expect(sorted && generator.reduced_basis().size() == reduced.size(),
               "DFBasisSetGenerator::reduced_shells, reduced_basis");
        libint2::DFBasisSetGenerator coarse(shells, 0.2);
        expect(coarse.reduced_shells().size() < reduced.size(),
               "DFBasisSetGenerator: a larger threshold keeps fewer shells");
        const auto in_L = libint2::detail::pivoted_cholesky_in_L(by_L[1], 1e-7);
        expect(!in_L.empty() && in_L.size() <= 3 && in_L[0].contr[0].l == 1,
               "detail::pivoted_cholesky_in_L");
    }
    {
        // Molden export
        const std::vector<libint2::Atom> atoms{{1, 0.0, 0.0, 0.0}, {8, 0.0, 0.0, 1.8}};
        const std::array<double, 3> H{{0.0, 0.0, 0.0}}, O{{0.0, 0.0, 1.8}};
        const std::vector<libint2::Shell> shells{
            libint2::Shell{{1.5, 0.4}, {{0, false, {0.6, 0.5}}}, H},
            libint2::Shell{{0.9}, {{1, false, {1.0}}}, O},
            libint2::Shell{{1.1}, {{2, true, {1.0}}}, O}};
        Eigen::MatrixXd C(9, 2);
        for (int i = 0; i < 9; ++i) {
            C(i, 0) = 0.1 * (i + 1);
            C(i, 1) = -0.01 * (i + 1) * (i + 1);
        }
        C(3, 1) = 1e-12;  // below the default threshold of 5e-11: not written
        Eigen::VectorXd occupancies(2), energies(2);
        occupancies << 2.0, 0.0;
        energies << -0.5, 0.25;
        const std::vector<std::string> labels{"A1", "B2"};
        const std::vector<bool> spins{true, false};
        const libint2::molden::Export xport(atoms, shells, C, occupancies, energies, labels, spins);
        std::ostringstream os;
        xport.write(os);
        // the contraction coefficients refer to normalized primitives, the
        // contraction normalized: 0.6 / sqrt(S), 0.5 / sqrt(S), S = 1.051762...
        // the pure d functions in Molden's order m = 0, +1, -1, +2, -2
        const std::string expected =
            "[Molden Format]\n"
            "[Atoms] AU\n"
            "   H     1     1    0.00000000    0.00000000    0.00000000\n"
            "   O     2     8    0.00000000    0.00000000    1.80000000\n"
            "[GTO]\n"
            "   1   0\n"
            "   s     2  1.00\n"
            "    1.5000000000E+00    5.8505193273E-01\n"
            "    4.0000000000E-01    4.8754327728E-01\n"
            "\n"
            "   2   0\n"
            "   p     1  1.00\n"
            "    9.0000000000E-01    1.0000000000E+00\n"
            "   d     1  1.00\n"
            "    1.1000000000E+00    1.0000000000E+00\n"
            "\n"
            "[5D]\n"
            "[MO]\n"
            "   Sym= A1\n"
            "   Ene=    -0.5000000000\n"
            "  Spin= Alpha\n"
            " Occup= 2.0000000000\n"
            "     1 1.0000000000E-01\n"
            "     2 2.0000000000E-01\n"
            "     3 3.0000000000E-01\n"
            "     4 4.0000000000E-01\n"
            "     5 7.0000000000E-01\n"
            "     6 8.0000000000E-01\n"
            "     7 6.0000000000E-01\n"
            "     8 9.0000000000E-01\n"
            "     9 5.0000000000E-01\n"
            "   Sym= B2\n"
            "   Ene=     0.2500000000\n"
            "  Spin= Beta\n"
            " Occup= 0.0000000000\n"
            "     1 -1.0000000000E-02\n"
            "     2 -4.0000000000E-02\n"
            "     3 -9.0000000000E-02\n"
            "     5 -4.9000000000E-01\n"
            "     6 -6.4000000000E-01\n"
            "     7 -3.6000000000E-01\n"
            "     8 -8.1000000000E-01\n"
            "     9 -2.5000000000E-01\n";
        if (os.str() != expected) std::printf("%s", os.str().c_str());
        expect(os.str() == expected, "molden::Export: the file of a small case");
        std::ostringstream parts;
        xport.write_prologue(parts);
        xport.write_atoms(parts);
        xport.write_basis(parts);
        xport.write_lcao(parts);
        expect(parts.str() == expected && close(xport.bohr_to_angstrom(), 0.529177210903),
               "molden::Export: write_prologue/atoms/basis/lcao, bohr_to_angstrom()");
        // defaults: energies 0, symmetry "A", spin Alpha
        const libint2::molden::Export plain(atoms, shells, C, occupancies);
        std::ostringstream os2;
        plain.write_lcao(os2);
        expect(os2.str().rfind("[MO]\n   Sym= A\n   Ene=     0.0000000000\n  Spin= Alpha\n", 0) == 0,
               "molden::Export: default energies, labels and spins");
        // Molden's conventions: d (and f, g) shells all Cartesian or all
        // solid harmonics, nothing beyond g
        std::vector<libint2::Shell> mixed = shells;
        mixed.push_back(libint2::Shell{{0.7}, {{2, false, {1.0}}}, O});
        const Eigen::MatrixXd C15 = Eigen::MatrixXd::Zero(15, 2);
        expect(throws<std::logic_error>([&] {
                   const libint2::molden::Export bad(atoms, mixed, C15, occupancies);
               }),
               "molden::Export: std::logic_error for d shells of both kinds");
        const std::vector<libint2::Shell> high{libint2::Shell{{0.7}, {{5, true, {1.0}}}, O}};
        const Eigen::MatrixXd C11 = Eigen::MatrixXd::Zero(11, 2);
        expect(throws<std::logic_error>([&] {
                   const libint2::molden::Export bad(atoms, high, C11, occupancies);
               }),
               "molden::Export: std::logic_error for h shells");

        // crystal orbitals: space group, operators, cell (lengths in
        // angstrom with the conversion factor given, angles in degrees)
        const std::array<Eigen::Vector3d, 3> cell{Eigen::Vector3d{10.0, 0.0, 0.0},
                                                  Eigen::Vector3d{0.0, 8.0, 0.0},
                                                  Eigen::Vector3d{0.0, 6.0, 6.0}};
        const libint2::molden::PBCExport crystal(atoms, cell, shells, C, occupancies, 3, energies,
                                                 labels, spins, 0.5);
        std::ostringstream cs;
        crystal.write_space_group(cs);
        crystal.write_operators(cs);
        crystal.write_cell_axes(cs);
        const std::string cell_text =
            "[SpaceGroup] (Number)\n3\n[Operators]\nx, y, z\n[Cell]\n"
            "           5           4     4.24264          45          90          90\n";
        if (cs.str() != cell_text) std::printf("%s", cs.str().c_str());
        expect(cs.str() == cell_text, "molden::PBCExport: [SpaceGroup], [Operators], [Cell]");
    }
#else
    std::printf("  (Eigen not found: pivoted_cholesky.h, diis.h, soad_fock.h, dfbs_generator.h and "
                "lcao/molden.h are not checked)\n");
#endif
}

}  // namespace libint2_api_test
