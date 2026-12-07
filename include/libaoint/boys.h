// SPDX-License-Identifier: Apache-2.0
//
// The Boys function
//     F_m(T) = int_0^1 t^(2m) exp(-T t^2) dt
// and the core integrals of the other two-body kernels, for client code,
// with the evaluator classes of libint2/boys.h.
//
// The four Boys evaluators return the same values, computed to the accuracy
// of double (a few units in the last place, relative to F_m(T), for every
// T >= 0 and m <= 128).  They are meant for correctness, not speed:
// libint2's FmEval_Chebyshev7 and FmEval_Taylor interpolate in tables,
// these evaluate a series or a recursion on every call.  Engine does not
// use them.
//
// Core integrals.  For two spherical Gaussian charge distributions with
// exponents p and q at distance R, rho = p q / (p + q) and T = rho R^2,
//     int int exp(-p r1P^2) exp(-q r2Q^2) g(r12) = 2 pi^(5/2) / (p q sqrt(p + q)) G_0(rho, T)
// and G_m = (-d/dT)^m G_0; for g = 1/r, G_m = F_m.  TennoGmEval (Yukawa and
// Slater kernels), GaussianGmEval (Gaussian geminals) and GenericGmEval with
// the evaluators of os_core_ints (delta function, r12, attenuated Coulomb)
// return G_m, m <= 128, from the formulas of the integral engine's general
// path, to a relative accuracy of about 1e-13 (Slater: 1e-11).
//
// One difference from libint2 2.13.1: os_core_ints::r12_xx_K_gm_eval returns
// the core integrals of r12 as defined above; libint2's are larger by the
// factor rho (and so are its Operator::r12 integrals).

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace libaoint {

namespace detail {

/// Largest m of boys_function().
inline constexpr int boys_max_m = 128;

/// F[m] = F_m(T) for m = 0..mmax.
/// @throw std::invalid_argument unless T >= 0 and 0 <= mmax <= boys_max_m
void boys_function(long double T, int mmax, long double* F);

// Core integrals G[m] = G_m(rho, T), m = 0..mmax, of the kernels
//   exp(-zeta r) / r                              (yukawa)
//   exp(-zeta r)                                  (slater)
//   r^k sum_i coefficients[i] exp(-exponents[i] r^2), k = -1, 0, 2  (geminal)
//   delta(r), r, (lambda erf(omega r) + sigma erfc(omega r)) / r.
// @throw std::invalid_argument unless rho > 0, T >= 0, 0 <= mmax <=
//        boys_max_m and the parameters of the kernel are not negative
void yukawa_core_integrals(double zeta, double rho, double T, int mmax, double* G);
void slater_core_integrals(double zeta, double rho, double T, int mmax, double* G);
void geminal_core_integrals(int k, std::size_t n, const double* exponents,
                            const double* coefficients, double rho, double T, int mmax,
                            double* G);
void delta_core_integrals(double rho, double T, int mmax, double* G);
void r12_core_integrals(double rho, double T, int mmax, double* G);
void erfx_coulomb_core_integrals(double omega, double lambda, double sigma, double rho, double T,
                                 int mmax, double* G);

// exp(-zeta r) as a sum of Gaussians (exponent, coefficient), in error by
// less than about eps for every r >= lo: a quadrature of its integral
// representation.
std::vector<std::pair<double, double>> slater_as_gaussians(double zeta, double lo, double hi,
                                                           double eps);

// The n Gaussians (exponent, coefficient), by increasing exponent, that
// minimize sum_k w(x_k) [sum_i c_i exp(-a_i x_k^2) + exp(-zeta x_k) / zeta]^2,
// w(x) = exp(-0.005 x^6), over npts equidistant points x_k of [xmin, xmax].
// @throw std::runtime_error if the minimization does not converge
void fit_slater_least_squares(unsigned int n, double zeta, double xmin, double xmax,
                              unsigned int npts, std::pair<double, double>* geminal);

template <typename Real>
void boys_function_as(Real* Fm, Real T, int mmax)
{
    static_assert(std::is_floating_point<Real>::value,
                  "the Boys function evaluators need a built-in floating-point type");
    long double F[boys_max_m + 1];
    boys_function(static_cast<long double>(T), mmax, F);
    for (int m = 0; m <= mmax; ++m) Fm[m] = static_cast<Real>(F[m]);
}

template <typename Real, typename Fn>
void eval_core_as(Real* Gm, int mmax, Fn&& fn)
{
    static_assert(std::is_floating_point<Real>::value,
                  "the core-integral evaluators need a built-in floating-point type");
    if constexpr (std::is_same_v<Real, double>) {
        fn(Gm);
    } else {
        if (mmax < 0 || mmax > boys_max_m) {
            throw std::invalid_argument("libaoint: need 0 <= mmax <= 128");
        }
        double G[boys_max_m + 1];
        fn(G);
        for (int m = 0; m <= mmax; ++m) Gm[m] = static_cast<Real>(G[m]);
    }
}

// one shared evaluator per class, replaced when a larger m_max is asked for
template <typename Evaluator, typename... Args>
std::shared_ptr<const Evaluator> shared_boys_evaluator(int m_max, Args... args)
{
    if (m_max < 0 || m_max > boys_max_m) {
        throw std::invalid_argument("libaoint: need 0 <= m_max <= 128");
    }
    static std::mutex mutex;
    static std::shared_ptr<const Evaluator> evaluator;
    const std::lock_guard<std::mutex> lock(mutex);
    if (!evaluator || evaluator->max_m() < m_max) {
        evaluator = std::make_shared<const Evaluator>(m_max, args...);
    }
    return evaluator;
}

}  // namespace detail

/// Computes F_m(T) one value or one array at a time.
template <typename Real>
struct FmEval_Reference {
    static std::shared_ptr<const FmEval_Reference> instance(int /* mmax */, Real /* precision */)
    {
        static const auto shared = std::make_shared<const FmEval_Reference>();
        return shared;
    }

    /// F_m(T)
    static Real eval(Real T, std::size_t m)
    {
        if (m > static_cast<std::size_t>(detail::boys_max_m)) {
            throw std::invalid_argument("libaoint::FmEval_Reference: need m <= 128");
        }
        Real F[detail::boys_max_m + 1];
        detail::boys_function_as(F, T, static_cast<int>(m));
        return F[m];
    }

    /// Fm[m] = F_m(T), m = 0..mmax
    static void eval(Real* Fm, Real T, std::size_t mmax)
    {
        if (mmax > static_cast<std::size_t>(detail::boys_max_m)) {
            throw std::invalid_argument("libaoint::FmEval_Reference: need mmax <= 128");
        }
        detail::boys_function_as(Fm, T, static_cast<int>(mmax));
    }
};

/// Same values as FmEval_Reference.
template <typename Real>
struct FmEval_Reference2 {
    static std::shared_ptr<const FmEval_Reference2> instance(int /* mmax */, Real /* precision */)
    {
        static const auto shared = std::make_shared<const FmEval_Reference2>();
        return shared;
    }

    /// Fm[m] = F_m(t), m = 0..mmax
    static void eval(Real* Fm, Real t, std::size_t mmax)
    {
        if (mmax > static_cast<std::size_t>(detail::boys_max_m)) {
            throw std::invalid_argument("libaoint::FmEval_Reference2: need mmax <= 128");
        }
        detail::boys_function_as(Fm, t, static_cast<int>(mmax));
    }
};

/// Evaluator for m <= m_max, with the interface of libint2's Chebyshev
/// interpolation.
template <typename Real = double>
class FmEval_Chebyshev7 {
public:
    /// @param m_max     largest m that eval() will be asked for
    /// @param precision accepted for compatibility; the values always have
    ///                  the accuracy of double
    /// @throw std::invalid_argument unless 0 <= m_max <= 128
    FmEval_Chebyshev7(int m_max, double /* precision */ = std::numeric_limits<double>::epsilon())
        : mmax_(m_max)
    {
        if (m_max < 0 || m_max > detail::boys_max_m) {
            throw std::invalid_argument("libaoint::FmEval_Chebyshev7: need 0 <= m_max <= 128");
        }
    }

    /// A shared evaluator good for m <= m_max.
    static std::shared_ptr<const FmEval_Chebyshev7> instance(int m_max, double = 0.0)
    {
        return detail::shared_boys_evaluator<FmEval_Chebyshev7>(m_max);
    }

    /// Largest m this evaluator accepts.
    int max_m() const { return mmax_; }

    /// Fm[m] = F_m(x), m = 0..m_max; m_max must not exceed max_m().
    void eval(Real* Fm, Real x, int m_max) const { detail::boys_function_as(Fm, x, m_max); }

private:
    int mmax_;
};

/// Evaluator for m <= mmax, with the interface of libint2's Taylor
/// interpolation.
template <typename Real = double, int INTERPOLATION_ORDER = 7>
class FmEval_Taylor {
public:
    static constexpr int max_interp_order = 8;

    /// @param mmax      largest m that eval() will be asked for
    /// @param precision reported by precision(); the values always have the
    ///                  accuracy of double
    /// @throw std::invalid_argument unless mmax <= 128
    FmEval_Taylor(unsigned int mmax, Real precision = std::numeric_limits<Real>::epsilon())
        : mmax_(static_cast<int>(mmax)), precision_(precision)
    {
        if (mmax > static_cast<unsigned int>(detail::boys_max_m)) {
            throw std::invalid_argument("libaoint::FmEval_Taylor: need mmax <= 128");
        }
    }

    /// A shared evaluator good for m <= mmax.
    static std::shared_ptr<const FmEval_Taylor> instance(
        unsigned int mmax, Real precision = std::numeric_limits<Real>::epsilon())
    {
        if (mmax > static_cast<unsigned int>(detail::boys_max_m)) {
            throw std::invalid_argument("libaoint::FmEval_Taylor: need mmax <= 128");
        }
        return detail::shared_boys_evaluator<FmEval_Taylor>(static_cast<int>(mmax), precision);
    }

    /// Largest m this evaluator accepts.
    int max_m() const { return mmax_; }
    /// The precision given to the constructor.
    Real precision() const { return precision_; }

    /// Fm[m] = F_m(T), m = 0..mmax; mmax must not exceed max_m().
    void eval(Real* Fm, Real T, int mmax) const { detail::boys_function_as(Fm, T, mmax); }

private:
    int mmax_;
    Real precision_;
};

// ---------------------------------------------------------------------------
// Core integrals of other kernels
// ---------------------------------------------------------------------------

/// Core integrals of the Yukawa kernel exp(-zeta r)/r and of the Slater
/// kernel exp(-zeta r).  With U = zeta^2 / (4 rho) and
///     G_m(T, U) = int_0^1 t^(2m) exp(-T t^2 + U (1 - 1/t^2)) dt,
/// the Yukawa core integrals are G_m(T, U) and those of the Slater kernel
/// (zeta / (2 rho)) (G_(m-1)(T, U) - G_m(T, U)).
/// Only Real = double (as in libint2).
template <typename Real = double>
struct TennoGmEval {
    static_assert(std::is_same<Real, double>::value,
                  "TennoGmEval only supports double as the real type");

    /// @param mmax      largest m that will be asked for
    /// @param precision reported by precision(); the values always have the
    ///                  accuracy described at the top of this file
    /// @throw std::invalid_argument if mmax > 128 (libint2: 36), or if
    ///        precision is below 1.4e-14
    TennoGmEval(unsigned int mmax, Real precision = Real(1.4e-14))
        : mmax_(mmax), precision_(precision)
    {
        if (mmax > static_cast<unsigned int>(detail::boys_max_m)) {
            throw std::invalid_argument("libaoint::TennoGmEval: need mmax <= 128");
        }
        if (precision < Real(1.4e-14)) {
            throw std::invalid_argument(
                "libaoint::TennoGmEval does not support precision smaller than 1.4e-14");
        }
    }

    /// A shared evaluator good for m <= m_max.
    static std::shared_ptr<const TennoGmEval> instance(int m_max, double = 0)
    {
        if (m_max < 0 || m_max > detail::boys_max_m) {
            throw std::invalid_argument("libaoint::TennoGmEval: need 0 <= m_max <= 128");
        }
        static std::mutex mutex;
        static std::shared_ptr<const TennoGmEval> evaluator;
        const std::lock_guard<std::mutex> lock(mutex);
        if (!evaluator || evaluator->max_m() < static_cast<unsigned int>(m_max)) {
            evaluator = std::make_shared<const TennoGmEval>(static_cast<unsigned int>(m_max));
        }
        return evaluator;
    }

    unsigned int max_m() const { return mmax_; }
    Real precision() const { return precision_; }

    /// Gm[m] = G_m(T, U), m = 0..mmax, U = zeta^2 one_over_rho / 4: the core
    /// integrals of exp(-zeta r)/r.  zeta = 0 gives the Boys function.
    void eval_yukawa(Real* Gm, Real one_over_rho, Real T, std::size_t mmax, Real zeta) const
    {
        if (mmax > static_cast<std::size_t>(detail::boys_max_m)) {
            throw std::invalid_argument("libaoint::TennoGmEval: need mmax <= 128");
        }
        detail::yukawa_core_integrals(zeta, 1.0 / one_over_rho, T, static_cast<int>(mmax), Gm);
    }

    /// Gm[m] = (zeta one_over_rho / 2) (G_(m-1)(T, U) - G_m(T, U)), m =
    /// 0..mmax: the core integrals of exp(-zeta r).
    void eval_slater(Real* Gm, Real one_over_rho, Real T, std::size_t mmax, Real zeta) const
    {
        if (mmax > static_cast<std::size_t>(detail::boys_max_m)) {
            throw std::invalid_argument("libaoint::TennoGmEval: need mmax <= 128");
        }
        detail::slater_core_integrals(zeta, 1.0 / one_over_rho, T, static_cast<int>(mmax), Gm);
    }

    /// exp(-zeta r) as a sum of Gaussians, coefficient * exp(-exponent r^2),
    /// returned as pairs (exponent, coefficient) by increasing exponent.
    /// @param lo   the smallest r to be represented
    /// @param hi   the largest r to be represented
    /// @param eps  the absolute error allowed for lo <= r <= hi
    /// The number of Gaussians follows from the arguments (about 100 for the
    /// defaults); they are not the ones libint2 returns, which come from a
    /// different quadrature of the same accuracy.
    static std::vector<std::pair<double, double>> fit_slater(double zeta, double lo = 1e-5,
                                                             double hi = 5, double eps = 1e-12)
    {
        return detail::slater_as_gaussians(zeta, lo, hi, eps);
    }

private:
    unsigned int mmax_;
    Real precision_;
};

namespace detail {

/// Per-thread scratch of a core-integral evaluator.  The evaluators here
/// need none; the class exists so that code written for libint2, which
/// passes such an object to GaussianGmEval<Real, -1>::eval(), compiles.
template <typename CoreEval>
struct CoreEvalScratch {
    CoreEvalScratch(const CoreEvalScratch&) = default;
    CoreEvalScratch(CoreEvalScratch&&) = default;
    explicit CoreEvalScratch(int) {}
};

}  // namespace detail

/// Core integrals of a contracted Gaussian geminal times a power of r12,
///     g(r12) = r12^k sum_i c_i exp(-a_i r12^2),   k = -1, 0 or 2.
template <typename Real, int k>
struct GaussianGmEval {
    static_assert(k == -1 || k == 0 || k == 2, "GaussianGmEval: k must be -1, 0 or 2");

    /// @param mmax      largest m that will be asked for
    /// @param precision reported by precision()
    /// @throw std::invalid_argument unless 0 <= mmax <= 128
    GaussianGmEval(int mmax, Real precision) : mmax_(mmax), precision_(precision)
    {
        if (mmax < 0 || mmax > detail::boys_max_m) {
            throw std::invalid_argument("libaoint::GaussianGmEval: need 0 <= mmax <= 128");
        }
    }

    /// A shared evaluator good for m <= mmax and the given precision.
    static std::shared_ptr<GaussianGmEval> instance(
        unsigned int mmax, Real precision = std::numeric_limits<Real>::epsilon())
    {
        if (mmax > static_cast<unsigned int>(detail::boys_max_m)) {
            throw std::invalid_argument("libaoint::GaussianGmEval: need mmax <= 128");
        }
        static std::mutex mutex;
        static std::shared_ptr<GaussianGmEval> evaluator;
        const std::lock_guard<std::mutex> lock(mutex);
        if (!evaluator || evaluator->max_m() < static_cast<int>(mmax) ||
            evaluator->precision() > precision) {
            evaluator = std::make_shared<GaussianGmEval>(static_cast<int>(mmax), precision);
        }
        return evaluator;
    }

    int max_m() const { return mmax_; }
    Real precision() const { return precision_; }

    /// Gm[m] = G_m(rho, T), m = 0..mmax.
    /// @param geminal  pairs (exponent a_i, coefficient c_i)
    /// @param scr      accepted for compatibility, not used
    template <typename AnyReal>
    void eval(Real* Gm, Real rho, Real T, std::size_t mmax,
              const std::vector<std::pair<AnyReal, AnyReal>>& geminal, void* /* scr */ = 0) const
    {
        if (mmax > static_cast<std::size_t>(detail::boys_max_m)) {
            throw std::invalid_argument("libaoint::GaussianGmEval: need mmax <= 128");
        }
        const std::size_t n = geminal.size();
        constexpr std::size_t kStackTerms = 32;
        double param_stk[2 * kStackTerms];
        std::vector<double> param_heap;
        double* parameters = param_stk;
        if (n > kStackTerms) {
            param_heap.resize(2 * n);
            parameters = param_heap.data();
        }
        for (std::size_t i = 0; i < n; ++i) {
            parameters[i] = static_cast<double>(geminal[i].first);
            parameters[n + i] = static_cast<double>(geminal[i].second);
        }
        const int mmax_i = static_cast<int>(mmax);
        detail::eval_core_as(Gm, mmax_i, [&](double* G) {
            detail::geminal_core_integrals(k, n, parameters, parameters + n,
                                           static_cast<double>(rho), static_cast<double>(T),
                                           mmax_i, G);
        });
    }

private:
    int mmax_;
    Real precision_;
};

/// Core integrals from a function object GmEvalFunction: a class with the
/// member type value_type, a constructor (mmax, precision) and
/// operator()(Gm, rho, T, mmax, extra arguments...), like the evaluators of
/// os_core_ints.
template <typename GmEvalFunction>
struct GenericGmEval {
    typedef typename GmEvalFunction::value_type Real;

    GenericGmEval(int mmax, Real precision)
        : function_(static_cast<unsigned int>(mmax), precision), mmax_(mmax), precision_(precision)
    {
        if (mmax < 0 || mmax > detail::boys_max_m) {
            throw std::invalid_argument("libaoint::GenericGmEval: need 0 <= mmax <= 128");
        }
    }

    static std::shared_ptr<const GenericGmEval> instance(
        int mmax, Real precision = std::numeric_limits<Real>::epsilon())
    {
        return std::make_shared<const GenericGmEval>(mmax, precision);
    }

    /// Gm[m] = G_m(rho, T), m = 0..mmax; `args` are the parameters of the
    /// kernel.  The function object is copied for the call, so concurrent
    /// calls do not share its state.
    template <typename AnyReal, typename... ExtraArgs>
    void eval(AnyReal* Gm, AnyReal rho, AnyReal T, int mmax, ExtraArgs... args) const
    {
        GmEvalFunction function(function_);
        function(Gm, rho, T, mmax, args...);
    }

    int max_m() const { return mmax_; }
    Real precision() const { return precision_; }

private:
    GmEvalFunction function_;
    int mmax_;
    Real precision_;
};

/// Function objects for GenericGmEval.
namespace os_core_ints {

/// The delta function delta(r12): G_m = rho / (2 pi) exp(-T).
template <typename Real>
struct delta_gm_eval {
    typedef Real value_type;

    delta_gm_eval(unsigned int, Real) {}
    void operator()(Real* Gm, Real rho, Real T, int mmax) const
    {
        detail::eval_core_as(Gm, mmax, [&](double* G) {
            detail::delta_core_integrals(static_cast<double>(rho), static_cast<double>(T), mmax,
                                         G);
        });
    }
};

/// r12^K; only K = 1.  (K = -1 is the Boys function.)
template <typename Real, int K>
struct r12_xx_K_gm_eval;

template <typename Real>
struct r12_xx_K_gm_eval<Real, 1> {
    typedef Real value_type;

    r12_xx_K_gm_eval(unsigned int, Real) {}
    /// See the top of this file for the factor rho between these values and
    /// libint2's.
    void operator()(Real* Gm, Real rho, Real T, int mmax) const
    {
        detail::eval_core_as(Gm, mmax, [&](double* G) {
            detail::r12_core_integrals(static_cast<double>(rho), static_cast<double>(T), mmax, G);
        });
    }
};

/// erf(omega r12) / r12; omega = 0 gives zeros.
template <typename Real>
struct erf_coulomb_gm_eval {
    typedef Real value_type;

    erf_coulomb_gm_eval(unsigned int, Real) {}
    void operator()(Real* Gm, Real rho, Real T, int mmax, Real omega) const
    {
        detail::eval_core_as(Gm, mmax, [&](double* G) {
            detail::erfx_coulomb_core_integrals(static_cast<double>(omega), 1.0, 0.0,
                                                static_cast<double>(rho), static_cast<double>(T),
                                                mmax, G);
        });
    }
};

/// (lambda erf(omega r12) + sigma erfc(omega r12)) / r12.
template <typename Real>
struct erfx_coulomb_gm_eval {
    typedef Real value_type;

    erfx_coulomb_gm_eval(unsigned int, Real) {}
    void operator()(Real* Gm, Real rho, Real T, int mmax, Real omega, Real lambda, Real sigma) const
    {
        detail::eval_core_as(Gm, mmax, [&](double* G) {
            detail::erfx_coulomb_core_integrals(
                static_cast<double>(omega), static_cast<double>(lambda),
                static_cast<double>(sigma), static_cast<double>(rho), static_cast<double>(T),
                mmax, G);
        });
    }
};

}  // namespace os_core_ints

/// Least-squares fit of the Slater geminal by n Gaussians:
///     -exp(-zeta r) / zeta ~ sum_i c_i exp(-a_i r^2),
/// minimizing the squared error weighted by exp(-0.005 r^6) on `npts`
/// equidistant points of [xmin, xmax].
/// @param[out] geminal  the n pairs (a_i, c_i), by increasing exponent
/// libint2 provides this function only when HAVE_LAPACK is set, and needs
/// `geminal` to have n elements on entry; here neither matters.
/// @throw std::runtime_error if the minimization does not converge
template <typename Real>
void stg_ng_fit(unsigned int n, Real zeta, std::vector<std::pair<Real, Real>>& geminal,
                Real xmin = 0.0, Real xmax = 10.0, unsigned int npts = 1001)
{
    if (n == 0) {
        geminal.clear();
        return;
    }
    if (n > 1024u || static_cast<std::uint64_t>(npts) < 2ULL * static_cast<std::uint64_t>(n)) {
        throw std::invalid_argument(
            "libaoint: stg_ng_fit needs n <= 1024 and at least 2 n grid points");
    }
    std::vector<std::pair<double, double>> fit(n);
    detail::fit_slater_least_squares(n, static_cast<double>(zeta), static_cast<double>(xmin),
                                     static_cast<double>(xmax), npts, fit.data());
    geminal.resize(n);
    for (unsigned int i = 0; i < n; ++i) {
        geminal[i] = std::make_pair(static_cast<Real>(fit[i].first),
                                    static_cast<Real>(fit[i].second));
    }
}

}  // namespace libaoint
