// SPDX-License-Identifier: Apache-2.0
//
// The Boys function
//     F_m(T) = int_0^1 t^(2m) exp(-T t^2) dt,
// for client code, with the evaluator classes of libint2/boys.h.
//
// All four evaluators return the same values, computed to the accuracy of
// double (a few units in the last place, relative to F_m(T), for every
// T >= 0 and m <= 128).  They are meant for correctness, not speed:
// libint2's FmEval_Chebyshev7 and FmEval_Taylor interpolate in tables,
// these evaluate a series or a recursion on every call.  Engine does not
// use them.

#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace gtoint {

namespace detail {

/// Largest m of boys_function().
inline constexpr int boys_max_m = 128;

/// F[m] = F_m(T) for m = 0..mmax.
/// @throw std::invalid_argument unless T >= 0 and 0 <= mmax <= boys_max_m
void boys_function(long double T, int mmax, long double* F);

template <typename Real>
void boys_function_as(Real* Fm, Real T, int mmax)
{
    static_assert(std::is_floating_point<Real>::value,
                  "the Boys function evaluators need a built-in floating-point type");
    long double F[boys_max_m + 1];
    boys_function(static_cast<long double>(T), mmax, F);
    for (int m = 0; m <= mmax; ++m) Fm[m] = static_cast<Real>(F[m]);
}

// one shared evaluator per class, replaced when a larger m_max is asked for
template <typename Evaluator, typename... Args>
std::shared_ptr<const Evaluator> shared_boys_evaluator(int m_max, Args... args)
{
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
        std::vector<Real> F(m + 1);
        detail::boys_function_as(F.data(), T, static_cast<int>(m));
        return F[m];
    }

    /// Fm[m] = F_m(T), m = 0..mmax
    static void eval(Real* Fm, Real T, std::size_t mmax)
    {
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
            throw std::invalid_argument("gtoint::FmEval_Chebyshev7: need 0 <= m_max <= 128");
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
            throw std::invalid_argument("gtoint::FmEval_Taylor: need mmax <= 128");
        }
    }

    /// A shared evaluator good for m <= mmax.
    static std::shared_ptr<const FmEval_Taylor> instance(
        unsigned int mmax, Real precision = std::numeric_limits<Real>::epsilon())
    {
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

}  // namespace gtoint
