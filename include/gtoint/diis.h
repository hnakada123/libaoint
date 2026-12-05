// SPDX-License-Identifier: Apache-2.0
//
// DIIS ("direct inversion in the iterative subspace") extrapolation, P. Pulay,
// Chem. Phys. Lett. 73, 393 (1980).  Same interface as libint2's
// <libint2/diis.h>; needs Eigen.
//
// An iterative solver of f(x) = 0 produces guesses x_i with errors
// e_i = f(x_i).  DIIS replaces the latest guess by the combination
//     x = sum_k c_k x_k,   sum_k c_k = 1,
// of the retained guesses whose combined error sum_k c_k e_k has the
// smallest norm: the c_k solve the linear system
//     | 0   -1  | | lambda |   | -1 |
//     | -1   B  | |   c    | = |  0 |,     B_kl = <e_k | e_l>.

#pragma once

#include <Eigen/Core>
#include <Eigen/QR>

#include <cmath>
#include <cstddef>
#include <deque>
#include <limits>

namespace gtoint {

namespace diis {

/// Describes the type D of the extrapolated quantity: traits<D>::element_type
/// is its scalar type.  Together with dot_product(), zero() and axpy() for D
/// this is what DIIS<D> needs; all four are provided for Eigen matrices.
template <typename D>
struct traits;

template <typename Scalar, int Rows, int Cols, int Options, int MaxRows, int MaxCols>
struct traits<Eigen::Matrix<Scalar, Rows, Cols, Options, MaxRows, MaxCols>> {
    typedef Eigen::Matrix<Scalar, Rows, Cols, Options, MaxRows, MaxCols> D;
    typedef typename D::Scalar element_type;
};

/// sum of the products of corresponding elements
template <typename Scalar, int Rows, int Cols, int Options, int MaxRows, int MaxCols>
Scalar dot_product(const Eigen::Matrix<Scalar, Rows, Cols, Options, MaxRows, MaxCols>& d1,
                   const Eigen::Matrix<Scalar, Rows, Cols, Options, MaxRows, MaxCols>& d2)
{
    return d1.cwiseProduct(d2).sum();
}

template <typename Scalar, int Rows, int Cols, int Options, int MaxRows, int MaxCols>
void zero(Eigen::Matrix<Scalar, Rows, Cols, Options, MaxRows, MaxCols>& d)
{
    d.setZero(d.rows(), d.cols());
}

/// y += a x
template <typename Scalar, int Rows, int Cols, int Options, int MaxRows, int MaxCols,
          typename Factor>
void axpy(Eigen::Matrix<Scalar, Rows, Cols, Options, MaxRows, MaxCols>& y, Factor a,
          const Eigen::Matrix<Scalar, Rows, Cols, Options, MaxRows, MaxCols>& x)
{
    y += a * x;
}

}  // namespace diis

/// @tparam D the type of x and of the error
template <typename D>
class DIIS {
public:
    typedef typename diis::traits<D>::element_type value_type;

    /// @param strt     the number of calls of extrapolate() before the
    ///                 extrapolation starts (the data of those calls are
    ///                 retained)
    /// @param ndi      the largest number of (x, error) pairs to retain
    /// @param dmp      damping: the diagonal of B is multiplied by 1 + dmp
    /// @param ngr      call number i (counted from 1) extrapolates if
    ///                 i > strt and (i - strt) mod ngr < ngrdiis: with the
    ///                 defaults, every call after the first `strt`
    /// @param ngrdiis  see `ngr`
    /// @param mf       mixing fraction f in [0, 1]: from the second call on,
    ///                 the retained guesses enter as (1 - f) x_k + f x'_k,
    ///                 with x'_k the result of the extrapolation of call k
    DIIS(unsigned int strt = 1, unsigned int ndi = 5, value_type dmp = 0, unsigned int ngr = 1,
         unsigned int ngrdiis = 1, value_type mf = 0)
        : start(strt),
          ndiis(ndi == 0 ? 1 : ndi),
          iter(0),
          ngroup(ngr == 0 ? 1 : ngr),
          ngroupdiis(ngrdiis),
          damping_factor(dmp),
          mixing_fraction(mf)
    {
    }
    ~DIIS() = default;

    /// @param[in,out] x      the latest guess; replaced by the extrapolated one
    /// @param[in,out] error  the latest error; replaced by the extrapolated
    ///                       error sum_k c_k e_k if `extrapolate_error`,
    ///                       unchanged otherwise.  (libint2 2.13.1 returns the
    ///                       latest error plus that sum for Eigen matrices.)
    void extrapolate(D& x, D& error, bool extrapolate_error = false)
    {
        using namespace ::gtoint::diis;
        ++iter;
        const bool do_mixing = mixing_fraction != value_type(0);
        // make room: the oldest pair goes
        if (errors_.size() == ndiis) {
            errors_.pop_front();
            x_.pop_front();
            if (!x_extrap_.empty()) x_extrap_.pop_front();
            const Eigen::Index n = B_.rows();
            EigenMatrixX shifted = B_.bottomRightCorner(n - 1, n - 1);
            B_ = shifted;
        }
        errors_.push_back(error);
        x_.push_back(x);
        const Eigen::Index nvec = static_cast<Eigen::Index>(errors_.size());
        // B gains a row and a column
        {
            EigenMatrixX grown = EigenMatrixX::Zero(nvec, nvec);
            grown.topLeftCorner(nvec - 1, nvec - 1) = B_;
            for (Eigen::Index i = 0; i < nvec; ++i) {
                const value_type bij = dot_product(errors_[static_cast<std::size_t>(i)],
                                                   errors_[static_cast<std::size_t>(nvec - 1)]);
                grown(i, nvec - 1) = bij;
                grown(nvec - 1, i) = bij;
            }
            B_ = grown;
        }

        const bool extrapolating = iter > start && ((iter - start) % ngroup) < ngroupdiis;
        if (extrapolating) {
            // use as many of the latest pairs as give a well-conditioned system
            EigenVectorX c;
            Eigen::Index first = 0;
            for (;; ++first) {
                const Eigen::Index n = nvec - first;
                EigenMatrixX A = EigenMatrixX::Zero(n + 1, n + 1);
                EigenVectorX rhs = EigenVectorX::Zero(n + 1);
                rhs(0) = value_type(-1);
                // scaled so that the largest diagonal element of B is 1
                value_type norm = value_type(1);
                {
                    using std::abs;
                    auto largest = abs(B_(first, first));
                    for (Eigen::Index i = first + 1; i < nvec; ++i) {
                        if (abs(B_(i, i)) > largest) largest = abs(B_(i, i));
                    }
                    if (largest > std::numeric_limits<decltype(largest)>::min()) {
                        norm = value_type(1) / value_type(largest);
                    }
                }
                for (Eigen::Index i = 0; i < n; ++i) {
                    A(0, i + 1) = value_type(-1);
                    A(i + 1, 0) = value_type(-1);
                    for (Eigen::Index j = 0; j < n; ++j) {
                        A(i + 1, j + 1) = B_(first + i, first + j) * norm;
                    }
                    A(i + 1, i + 1) *= value_type(1) + damping_factor;
                }
                Eigen::ColPivHouseholderQR<EigenMatrixX> qr(A);
                if (n == 1 || qr.absDeterminant() > 1e-12) {
                    c = qr.solve(rhs).tail(n);
                    break;
                }
            }
            D result;
            zero_like(result, x);
            for (Eigen::Index k = first; k < nvec; ++k) {
                const auto kk = static_cast<std::size_t>(k);
                const value_type ck = c(k - first);
                if (do_mixing && iter > 1 && kk < x_extrap_.size()) {
                    axpy(result, ck * (value_type(1) - mixing_fraction), x_[kk]);
                    axpy(result, ck * mixing_fraction, x_extrap_[kk]);
                } else {
                    axpy(result, ck, x_[kk]);
                }
            }
            x = result;
            if (extrapolate_error) {
                D combined;
                zero_like(combined, error);
                for (Eigen::Index k = first; k < nvec; ++k) {
                    axpy(combined, c(k - first), errors_[static_cast<std::size_t>(k)]);
                }
                error = combined;
            }
        }
        // what this call returned, for the mixing of later calls
        if (do_mixing) x_extrap_.push_back(x);
    }

    /// Ends the waiting for call number `strt`: the call of extrapolate()
    /// after the next one extrapolates (as with libint2).
    void start_extrapolation()
    {
        if (start > iter) start = iter + 1;
    }

    /// Restarts the count of calls: extrapolation pauses until call number
    /// `strt` + 1 again.  The retained pairs are kept, and `data` is accepted
    /// for compatibility and not used -- both as libint2 behaves.
    void reinitialize(const D* data = 0)
    {
        (void)data;
        iter = 0;
    }

private:
    typedef Eigen::Matrix<value_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> EigenMatrixX;
    typedef Eigen::Matrix<value_type, Eigen::Dynamic, 1> EigenVectorX;

    // `target` becomes a zero of the shape of `like`
    static void zero_like(D& target, const D& like)
    {
        target = like;
        ::gtoint::diis::zero(target);
    }

    unsigned int start;
    unsigned int ndiis;
    unsigned int iter;
    unsigned int ngroup;
    unsigned int ngroupdiis;
    value_type damping_factor;
    value_type mixing_fraction;

    EigenMatrixX B_;           // B_kl = <e_k | e_l> of the retained errors
    std::deque<D> x_;          // retained guesses, oldest first
    std::deque<D> errors_;     // their errors
    std::deque<D> x_extrap_;   // what extrapolate() returned for them (mixing only)
};

}  // namespace gtoint
