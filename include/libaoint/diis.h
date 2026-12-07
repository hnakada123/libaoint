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
#include <Eigen/Eigenvalues>
#include <Eigen/QR>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <limits>
#include <vector>

namespace libaoint {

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

namespace detail {
struct default_ops {
    template <typename D>
    static auto dot(const D& a, const D& b)
    {
        using namespace ::libaoint::diis;
        return dot_product(a, b);
    }
    template <typename D>
    static void make_zero(D& target)
    {
        using namespace ::libaoint::diis;
        zero(target);
    }
    template <typename D, typename Factor>
    static void add_scaled(D& y, Factor a, const D& x)
    {
        using namespace ::libaoint::diis;
        axpy(y, a, x);
    }
};
}  // namespace detail

}  // namespace diis

/// @tparam D the type of x and of the error
template <typename D, typename Traits = diis::traits<D>,
          typename Ops = diis::detail::default_ops>
class DIIS {
public:
    typedef typename Traits::element_type value_type;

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
            if (nvec > 1) grown.topLeftCorner(nvec - 1, nvec - 1) = B_;
            for (Eigen::Index i = 0; i < nvec; ++i) {
                const value_type bij = Ops::dot(errors_[static_cast<std::size_t>(i)],
                                                errors_[static_cast<std::size_t>(nvec - 1)]);
                grown(i, nvec - 1) = bij;
                grown(nvec - 1, i) = bij;
            }
            B_ = grown;
        }

        const bool extrapolating = iter > start && ((iter - start) % ngroup) < ngroupdiis;
        if (extrapolating) {
            using std::abs;
            using std::isfinite;
            using std::sqrt;
            EigenVectorX c = EigenVectorX::Zero(nvec);
            if (nvec == 1) {
                c(0) = value_type(1);
            } else {
                // Eliminate c_piv = 1 - sum_{j != piv} c_j on the retained
                // error with smallest |B_kk| (preferring newer vectors on
                // ties) and equilibrate the reduced SPD Hessian so dynamic
                // ranges ||e_0|| / ||e_last|| >> 1e7 lose no precision and do
                // not trigger determinant underflow.
                Eigen::Index piv = nvec - 1;
                auto min_diag = abs(B_(piv, piv));
                for (Eigen::Index i = nvec - 1; i-- > 0;) {
                    if (abs(B_(i, i)) < min_diag) {
                        min_diag = abs(B_(i, i));
                        piv = i;
                    }
                }
                if (min_diag <= std::numeric_limits<decltype(min_diag)>::min()) {
                    c(piv) = value_type(1);
                } else {
                    const value_type eps_mach = std::numeric_limits<value_type>::epsilon();
                    const value_type dmp_scale = value_type(1) + damping_factor;
                    const value_type bt_pp = B_(piv, piv) * dmp_scale;

                    std::vector<Eigen::Index> valid_idx;
                    valid_idx.reserve(static_cast<std::size_t>(nvec - 1));
                    std::vector<value_type> d_norm;
                    d_norm.reserve(static_cast<std::size_t>(nvec - 1));

                    for (Eigen::Index j = 0; j < nvec; ++j) {
                        if (j == piv) continue;
                        const value_type bt_jj = B_(j, j) * dmp_scale;
                        const value_type g_jj = bt_jj - value_type(2) * B_(piv, j) + bt_pp;
                        const auto scale_ref = std::max(abs(bt_jj), abs(bt_pp));
                        if (g_jj > value_type(16) * eps_mach * eps_mach * value_type(scale_ref) &&
                            g_jj > std::numeric_limits<value_type>::min()) {
                            valid_idx.push_back(j);
                            d_norm.push_back(sqrt(g_jj));
                        }
                    }

                    const Eigen::Index mv = static_cast<Eigen::Index>(valid_idx.size());
                    if (mv == 0) {
                        c(piv) = value_type(1);
                    } else {
                        EigenMatrixX G_hat(mv, mv);
                        EigenVectorX g_hat(mv);
                        for (Eigen::Index a = 0; a < mv; ++a) {
                            const Eigen::Index j = valid_idx[static_cast<std::size_t>(a)];
                            const value_type da = d_norm[static_cast<std::size_t>(a)];
                            g_hat(a) = (bt_pp - B_(piv, j)) / da;
                            G_hat(a, a) = value_type(1);
                            for (Eigen::Index b = a + 1; b < mv; ++b) {
                                const Eigen::Index k = valid_idx[static_cast<std::size_t>(b)];
                                const value_type db = d_norm[static_cast<std::size_t>(b)];
                                const value_type g_jk = B_(j, k) - B_(piv, j) - B_(piv, k) + bt_pp;
                                G_hat(a, b) = G_hat(b, a) = g_jk / (da * db);
                            }
                        }

                        Eigen::SelfAdjointEigenSolver<EigenMatrixX> es(G_hat);
                        if (es.info() != Eigen::Success) {
                            c.setZero(nvec);
                            c(piv) = value_type(1);
                        } else {
                            const EigenVectorX evals = es.eigenvalues();
                            const EigenMatrixX& U = es.eigenvectors();
                            const value_type lmax = std::max(evals.maxCoeff(), value_type(1));
                            const value_type lmin = evals.minCoeff();
                            const EigenVectorX ut_g = U.transpose() * g_hat;
                            const value_type null_tol = value_type(64) * eps_mach * lmax;

                            auto eval_coeffs = [&](value_type ridge,
                                                   EigenVectorX& c_out) -> value_type {
                                c_out.setZero(nvec);
                                EigenVectorX gamma_hat = EigenVectorX::Zero(mv);
                                for (Eigen::Index p = 0; p < mv; ++p) {
                                    const value_type lp = evals(p);
                                    if (lp <= null_tol) continue;
                                    gamma_hat(p) = ut_g(p) / (lp + ridge);
                                }
                                const EigenVectorX gamma = U * gamma_hat;
                                value_type sum_other = value_type(0);
                                value_type l1_norm = value_type(0);
                                for (Eigen::Index a = 0; a < mv; ++a) {
                                    const Eigen::Index j = valid_idx[static_cast<std::size_t>(a)];
                                    const value_type cj =
                                        gamma(a) / d_norm[static_cast<std::size_t>(a)];
                                    c_out(j) = cj;
                                    sum_other += cj;
                                    l1_norm += abs(cj);
                                }
                                c_out(piv) = value_type(1) - sum_other;
                                l1_norm += abs(c_out(piv));
                                return l1_norm;
                            };

                            if (lmin > value_type(5000) * eps_mach * lmax) {
                                eval_coeffs(value_type(0), c);
                            } else {
                                const value_type max_coeff_gain = value_type(10);
                                value_type ridge = value_type(500) * eps_mach * lmax;
                                if (eval_coeffs(ridge, c) > max_coeff_gain) {
                                    value_type lo_r = ridge, hi_r = lmax * value_type(1e4);
                                    while (eval_coeffs(hi_r, c) > max_coeff_gain &&
                                           hi_r < lmax * value_type(1e12)) {
                                        hi_r *= value_type(10);
                                    }
                                    for (int bis = 0; bis < 24; ++bis) {
                                        const value_type mid = sqrt(lo_r * hi_r);
                                        if (eval_coeffs(mid, c) > max_coeff_gain) lo_r = mid;
                                        else hi_r = mid;
                                    }
                                    eval_coeffs(hi_r, c);
                                }
                            }

                            bool finite_ok = true;
                            for (Eigen::Index k = 0; k < nvec; ++k) {
                                if (!isfinite(c(k))) {
                                    finite_ok = false;
                                    break;
                                }
                            }
                            if (!finite_ok) {
                                c.setZero(nvec);
                                c(piv) = value_type(1);
                            }
                        }
                    }
                }
            }
            D result;
            zero_like(result, x);
            for (Eigen::Index k = 0; k < nvec; ++k) {
                const auto kk = static_cast<std::size_t>(k);
                const value_type ck = c(k);
                if (ck == value_type(0)) continue;
                if (do_mixing && iter > 1 && kk < x_extrap_.size()) {
                    Ops::add_scaled(result, ck * (value_type(1) - mixing_fraction), x_[kk]);
                    Ops::add_scaled(result, ck * mixing_fraction, x_extrap_[kk]);
                } else {
                    Ops::add_scaled(result, ck, x_[kk]);
                }
            }
            x = result;
            if (extrapolate_error) {
                D combined;
                zero_like(combined, error);
                for (Eigen::Index k = 0; k < nvec; ++k) {
                    Ops::add_scaled(combined, c(k), errors_[static_cast<std::size_t>(k)]);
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
        Ops::make_zero(target);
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

}  // namespace libaoint
