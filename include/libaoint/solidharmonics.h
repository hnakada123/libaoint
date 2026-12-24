// SPDX-License-Identifier: Apache-2.0
//
// Cartesian -> real solid harmonic transformations for client code, with the
// interface of libint2/solidharmonics.h.
//
// Conventions (those of Engine): Cartesian functions in CCA order (xx, xy,
// xz, yy, yz, zz, ...), all carrying the normalization factor of x^l; real
// solid harmonics with unit norm, ordered m = -l, ..., +l or, after
// set_solid_harmonics_ordering(SHGShellOrdering_Gaussian), m = 0, +1, -1,
// ..., +l, -l.  Shells with l <= 8 are supported.

#pragma once

#include "libaoint/initialize.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

namespace libaoint {

namespace detail {

/// Row-major (2l+1) x ncart(l) matrix C with
///     pure_m = sum_c C[m][c] * cart_c
/// in the conventions above; m > 0: Re[(x + i y)^m] Pi_l^m(z, r^2),
/// m = 0: Pi_l^0, m < 0: Im[(x + i y)^|m|] Pi_l^|m| (no Condon-Shortley
/// phase).
/// @throw std::out_of_range unless 0 <= l <= 8
const std::vector<double>& cart2pure(int l);

}  // namespace detail

namespace solidharmonics {

/// The coefficients of the Cartesian Gaussians in the real solid harmonic
/// Gaussians of one angular momentum: a (2l+1) x ncart(l) sparse matrix in
/// compressed-row form.  The rows follow solid_harmonics_ordering() as it
/// was when the object was initialized (row r belongs to m = r - l in the
/// standard ordering); the column indices of a row increase.
template <typename Real>
class SolidHarmonicsCoefficients {
public:
    typedef Real real_t;

    SolidHarmonicsCoefficients() = default;
    SolidHarmonicsCoefficients(unsigned char l) : l_(static_cast<int>(l)) { build(); }
    SolidHarmonicsCoefficients(const SolidHarmonicsCoefficients&) = default;
    SolidHarmonicsCoefficients(SolidHarmonicsCoefficients&&) = default;
    SolidHarmonicsCoefficients& operator=(const SolidHarmonicsCoefficients&) = default;
    SolidHarmonicsCoefficients& operator=(SolidHarmonicsCoefficients&&) = default;

    void init(unsigned char l)
    {
        l_ = static_cast<int>(l);
        build();
    }

    /// The shared, immutable coefficients of angular momentum l, in the
    /// currently selected solid_harmonics_ordering().
    static const SolidHarmonicsCoefficients& instance(unsigned int l)
    {
        if (l > max_l) {
            throw std::out_of_range("libaoint::solidharmonics: only l <= 8 is supported");
        }
        static const std::vector<SolidHarmonicsCoefficients> standard_all = make_table(true);
        static const std::vector<SolidHarmonicsCoefficients> gaussian_all = make_table(false);
        return ::libaoint::solid_harmonics_ordering() == SHGShellOrdering_Standard
                   ? standard_all[l]
                   : gaussian_all[l];
    }

    /// A new object for angular momentum l.
    static SolidHarmonicsCoefficients make_instance(unsigned int l)
    {
        if (l > max_l) {
            throw std::out_of_range("libaoint::solidharmonics: only l <= 8 is supported");
        }
        return SolidHarmonicsCoefficients(static_cast<unsigned char>(l));
    }

    /// The nonzero coefficients of row r ...
    const Real* row_values(std::size_t r) const
    {
        check_row(r);
        return nonzeros_.data() + row_begin_[r];
    }
    /// ... the Cartesian functions they multiply ...
    const unsigned int* row_idx(std::size_t r) const
    {
        check_row(r);
        return columns_.data() + row_begin_[r];
    }
    /// ... and their number.
    unsigned int nnz(std::size_t r) const
    {
        check_row(r);
        return row_begin_[r + 1] - row_begin_[r];
    }

    /// Coefficient of the Cartesian Gaussian x^lx y^ly z^lz in the real
    /// solid harmonic Gaussian (l, m); 0 unless lx + ly + lz == l.
    static Real coeff(int l, int m, int lx, int ly, int lz)
    {
        if (l < 0 || lx < 0 || ly < 0 || lz < 0) return Real(0);
        if (static_cast<unsigned int>(l) > max_l) {
            throw std::out_of_range("libaoint::solidharmonics: only 0 <= l <= 8 is supported");
        }
        if (lx > l || ly > l || lz > l || lx + ly + lz != l || m < -l || m > l) {
            return Real(0);
        }
        const int nc = (l + 1) * (l + 2) / 2;
        // position of (lx, ly, lz) in CCA order
        const int c = (l - lx) * (l - lx + 1) / 2 + lz;
        return static_cast<Real>(
            ::libaoint::detail::cart2pure(l)[static_cast<std::size_t>((m + l) * nc + c)]);
    }

private:
    static constexpr unsigned int max_l = 8;

    void check_row(std::size_t r) const
    {
        if (row_begin_.size() < 2 || r + 1 >= row_begin_.size()) {
            throw std::out_of_range("libaoint::solidharmonics: row index out of range");
        }
    }

    SolidHarmonicsCoefficients(int l, bool standard) : l_(l) { init_for_ordering(standard); }

    static std::vector<SolidHarmonicsCoefficients> make_table(bool standard)
    {
        std::vector<SolidHarmonicsCoefficients> v;
        v.reserve(max_l + 1);
        for (unsigned int k = 0; k <= max_l; ++k) {
            v.push_back(SolidHarmonicsCoefficients(static_cast<int>(k), standard));
        }
        return v;
    }

    // the transformation matrix, row by row: row r holds nonzeros_[k] in column
    // columns_[k] for k in [row_begin_[r], row_begin_[r + 1])
    int l_ = -1;  // -1: no coefficients yet
    std::vector<unsigned int> row_begin_;
    std::vector<unsigned int> columns_;
    std::vector<Real> nonzeros_;

    void build()
    {
        init_for_ordering(::libaoint::solid_harmonics_ordering() == SHGShellOrdering_Standard);
    }

    void init_for_ordering(bool standard)
    {
        const int l = l_;
        if (l < 0 || static_cast<unsigned int>(l) > max_l) {
            throw std::out_of_range("libaoint::solidharmonics: only l <= 8 is supported");
        }
        const auto& C = ::libaoint::detail::cart2pure(l);
        const unsigned int nc = static_cast<unsigned int>((l + 1) * (l + 2) / 2);
        const unsigned int np = static_cast<unsigned int>(2 * l + 1);
        nonzeros_.clear();
        columns_.clear();
        row_begin_.assign(np + 1, 0);
        for (unsigned int r = 0; r < np; ++r) {
            row_begin_[r] = static_cast<unsigned int>(nonzeros_.size());
            // the row of C that belongs to row r: m = 0, +1, -1, +2, -2, ...
            // in the Gaussian ordering
            const int m = standard ? static_cast<int>(r) - l
                                   : (r % 2 == 1 ? static_cast<int>(r + 1) / 2
                                                 : -static_cast<int>(r / 2));
            const unsigned int source = static_cast<unsigned int>(m + l);
            for (unsigned int c = 0; c < nc; ++c) {
                const double v = C[source * nc + c];
                if (v != 0.0) {
                    nonzeros_.push_back(static_cast<Real>(v));
                    columns_.push_back(c);
                }
            }
        }
        row_begin_[np] = static_cast<unsigned int>(nonzeros_.size());
    }
};

namespace detail {

/// tgt[o, m, i] = sum_c C(m, c) src[o, c, i]: transforms the middle index of
/// an [outer x ncart(l) x inner] array, giving [outer x (2l+1) x inner].
template <typename Real>
void transform_index(std::size_t outer, std::size_t l, std::size_t inner, const Real* src,
                     Real* tgt)
{
    if (l > 8) {
        throw std::out_of_range("libaoint::solidharmonics: only l <= 8 is supported");
    }
    const auto& coefs = SolidHarmonicsCoefficients<Real>::instance(static_cast<unsigned int>(l));
    const std::size_t nc = (l + 1) * (l + 2) / 2;
    const std::size_t np = 2 * l + 1;
    const std::size_t max_dim = std::max(nc, np);
    if (inner != 0 && outer > std::numeric_limits<std::size_t>::max() / max_dim / inner) {
        throw std::overflow_error("libaoint::solidharmonics: size overflow");
    }
    if (outer == 0 || inner == 0) return;
    if (src == nullptr || tgt == nullptr) {
        throw std::invalid_argument("libaoint::solidharmonics: null source or target pointer");
    }

    const std::size_t slice_in = nc * inner;
    const std::size_t slice_out = np * inner;
    const std::size_t total_in = outer * slice_in;
    const std::size_t total_out = outer * slice_out;

    std::less<const Real*> lt{};
    const bool overlaps = lt(tgt, src + total_in) && lt(src, tgt + total_out);

    std::vector<Real> full_stage;
    if (overlaps && src != tgt) {
        full_stage.assign(src, src + total_in);
        src = full_stage.data();
    }

    Real stack_slice[256];
    std::vector<Real> heap_slice;
    Real* slice_buf = nullptr;
    if (src == tgt) {
        if (slice_in <= 256) {
            slice_buf = stack_slice;
        } else {
            heap_slice.resize(slice_in);
            slice_buf = heap_slice.data();
        }
    }

    for (std::size_t o = 0; o < outer; ++o) {
        const Real* s = src + o * slice_in;
        if (slice_buf != nullptr) {
            std::copy_n(s, slice_in, slice_buf);
            s = slice_buf;
        }
        Real* t = tgt + o * slice_out;
        for (std::size_t m = 0; m < np; ++m) {
            Real* row = t + m * inner;
            for (std::size_t i = 0; i < inner; ++i) row[i] = Real(0);
            const unsigned int nnz = coefs.nnz(m);
            const unsigned int* idx = coefs.row_idx(m);
            const Real* val = coefs.row_values(m);
            for (unsigned int k = 0; k < nnz; ++k) {
                const Real v = val[k];
                const Real* in = s + idx[k] * inner;
                for (std::size_t i = 0; i < inner; ++i) row[i] += v * in[i];
            }
        }
    }
}

}  // namespace detail

/// Transforms the first index: [ncart(l) x n2] -> [(2l+1) x n2].
template <typename Real>
void transform_first(std::size_t l, std::size_t n2, const Real* src, Real* tgt)
{
    detail::transform_index(1, l, n2, src, tgt);
}

/// Transforms the middle index: [n1 x ncart(l) x n2] -> [n1 x (2l+1) x n2].
template <typename Real>
void transform_inner(std::size_t n1, std::size_t l, std::size_t n2, const Real* src, Real* tgt)
{
    detail::transform_index(n1, l, n2, src, tgt);
}

/// Transforms the last index: [n1 x ncart(l)] -> [n1 x (2l+1)].
template <typename Real>
void transform_last(std::size_t n1, std::size_t l, const Real* src, Real* tgt)
{
    detail::transform_index(n1, l, 1, src, tgt);
}

/// Transforms the first two indices:
/// [ncart(l1) x ncart(l2) x inner_dim] -> [(2 l1 + 1) x (2 l2 + 1) x inner_dim].
template <typename Real>
void transform_first2(int l1, int l2, std::size_t inner_dim, const Real* source_blk,
                      Real* target_blk)
{
    if (l1 < 0 || l1 > 8 || l2 < 0 || l2 > 8) {
        throw std::out_of_range("libaoint::solidharmonics: only 0 <= l <= 8 is supported");
    }
    const std::size_t nc1 = static_cast<std::size_t>((l1 + 1) * (l1 + 2) / 2);
    const std::size_t np2 = static_cast<std::size_t>(2 * l2 + 1);
    const std::size_t block = nc1 * np2;
    if (inner_dim > std::numeric_limits<std::size_t>::max() / block) {
        throw std::overflow_error("libaoint::solidharmonics::transform_first2: size overflow");
    }
    const std::size_t half_size = block * inner_dim;
    constexpr std::size_t kStackSize = 512;
    Real stack_buf[kStackSize];
    std::vector<Real> heap_buf;
    Real* half = stack_buf;
    if (half_size > kStackSize) {
        heap_buf.resize(half_size);
        half = heap_buf.data();
    }
    detail::transform_index(nc1, static_cast<std::size_t>(l2), inner_dim, source_blk, half);
    detail::transform_index(1, static_cast<std::size_t>(l1), np2 * inner_dim, half, target_blk);
}

/// Transforms the last two indices:
/// [n1 x ncart(l_row) x ncart(l_col)] -> [n1 x (2 l_row + 1) x (2 l_col + 1)].
template <typename Real>
void tform_last2(std::size_t n1, int l_row, int l_col, const Real* source_blk,
                 Real* target_blk)
{
    if (l_row < 0 || l_row > 8 || l_col < 0 || l_col > 8) {
        throw std::out_of_range("libaoint::solidharmonics: only 0 <= l <= 8 is supported");
    }
    const std::size_t nc_row = static_cast<std::size_t>((l_row + 1) * (l_row + 2) / 2);
    const std::size_t np_col = static_cast<std::size_t>(2 * l_col + 1);
    const std::size_t block = nc_row * np_col;
    if (n1 > std::numeric_limits<std::size_t>::max() / block) {
        throw std::overflow_error("libaoint::solidharmonics::tform_last2: size overflow");
    }
    const std::size_t half_size = n1 * block;
    constexpr std::size_t kStackSize = 512;
    Real stack_buf[kStackSize];
    std::vector<Real> heap_buf;
    Real* half = stack_buf;
    if (half_size > kStackSize) {
        heap_buf.resize(half_size);
        half = heap_buf.data();
    }
    detail::transform_index(n1 * nc_row, static_cast<std::size_t>(l_col), 1, source_blk, half);
    detail::transform_index(n1, static_cast<std::size_t>(l_row), np_col, half, target_blk);
}

/// Transforms the columns of a matrix: [nrow x ncart(l_col)] -> [nrow x (2 l_col + 1)].
template <typename Real>
void tform_cols(std::size_t nrow, int l_col, const Real* source_blk, Real* target_blk)
{
    if (l_col < 0 || l_col > 8) {
        throw std::out_of_range("libaoint::solidharmonics: only 0 <= l <= 8 is supported");
    }
    detail::transform_index(nrow, static_cast<std::size_t>(l_col), 1, source_blk, target_blk);
}

/// Transforms the rows of a matrix: [ncart(l_row) x ncol] -> [(2 l_row + 1) x ncol].
template <typename Real>
void tform_rows(int l_row, std::size_t ncol, const Real* source_blk, Real* target_blk)
{
    if (l_row < 0 || l_row > 8) {
        throw std::out_of_range("libaoint::solidharmonics: only 0 <= l <= 8 is supported");
    }
    detail::transform_index(1, static_cast<std::size_t>(l_row), ncol, source_blk, target_blk);
}

/// Transforms both indices of a matrix:
/// [ncart(l_row) x ncart(l_col)] -> [(2 l_row + 1) x (2 l_col + 1)].
template <typename Real>
void tform(int l_row, int l_col, const Real* source_blk, Real* target_blk)
{
    tform_last2(1, l_row, l_col, source_blk, target_blk);
}

/// Transforms a matrix over the Cartesian functions of two contractions
/// (Shell::Contraction): the index of a pure contraction is transformed,
/// that of a Cartesian one is left alone (if both are Cartesian, the block
/// is copied unchanged).
template <typename Real, typename Shell>
void tform(const Shell& shell_row, const Shell& shell_col, const Real* source_blk,
           Real* target_blk)
{
    if (shell_row.pure) {
        if (shell_col.pure) {
            tform(shell_row.l, shell_col.l, source_blk, target_blk);
        } else {
            tform_rows(shell_row.l, shell_col.cartesian_size(), source_blk, target_blk);
        }
    } else if (shell_col.pure) {
        tform_cols(shell_row.cartesian_size(), shell_col.l, source_blk, target_blk);
    } else {
        if (shell_row.l < 0 || shell_row.l > 8 || shell_col.l < 0 || shell_col.l > 8) {
            throw std::out_of_range("libaoint::solidharmonics: only 0 <= l <= 8 is supported");
        }
        const std::size_t n = shell_row.cartesian_size() * shell_col.cartesian_size();
        if (n == 0) return;
        if (source_blk == nullptr || target_blk == nullptr) {
            throw std::invalid_argument("libaoint::solidharmonics: null source or target pointer");
        }
        if (source_blk == target_blk) return;
        std::less<const Real*> lt{};
        if (lt(source_blk, target_blk) && lt(target_blk, source_blk + n)) {
            std::copy_backward(source_blk, source_blk + n, target_blk + n);
        } else {
            std::copy_n(source_blk, n, target_blk);
        }
    }
}

}  // namespace solidharmonics

}  // namespace libaoint
