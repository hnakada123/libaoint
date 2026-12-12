// SPDX-License-Identifier: Apache-2.0
//
// Gaussian shell, modelled on libint2::Shell.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <stdexcept>
#include <vector>

namespace libaoint {

/// Factorials, double factorials and binomial coefficients, with the names
/// of libint2::math.
namespace math {

namespace detail {
constexpr std::array<std::int64_t, 21> make_fac()
{
    std::array<std::int64_t, 21> t{};
    t[0] = 1;
    for (std::size_t k = 1; k < t.size(); ++k) t[k] = t[k - 1] * static_cast<std::int64_t>(k);
    return t;
}
constexpr std::array<std::int64_t, 35> make_df_Kminus1()
{
    std::array<std::int64_t, 35> t{};
    t[0] = 1;  // (-1)!!
    t[1] = 1;  // 0!!
    for (std::size_t k = 2; k < t.size(); ++k) t[k] = t[k - 2] * static_cast<std::int64_t>(k - 1);
    return t;
}
constexpr std::array<long double, 171> make_fac_ld()
{
    std::array<long double, 171> t{};
    t[0] = 1;
    for (std::size_t k = 1; k < t.size(); ++k) t[k] = t[k - 1] * static_cast<long double>(k);
    return t;
}
constexpr std::array<long double, 302> make_df_Kminus1_ld()
{
    std::array<long double, 302> t{};
    t[0] = 1;
    t[1] = 1;
    for (std::size_t k = 2; k < t.size(); ++k) t[k] = t[k - 2] * static_cast<long double>(k - 1);
    return t;
}
}  // namespace detail

/// fac[k] = k!, 0 <= k <= 20
inline constexpr std::array<std::int64_t, 21> fac = detail::make_fac();
/// fac_ld[k] = k! as long double, 0 <= k <= 170.  This table and
/// df_Kminus1_ld are accumulated products: exact as long as the value fits
/// the mantissa of long double, within a few units in its last place beyond.
inline constexpr std::array<long double, 171> fac_ld = detail::make_fac_ld();
/// df_Kminus1[k] = (k-1)!!, 0 <= k <= 34
inline constexpr std::array<std::int64_t, 35> df_Kminus1 = detail::make_df_Kminus1();
/// df_Kminus1_ld[k] = (k-1)!! as long double, 0 <= k <= 301
inline constexpr std::array<long double, 302> df_Kminus1_ld = detail::make_df_Kminus1_ld();

/// k!; @throw std::out_of_range unless 0 <= k <= 20 (a negative k counts as
/// too large, here and below)
template <typename Int>
constexpr std::int64_t fac_int(Int k)
{
    return (static_cast<std::size_t>(k) < fac.size())
               ? fac[static_cast<std::size_t>(k)]
               : throw std::out_of_range("libaoint::math::fac_int: k! does not fit in 64 bits");
}

/// k! as a floating-point number; @throw std::out_of_range unless 0 <= k <= 170
template <typename Real, typename Int>
constexpr Real fac_real(Int k)
{
    return (static_cast<std::size_t>(k) < fac.size())
               ? static_cast<Real>(fac[static_cast<std::size_t>(k)])
           : (static_cast<std::size_t>(k) < fac_ld.size())
               ? static_cast<Real>(fac_ld[static_cast<std::size_t>(k)])
               : throw std::out_of_range("libaoint::math::fac_real: k out of range");
}

/// (k-1)!!; @throw std::out_of_range unless 0 <= k <= 34
template <typename Int>
constexpr std::int64_t df_Kminus1_int(Int k)
{
    return (static_cast<std::size_t>(k) < df_Kminus1.size())
               ? df_Kminus1[static_cast<std::size_t>(k)]
               : throw std::out_of_range(
                     "libaoint::math::df_Kminus1_int: (k-1)!! does not fit in 64 bits");
}

/// (k-1)!! as a floating-point number; @throw std::out_of_range unless 0 <= k <= 301
template <typename Real, typename Int>
constexpr Real df_Kminus1_real(Int k)
{
    return (static_cast<std::size_t>(k) < df_Kminus1.size())
               ? static_cast<Real>(df_Kminus1[static_cast<std::size_t>(k)])
           : (static_cast<std::size_t>(k) < df_Kminus1_ld.size())
               ? static_cast<Real>(df_Kminus1_ld[static_cast<std::size_t>(k)])
               : throw std::out_of_range("libaoint::math::df_Kminus1_real: k out of range");
}

/// Binomial coefficient i! / (j! (i-j)!), 0 <= j <= i <= 20.
template <typename Int>
constexpr std::int64_t bc_int(Int i, Int j)
{
    return (static_cast<std::size_t>(j) <= static_cast<std::size_t>(i))
               ? fac_int(i) / (fac_int(j) * fac_int(i - j))
               : throw std::out_of_range("libaoint::math::bc_int: need 0 <= j <= i");
}

/// Binomial coefficient as a floating-point number, 0 <= j <= i <= 170.
template <typename Real, typename Int>
constexpr Real bc_real(Int i, Int j)
{
    return (static_cast<std::size_t>(j) <= static_cast<std::size_t>(i))
               ? fac_real<Real>(i) / (fac_real<Real>(j) * fac_real<Real>(i - j))
               : throw std::out_of_range("libaoint::math::bc_real: need 0 <= j <= i");
}

}  // namespace math

/// Small-vector alias (libint2 uses boost::container::small_vector or
/// std::vector depending on its configuration; libaoint always uses
/// std::vector).
template <typename T>
using svector = std::vector<T>;

/// Largest shell angular momentum accepted by `Shell` containers.
inline constexpr int max_shell_am = 32;

/// Number of Cartesian functions in a shell of angular momentum l.
constexpr std::size_t ncart(int l)
{
    return l < 0 ? 0u
                 : (static_cast<std::size_t>(l) + 1u) *
                       (static_cast<std::size_t>(l) + 2u) / 2u;
}

/// Number of solid harmonics in a shell of angular momentum l.
constexpr std::size_t npure(int l)
{
    return l < 0 ? 0u : 2u * static_cast<std::size_t>(l) + 1u;
}

/// A contracted Gaussian shell: primitive exponents `alpha`, one or more
/// contractions (each with its angular momentum `l`, Cartesian/solid-harmonic
/// flag `pure` and coefficients), centred at `O`.
///
/// As in libint2, the constructor by default absorbs the primitive
/// normalization into the coefficients and rescales them so that the
/// contracted function with Cartesian component x^l has unit norm (all
/// Cartesian components share that normalization factor).
struct Shell {
    using real_t = double;

    struct Contraction {
        int l = 0;
        bool pure = false;
        svector<real_t> coeff;

        bool operator==(const Contraction& other) const
        {
            return l == other.l && pure == other.pure && coeff == other.coeff;
        }
        bool operator!=(const Contraction& other) const { return !(*this == other); }

        std::size_t cartesian_size() const { return ncart(l); }
        std::size_t size() const { return pure ? npure(l) : ncart(l); }
    };

    svector<real_t> alpha;             ///< primitive exponents
    svector<Contraction> contr;        ///< contractions
    std::array<real_t, 3> O{{0, 0, 0}};  ///< origin (Bohr)
    svector<real_t> max_ln_coeff;      ///< max_c ln|coeff[c][p]| per primitive

    Shell() = default;
    Shell(const Shell&) = default;
    Shell(Shell&&) = default;
    Shell& operator=(const Shell&) = default;
    Shell& operator=(Shell&&) = default;
    ~Shell() = default;

    /// @param embed_normalization_into_coefficients if true (default) the
    ///        coefficients are taken to refer to normalized primitives and are
    ///        converted to refer to unnormalized ones, then renormalized
    ///        (see do_enforce_unit_normalization()).
    Shell(svector<real_t> _alpha,
          svector<Contraction> _contr,
          std::array<real_t, 3> _O,
          bool embed_normalization_into_coefficients = true);

    /// Moves the shell to a new origin.
    Shell& move(std::array<real_t, 3> new_origin)
    {
        if (!std::isfinite(new_origin[0]) || !std::isfinite(new_origin[1]) ||
            !std::isfinite(new_origin[2])) {
            throw std::invalid_argument("libaoint::Shell::move: center coordinates must be finite");
        }
        O = new_origin;
        return *this;
    }

    std::size_t cartesian_size() const;
    std::size_t size() const;
    std::size_t ncontr() const { return contr.size(); }
    std::size_t nprim() const { return alpha.size(); }

    bool operator==(const Shell& other) const
    {
        return O == other.O && alpha == other.alpha && contr == other.contr;
    }
    bool operator!=(const Shell& other) const { return !(*this == other); }

    /// The "unit" shell: an s function with zero exponent and unit
    /// coefficient (the constant function 1).  Used in place of a missing
    /// centre for 3- and 2-centre integrals.
    static const Shell& unit();

    /// Coefficient of contraction c with respect to the *normalized*
    /// primitive p.
    real_t coeff_normalized(std::size_t c, std::size_t p) const;

    /// Whether the constructor rescales contractions to unit norm
    /// (default true).  With an argument, sets the flag; either form returns
    /// the value in effect after the call.
    static bool do_enforce_unit_normalization(bool flag);
    static bool do_enforce_unit_normalization();

    /// The shell made of primitive `p` alone, at the same origin and with
    /// the same angular momenta: unit-normalized by default, or with the
    /// bare coefficient 1 if `unit_normalized` is false.
    /// @throw std::out_of_range if p >= nprim()
    Shell extract_primitive(std::size_t p, bool unit_normalized = true) const;

    /// Letter of angular momentum l: "spdfghiklmnoqrtuvwxyz"[l], 0 <= l <= 20
    /// (no j).
    /// @throw std::out_of_range if l > 20
    static char am_symbol(std::size_t l);
    /// Inverse of am_symbol(); upper-case letters are accepted.
    /// @throw std::invalid_argument for a letter that names no shell
    static unsigned short am_symbol_to_l(char am_symbol);

private:
    void renorm();
};

std::ostream& operator<<(std::ostream& os, const Shell& shell);

}  // namespace libaoint
