// SPDX-License-Identifier: Apache-2.0
//
// Gaussian shell, modelled on libint2::Shell.

#pragma once

#include <array>
#include <cstddef>
#include <iosfwd>
#include <vector>

namespace gtoint {

/// Small-vector alias (libint2 uses boost::container::small_vector or
/// std::vector depending on its configuration; gtoint always uses
/// std::vector).
template <typename T>
using svector = std::vector<T>;

/// Number of Cartesian functions in a shell of angular momentum l.
constexpr std::size_t ncart(int l)
{
    return static_cast<std::size_t>((l + 1) * (l + 2) / 2);
}

/// Number of solid harmonics in a shell of angular momentum l.
constexpr std::size_t npure(int l)
{
    return static_cast<std::size_t>(2 * l + 1);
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
    /// (default true).  Returns the previous value when called with an
    /// argument.
    static bool do_enforce_unit_normalization(bool flag);
    static bool do_enforce_unit_normalization();

    static char am_symbol(std::size_t l);
    static unsigned short am_symbol_to_l(char am_symbol);

private:
    void renorm();
};

std::ostream& operator<<(std::ostream& os, const Shell& sh);

}  // namespace gtoint
