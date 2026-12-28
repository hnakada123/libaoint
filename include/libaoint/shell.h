// SPDX-License-Identifier: Apache-2.0
//
// Gaussian shell, modelled on libint2::Shell.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <iosfwd>
#include <stdexcept>
#include <vector>

namespace libaoint {

/// Small-vector alias (std::vector).
template <typename T>
using svector = std::vector<T>;

/// Largest shell angular momentum accepted by `Shell` containers.
inline constexpr int max_shell_am = 32;

/// Largest number of primitives per shell accepted by `Shell` containers.
inline constexpr std::size_t max_shell_nprim = 16384;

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

    svector<real_t> alpha;               ///< primitive exponents
    svector<Contraction> contr;          ///< contractions
    std::array<real_t, 3> O{{0, 0, 0}};  ///< origin (Bohr)
    svector<real_t> max_ln_coeff;        ///< max_c ln|coeff[c][p]| per primitive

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

    /// Thread-safe constructor taking an explicit `enforce_unit_normalization`
    /// flag instead of reading `do_enforce_unit_normalization()`.
    Shell(svector<real_t> _alpha,
          svector<Contraction> _contr,
          std::array<real_t, 3> _O,
          bool embed_normalization_into_coefficients,
          bool enforce_unit_normalization);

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
    /// centre for 3- and 2-centre integrals, and accepted by
    /// Engine::compute() in place of one shell of each pair.
    static const Shell& unit();

    /// Coefficient of contraction c with respect to the *normalized*
    /// primitive p.
    real_t coeff_normalized(std::size_t c, std::size_t p) const;

    /// Whether the 4-argument constructor rescales contractions to unit norm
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
    void renorm(bool enforce_unit);
};

std::ostream& operator<<(std::ostream& os, const Shell& shell);

}  // namespace libaoint
