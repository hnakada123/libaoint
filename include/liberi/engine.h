// SPDX-License-Identifier: Apache-2.0
//
// Integral engine with the libint2::Engine interface.
//
// Supported: the two-body operators coulomb (1/r12), erf_coulomb
// (erf(omega r12)/r12) and erfc_coulomb (erfc(omega r12)/r12) for the
// brakets xx_xx (4-centre), xs_xx / xx_xs (3-centre) and xs_xs (2-centre),
// with geometrical derivatives of order 0, 1 and 2.  Every other operator
// is declared for source compatibility with libint2 but rejected at
// construction with std::invalid_argument.
//
// Result layout follows libint2:
//   * each shell set is a row-major array over the functions of
//     (bra1, bra2, ket1, ket2); a unit shell contributes a dimension of 1;
//   * deriv_order = 1 yields 3*N shell sets (N = number of non-unit centres:
//     4, 3 or 2), ordered (centre, axis) with centres in argument order;
//   * deriv_order = 2 yields 3N(3N+1)/2 shell sets: the upper triangle
//     (row-major, including the diagonal) of the Hessian with respect to the
//     same 3N coordinates.

#pragma once

#include "liberi/config.h"
#include "liberi/shell.h"
#include "liberi/shellpair.h"

#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace liberi {

/// Library initialization / finalization (no-ops kept for libint2
/// compatibility; liberi needs no global setup).
void initialize(bool verbose = false);
void finalize();
bool initialized();

/// Operators of libint2.  Only coulomb, erf_coulomb and erfc_coulomb are
/// implemented by liberi.
enum class Operator {
    overlap = 0,
    kinetic,
    nuclear,
    erf_nuclear,
    erfc_nuclear,
    emultipole1,
    emultipole2,
    emultipole3,
    sphemultipole,
    opVop,
    delta,
    coulomb,
    cgtg,
    cgtg_x_coulomb,
    delcgtg2,
    r12,
    erf_coulomb,
    erfc_coulomb,
    stg,
    stg_x_coulomb,
    invalid = -1,
    first_1body_oper = overlap,
    last_1body_oper = opVop,
    first_2body_oper = delta,
    last_2body_oper = stg_x_coulomb,
    first_oper = first_1body_oper,
    last_oper = last_2body_oper,
};

/// Bra-ket layouts of libint2.  'x' is a real shell, 's' the unit shell.
enum class BraKet {
    x_x = 0,
    xx_xx,
    xs_xx,
    xx_xs,
    xs_xs,
    invalid = -1,
    first_1body_braket = x_x,
    last_1body_braket = x_x,
    first_2body_braket = xx_xx,
    last_2body_braket = xs_xs,
    first_braket = first_1body_braket,
    last_braket = last_2body_braket,
};

/// Number of particles an operator acts on.
constexpr int rank(Operator oper)
{
    return (oper >= Operator::first_2body_oper && oper <= Operator::last_2body_oper) ? 2 : 1;
}

/// Number of shells (including unit shells) a braket takes.
constexpr int rank(BraKet braket)
{
    return braket == BraKet::x_x ? 2
         : braket == BraKet::xx_xx ? 4
         : (braket == BraKet::xs_xx || braket == BraKet::xx_xs) ? 3
         : braket == BraKet::xs_xs ? 2
                                   : 0;
}

constexpr BraKet default_braket(Operator oper)
{
    return rank(oper) == 2 ? BraKet::xx_xx : BraKet::x_x;
}

/// Default operator parameters (the range-separation parameter omega for
/// erf/erfc_coulomb; unused otherwise).
constexpr double default_params(Operator) { return 0.0; }

/// Number of distinct geometrical derivatives of order `deriv_order` with
/// respect to the coordinates of `ncenter` centres:
/// binomial(3*ncenter + deriv_order - 1, deriv_order).
constexpr std::size_t num_geometrical_derivatives(std::size_t ncenter,
                                                  std::size_t deriv_order)
{
    return deriv_order == 0
               ? 1
               : num_geometrical_derivatives(ncenter, deriv_order - 1) *
                     (3 * ncenter + deriv_order - 1) / deriv_order;
}

/// liberi extension: how quartets that KAGAMI evaluates by Rys quadrature
/// (those without a generated PH+MD kernel: g and higher, and f quartets
/// outside the PH+MD set) are computed.
enum class RysMode {
    /// KAGAMI's production dispatch (default): Pople-Hehre "direct" Rys for
    /// f-only bases, global-frame full-direct Rys for the other f/g/h/i
    /// quartets, Rys+HRR otherwise.
    automatic,
    /// KAGAMI's general Rys+HRR backend for all of them.  Useful as an
    /// independent cross-check; faster for strongly contracted high-l shells,
    /// slower for single-primitive ones, and less accurate than `automatic`
    /// for quartets involving h/i shells.
    hrr,
};

class Engine {
public:
    using value_type = double;
    using scalar_type = double;
    using real_t = double;
    using target_ptr_vec = std::vector<const value_type*>;

    /// Thrown when a shell's angular momentum exceeds what the engine was
    /// constructed for (max_l) or what liberi supports.
    struct lmax_exceeded : public std::logic_error {
        lmax_exceeded(const char* task_name, std::size_t lmax_limit_,
                      std::size_t lmax_requested_)
            : std::logic_error(std::string("liberi::Engine::lmax_exceeded: ") +
                               task_name + " requested l=" +
                               std::to_string(lmax_requested_) + " > limit " +
                               std::to_string(lmax_limit_)),
              lmax_limit(lmax_limit_),
              lmax_requested(lmax_requested_)
        {
        }
        std::size_t lmax_limit;
        std::size_t lmax_requested;
    };

    /// Thrown when compute() is called on a default-constructed Engine.
    struct using_default_initialized : public std::logic_error {
        using_default_initialized()
            : std::logic_error(
                  "liberi::Engine: compute() called on a default-initialized Engine")
        {
        }
    };

    /// Creates an invalid engine; assign a properly constructed one before use.
    Engine();

    /// @param oper        operator (coulomb, erf_coulomb or erfc_coulomb)
    /// @param max_nprim   largest number of primitives per shell (accepted
    ///                    for compatibility; liberi has no such limit)
    /// @param max_l       largest shell angular momentum to be used
    /// @param deriv_order geometrical derivative order (0, 1 or 2)
    /// @param precision   target precision (used for primitive screening)
    /// @param params      omega for erf_coulomb / erfc_coulomb
    /// @param braket      braket layout (default: xx_xx for 2-body operators)
    template <typename Params = double>
    Engine(Operator oper, std::size_t max_nprim, int max_l, int deriv_order = 0,
           scalar_type precision = std::numeric_limits<scalar_type>::epsilon(),
           Params params = Params{}, BraKet braket = BraKet::invalid)
        : oper_(oper),
          braket_(braket == BraKet::invalid ? default_braket(oper) : braket),
          deriv_order_(deriv_order),
          max_nprim_(max_nprim),
          max_l_(max_l),
          precision_(precision)
    {
        set_params(params);
        validate_configuration();
    }

    Engine(const Engine& other);
    Engine(Engine&& other) noexcept;
    Engine& operator=(const Engine& other);
    Engine& operator=(Engine&& other) noexcept;
    ~Engine();

    /// Computes the shell sets for 2, 3 or 4 shells, as appropriate for the
    /// braket: xs_xs takes (bra, ket), xs_xx (bra, ket1, ket2), xx_xs
    /// (bra1, bra2, ket), xx_xx (bra1, bra2, ket1, ket2).  Four shells (with
    /// Shell::unit() in the unit positions) are accepted for every braket.
    template <typename... ShellPack>
    const target_ptr_vec& compute(const Shell& first_shell,
                                  const ShellPack&... rest_of_shells)
    {
        constexpr std::size_t nargs = 1 + sizeof...(rest_of_shells);
        static_assert(nargs >= 2 && nargs <= 4,
                      "liberi::Engine::compute takes 2, 3 or 4 shells");
        const Shell* shells[nargs] = {&first_shell, &rest_of_shells...};
        return compute_n(nargs, shells);
    }

    /// One-body integrals are not provided by liberi; always throws.
    const target_ptr_vec& compute1(const Shell& s1, const Shell& s2);

    /// Two-body integrals of the 4 shells (unit shells in unit positions).
    /// The template arguments must agree with the engine's state.  The
    /// optional shell pairs, if given, are used only to skip quartets whose
    /// pairs are entirely screened (results()[0] == nullptr then).
    template <Operator oper, BraKet braket, std::size_t deriv_order>
    const target_ptr_vec& compute2(const Shell& bra1, const Shell& bra2,
                                   const Shell& ket1, const Shell& ket2,
                                   const ShellPair* spbra = nullptr,
                                   const ShellPair* spket = nullptr)
    {
        if (oper != oper_ || braket != braket_ ||
            deriv_order != static_cast<std::size_t>(deriv_order_)) {
            throw std::logic_error(
                "liberi::Engine::compute2: template arguments do not match the engine");
        }
        return compute2_impl(bra1, bra2, ket1, ket2, spbra, spket);
    }

    /// Results of the most recent compute call: nshellsets() pointers.
    const target_ptr_vec& results() const { return targets_; }

    /// Number of shell sets produced by each compute call.
    unsigned int nshellsets() const;

    Engine& set(Operator oper);
    Engine& set(BraKet braket);

    /// Sets the operator parameters: the range-separation parameter omega
    /// for erf_coulomb / erfc_coulomb; ignored for other operators.
    template <typename Params>
    Engine& set_params(const Params& params)
    {
        if constexpr (std::is_arithmetic_v<Params>) {
            omega_ = static_cast<scalar_type>(params);
        }
        return *this;
    }

    Engine& set_precision(scalar_type prec);
    scalar_type precision() const { return precision_; }

    /// All subsequent results are multiplied by `factor`.
    Engine& prescale_by(scalar_type factor);

    Engine& set_max_nprim(std::size_t n);

    /// liberi extension (not in libint2): select the Rys algorithm.
    Engine& set_rys_mode(RysMode mode)
    {
        rys_mode_ = mode;
        return *this;
    }
    RysMode rys_mode() const { return rys_mode_; }

    Operator oper() const { return oper_; }
    BraKet braket() const { return braket_; }
    std::size_t deriv_order() const { return static_cast<std::size_t>(deriv_order_); }
    int max_l() const { return max_l_; }
    std::size_t max_nprim() const { return max_nprim_; }
    scalar_type omega() const { return omega_; }

    /// Number of 1-body/2-body operator components (always 1 here).
    unsigned int nopers() const { return 1; }

    /// libint2 prints profiling data here; liberi has none.
    void print_timers() const {}

private:
    void validate_configuration() const;
    const target_ptr_vec& compute_n(std::size_t nargs, const Shell* const* shells);
    const target_ptr_vec& compute2_impl(const Shell& bra1, const Shell& bra2,
                                        const Shell& ket1, const Shell& ket2,
                                        const ShellPair* spbra,
                                        const ShellPair* spket);

    Operator oper_ = Operator::invalid;
    BraKet braket_ = BraKet::invalid;
    int deriv_order_ = 0;
    std::size_t max_nprim_ = 0;
    int max_l_ = 0;
    scalar_type precision_ = std::numeric_limits<scalar_type>::epsilon();
    scalar_type omega_ = 0;
    scalar_type prescale_ = 1;
    RysMode rys_mode_ = RysMode::automatic;

    std::vector<value_type> storage_;
    target_ptr_vec targets_;
};

}  // namespace liberi
