// SPDX-License-Identifier: Apache-2.0
//
// Integral engine with the libint2::Engine interface.
//
// Supported, each with geometrical derivatives of order 0, 1 and 2:
//   * the two-body operators coulomb (1/r12), erf_coulomb
//     (erf(omega r12)/r12) and erfc_coulomb (erfc(omega r12)/r12) for the
//     brakets xx_xx (4-centre), xs_xx / xx_xs (3-centre) and xs_xs
//     (2-centre);
//   * the one-body operators overlap, kinetic (-1/2 nabla^2) and nuclear
//     (the potential -sum_c q_c / |r - C_c| of point charges, set with
//     set_params(make_point_charges(atoms))) for the braket x_x.
// Every other operator is declared for source compatibility with libint2 but
// rejected at construction with std::invalid_argument.
//
// Result layout follows libint2:
//   * each shell set is a row-major array over the functions of
//     (bra1, bra2, ket1, ket2) or, for one-body operators, (bra, ket); a
//     unit shell contributes a dimension of 1;
//   * deriv_order = 1 yields 3*N shell sets (N = number of non-unit centres:
//     4, 3 or 2), ordered (centre, axis) with centres in argument order;
//   * deriv_order = 2 yields 3N(3N+1)/2 shell sets: the upper triangle
//     (row-major, including the diagonal) of the Hessian with respect to the
//     same 3N coordinates;
//   * for the nuclear operator the positions of the point charges are
//     differentiated too: the centres are (bra, ket, charge 0, charge 1,
//     ...), i.e. N = 2 + number of charges.  The shell sets of the bra and
//     ket centres hold the derivatives at fixed charges; those of a charge
//     hold the derivatives with respect to its position.

#pragma once

#include "gtoint/config.h"
#include "gtoint/shell.h"
#include "gtoint/shellpair.h"

#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gtoint {

/// Library initialization / finalization (no-ops kept for libint2
/// compatibility; gtoint needs no global setup).
void initialize(bool verbose = false);
void finalize();
bool initialized();

/// Operators of libint2.  gtoint implements overlap, kinetic, nuclear,
/// coulomb, erf_coulomb and erfc_coulomb.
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

/// gtoint extension: how the quartets evaluated by Rys quadrature
/// (those without a generated PH+MD kernel: g and higher, and f quartets
/// outside the PH+MD set) are computed.
enum class RysMode {
    /// Default dispatch: Pople-Hehre "direct" Rys for
    /// f-only bases, global-frame full-direct Rys for the other f/g/h/i
    /// quartets, Rys+HRR otherwise.
    automatic,
    /// The general Rys+HRR backend for all of them.  Useful as an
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
    /// Parameters of Operator::nuclear: (charge, position) of every point
    /// charge, as returned by make_point_charges().
    using point_charges_type =
        std::vector<std::pair<scalar_type, std::array<scalar_type, 3>>>;

    /// Thrown when a shell's angular momentum exceeds what the engine was
    /// constructed for (max_l) or what gtoint supports.
    struct lmax_exceeded : public std::logic_error {
        lmax_exceeded(const char* task_name, std::size_t lmax_limit_,
                      std::size_t lmax_requested_)
            : std::logic_error(std::string("gtoint::Engine::lmax_exceeded: ") +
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
                  "gtoint::Engine: compute() called on a default-initialized Engine")
        {
        }
    };

    /// Creates an invalid engine; assign a properly constructed one before use.
    Engine();

    /// @param oper        operator (overlap, kinetic, nuclear, coulomb,
    ///                    erf_coulomb or erfc_coulomb)
    /// @param max_nprim   largest number of primitives per shell (accepted
    ///                    for compatibility; gtoint has no such limit)
    /// @param max_l       largest shell angular momentum to be used
    /// @param deriv_order geometrical derivative order (0, 1 or 2)
    /// @param precision   target precision (used for the primitive screening
    ///                    of two-body integrals; one-body integrals are not
    ///                    screened)
    /// @param params      omega for erf_coulomb / erfc_coulomb; the point
    ///                    charges (point_charges_type) for nuclear
    /// @param braket      braket layout (default: xx_xx for 2-body
    ///                    operators, x_x for 1-body operators)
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
    /// braket: x_x and xs_xs take (bra, ket), xs_xx (bra, ket1, ket2), xx_xs
    /// (bra1, bra2, ket), xx_xx (bra1, bra2, ket1, ket2).  Four shells (with
    /// Shell::unit() in the unit positions) are accepted for every two-body
    /// braket.
    template <typename... ShellPack>
    const target_ptr_vec& compute(const Shell& first_shell,
                                  const ShellPack&... rest_of_shells)
    {
        constexpr std::size_t nargs = 1 + sizeof...(rest_of_shells);
        static_assert(nargs >= 2 && nargs <= 4,
                      "gtoint::Engine::compute takes 2, 3 or 4 shells");
        const Shell* shells[nargs] = {&first_shell, &rest_of_shells...};
        return compute_n(nargs, shells);
    }

    /// One-body integrals (overlap, kinetic, nuclear) of the shell pair.
    /// With deriv_order = 2 and Operator::nuclear the shell sets that mix
    /// the positions of two different charges vanish identically; their
    /// pointers all refer to one shared block of zeros.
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
                "gtoint::Engine::compute2: template arguments do not match the engine");
        }
        return compute2_impl(bra1, bra2, ket1, ket2, spbra, spket);
    }

    /// Results of the most recent compute call: nshellsets() pointers.
    const target_ptr_vec& results() const { return targets_; }

    /// Number of shell sets produced by each compute call.
    unsigned int nshellsets() const;

    Engine& set(Operator oper);
    Engine& set(BraKet braket);

    /// Sets the operator parameters: a number is the range-separation
    /// parameter omega of erf_coulomb / erfc_coulomb, a point_charges_type
    /// the point charges of nuclear.  Each kind is kept until it is set
    /// again; parameters of any other type are ignored.
    template <typename Params>
    Engine& set_params(const Params& params)
    {
        if constexpr (std::is_arithmetic_v<Params>) {
            omega_ = static_cast<scalar_type>(params);
        } else if constexpr (std::is_convertible_v<const Params&, point_charges_type>) {
            set_point_charges(params);
        }
        return *this;
    }

    Engine& set_precision(scalar_type prec);
    scalar_type precision() const { return precision_; }

    /// All subsequent results are multiplied by `factor`.
    Engine& prescale_by(scalar_type factor);

    Engine& set_max_nprim(std::size_t n);

    /// gtoint extension (not in libint2): select the Rys algorithm.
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
    /// The point charges used by Operator::nuclear.
    const point_charges_type& point_charges() const { return charges_; }

    /// Number of 1-body/2-body operator components (always 1 here).
    unsigned int nopers() const { return 1; }

    /// Number of operator parameter sets, as in libint2: the number of
    /// point charges for nuclear, 1 otherwise.
    unsigned int nparams() const
    {
        return oper_ == Operator::nuclear ? static_cast<unsigned int>(charges_.size()) : 1;
    }

    /// libint2 prints profiling data here; gtoint has none.
    void print_timers() const {}

private:
    void validate_configuration() const;
    void set_point_charges(point_charges_type charges);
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
    point_charges_type charges_;

    std::vector<value_type> storage_;
    target_ptr_vec targets_;
};

}  // namespace gtoint
