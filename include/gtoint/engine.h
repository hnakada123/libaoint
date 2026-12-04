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
//
// Operator parameters follow libint2 as well: the engine has one parameter
// slot, filled by the constructor or set_params() and read by compute().
//   * erf_coulomb / erfc_coulomb need a number (omega); constructed without
//     parameters they use omega = 0;
//   * nuclear needs point charges;
//   * the other implemented operators take no parameters and ignore the slot.
// A slot that holds something else is an error, reported with an exception
// derived from std::bad_any_cast (and so from std::bad_cast): by the
// constructor at once, after set_params() by the next compute().
// Differences from libint2, all on the lenient side: a number of any
// arithmetic type is accepted as omega; set(Operator) never clears the slot
// (libint2 forgets the point charges); the constructor accepts and ignores
// parameters given to an operator that takes none.

#pragma once

#include "gtoint/braket.h"
#include "gtoint/config.h"
#include "gtoint/initialize.h"
#include "gtoint/shell.h"
#include "gtoint/shellpair.h"

#include <array>
#include <cstddef>
#include <iosfwd>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gtoint {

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

/// Numbers of two-body operators, two-body brakets and derivative orders:
/// the dimensions of Engine::compute2_ptrs().
constexpr std::size_t nopers_2body = static_cast<std::size_t>(
    static_cast<int>(Operator::last_2body_oper) - static_cast<int>(Operator::first_2body_oper) + 1);
constexpr std::size_t nbrakets_2body = static_cast<std::size_t>(
    static_cast<int>(BraKet::last_2body_braket) - static_cast<int>(BraKet::first_2body_braket) + 1);
constexpr std::size_t nderivorders_2body = GTOINT_MAX_DERIV_ORDER + 1;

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
    using value_type = gtoint::value_type;
    using scalar_type = gtoint::scalar_type;
    using real_t = double;
    using target_ptr_vec = std::vector<const value_type*>;
    /// Parameters of Operator::nuclear: (charge, position) of every point
    /// charge, as returned by make_point_charges().
    using point_charges_type = operator_traits<Operator::nuclear>::oper_params_type;

    /// Largest number of shell sets of a two-body compute call (the second
    /// derivatives of a 4-centre integral).  The nuclear operator produces
    /// more when it has many point charges: use nshellsets().
    static constexpr unsigned int max_ntargets = 78;

    /// The type of the constructor's `params` argument when none is given:
    /// "the default parameters of the operator".
    struct empty_pod {};

    /// Thrown when a shell's angular momentum exceeds what the engine was
    /// constructed for (max_l) or what gtoint supports.
    class lmax_exceeded : public std::logic_error {
    public:
        /// @param task_name       libint2's name of the integral class:
        ///                        "eri", "3eri", "2eri", "overlap", "kinetic"
        ///                        or "elecpot", followed by the derivative
        ///                        order if it is not 0 ("eri1", ...)
        /// @param lmax_limit      the smallest angular momentum that is not
        ///                        supported (libint2's convention)
        /// @param lmax_requested  the angular momentum asked for
        lmax_exceeded(const char* task_name, std::size_t lmax_limit,
                      std::size_t lmax_requested)
            : std::logic_error(std::string("gtoint::Engine::lmax_exceeded: ") + task_name +
                               " integrals requested for l = " +
                               std::to_string(lmax_requested) + ", but only l < " +
                               std::to_string(lmax_limit) + " is available"),
              task_name_(task_name),
              lmax_limit_(lmax_limit),
              lmax_requested_(lmax_requested)
        {
        }
        const std::string& task_name() const { return task_name_; }
        std::size_t lmax_limit() const { return lmax_limit_; }
        std::size_t lmax_requested() const { return lmax_requested_; }

    private:
        std::string task_name_;
        std::size_t lmax_limit_;
        std::size_t lmax_requested_;
    };

    /// Thrown when compute() is called on a default-constructed Engine.
    class using_default_initialized : public std::logic_error {
    public:
        using_default_initialized()
            : std::logic_error(
                  "gtoint::Engine: compute() called on a default-initialized Engine")
        {
        }
    };

    /// Thrown when the operator parameters do not have the type the operator
    /// needs (see the top of this file).
    class bad_params : public std::bad_any_cast {
    public:
        explicit bad_params(std::string message)
            : message_(std::make_shared<const std::string>(std::move(message)))
        {
        }
        const char* what() const noexcept override { return message_->c_str(); }

    private:
        std::shared_ptr<const std::string> message_;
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
    ///                    screened); values <= 0 mean 0
    /// @param params      omega for erf_coulomb / erfc_coulomb; the point
    ///                    charges (point_charges_type) for nuclear; either
    ///                    may be wrapped in an `any`
    /// @param braket      braket layout (default: xx_xx for 2-body
    ///                    operators, x_x for 1-body operators)
    /// @param screening_method  recorded and reported by screening_method();
    ///                    gtoint's own screening does not depend on it
    /// @throw std::invalid_argument  operator not implemented, braket not
    ///                    valid for the operator, deriv_order not 0, 1 or 2
    /// @throw lmax_exceeded  max_l beyond gtoint's limit for this integral
    ///                    class and derivative order
    /// @throw bad_params  `params` of a type the operator cannot use
    template <typename Params = empty_pod>
    Engine(Operator oper, std::size_t max_nprim, int max_l, int deriv_order = 0,
           scalar_type precision = std::numeric_limits<scalar_type>::epsilon(),
           Params params = Params{}, BraKet braket = BraKet::invalid,
           ScreeningMethod screening_method = default_screening_method())
        : oper_(oper),
          braket_(braket),
          deriv_order_(deriv_order),
          max_nprim_(max_nprim),
          max_l_(max_l),
          screening_method_(screening_method)
    {
        set_precision(precision);
        store_params(params);
        finish_construction(std::is_empty_v<std::decay_t<Params>>);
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

    /// Pointer to a function that computes two-body integrals like
    /// compute2<oper, braket, deriv_order>().
    typedef const target_ptr_vec& (Engine::*compute2_ptr_type)(const Shell& bra1,
                                                               const Shell& bra2,
                                                               const Shell& ket1,
                                                               const Shell& ket2,
                                                               const ShellPair* spbra,
                                                               const ShellPair* spket);

    /// Table of such pointers for dispatch in client code, indexed by
    ///   ((oper - Operator::first_2body_oper) * nbrakets_2body
    ///    + (braket - BraKet::first_2body_braket)) * nderivorders_2body
    ///   + deriv_order.
    /// The entries of operators gtoint does not implement are null.  A
    /// non-null entry computes for the operator, braket and derivative
    /// order of the engine it is called on, which must be those of its
    /// index.
    const std::vector<compute2_ptr_type>& compute2_ptrs() const;

    /// Results of the most recent compute call: nshellsets() pointers
    /// (null before the first call, and for skipped quartets).
    const target_ptr_vec& results() const { return targets_; }

    /// Number of shell sets produced by each compute call.
    unsigned int nshellsets() const;

    /// Changes the operator.  As in libint2 the braket becomes the default
    /// braket of the new operator when the operator changes.
    Engine& set(Operator new_oper);
    Engine& set(BraKet new_braket);

    /// Recorded and reported by screening_method(); gtoint's own screening
    /// does not depend on it.
    Engine& set(ScreeningMethod screening_method)
    {
        screening_method_ = screening_method;
        return *this;
    }
    ScreeningMethod screening_method() const { return screening_method_; }

    /// Only CartesianShellNormalization::standard is implemented.
    /// @throw std::invalid_argument for CartesianShellNormalization::uniform
    Engine& set(CartesianShellNormalization norm);
    CartesianShellNormalization cartesian_shell_normalization() const
    {
        return CartesianShellNormalization::standard;
    }

    /// Fills the parameter slot (see the top of this file): a number is the
    /// range-separation parameter omega of erf_coulomb / erfc_coulomb, a
    /// point_charges_type the point charges of nuclear; either may be
    /// wrapped in an `any`.  Whatever was there before is replaced.  A value
    /// the current operator cannot use makes the next compute() throw
    /// bad_params.
    template <typename Params>
    Engine& set_params(const Params& params)
    {
        store_params(params);
        params_changed();
        return *this;
    }

    /// Values <= 0 mean 0.
    Engine& set_precision(scalar_type prec);
    scalar_type precision() const { return precision_; }

    /// All subsequent results are multiplied by `sc`.
    Engine& prescale_by(scalar_type sc);
    scalar_type prescaled_by() const { return scalar_type(prescale_); }

    /// Raises max_nprim() if `n` is larger (it never shrinks).
    Engine& set_max_nprim(std::size_t n);
    /// Raises max_l() if `L` is larger (it never shrinks).
    /// @throw lmax_exceeded if `L` is beyond gtoint's limit
    Engine& set_max_l(std::size_t L);

    /// gtoint extension (not in libint2): select the Rys algorithm.
    Engine& set_rys_mode(RysMode mode)
    {
        rys_mode_ = mode;
        return *this;
    }
    RysMode rys_mode() const { return rys_mode_; }

    Operator oper() const { return oper_; }
    BraKet braket() const { return braket_; }
    /// rank(oper()) and rank(braket()); @throw std::logic_error for a
    /// default-constructed engine.
    int operator_rank() const { return rank(oper_); }
    int braket_rank() const { return rank(braket_); }
    int deriv_order() const { return deriv_order_; }
    std::size_t max_l() const { return static_cast<std::size_t>(max_l_); }
    std::size_t max_nprim() const { return max_nprim_; }

    /// gtoint extensions: the parameters in the slot.  omega() is 0 and
    /// point_charges() empty when the slot holds something else.
    scalar_type omega() const { return omega_; }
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
    void print_timers(std::ostream&) const {}

private:
    enum class ParamsKind { none, number, charges, other };

    template <typename Params>
    void store_params(const Params& params)
    {
        using P = std::decay_t<Params>;
        if constexpr (std::is_same_v<P, any>) {
            store_any(params);
        } else if constexpr (std::is_arithmetic_v<P>) {
            store_number(static_cast<scalar_type>(params));
        } else if constexpr (std::is_convertible_v<const P&, point_charges_type>) {
            store_charges(params);
        } else {
            // an empty type means "no parameters"; anything else is kept
            // only as "something this engine cannot use"
            store_kind(std::is_empty_v<P> ? ParamsKind::none : ParamsKind::other);
        }
    }
    void store_any(const any& params);
    void store_number(scalar_type omega);
    void store_charges(point_charges_type charges);
    void store_kind(ParamsKind kind);
    void finish_construction(bool default_params);
    void params_changed();
    void check_params(bool for_compute) const;

    static void validate(Operator oper, BraKet braket, int deriv_order, int max_l);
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
    scalar_type prescale_ = 1;
    ScreeningMethod screening_method_ = ScreeningMethod::Original;
    RysMode rys_mode_ = RysMode::automatic;
    ParamsKind params_kind_ = ParamsKind::none;
    scalar_type omega_ = 0;
    point_charges_type charges_;

    std::vector<value_type> storage_;
    target_ptr_vec targets_;
};

}  // namespace gtoint
