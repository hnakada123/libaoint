// SPDX-License-Identifier: Apache-2.0
//
// Integral engine with the libint2::Engine interface.
//
// Every operator of libint2 is implemented, with geometrical derivatives of
// order 0, 1 and 2:
//   * two-body operators, for the brakets xx_xx (4-centre), xs_xx / xx_xs
//     (3-centre) and xs_xs (2-centre): coulomb (1/r12), erf_coulomb,
//     erfc_coulomb, erfx_coulomb, the Gaussian geminal operators cgtg,
//     cgtg_x_coulomb and delcgtg2, stg (exp(-zeta r12)), stg_x_coulomb
//     (Yukawa), delta (delta(r12)) and r12;
//   * one-body operators, for the braket x_x: overlap, kinetic
//     (-1/2 nabla^2), nuclear (the potential -sum_c q_c / |r - C_c| of point
//     charges, set with set_params(make_point_charges(atoms))), erf_nuclear,
//     erfc_nuclear, erfx_nuclear, the multipole moments emultipole1..3 and
//     sphemultipole, and opVop.
// coulomb, erf_coulomb and erfc_coulomb are evaluated by optimized kernels
// (PH+MD, Rys); the other two-body operators, and Coulomb-type integrals
// with a fitting shell beyond max_am(), by a general McMurchie-Davidson
// path written for generality, not speed (src/engine/md_general.hpp).
//
// Largest angular momentum: max_am(deriv_order) (6, 5, 4 for derivative
// orders 0, 1, 2; opVop one less); the fitting shell of a 3- or 2-centre
// integral (the shell alone in its bra or ket) may go up to
// max_am_fitting(deriv_order) (7, 6, 5).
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
//   * for the operators with point charges (nuclear, erf/erfc/erfx_nuclear,
//     opVop) the positions of the charges are differentiated too: the
//     centres are (bra, ket, charge 0, charge 1, ...), i.e. N = 2 + number
//     of charges.  The shell sets of the bra and ket centres hold the
//     derivatives at fixed charges; those of a charge hold the derivatives
//     with respect to its position;
//   * operators with several components (operator_traits<>::nopers: the
//     multipoles, opVop) give nopers shell sets per derivative; with
//     derivatives, set d * nopers + m is component m of derivative d.  (The
//     installed libint2 2.13.1 has no derivatives of these operators, so
//     this layout could not be compared with libint2's.)
//
// Operator parameters follow libint2 as well: the engine has one parameter
// slot, filled by the constructor or set_params() and read by compute(); its
// type is operator_traits<oper>::oper_params_type (braket.h): omega for
// erf_coulomb / erfc_coulomb, (omega, lambda, sigma) for erfx_coulomb, zeta
// for stg / stg_x_coulomb, the (exponent, coefficient) pairs of the
// geminal for cgtg, cgtg_x_coulomb and delcgtg2, point charges for nuclear
// and opVop, (omega, charges) or ((omega, lambda, sigma), charges) for the
// attenuated potentials, the origin for the multipoles.  Constructed
// without parameters, an engine uses operator_traits<oper>::default_params().
// A slot that holds something else is an error, reported with an exception
// derived from std::bad_any_cast (and so from std::bad_cast): by the
// constructor at once, after set_params() by the next compute().
// Differences from libint2, all on the lenient side: a number of any
// arithmetic type is accepted as omega; set(Operator) never clears the slot
// (libint2 forgets the point charges); the constructor accepts and ignores
// parameters given to an operator that takes none; a delcgtg2 engine
// constructed without parameters has the default, a geminal without terms
// (libint2 2.13.1 throws std::bad_any_cast from its constructor).
//
// Screening of two-body integrals, as libint2 defines it, with
// ln_precision = ln(precision()): a primitive pair is estimated by
// ln_scr = ln(max|c1| max|c2|) - mu |AB|^2 (ScreeningMethod::Original, the
// default) or, for the other methods, as ShellPair computes it for
// ScreeningMethod::Conservative (the integrals a Schwarz estimate needs are
// not available at that point); a shell
// quartet whose two best pair estimates do not together exceed ln_precision
// (or one of which is below it) has no integrals: compute() returns null
// targets (results()[0] == nullptr) and the caller treats the shell set as
// zero.  Like libint2's default, Original can drop integrals of diffuse
// functions that are not negligible (an (ab|ab) of 3e-13 at the default
// precision has been seen); ScreeningMethod::Conservative, or a precision
// of 0, avoids that.  Inside a quartet the kernels skip primitive pairs with
// |c_a N_a c_b N_b| exp(-mu |AB|^2) < precision.
//
// One deliberate difference in values: Operator::r12 gives the integrals of
// r12.  libint2 2.13.1 returns rho = p q / (p + q) times that for every
// primitive quartet (p, q the exponents of the bra and ket pairs), which is
// the integral itself only where rho = 1.

#pragma once

#include "libaoint/braket.h"
#include "libaoint/config.h"
#include "libaoint/initialize.h"
#include "libaoint/shell.h"
#include "libaoint/shellpair.h"

#include <array>
#include <cstddef>
#include <iosfwd>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace libaoint {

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
constexpr std::size_t nderivorders_2body = LIBAOINT_MAX_DERIV_ORDER + 1;

/// libaoint extension: how the quartets evaluated by Rys quadrature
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
    using value_type = libaoint::value_type;
    using scalar_type = libaoint::scalar_type;
    using real_t = double;
    using target_ptr_vec = std::vector<const value_type*>;
    /// Parameters of Operator::nuclear: (charge, position) of every point
    /// charge, as returned by make_point_charges().
    using point_charges_type = operator_traits<Operator::nuclear>::oper_params_type;
    /// libaoint extension: per-atom Gaussian nuclear charge parameters
    /// (charge, position, zeta), as returned by make_gaussian_charges().
    using gaussian_charges_type = GaussianCharges;

    /// Largest number of shell sets of a two-body compute call (the second
    /// derivatives of a 4-centre integral).  The nuclear operator produces
    /// more when it has many point charges: use nshellsets().
    static constexpr unsigned int max_ntargets = 78;

    /// The type of the constructor's `params` argument when none is given:
    /// "the default parameters of the operator".
    struct empty_pod {};

    /// Thrown when a shell's angular momentum exceeds what the engine was
    /// constructed for (max_l) or what libaoint supports.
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
            : std::logic_error(std::string("libaoint::Engine::lmax_exceeded: ") + task_name +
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
                  "libaoint::Engine: compute() called on a default-initialized Engine")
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

    /// @param oper        operator (any of libint2's; see the top of this file)
    /// @param max_nprim   largest number of primitives per shell (accepted
    ///                    for compatibility; libaoint has no such limit)
    /// @param max_l       largest shell angular momentum to be used
    /// @param deriv_order geometrical derivative order (0, 1 or 2)
    /// @param precision   target precision of two-body integrals (the
    ///                    screening described at the top of this file;
    ///                    one-body integrals are not screened); values <= 0
    ///                    mean 0, no screening
    /// @param params      the operator's parameters,
    ///                    operator_traits<oper>::oper_params_type, possibly
    ///                    wrapped in an `any`
    /// @param braket      braket layout (default: xx_xx for 2-body
    ///                    operators, x_x for 1-body operators)
    /// @param screening_method  how primitive pairs are estimated for the
    ///                    screening of shell quartets (top of this file)
    /// @throw std::invalid_argument  braket not valid for the operator,
    ///                    deriv_order not 0, 1 or 2
    /// @throw lmax_exceeded  max_l beyond libaoint's limit for this integral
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
                      "libaoint::Engine::compute takes 2, 3 or 4 shells");
        const Shell* shells[nargs] = {&first_shell, &rest_of_shells...};
        return compute_n(nargs, shells);
    }

    /// One-body integrals of the shell pair.  With deriv_order = 2 and an
    /// operator with point charges the shell sets that mix the positions of
    /// two different charges vanish identically; their pointers all refer
    /// to one shared block of zeros.
    const target_ptr_vec& compute1(const Shell& s1, const Shell& s2);

    /// Two-body integrals of the 4 shells (unit shells in unit positions).
    /// The template arguments must agree with the engine's state.  The
    /// optional shell pairs, if given, supply the pair estimates of the
    /// screening (top of this file) in place of the engine's own; a
    /// screened quartet gives results()[0] == nullptr.
    template <Operator oper, BraKet braket, std::size_t deriv_order>
    const target_ptr_vec& compute2(const Shell& bra1, const Shell& bra2,
                                   const Shell& ket1, const Shell& ket2,
                                   const ShellPair* spbra = nullptr,
                                   const ShellPair* spket = nullptr)
    {
        if (oper != oper_ || braket != braket_ ||
            deriv_order != static_cast<std::size_t>(deriv_order_)) {
            throw std::logic_error(
                "libaoint::Engine::compute2: template arguments do not match the engine");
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
    /// Every entry is set.  An entry computes for the operator, braket and
    /// derivative order of the engine it is called on, which must be those
    /// of its index.
    const std::vector<compute2_ptr_type>& compute2_ptrs() const;

    /// Results of the most recent compute call: nshellsets() pointers
    /// (null before the first call, and for skipped quartets).
    /// The returned pointers remain valid only until the next compute/set/
    /// set_params call on this Engine or its destruction.
    const target_ptr_vec& results() const { return targets_; }

    /// Number of shell sets produced by each compute call.
    unsigned int nshellsets() const;

    /// Changes the operator.  As in libint2 the braket becomes the default
    /// braket of the new operator when the operator changes.
    Engine& set(Operator new_oper);
    Engine& set(BraKet new_braket);

    /// How primitive pairs are estimated for the screening of shell
    /// quartets (top of this file).
    Engine& set(ScreeningMethod screening_method)
    {
        screening_method_ = screening_method;
        return *this;
    }
    ScreeningMethod screening_method() const { return screening_method_; }

    /// Normalization of the functions of Cartesian shells in the results:
    /// `standard` (the default) gives every function the factor that
    /// normalizes x^l, with `uniform` every function has unit norm.  Solid
    /// harmonic shells are not affected.
    Engine& set(CartesianShellNormalization norm);
    CartesianShellNormalization cartesian_shell_normalization() const
    {
        return cartesian_normalization_;
    }

    /// The order of the solid harmonics in the results: the value of
    /// libaoint::solid_harmonics_ordering() when the engine was constructed.
    SHGShellOrdering solid_harmonics_ordering() const { return solid_harmonics_ordering_; }

    /// Fills the parameter slot (see the top of this file) with a value of
    /// the operator's operator_traits<>::oper_params_type, which may be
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
    /// @throw lmax_exceeded if `L` is beyond libaoint's limit
    Engine& set_max_l(std::size_t L);

    /// libaoint extension (not in libint2): select the Rys algorithm.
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

    /// libaoint extensions: the parameters in the slot.  omega() is the number
    /// (omega or zeta) or the first of three numbers, 0 if the slot holds
    /// neither; point_charges() and geminal() are empty and origin() is the
    /// zero vector when the slot holds something else.
    scalar_type omega() const { return omega_; }
    const point_charges_type& point_charges() const { return charges_; }
    /// Per-charge Gaussian nuclear exponents (empty if all charges are point charges).
    const std::vector<scalar_type>& charge_zetas() const { return charge_zetas_; }
    const ContractedGaussianGeminal& geminal() const { return geminal_; }
    std::array<scalar_type, 3> origin() const;

    /// Number of components of the operator (operator_traits<>::nopers):
    /// the shell sets of every geometrical derivative.
    unsigned int nopers() const;

    /// Number of operator parameter sets, as in libint2: the number of
    /// point charges for the operators that have them, 1 otherwise.
    unsigned int nparams() const;

    /// libint2 prints profiling data here; libaoint has none.
    void print_timers() const {}
    void print_timers(std::ostream&) const {}

private:
    // What the parameter slot holds: nothing, one number, point charges, a
    // number and point charges, three numbers and point charges, three
    // numbers, a contracted Gaussian geminal, or a value no operator takes.
    enum class ParamsKind {
        none,
        number,
        charges,
        number_charges,
        triple_charges,
        triple,
        geminal,
        other,
    };
    using triple_type = std::array<scalar_type, 3>;

    template <typename Params>
    void store_params(const Params& params)
    {
        using P = std::decay_t<Params>;
        if constexpr (std::is_same_v<P, any>) {
            store_any(params);
        } else if constexpr (std::is_arithmetic_v<P>) {
            store(ParamsKind::number, {{static_cast<scalar_type>(params), 0, 0}}, {}, {}, {});
        } else if constexpr (std::is_convertible_v<const P&, point_charges_type>) {
            store(ParamsKind::charges, {{0, 0, 0}}, params, {}, {});
        } else if constexpr (std::is_convertible_v<const P&, gaussian_charges_type>) {
            store_gaussian_charges(ParamsKind::charges, {{0, 0, 0}}, params);
        } else if constexpr (std::is_convertible_v<const P&, ContractedGaussianGeminal>) {
            store(ParamsKind::geminal, {{0, 0, 0}}, {}, {}, params);
        } else if constexpr (std::is_convertible_v<const P&, triple_type>) {
            store(ParamsKind::triple, params, {}, {}, {});
        } else if constexpr (std::is_convertible_v<
                                 const P&, std::tuple<scalar_type, point_charges_type>>) {
            const std::tuple<scalar_type, point_charges_type> t = params;
            store(ParamsKind::number_charges, {{std::get<0>(t), 0, 0}}, std::get<1>(t), {}, {});
        } else if constexpr (std::is_convertible_v<
                                 const P&, std::tuple<scalar_type, gaussian_charges_type>>) {
            const std::tuple<scalar_type, gaussian_charges_type> t = params;
            store_gaussian_charges(ParamsKind::number_charges, {{std::get<0>(t), 0, 0}},
                                   std::get<1>(t));
        } else if constexpr (std::is_convertible_v<
                                 const P&, std::tuple<triple_type, point_charges_type>>) {
            const std::tuple<triple_type, point_charges_type> t = params;
            store(ParamsKind::triple_charges, std::get<0>(t), std::get<1>(t), {}, {});
        } else if constexpr (std::is_convertible_v<
                                 const P&, std::tuple<triple_type, gaussian_charges_type>>) {
            const std::tuple<triple_type, gaussian_charges_type> t = params;
            store_gaussian_charges(ParamsKind::triple_charges, std::get<0>(t), std::get<1>(t));
        } else {
            // an empty type means "no parameters"; anything else is kept
            // only as "something this engine cannot use"
            store(std::is_empty_v<P> ? ParamsKind::none : ParamsKind::other, {{0, 0, 0}}, {}, {},
                  {});
        }
    }
    void store_any(const any& params);
    void store(ParamsKind kind, const triple_type& numbers, point_charges_type charges,
               std::vector<scalar_type> charge_zetas, ContractedGaussianGeminal geminal);
    void store_gaussian_charges(ParamsKind kind, const triple_type& numbers,
                                const gaussian_charges_type& gcharges);
    void store_default_params();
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
    scalar_type ln_precision_ = -36.043653389117156;  // ln(DBL_EPSILON)
    scalar_type prescale_ = 1;
    ScreeningMethod screening_method_ = ScreeningMethod::Original;
    CartesianShellNormalization cartesian_normalization_ = CartesianShellNormalization::standard;
    SHGShellOrdering solid_harmonics_ordering_ = SHGShellOrdering_Standard;
    RysMode rys_mode_ = RysMode::automatic;
    ParamsKind params_kind_ = ParamsKind::none;
    scalar_type omega_ = 0;              // the number, or the first of three
    triple_type triple_{{0, 0, 0}};      // the three numbers
    point_charges_type charges_;
    std::vector<scalar_type> charge_zetas_;
    ContractedGaussianGeminal geminal_;

    std::vector<value_type> storage_;
    target_ptr_vec targets_;
};

}  // namespace libaoint
