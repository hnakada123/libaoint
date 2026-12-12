// SPDX-License-Identifier: Apache-2.0
//
// Operators, bra-ket layouts and operator traits, with the names, integer
// values and parameter types of libint2 (braket.h / engine.h).

#pragma once

#include <any>
#include <array>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace libaoint {

using value_type = double;   ///< type of the integrals
using scalar_type = double;  ///< type of exponents, coefficients, parameters

/// Type-erased operator parameters (libint2::any).
using any = std::any;
using std::any_cast;
using std::bad_any_cast;

/// Operators of libint2, with libint2's integer values; Engine implements
/// all of them (engine.h).
enum class Operator {
    overlap = 0,     ///< 1
    kinetic,         ///< -1/2 nabla^2
    nuclear,         ///< potential of point charges, -sum_c q_c / |r - C_c|
    erf_nuclear,     ///< the same with erf(omega x)/x in place of 1/x
    erfc_nuclear,    ///< the same with erfc(omega x)/x
    erfx_nuclear,    ///< the same with (lambda erf(omega x) + sigma erfc(omega x))/x
    emultipole1,     ///< 1 and the first moments x, y, z about an origin
    emultipole2,     ///< those and the 6 second moments xx, xy, ..., zz
    emultipole3,     ///< those and the 10 third moments xxx, xxy, ..., zzz
    sphemultipole,   ///< the 25 multipole moments of orders 0 to 4 in spherical form
    opVop,           ///< (sigma.p) V (sigma.p)
    delta,           ///< delta(r12)
    coulomb,         ///< 1/r12
    r12_m1 = coulomb,
    cgtg,            ///< Gaussian geminal, sum_i c_i exp(-a_i r12^2)
    cgtg_x_coulomb,  ///< cgtg / r12
    delcgtg2,        ///< |nabla cgtg|^2
    r12,             ///< r12
    r12_1 = r12,
    erf_coulomb,     ///< erf(omega r12)/r12
    erfc_coulomb,    ///< erfc(omega r12)/r12
    erfx_coulomb,    ///< (lambda erf(omega r12) + sigma erfc(omega r12))/r12
    stg,             ///< exp(-zeta r12)
    stg_x_coulomb,   ///< exp(-zeta r12)/r12
    yukawa = stg_x_coulomb,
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

/// Number of particles an operator acts on (1 or 2).
/// @throw std::logic_error for a value that is not an operator
constexpr int rank(Operator oper)
{
    if (oper >= Operator::first_1body_oper && oper <= Operator::last_1body_oper) return 1;
    if (oper >= Operator::first_2body_oper && oper <= Operator::last_2body_oper) return 2;
    throw std::logic_error("libaoint::rank(Operator): the value names no operator");
}

/// Number of shells a braket takes, the unit shells of xs_xx, xx_xs and
/// xs_xs not counted (2, 3 or 4).
/// @throw std::logic_error for a value that is not a braket
constexpr int rank(BraKet braket)
{
    switch (braket) {
    case BraKet::xx_xx: return 4;
    case BraKet::xs_xx:
    case BraKet::xx_xs: return 3;
    case BraKet::x_x:
    case BraKet::xs_xs: return 2;
    default: break;
    }
    throw std::logic_error("libaoint::rank(BraKet): the value names no braket");
}

/// x_x for one-body operators, xx_xx for two-body operators.
/// @throw std::logic_error for a value that is not an operator
constexpr BraKet default_braket(Operator oper)
{
    return rank(oper) == 1 ? BraKet::x_x : BraKet::xx_xx;
}

/// Parameters of the Gaussian geminal operators: (exponent, coefficient)
/// of every primitive geminal.
using ContractedGaussianGeminal = std::vector<std::pair<double, double>>;

/// libaoint extension: nuclear charge with optional finite Gaussian charge
/// distribution rho_c(r) = charge * (zeta / pi)^(3/2) * exp(-zeta |r - center|^2).
/// zeta == 0 (or +inf) represents a point charge; zeta > 0 represents a
/// Gaussian nuclear charge whose potential is -charge * erf(sqrt(zeta) r) / r.
struct GaussianCharge {
    scalar_type charge = 0;
    std::array<scalar_type, 3> center{{0, 0, 0}};
    scalar_type zeta = 0;
};
using GaussianCharges = std::vector<GaussianCharge>;

namespace detail {

/// An operator without parameters and of one component.  The other bases
/// add a parameter type; they are named after what the parameters are.
struct plain_operator_traits {
    /// operators without parameters take this empty type
    struct oper_params_type {};
    static oper_params_type default_params() { return {}; }
    /// number of shell sets the operator produces per geometrical derivative
    static constexpr unsigned int nopers = 1;
    /// order of the derivatives of Gaussians the operator involves
    static constexpr unsigned int intrinsic_deriv_order = 0;
};

/// Point charges: (charge, position) of each.
struct charges_operator_traits : plain_operator_traits {
    using oper_params_type = std::vector<std::pair<scalar_type, std::array<scalar_type, 3>>>;
    static oper_params_type default_params() { return {}; }
};

/// A range-separation parameter omega and point charges.
struct attenuated_charges_operator_traits : plain_operator_traits {
    using oper_params_type = std::tuple<scalar_type, charges_operator_traits::oper_params_type>;
    static oper_params_type default_params() { return {}; }
};

/// The origin of the multipole moments.
struct origin_operator_traits : plain_operator_traits {
    using oper_params_type = std::array<scalar_type, 3>;
    static oper_params_type default_params() { return {}; }
};

/// A contracted Gaussian geminal.
struct geminal_operator_traits : plain_operator_traits {
    using oper_params_type = ContractedGaussianGeminal;
    static oper_params_type default_params() { return {}; }
};

/// One number: omega of the attenuated Coulomb operators, zeta of the Slater
/// geminals.
struct number_operator_traits : plain_operator_traits {
    using oper_params_type = scalar_type;
    static oper_params_type default_params() { return {}; }
};

}  // namespace detail

/// Properties of an operator: the type of its parameters
/// (oper_params_type, what Engine::set_params() takes), their default value
/// (default_params(): no charges, zeros), and the number of its components
/// (nopers).  The specializations follow the order of the enumerators.
template <Operator>
struct operator_traits : detail::plain_operator_traits {};

/// nuclear: the point charges.
template <>
struct operator_traits<Operator::nuclear> : detail::charges_operator_traits {};

/// erf_nuclear, erfc_nuclear: (omega, point charges).
template <>
struct operator_traits<Operator::erf_nuclear> : detail::attenuated_charges_operator_traits {};
template <>
struct operator_traits<Operator::erfc_nuclear> : detail::attenuated_charges_operator_traits {};

/// erfx_nuclear: ((omega, lambda, sigma), point charges).
template <>
struct operator_traits<Operator::erfx_nuclear> : detail::plain_operator_traits {
    using oper_params_type = std::tuple<std::array<scalar_type, 3>,
                                        detail::charges_operator_traits::oper_params_type>;
    static oper_params_type default_params() { return {}; }
};

/// emultipole1: the origin; 4 components, 1 and x, y, z.
template <>
struct operator_traits<Operator::emultipole1> : detail::origin_operator_traits {
    static constexpr unsigned int nopers = 4;
};

/// emultipole2: the origin; 10 components, those and the 6 second moments.
template <>
struct operator_traits<Operator::emultipole2> : detail::origin_operator_traits {
    static constexpr unsigned int nopers = 10;
};

/// emultipole3: the origin; 20 components, those and the 10 third moments.
template <>
struct operator_traits<Operator::emultipole3> : detail::origin_operator_traits {
    static constexpr unsigned int nopers = 20;
};

/// sphemultipole: the origin; 25 components, 2 l + 1 for each order l = 0..4.
template <>
struct operator_traits<Operator::sphemultipole> : detail::origin_operator_traits {
    static constexpr unsigned int nopers = 25;
};

/// opVop: the point charges; 4 components, p.Vp and the three of p x Vp.
/// Its integrals involve second derivatives of the Gaussians.
template <>
struct operator_traits<Operator::opVop> : detail::charges_operator_traits {
    static constexpr unsigned int nopers = 4;
    static constexpr unsigned int intrinsic_deriv_order = 2;
};

/// cgtg, cgtg_x_coulomb, delcgtg2: the geminal.
template <>
struct operator_traits<Operator::cgtg> : detail::geminal_operator_traits {};
template <>
struct operator_traits<Operator::cgtg_x_coulomb> : detail::geminal_operator_traits {};
template <>
struct operator_traits<Operator::delcgtg2> : detail::geminal_operator_traits {};

/// erf_coulomb, erfc_coulomb: the range-separation parameter omega.
template <>
struct operator_traits<Operator::erf_coulomb> : detail::number_operator_traits {};
template <>
struct operator_traits<Operator::erfc_coulomb> : detail::number_operator_traits {};

/// erfx_coulomb: (omega, lambda, sigma).
template <>
struct operator_traits<Operator::erfx_coulomb> : detail::plain_operator_traits {
    using oper_params_type = std::array<scalar_type, 3>;
    static oper_params_type default_params() { return {}; }
};

/// stg, stg_x_coulomb: the exponent zeta.
template <>
struct operator_traits<Operator::stg> : detail::number_operator_traits {};
template <>
struct operator_traits<Operator::stg_x_coulomb> : detail::number_operator_traits {};

/// The default parameters of an operator that is known only at run time:
/// operator_traits<oper>::default_params() wrapped in an any.
/// @throw std::logic_error for a value that is not an operator
inline any default_params(const Operator& oper)
{
    switch (oper) {
    case Operator::overlap: return operator_traits<Operator::overlap>::default_params();
    case Operator::kinetic: return operator_traits<Operator::kinetic>::default_params();
    case Operator::nuclear: return operator_traits<Operator::nuclear>::default_params();
    case Operator::erf_nuclear: return operator_traits<Operator::erf_nuclear>::default_params();
    case Operator::erfc_nuclear: return operator_traits<Operator::erfc_nuclear>::default_params();
    case Operator::erfx_nuclear: return operator_traits<Operator::erfx_nuclear>::default_params();
    case Operator::emultipole1: return operator_traits<Operator::emultipole1>::default_params();
    case Operator::emultipole2: return operator_traits<Operator::emultipole2>::default_params();
    case Operator::emultipole3: return operator_traits<Operator::emultipole3>::default_params();
    case Operator::sphemultipole: return operator_traits<Operator::sphemultipole>::default_params();
    case Operator::opVop: return operator_traits<Operator::opVop>::default_params();
    case Operator::delta: return operator_traits<Operator::delta>::default_params();
    case Operator::coulomb: return operator_traits<Operator::coulomb>::default_params();
    case Operator::cgtg: return operator_traits<Operator::cgtg>::default_params();
    case Operator::cgtg_x_coulomb: return operator_traits<Operator::cgtg_x_coulomb>::default_params();
    case Operator::delcgtg2: return operator_traits<Operator::delcgtg2>::default_params();
    case Operator::r12: return operator_traits<Operator::r12>::default_params();
    case Operator::erf_coulomb: return operator_traits<Operator::erf_coulomb>::default_params();
    case Operator::erfc_coulomb: return operator_traits<Operator::erfc_coulomb>::default_params();
    case Operator::erfx_coulomb: return operator_traits<Operator::erfx_coulomb>::default_params();
    case Operator::stg: return operator_traits<Operator::stg>::default_params();
    case Operator::stg_x_coulomb: return operator_traits<Operator::stg_x_coulomb>::default_params();
    default: break;
    }
    throw std::logic_error("libaoint::default_params(Operator): the value names no operator");
}

}  // namespace libaoint
