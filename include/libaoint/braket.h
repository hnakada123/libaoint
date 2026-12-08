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
    overlap = 0,     ///< overlap
    kinetic,         ///< -1/2 nabla^2
    nuclear,         ///< potential of point charges
    erf_nuclear,     ///< erf-attenuated potential of point charges
    erfc_nuclear,    ///< erfc-attenuated potential of point charges
    erfx_nuclear,    ///< mixture of the two
    emultipole1,     ///< overlap + electric dipole moment
    emultipole2,     ///< ... + quadrupole moment
    emultipole3,     ///< ... + octupole moment
    sphemultipole,   ///< spherical electric multipole moments
    opVop,           ///< (sigma.p) V (sigma.p)
    delta,           ///< delta(r12)
    coulomb,         ///< 1/r12
    r12_m1 = coulomb,
    cgtg,            ///< contracted Gaussian geminal
    cgtg_x_coulomb,  ///< contracted Gaussian geminal times 1/r12
    delcgtg2,        ///< |nabla (contracted Gaussian geminal)|^2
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
    return (oper >= Operator::first_1body_oper && oper <= Operator::last_1body_oper) ? 1
         : (oper >= Operator::first_2body_oper && oper <= Operator::last_2body_oper) ? 2
         : throw std::logic_error("libaoint::rank(Operator): invalid operator");
}

/// Number of shells a braket takes, the unit shells of xs_xx, xx_xs and
/// xs_xs not counted (2, 3 or 4).
/// @throw std::logic_error for a value that is not a braket
constexpr int rank(BraKet braket)
{
    return (braket == BraKet::x_x || braket == BraKet::xs_xs) ? 2
         : (braket == BraKet::xs_xx || braket == BraKet::xx_xs) ? 3
         : braket == BraKet::xx_xx ? 4
         : throw std::logic_error("libaoint::rank(BraKet): invalid braket");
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

/// What an operator has unless its operator_traits says otherwise.
struct default_operator_traits {
    /// operators without parameters take this empty type
    struct oper_params_type {};
    static oper_params_type default_params() { return oper_params_type{}; }
    /// number of shell sets the operator produces per geometrical derivative
    static constexpr unsigned int nopers = 1;
    /// order of the derivatives of Gaussians the operator involves
    static constexpr unsigned int intrinsic_deriv_order = 0;
};

}  // namespace detail

/// Properties of an operator: the type of its parameters
/// (oper_params_type, what Engine::set_params() takes), their default value
/// (default_params()), and the number of its components (nopers).
template <Operator Op>
struct operator_traits : public detail::default_operator_traits {};

/// nuclear: (charge, position) of every point charge.
template <>
struct operator_traits<Operator::nuclear> : public detail::default_operator_traits {
    using oper_params_type = std::vector<std::pair<scalar_type, std::array<scalar_type, 3>>>;
    static oper_params_type default_params() { return oper_params_type{}; }
};

/// opVop: the point charges; p.Vp and the three components of p x Vp.
template <>
struct operator_traits<Operator::opVop> : public operator_traits<Operator::nuclear> {
    static constexpr unsigned int nopers = 4;
    static constexpr unsigned int intrinsic_deriv_order = 2;
};

/// erf_nuclear: (omega, point charges).
template <>
struct operator_traits<Operator::erf_nuclear> : public detail::default_operator_traits {
    using oper_params_type =
        std::tuple<scalar_type, operator_traits<Operator::nuclear>::oper_params_type>;
    static oper_params_type default_params()
    {
        return oper_params_type{0, operator_traits<Operator::nuclear>::default_params()};
    }
};

/// erfc_nuclear: (omega, point charges).
template <>
struct operator_traits<Operator::erfc_nuclear> : public operator_traits<Operator::erf_nuclear> {};

/// erfx_nuclear: ((omega, lambda, sigma), point charges).
template <>
struct operator_traits<Operator::erfx_nuclear> : public detail::default_operator_traits {
    using oper_params_type = std::tuple<std::array<scalar_type, 3>,
                                        operator_traits<Operator::nuclear>::oper_params_type>;
    static oper_params_type default_params()
    {
        return oper_params_type{std::array<scalar_type, 3>{{0, 0, 0}},
                                operator_traits<Operator::nuclear>::default_params()};
    }
};

/// emultipole1: the origin; overlap and the 3 components of the dipole.
template <>
struct operator_traits<Operator::emultipole1> : public detail::default_operator_traits {
    using oper_params_type = std::array<double, 3>;
    static oper_params_type default_params() { return oper_params_type{{0, 0, 0}}; }
    static constexpr unsigned int nopers = 4;
};

/// emultipole2: ... and the 6 components of the quadrupole.
template <>
struct operator_traits<Operator::emultipole2> : public operator_traits<Operator::emultipole1> {
    static constexpr unsigned int nopers = operator_traits<Operator::emultipole1>::nopers + 6;
};

/// emultipole3: ... and the 10 components of the octupole.
template <>
struct operator_traits<Operator::emultipole3> : public operator_traits<Operator::emultipole1> {
    static constexpr unsigned int nopers = operator_traits<Operator::emultipole2>::nopers + 10;
};

/// sphemultipole: the origin; spherical multipoles of orders 0 to 4.
template <>
struct operator_traits<Operator::sphemultipole> : public operator_traits<Operator::emultipole1> {
    static constexpr unsigned int nopers = (4 + 1) * (4 + 1);
};

namespace detail {
struct geminal_operator_traits : public default_operator_traits {
    using oper_params_type = ContractedGaussianGeminal;
    static oper_params_type default_params() { return oper_params_type{}; }
};
struct number_operator_traits : public default_operator_traits {
    using oper_params_type = scalar_type;
    static oper_params_type default_params() { return oper_params_type{0}; }
};
}  // namespace detail

template <>
struct operator_traits<Operator::cgtg> : public detail::geminal_operator_traits {};
template <>
struct operator_traits<Operator::cgtg_x_coulomb> : public detail::geminal_operator_traits {};
template <>
struct operator_traits<Operator::delcgtg2> : public detail::geminal_operator_traits {};

/// erf_coulomb, erfc_coulomb: the range-separation parameter omega.
template <>
struct operator_traits<Operator::erf_coulomb> : public detail::number_operator_traits {};
template <>
struct operator_traits<Operator::erfc_coulomb> : public detail::number_operator_traits {};

/// erfx_coulomb: (omega, lambda, sigma).
template <>
struct operator_traits<Operator::erfx_coulomb> : public detail::default_operator_traits {
    using oper_params_type = std::array<scalar_type, 3>;
    static oper_params_type default_params() { return oper_params_type{{0, 0, 0}}; }
};

/// stg, stg_x_coulomb: the exponent zeta.
template <>
struct operator_traits<Operator::stg> : public detail::number_operator_traits {};
template <>
struct operator_traits<Operator::stg_x_coulomb> : public detail::number_operator_traits {};

/// The run-time form of operator_traits<oper>::default_params().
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
    throw std::logic_error("libaoint::default_params(Operator): invalid operator");
}

}  // namespace libaoint
