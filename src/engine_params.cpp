// SPDX-License-Identifier: Apache-2.0
//
// Unified operator metadata, `OperatorParamSlot` storage and validation,
// shell validation / derivative-shift attachment, layout helpers, and
// `libaoint::Engine` lifecycle implementation.

#include "engine_params.hpp"

#include "engine/derivative_shift.hpp"
#include "engine/eri_quartet.hpp"
#include "engine/math_tables.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <typeinfo>
#include <utility>

namespace libaoint {

namespace detail {

namespace {

enum class SlotKind {
    none,
    number,
    charges,
    number_charges,
    triple_charges,
    triple,
    geminal,
    other,
};

SlotKind slot_kind(const OperatorParamSlot::Variant& v) noexcept
{
    if (std::holds_alternative<std::monostate>(v)) return SlotKind::none;
    if (std::holds_alternative<scalar_type>(v)) return SlotKind::number;
    if (std::holds_alternative<OperatorParamSlot::triple_type>(v)) return SlotKind::triple;
    if (std::holds_alternative<OperatorParamSlot::ChargesPayload>(v)) return SlotKind::charges;
    if (std::holds_alternative<OperatorParamSlot::NumberChargesPayload>(v)) {
        return SlotKind::number_charges;
    }
    if (std::holds_alternative<OperatorParamSlot::TripleChargesPayload>(v)) {
        return SlotKind::triple_charges;
    }
    if (std::holds_alternative<ContractedGaussianGeminal>(v)) return SlotKind::geminal;
    return SlotKind::other;
}

OperatorParamSlot::ChargesPayload unpack_gaussian_charges(
    const OperatorParamSlot::gaussian_charges_type& gcharges)
{
    OperatorParamSlot::ChargesPayload out;
    out.charges.reserve(gcharges.size());
    out.charge_zetas.reserve(gcharges.size());
    bool any_nonzero = false;
    for (const auto& gc : gcharges) {
        out.charges.emplace_back(gc.charge, gc.center);
        out.charge_zetas.push_back(gc.zeta);
        if (gc.zeta != 0.0) any_nonzero = true;
    }
    if (!any_nonzero) out.charge_zetas.clear();
    return out;
}

const OperatorParamSlot::ChargesPayload* charges_payload_ptr(
    const OperatorParamSlot::Variant& v) noexcept
{
    if (const auto* c = std::get_if<OperatorParamSlot::ChargesPayload>(&v)) return c;
    if (const auto* nc = std::get_if<OperatorParamSlot::NumberChargesPayload>(&v)) {
        return &nc->charges;
    }
    if (const auto* tc = std::get_if<OperatorParamSlot::TripleChargesPayload>(&v)) {
        return &tc->charges;
    }
    return nullptr;
}

}  // namespace

// ---------------------------------------------------------------------------
// OperatorParamSlot implementation
// ---------------------------------------------------------------------------

void OperatorParamSlot::set_charges(point_charges_type c)
{
    data_.emplace<ChargesPayload>(ChargesPayload{std::move(c), {}});
}

void OperatorParamSlot::set_gaussian_charges(const gaussian_charges_type& gc)
{
    data_.emplace<ChargesPayload>(unpack_gaussian_charges(gc));
}

void OperatorParamSlot::set_number_charges(scalar_type w, point_charges_type c)
{
    data_.emplace<NumberChargesPayload>(
        NumberChargesPayload{w, ChargesPayload{std::move(c), {}}});
}

void OperatorParamSlot::set_number_gaussian_charges(
    scalar_type w, const gaussian_charges_type& gc)
{
    data_.emplace<NumberChargesPayload>(
        NumberChargesPayload{w, unpack_gaussian_charges(gc)});
}

void OperatorParamSlot::set_triple_charges(const triple_type& t, point_charges_type c)
{
    data_.emplace<TripleChargesPayload>(
        TripleChargesPayload{t, ChargesPayload{std::move(c), {}}});
}

void OperatorParamSlot::set_triple_gaussian_charges(
    const triple_type& t, const gaussian_charges_type& gc)
{
    data_.emplace<TripleChargesPayload>(
        TripleChargesPayload{t, unpack_gaussian_charges(gc)});
}

void OperatorParamSlot::set_geminal(ContractedGaussianGeminal g)
{
    data_.emplace<ContractedGaussianGeminal>(std::move(g));
}

void OperatorParamSlot::store_any(const any& params)
{
    using number_charges = std::tuple<scalar_type, point_charges_type>;
    using number_gcharges = std::tuple<scalar_type, gaussian_charges_type>;
    using triple_charges = std::tuple<triple_type, point_charges_type>;
    using triple_gcharges = std::tuple<triple_type, gaussian_charges_type>;

    if (const auto* number = any_cast<scalar_type>(&params)) {
        set_number(*number);
    } else if (const auto* charges = any_cast<point_charges_type>(&params)) {
        set_charges(*charges);
    } else if (const auto* gcharges = any_cast<gaussian_charges_type>(&params)) {
        set_gaussian_charges(*gcharges);
    } else if (const auto* nc = any_cast<number_charges>(&params)) {
        set_number_charges(std::get<0>(*nc), std::get<1>(*nc));
    } else if (const auto* ngc = any_cast<number_gcharges>(&params)) {
        set_number_gaussian_charges(std::get<0>(*ngc), std::get<1>(*ngc));
    } else if (const auto* tc = any_cast<triple_charges>(&params)) {
        set_triple_charges(std::get<0>(*tc), std::get<1>(*tc));
    } else if (const auto* tgc = any_cast<triple_gcharges>(&params)) {
        set_triple_gaussian_charges(std::get<0>(*tgc), std::get<1>(*tgc));
    } else if (const auto* tr = any_cast<triple_type>(&params)) {
        set_triple(*tr);
    } else if (const auto* gem = any_cast<ContractedGaussianGeminal>(&params)) {
        set_geminal(*gem);
    } else if (params.has_value() &&
               (params.type() == typeid(default_operator_traits::oper_params_type) ||
                params.type() == typeid(Engine::empty_pod))) {
        reset();
    } else {
        set_invalid();
    }
}

void OperatorParamSlot::apply_defaults_if_empty(Operator oper)
{
    if (!is_empty()) return;
    switch (oper) {
    case Operator::nuclear:
    case Operator::opVop:
        set_charges({});
        break;
    case Operator::erf_nuclear:
    case Operator::erfc_nuclear:
        set_number_charges(0.0, {});
        break;
    case Operator::erfx_nuclear:
        set_triple_charges({{0.0, 0.0, 0.0}}, {});
        break;
    case Operator::emultipole1:
    case Operator::emultipole2:
    case Operator::emultipole3:
    case Operator::sphemultipole:
    case Operator::erfx_coulomb:
        set_triple({{0.0, 0.0, 0.0}});
        break;
    case Operator::erf_coulomb:
    case Operator::erfc_coulomb:
    case Operator::stg:
    case Operator::stg_x_coulomb:
        set_number(0.0);
        break;
    case Operator::cgtg:
    case Operator::cgtg_x_coulomb:
    case Operator::delcgtg2:
        set_geminal({});
        break;
    default:
        break;
    }
}

scalar_type OperatorParamSlot::omega() const noexcept
{
    if (const auto* v = std::get_if<scalar_type>(&data_)) return *v;
    if (const auto* t = std::get_if<triple_type>(&data_)) return (*t)[0];
    if (const auto* nc = std::get_if<NumberChargesPayload>(&data_)) return nc->omega;
    if (const auto* tc = std::get_if<TripleChargesPayload>(&data_)) return tc->triple[0];
    return 0.0;
}

OperatorParamSlot::triple_type OperatorParamSlot::triple() const noexcept
{
    if (const auto* t = std::get_if<triple_type>(&data_)) return *t;
    if (const auto* tc = std::get_if<TripleChargesPayload>(&data_)) return tc->triple;
    if (const auto* v = std::get_if<scalar_type>(&data_)) return {{*v, 0.0, 0.0}};
    if (const auto* nc = std::get_if<NumberChargesPayload>(&data_)) {
        return {{nc->omega, 0.0, 0.0}};
    }
    return {{0.0, 0.0, 0.0}};
}

OperatorParamSlot::triple_type OperatorParamSlot::origin() const noexcept
{
    if (const auto* t = std::get_if<triple_type>(&data_)) return *t;
    return {{0.0, 0.0, 0.0}};
}

const OperatorParamSlot::point_charges_type& OperatorParamSlot::point_charges() const noexcept
{
    static const point_charges_type kEmpty;
    if (const auto* cp = charges_payload_ptr(data_)) return cp->charges;
    return kEmpty;
}

const std::vector<scalar_type>& OperatorParamSlot::charge_zetas() const noexcept
{
    static const std::vector<scalar_type> kEmpty;
    if (const auto* cp = charges_payload_ptr(data_)) return cp->charge_zetas;
    return kEmpty;
}

const ContractedGaussianGeminal& OperatorParamSlot::geminal() const noexcept
{
    static const ContractedGaussianGeminal kEmpty;
    if (const auto* g = std::get_if<ContractedGaussianGeminal>(&data_)) return *g;
    return kEmpty;
}

void ParamValidationStatus::rethrow() const
{
    if (kind == ParamErrorKind::bad_params) {
        throw Engine::bad_params(message);
    }
    if (kind == ParamErrorKind::missing_charges) {
        throw std::logic_error(message);
    }
    throw std::invalid_argument(message);
}

ParamValidationStatus validate_operator_params(
    Operator oper,
    const OperatorParamSlot& slot,
    double prescale,
    bool check_values,
    const char* caller)
{
    if (check_values && !std::isfinite(prescale)) {
        return {ParamErrorKind::invalid_value,
                std::string(caller) + ": prescale must be finite"};
    }

    const SlotKind actual = slot_kind(slot.variant());
    const char* held = "a value of another type";
    switch (actual) {
    case SlotKind::none: held = "no parameters"; break;
    case SlotKind::number: held = "a number"; break;
    case SlotKind::charges: held = "point charges"; break;
    case SlotKind::number_charges: held = "a number and point charges"; break;
    case SlotKind::triple_charges: held = "three numbers and point charges"; break;
    case SlotKind::triple: held = "three numbers"; break;
    case SlotKind::geminal: held = "a contracted Gaussian geminal"; break;
    case SlotKind::other: break;
    }

    SlotKind wanted = SlotKind::none;
    const char* what = nullptr;
    const char* how = nullptr;
    switch (oper) {
    case Operator::nuclear:
    case Operator::opVop:
        wanted = SlotKind::charges;
        what = "point charges (Engine::point_charges_type)";
        how = "set_params(make_point_charges(atoms))";
        break;
    case Operator::erf_nuclear:
    case Operator::erfc_nuclear:
        wanted = SlotKind::number_charges;
        what = "the attenuation parameter omega and point charges "
               "(std::tuple<double, Engine::point_charges_type>)";
        how = "set_params(std::make_tuple(omega, make_point_charges(atoms)))";
        break;
    case Operator::erfx_nuclear:
        wanted = SlotKind::triple_charges;
        what = "(omega, lambda, sigma) and point charges "
               "(std::tuple<std::array<double, 3>, Engine::point_charges_type>)";
        how = "set_params(std::make_tuple(std::array<double, 3>{omega, lambda, sigma}, "
              "make_point_charges(atoms)))";
        break;
    case Operator::emultipole1:
    case Operator::emultipole2:
    case Operator::emultipole3:
    case Operator::sphemultipole:
        wanted = SlotKind::triple;
        what = "the origin of the multipole expansion (std::array<double, 3>)";
        how = "set_params(std::array<double, 3>{Ox, Oy, Oz})";
        break;
    case Operator::erf_coulomb:
    case Operator::erfc_coulomb:
        wanted = SlotKind::number;
        what = "a number, the range-separation parameter omega,";
        how = "set_params(omega)";
        break;
    case Operator::stg:
    case Operator::stg_x_coulomb:
        wanted = SlotKind::number;
        what = "a number, the exponent zeta of the Slater-type geminal,";
        how = "set_params(zeta)";
        break;
    case Operator::erfx_coulomb:
        wanted = SlotKind::triple;
        what = "(omega, lambda, sigma) (std::array<double, 3>)";
        how = "set_params(std::array<double, 3>{omega, lambda, sigma})";
        break;
    case Operator::cgtg:
    case Operator::cgtg_x_coulomb:
    case Operator::delcgtg2:
        wanted = SlotKind::geminal;
        what = "a contracted Gaussian geminal (ContractedGaussianGeminal: exponents and "
               "coefficients)";
        how = "set_params(geminal)";
        break;
    default:
        return {};
    }

    const bool empty_is_default =
        is_multipole(oper) || oper == Operator::nuclear || oper == Operator::opVop;
    if (actual != wanted && !(empty_is_default && actual == SlotKind::none)) {
        return {ParamErrorKind::bad_params,
                std::string(caller) + ": this operator takes " + what + " but was given " +
                    held + "; call " + how};
    }

    if (!check_values) return {};

    if (is_nuclear_family(oper) || oper == Operator::opVop) {
        const auto& charges = slot.point_charges();
        if (charges.empty()) {
            return {ParamErrorKind::missing_charges,
                    std::string(caller) +
                        ": this operator requires point charges, but none were given; "
                        "forgot to call set_params()?"};
        }
        for (const auto& q : charges) {
            if (!std::isfinite(q.first) || !std::isfinite(q.second[0]) ||
                !std::isfinite(q.second[1]) || !std::isfinite(q.second[2])) {
                return {ParamErrorKind::invalid_value,
                        std::string(caller) +
                            ": point charges and coordinates must be finite"};
            }
        }
        for (const double z : slot.charge_zetas()) {
            if (std::isnan(z) || z < 0.0) {
                return {ParamErrorKind::invalid_value,
                        std::string(caller) +
                            ": Gaussian nuclear exponent zeta must be non-negative"};
            }
        }
    }

    const double w = slot.omega();
    const auto tr = slot.triple();
    switch (oper) {
    case Operator::erf_nuclear:
    case Operator::erfc_nuclear:
    case Operator::erf_coulomb:
    case Operator::erfc_coulomb:
        if (std::isnan(w)) {
            return {ParamErrorKind::invalid_value,
                    std::string(caller) + ": attenuation parameter must not be NaN"};
        }
        break;
    case Operator::erfx_nuclear:
    case Operator::erfx_coulomb:
        if (std::isnan(tr[0]) || !std::isfinite(tr[1]) || !std::isfinite(tr[2])) {
            return {ParamErrorKind::invalid_value,
                    std::string(caller) + ": invalid erfx parameters"};
        }
        break;
    case Operator::emultipole1:
    case Operator::emultipole2:
    case Operator::emultipole3:
    case Operator::sphemultipole:
        if (!std::isfinite(tr[0]) || !std::isfinite(tr[1]) || !std::isfinite(tr[2])) {
            return {ParamErrorKind::invalid_value,
                    std::string(caller) + ": multipole origin must be finite"};
        }
        break;
    case Operator::stg:
    case Operator::stg_x_coulomb:
        if (!(w >= 0.0) || !std::isfinite(w)) {
            return {ParamErrorKind::invalid_value,
                    std::string(caller) +
                        ": Slater/Yukawa exponent must be finite and non-negative"};
        }
        break;
    case Operator::cgtg:
    case Operator::cgtg_x_coulomb:
    case Operator::delcgtg2:
        for (const auto& g : slot.geminal()) {
            if (!(g.first >= 0.0) || !std::isfinite(g.first) || !std::isfinite(g.second)) {
                return {ParamErrorKind::invalid_value,
                        std::string(caller) +
                            ": Gaussian geminal parameters must be finite with non-negative "
                            "exponents"};
            }
        }
        break;
    default:
        break;
    }
    return {};
}

// ---------------------------------------------------------------------------
// Operator classification & config translation
// ---------------------------------------------------------------------------

bool is_coulomb_family(Operator oper) noexcept
{
    return oper == Operator::coulomb || oper == Operator::erf_coulomb ||
           oper == Operator::erfc_coulomb || oper == Operator::erfx_coulomb;
}

bool is_1body_operator(Operator oper) noexcept
{
    return oper >= Operator::first_1body_oper && oper <= Operator::last_1body_oper;
}

bool is_nuclear_family(Operator oper) noexcept
{
    return oper == Operator::nuclear || oper == Operator::erf_nuclear ||
           oper == Operator::erfc_nuclear || oper == Operator::erfx_nuclear;
}

bool is_multipole(Operator oper) noexcept
{
    return oper == Operator::emultipole1 || oper == Operator::emultipole2 ||
           oper == Operator::emultipole3 || oper == Operator::sphemultipole;
}

int multipole_order(Operator oper) noexcept
{
    switch (oper) {
    case Operator::emultipole1: return 1;
    case Operator::emultipole2: return 2;
    case Operator::emultipole3: return 3;
    default: return 4;  // sphemultipole
    }
}

unsigned int operator_components(Operator oper) noexcept
{
    switch (oper) {
    case Operator::emultipole1: return operator_traits<Operator::emultipole1>::nopers;
    case Operator::emultipole2: return operator_traits<Operator::emultipole2>::nopers;
    case Operator::emultipole3: return operator_traits<Operator::emultipole3>::nopers;
    case Operator::sphemultipole: return operator_traits<Operator::sphemultipole>::nopers;
    case Operator::opVop: return operator_traits<Operator::opVop>::nopers;
    default: return 1;
    }
}

bool is_2body_braket(BraKet b) noexcept
{
    return b == BraKet::xx_xx || b == BraKet::xs_xx || b == BraKet::xx_xs ||
           b == BraKet::xs_xs;
}

bool is_fitting_position(BraKet braket, int pos) noexcept
{
    switch (braket) {
    case BraKet::xs_xx: return pos == 0;
    case BraKet::xx_xs: return pos == 2;
    case BraKet::xs_xs: return pos == 0 || pos == 2;
    default: return false;
    }
}

int largest_l(Operator oper, BraKet braket, int deriv_order) noexcept
{
    if (oper == Operator::opVop) return max_am(deriv_order) - 1;
    const bool fitting = braket == BraKet::xs_xx || braket == BraKet::xx_xs ||
                         braket == BraKet::xs_xs;
    return fitting ? max_am_fitting(deriv_order) : max_am(deriv_order);
}

std::string task_name(Operator oper, BraKet braket, int deriv_order)
{
    std::string name;
    switch (oper) {
    case Operator::overlap: name = "overlap"; break;
    case Operator::kinetic: name = "kinetic"; break;
    case Operator::nuclear:
    case Operator::erf_nuclear:
    case Operator::erfc_nuclear:
    case Operator::erfx_nuclear: name = "elecpot"; break;
    case Operator::emultipole1: name = "1emultipole"; break;
    case Operator::emultipole2: name = "2emultipole"; break;
    case Operator::emultipole3: name = "3emultipole"; break;
    case Operator::sphemultipole: name = "sphemultipole"; break;
    case Operator::opVop: name = "opVop"; break;
    default:
        name = braket == BraKet::xs_xs ? "2eri"
             : (braket == BraKet::xs_xx || braket == BraKet::xx_xs) ? "3eri"
                                                                    : "eri";
        break;
    }
    if (deriv_order > 0) name += std::to_string(deriv_order);
    return name;
}

[[noreturn]] void throw_lmax_exceeded(Operator oper, BraKet braket, int deriv_order,
                                      std::size_t largest_supported, std::size_t requested)
{
    // libint2 reports the first unsupported angular momentum as the limit
    throw Engine::lmax_exceeded(task_name(oper, braket, deriv_order).c_str(),
                                largest_supported + 1, requested);
}

std::array<bool, 4> unit_positions(BraKet b) noexcept
{
    switch (b) {
    case BraKet::xs_xx: return {false, true, false, false};
    case BraKet::xx_xs: return {false, false, false, true};
    case BraKet::xs_xs: return {false, true, false, true};
    default: return {false, false, false, false};
    }
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* context)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(context) + ": size overflow");
    }
    return a * b;
}

std::size_t checked_nshellsets(Operator oper, BraKet braket, int deriv_order,
                               std::size_t ncharges)
{
    if (oper == Operator::invalid || braket == BraKet::invalid) return 0;
    const auto base_centers = static_cast<std::size_t>(rank(braket));
    const std::size_t extra =
        (is_nuclear_family(oper) || oper == Operator::opVop) ? ncharges : 0;
    if (extra > std::numeric_limits<std::size_t>::max() - base_centers) {
        throw std::overflow_error("libaoint::Engine::nshellsets: too many centres");
    }
    const std::size_t ncenter = base_centers + extra;
    std::size_t nderiv = 1;
    if (deriv_order == 1) {
        nderiv = checked_mul(3, ncenter, "libaoint::Engine::nshellsets");
    } else if (deriv_order == 2) {
        const std::size_t m = checked_mul(3, ncenter, "libaoint::Engine::nshellsets");
        if (m == std::numeric_limits<std::size_t>::max()) {
            throw std::overflow_error("libaoint::Engine::nshellsets: size overflow");
        }
        const std::size_t a = (m % 2 == 0) ? (m / 2) : m;
        const std::size_t b = (m % 2 == 0) ? (m + 1) : ((m + 1) / 2);
        nderiv = checked_mul(a, b, "libaoint::Engine::nshellsets");
    } else if (deriv_order != 0) {
        throw std::invalid_argument("libaoint::Engine: deriv_order must be 0, 1 or 2");
    }
    return checked_mul(static_cast<std::size_t>(operator_components(oper)), nderiv,
                       "libaoint::Engine::nshellsets");
}

engine::ShellAxisMode to_shell_axis_mode(int l, bool pure,
                                         const ShellConvention& convention) noexcept
{
    if (l <= 0) return engine::ShellAxisMode::uniform_cartesian;
    if (pure) {
        return convention.gaussian_order ? engine::ShellAxisMode::pure_gaussian
                                         : engine::ShellAxisMode::pure_standard;
    }
    return (l >= 2 && !convention.uniform_cartesian)
               ? engine::ShellAxisMode::xl_cartesian
               : engine::ShellAxisMode::uniform_cartesian;
}

bool populate_two_body_operator(
    Operator oper,
    const OperatorParamSlot& slot,
    engine::TwoBodyKernel& kernel_storage,
    engine::QuartetConfig& config)
{
    const double omega_param = slot.omega();
    const auto triple_param = slot.triple();
    const auto& geminal_param = slot.geminal();

    double full = 1.0;
    double erf = 0.0;
    double omega = 0.0;
    if (oper == Operator::erf_coulomb) {
        full = 0.0, erf = 1.0, omega = omega_param;
    } else if (oper == Operator::erfc_coulomb) {
        full = 1.0, erf = -1.0, omega = omega_param;
    } else if (oper == Operator::erfx_coulomb) {
        full = triple_param[2];
        erf = triple_param[1] - triple_param[2];
        omega = triple_param[0];
    }
    normalize_attenuation(full, erf, omega);

    kernel_storage.terms.clear();
    using engine::KernelKind;
    auto push_term = [&](KernelKind kind, double coef, double param) {
        if (coef == 0.0) return;
        for (auto& existing : kernel_storage.terms) {
            if (existing.kind == kind && existing.param == param) {
                existing.coef += coef;
                return;
            }
        }
        kernel_storage.terms.push_back({kind, coef, param});
    };
    switch (oper) {
    case Operator::cgtg:
        for (const auto& g : geminal_param) {
            push_term(KernelKind::gaussian, g.second, g.first);
        }
        break;
    case Operator::cgtg_x_coulomb:
        for (const auto& g : geminal_param) {
            push_term(KernelKind::gaussian_coulomb, g.second, g.first);
        }
        break;
    case Operator::delcgtg2:
        for (std::size_t i = 0; i < geminal_param.size(); ++i) {
            for (std::size_t j = i; j < geminal_param.size(); ++j) {
                const double c = (i == j ? 4.0 : 8.0) *
                                 geminal_param[i].first * geminal_param[j].first *
                                 geminal_param[i].second * geminal_param[j].second;
                push_term(KernelKind::r2_gaussian, c,
                          geminal_param[i].first + geminal_param[j].first);
            }
        }
        break;
    case Operator::delta:
        kernel_storage.terms.push_back({KernelKind::delta, 1.0, 0.0});
        break;
    case Operator::r12:
        kernel_storage.terms.push_back({KernelKind::r12, 1.0, 0.0});
        break;
    case Operator::stg:
        kernel_storage.terms.push_back({KernelKind::slater, 1.0, omega_param});
        break;
    case Operator::stg_x_coulomb:
        kernel_storage.terms.push_back({KernelKind::yukawa, 1.0, omega_param});
        break;
    default:
        break;
    }
    std::erase_if(kernel_storage.terms, [](const engine::KernelTerm& t) { return t.coef == 0.0; });

    const bool general = !is_coulomb_family(oper);
    if (general) {
        config.kernel = &kernel_storage;
        full = 1.0, erf = 0.0, omega = 0.0;
    } else {
        config.kernel = nullptr;
    }
    config.full_scale = full;
    config.erf_scale = erf;
    config.omega = omega;
    return general ? kernel_storage.terms.empty() : (full == 0.0 && erf == 0.0);
}

engine::OneBodyOperator populate_one_body_operator(
    Operator oper,
    const OperatorParamSlot& slot,
    std::vector<engine::PointCharge>& charge_storage,
    engine::OneBodyParams& params)
{
    if (is_nuclear_family(oper) || oper == Operator::opVop) {
        const auto& charges_param = slot.point_charges();
        const auto& charge_zetas_param = slot.charge_zetas();
        const std::size_t ncharges = charges_param.size();
        charge_storage.resize(ncharges);
        for (std::size_t c = 0; c < ncharges; ++c) {
            charge_storage[c].charge = charges_param[c].first;
            charge_storage[c].center = charges_param[c].second;
            charge_storage[c].zeta =
                (c < charge_zetas_param.size()) ? charge_zetas_param[c] : 0.0;
        }
        params.charges = charge_storage.data();
        params.ncharges = ncharges;
        const double omega_param = slot.omega();
        const auto triple_param = slot.triple();
        if (oper == Operator::erf_nuclear) {
            params.potential = {0.0, 1.0, omega_param};
        } else if (oper == Operator::erfc_nuclear) {
            params.potential = {1.0, -1.0, omega_param};
        } else if (oper == Operator::erfx_nuclear) {
            params.potential = {triple_param[2], triple_param[1] - triple_param[2],
                                triple_param[0]};
        }
        return is_nuclear_family(oper) ? engine::OneBodyOperator::nuclear
                                       : engine::OneBodyOperator::opVop;
    }
    if (oper == Operator::sphemultipole) {
        params.origin = slot.origin();
        params.multipole_order = 4;
        return engine::OneBodyOperator::sphemultipole;
    }
    if (is_multipole(oper)) {
        params.origin = slot.origin();
        params.multipole_order = multipole_order(oper);
        return engine::OneBodyOperator::multipole;
    }
    if (oper == Operator::kinetic) {
        return engine::OneBodyOperator::kinetic;
    }
    return engine::OneBodyOperator::overlap;
}

// ---------------------------------------------------------------------------
// Unified Shell validation, conversion, derivative shifts, and layout helpers
// ---------------------------------------------------------------------------

void validate_public_shell(
    const Shell& s,
    bool require_positive_exponents,
    bool require_nonempty,
    const char* caller)
{
    if (s.contr.size() != 1) {
        throw std::invalid_argument(
            std::string(caller) +
            ": generally contracted shells are not supported (split into one contraction per shell)");
    }
    const auto& c = s.contr[0];
    if (c.l < 0) {
        throw std::invalid_argument(
            std::string(caller) + ": angular momentum must be non-negative");
    }
    if (require_nonempty && s.alpha.empty()) {
        throw std::invalid_argument(
            std::string(caller) + ": shell has zero primitives");
    }
    if (c.coeff.size() != s.alpha.size()) {
        throw std::invalid_argument(
            std::string(caller) + ": number of coefficients != number of exponents");
    }
    if (!std::isfinite(s.O[0]) || !std::isfinite(s.O[1]) || !std::isfinite(s.O[2])) {
        throw std::invalid_argument(
            std::string(caller) + ": shell center coordinates must be finite");
    }
    for (std::size_t p = 0; p < s.alpha.size(); ++p) {
        const double a = s.alpha[p];
        if (!std::isfinite(a) || (require_positive_exponents && !(a > 0.0))) {
            throw std::invalid_argument(
                std::string(caller) +
                (require_positive_exponents
                     ? ": primitive exponents must be finite and positive"
                     : ": primitive exponents must be finite"));
        }
        if (!std::isfinite(c.coeff[p])) {
            throw std::invalid_argument(
                std::string(caller) + ": primitive coefficients must be finite");
        }
    }
}

void convert_shell_unchecked(
    const Shell& s,
    std::uint64_t uid,
    engine::md_eri::Shell& out)
{
    const auto& c = s.contr[0];
    out.l = c.l;
    out.center = s.O;
    out.uid = uid;
    out.uid_shift_depth = 0;
    out.shifted_up = nullptr;
    out.shifted_dn = nullptr;
    out.primitives.resize(s.alpha.size());
    for (std::size_t p = 0; p < s.alpha.size(); ++p) {
        out.primitives[p].exponent = s.alpha[p];
        out.primitives[p].coefficient = c.coeff[p];
    }
    out.single_prim_inv_exp =
        (s.alpha.size() == 1 && s.alpha[0] > 0.0) ? (1.0 / s.alpha[0]) : 0.0;
}

void validate_and_convert_shell(
    const Shell& s,
    std::uint64_t uid,
    bool require_positive_exponents,
    bool require_nonempty,
    const char* caller,
    engine::md_eri::Shell& out)
{
    validate_public_shell(s, require_positive_exponents, require_nonempty, caller);
    convert_shell_unchecked(s, uid, out);
}

void attach_shifted_shells_d1(
    engine::md_eri::Shell& base,
    engine::md_eri::Shell& up1,
    engine::md_eri::Shell& dn1)
{
    if (base.l + 1 <= engine::kGeneralMaxL) {
        engine::make_derivative_shifted_shell(base, 1, base.l + 1, up1, /*update_uid=*/true);
        base.shifted_up = &up1;
    }
    if (base.l >= 1) {
        engine::make_derivative_shifted_shell(base, 1, base.l - 1, dn1, /*update_uid=*/true);
        base.shifted_dn = &dn1;
    }
}

void attach_shifted_shells_d2(
    engine::md_eri::Shell& base,
    engine::md_eri::Shell& up1,
    engine::md_eri::Shell& dn1,
    engine::md_eri::Shell& up2,
    engine::md_eri::Shell& mid2,
    engine::md_eri::Shell& dn2)
{
    bool mid_built = false;
    if (base.shifted_up != nullptr) {
        if (up1.l + 1 <= engine::kGeneralMaxL) {
            engine::make_derivative_shifted_shell(up1, 1, up1.l + 1, up2, /*update_uid=*/true);
            up1.shifted_up = &up2;
        }
        engine::make_derivative_shifted_shell(up1, 1, base.l, mid2, /*update_uid=*/true);
        up1.shifted_dn = &mid2;
        mid_built = true;
    }
    if (base.shifted_dn != nullptr) {
        if (!mid_built) {
            engine::make_derivative_shifted_shell(dn1, 1, base.l, mid2, /*update_uid=*/true);
        }
        dn1.shifted_up = &mid2;
        if (dn1.l >= 1) {
            engine::make_derivative_shifted_shell(dn1, 1, dn1.l - 1, dn2, /*update_uid=*/true);
            dn1.shifted_dn = &dn2;
        }
    }
}

std::size_t nuclear_deriv2_compact_index(std::size_t P, std::size_t Q) noexcept
{
    if (Q < 6) {
        return static_cast<std::size_t>(
            engine::tri_index(6, static_cast<int>(P), static_cast<int>(Q)));
    }
    const std::size_t cq = (Q - 6) / 3;
    const std::size_t jj = (Q - 6) % 3;
    if (P < 6) {
        return 21 + 24 * cq + 3 * P + jj;
    }
    if ((P - 6) / 3 == cq) {
        const std::size_t ii = (P - 6) % 3;
        return 21 + 24 * cq + 18 +
               static_cast<std::size_t>(
                   engine::tri_index(3, static_cast<int>(ii), static_cast<int>(jj)));
    }
    return std::numeric_limits<std::size_t>::max();
}

void evaluate_two_body_full(
    const engine::QuartetConfig& cfg,
    int deriv_order,
    bool zero_operator,
    const std::array<const engine::md_eri::Shell*, 4>& kshells,
    const std::array<int, 4>& center_of_pos,
    unsigned center_mask,
    int ncenter,
    std::size_t nsets,
    std::size_t out_size,
    double* out)
{
    if (zero_operator) {
        std::fill_n(out, nsets * out_size, 0.0);
        return;
    }
    if (deriv_order == 0) {
        engine::compute_quartet(cfg, *kshells[0], *kshells[1], *kshells[2], *kshells[3], out);
    } else if (deriv_order == 1) {
        std::array<double*, 12> out_ptrs{};
        for (int pos = 0; pos < 4; ++pos) {
            if ((center_mask & (1u << pos)) == 0) continue;
            const int c = center_of_pos[static_cast<std::size_t>(pos)];
            for (int ax = 0; ax < 3; ++ax) {
                out_ptrs[static_cast<std::size_t>(3 * pos + ax)] =
                    out + static_cast<std::size_t>(3 * c + ax) * out_size;
            }
        }
        engine::compute_quartet_deriv1(cfg, kshells, center_mask, out_ptrs);
    } else {
        const int ncoord = 3 * ncenter;
        std::array<double*, 144> out_ptrs{};
        for (int p = 0; p < 12; ++p) {
            const int pos_p = p / 3;
            if ((center_mask & (1u << pos_p)) == 0) continue;
            const int P = 3 * center_of_pos[static_cast<std::size_t>(pos_p)] + (p % 3);
            for (int q = p; q < 12; ++q) {
                const int pos_q = q / 3;
                if ((center_mask & (1u << pos_q)) == 0) continue;
                const int Q = 3 * center_of_pos[static_cast<std::size_t>(pos_q)] + (q % 3);
                const auto idx = static_cast<std::size_t>(engine::tri_index(ncoord, P, Q));
                out_ptrs[static_cast<std::size_t>(p * 12 + q)] = out + idx * out_size;
            }
        }
        engine::compute_quartet_deriv2(cfg, kshells, center_mask, out_ptrs);
    }
}

}  // namespace detail

// ---------------------------------------------------------------------------
// libaoint::Engine lifecycle & configuration
// ---------------------------------------------------------------------------

Engine::Engine() = default;
Engine::~Engine() = default;

Engine::Engine(const Engine& other)
    : oper_(other.oper_),
      braket_(other.braket_),
      deriv_order_(other.deriv_order_),
      max_nprim_(other.max_nprim_),
      max_l_(other.max_l_),
      precision_(other.precision_),
      ln_precision_(other.ln_precision_),
      prescale_(other.prescale_),
      screening_method_(other.screening_method_),
      cartesian_normalization_(other.cartesian_normalization_),
      solid_harmonics_ordering_(other.solid_harmonics_ordering_),
      params_(other.params_),
      targets_(other.targets_.size(), nullptr)
{
}

Engine::Engine(Engine&& other) noexcept = default;

Engine& Engine::operator=(const Engine& other)
{
    if (this != &other) {
        oper_ = other.oper_;
        braket_ = other.braket_;
        deriv_order_ = other.deriv_order_;
        max_nprim_ = other.max_nprim_;
        max_l_ = other.max_l_;
        precision_ = other.precision_;
        ln_precision_ = other.ln_precision_;
        prescale_ = other.prescale_;
        screening_method_ = other.screening_method_;
        cartesian_normalization_ = other.cartesian_normalization_;
        solid_harmonics_ordering_ = other.solid_harmonics_ordering_;
        params_ = other.params_;
        storage_.clear();
        targets_.assign(other.targets_.size(), nullptr);
    }
    return *this;
}

Engine& Engine::operator=(Engine&& other) noexcept = default;

void Engine::validate(Operator oper, BraKet braket, int deriv_order, int max_l)
{
    if (oper < Operator::first_oper || oper > Operator::last_oper) {
        throw std::invalid_argument("libaoint::Engine: invalid operator");
    }
    const bool one_body = detail::is_1body_operator(oper);
    if (one_body) {
        if (braket != BraKet::x_x) {
            throw std::invalid_argument(
                "libaoint::Engine: invalid braket for a one-body operator");
        }
    } else if (!detail::is_2body_braket(braket)) {
        throw std::invalid_argument("libaoint::Engine: invalid braket for a two-body operator");
    }
    if (deriv_order < 0 || deriv_order > LIBAOINT_MAX_DERIV_ORDER) {
        throw std::invalid_argument("libaoint::Engine: deriv_order must be 0, 1 or 2");
    }
    if (max_l < 0) {
        throw std::invalid_argument("libaoint::Engine: max_l must be non-negative");
    }
    const int limit = detail::largest_l(oper, braket, deriv_order);
    if (max_l > limit) {
        detail::throw_lmax_exceeded(oper, braket, deriv_order, static_cast<std::size_t>(limit),
                                    static_cast<std::size_t>(max_l));
    }
}

void Engine::finish_construction(bool default_params)
{
    if (oper_ < Operator::first_oper || oper_ > Operator::last_oper) {
        throw std::invalid_argument("libaoint::Engine: invalid operator");
    }
    const BraKet braket =
        braket_ != BraKet::invalid ? braket_
        : detail::is_1body_operator(oper_) ? BraKet::x_x
                                           : BraKet::xx_xx;
    validate(oper_, braket, deriv_order_, max_l_);
    braket_ = braket;
    solid_harmonics_ordering_ = ::libaoint::solid_harmonics_ordering();
    if (default_params) params_.apply_defaults_if_empty(oper_);
    check_params(false);
    targets_.assign(nshellsets(), nullptr);
}

void Engine::params_changed()
{
    targets_.assign(nshellsets(), nullptr);
}

void Engine::check_params(bool for_compute) const
{
    const auto status = detail::validate_operator_params(
        oper_, params_, prescale_, for_compute, "libaoint::Engine");
    if (!status) status.rethrow();
}

unsigned int Engine::nopers() const
{
    return detail::operator_components(oper_);
}

unsigned int Engine::nparams() const
{
    if (detail::is_nuclear_family(oper_) || oper_ == Operator::opVop) {
        const std::size_t n = params_.point_charges().size();
        if (n > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
            throw std::overflow_error(
                "libaoint::Engine::nparams: point-charge count exceeds unsigned int limit");
        }
        return static_cast<unsigned int>(n);
    }
    return 1;
}

unsigned int Engine::nshellsets() const
{
    const std::size_t n = detail::checked_nshellsets(
        oper_, braket_, deriv_order_, params_.point_charges().size());
    if (n > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
        throw std::overflow_error(
            "libaoint::Engine::nshellsets: shell-set count exceeds unsigned int limit");
    }
    return static_cast<unsigned int>(n);
}

Engine& Engine::set(Operator new_oper)
{
    if (new_oper == oper_) return *this;
    if (new_oper < Operator::first_oper || new_oper > Operator::last_oper) {
        throw std::invalid_argument("libaoint::Engine: invalid operator");
    }
    const BraKet braket = detail::is_1body_operator(new_oper) ? BraKet::x_x : BraKet::xx_xx;
    validate(new_oper, braket, deriv_order_, max_l_);
    const std::size_t n = detail::checked_nshellsets(
        new_oper, braket, deriv_order_, params_.point_charges().size());
    if (n > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
        throw std::overflow_error(
            "libaoint::Engine::nshellsets: shell-set count exceeds unsigned int limit");
    }
    oper_ = new_oper;
    braket_ = braket;
    targets_.assign(n, nullptr);
    return *this;
}

Engine& Engine::set(BraKet new_braket)
{
    if (new_braket == braket_) return *this;
    validate(oper_, new_braket, deriv_order_, max_l_);
    const std::size_t n = detail::checked_nshellsets(
        oper_, new_braket, deriv_order_, params_.point_charges().size());
    if (n > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
        throw std::overflow_error(
            "libaoint::Engine::nshellsets: shell-set count exceeds unsigned int limit");
    }
    braket_ = new_braket;
    targets_.assign(n, nullptr);
    return *this;
}

Engine& Engine::set(CartesianShellNormalization norm)
{
    cartesian_normalization_ = norm;
    return *this;
}

Engine& Engine::set_precision(scalar_type prec)
{
    precision_ = (prec > 0 && std::isfinite(prec)) ? prec : 0;
    ln_precision_ = precision_ > 0 ? std::log(precision_)
                                   : std::numeric_limits<scalar_type>::lowest();
    return *this;
}

Engine& Engine::prescale_by(scalar_type sc)
{
    prescale_ = sc;
    return *this;
}

Engine& Engine::set_max_nprim(std::size_t n)
{
    if (n > max_nprim_) max_nprim_ = n;
    return *this;
}

Engine& Engine::set_max_l(std::size_t L)
{
    if (L > static_cast<std::size_t>(max_l_)) {
        const auto limit =
            static_cast<std::size_t>(detail::largest_l(oper_, braket_, deriv_order_));
        if (L > limit) detail::throw_lmax_exceeded(oper_, braket_, deriv_order_, limit, L);
        max_l_ = static_cast<int>(L);
    }
    return *this;
}

}  // namespace libaoint
