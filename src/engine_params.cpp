// SPDX-License-Identifier: Apache-2.0
//
// libaoint::Engine lifecycle, operator metadata, parameter slot storage and
// validation, and translation to internal engine operator descriptors.

#include "engine_params.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <typeinfo>
#include <utility>

namespace libaoint {

namespace detail {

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
    scalar_type omega_param,
    const std::array<scalar_type, 3>& triple_param,
    const ContractedGaussianGeminal& geminal_param,
    engine::TwoBodyKernel& kernel_storage,
    engine::QuartetConfig& config)
{
    double full = 1.0;
    double erf = 0.0;
    double omega = 0.0;
    if (oper == Operator::erf_coulomb) {
        full = 0.0, erf = 1.0, omega = omega_param;
    } else if (oper == Operator::erfc_coulomb) {
        full = 1.0, erf = -1.0, omega = omega_param;
    } else if (oper == Operator::erfx_coulomb) {
        // (omega, lambda, sigma): lambda erf + sigma erfc
        full = triple_param[2];
        erf = triple_param[1] - triple_param[2];
        omega = triple_param[0];
    }
    if (omega < 0.0) { omega = -omega; erf = -erf; }
    if (omega == 0.0) erf = 0.0;  // erf(0) = 0
    if (std::isinf(omega)) { full += erf; erf = 0.0; omega = 0.0; }  // erf(inf) = 1
    if (erf == 0.0) omega = 0.0;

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
        // |grad sum_i c_i exp(-g_i r^2)|^2 = sum_ij 4 g_i g_j c_i c_j r^2 exp(-(g_i + g_j) r^2)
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
    scalar_type omega_param,
    const std::array<scalar_type, 3>& triple_param,
    const Engine::point_charges_type& charges_param,
    const std::vector<scalar_type>& charge_zetas_param,
    const std::array<scalar_type, 3>& origin_param,
    std::vector<engine::PointCharge>& charge_storage,
    engine::OneBodyParams& params)
{
    if (is_nuclear_family(oper) || oper == Operator::opVop) {
        const std::size_t ncharges = charges_param.size();
        charge_storage.resize(ncharges);
        for (std::size_t c = 0; c < ncharges; ++c) {
            charge_storage[c].charge = charges_param[c].first;
            charge_storage[c].center = charges_param[c].second;
            charge_storage[c].zeta = (c < charge_zetas_param.size()) ? charge_zetas_param[c] : 0.0;
        }
        params.charges = charge_storage.data();
        params.ncharges = ncharges;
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
        params.origin = origin_param;
        params.multipole_order = 4;
        return engine::OneBodyOperator::sphemultipole;
    }
    if (is_multipole(oper)) {
        params.origin = origin_param;
        params.multipole_order = multipole_order(oper);
        return engine::OneBodyOperator::multipole;
    }
    if (oper == Operator::kinetic) {
        return engine::OneBodyOperator::kinetic;
    }
    return engine::OneBodyOperator::overlap;
}

}  // namespace detail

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
      params_kind_(other.params_kind_),
      omega_(other.omega_),
      triple_(other.triple_),
      charges_(other.charges_),
      charge_zetas_(other.charge_zetas_),
      geminal_(other.geminal_),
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
        params_kind_ = other.params_kind_;
        omega_ = other.omega_;
        triple_ = other.triple_;
        charges_ = other.charges_;
        charge_zetas_ = other.charge_zetas_;
        geminal_ = other.geminal_;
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
    solid_harmonics_ordering_ = ::libaoint::solid_harmonics_ordering();  // the global setting
    if (default_params && params_kind_ == ParamsKind::none) store_default_params();
    check_params(false);
    targets_.assign(nshellsets(), nullptr);
}

void Engine::store_any(const any& params)
{
    using number_charges = std::tuple<scalar_type, point_charges_type>;
    using number_gcharges = std::tuple<scalar_type, gaussian_charges_type>;
    using triple_charges = std::tuple<triple_type, point_charges_type>;
    using triple_gcharges = std::tuple<triple_type, gaussian_charges_type>;
    if (const auto* number = any_cast<scalar_type>(&params)) {
        store(ParamsKind::number, {{*number, 0, 0}}, {}, {}, {});
    } else if (const auto* charges = any_cast<point_charges_type>(&params)) {
        store(ParamsKind::charges, {{0, 0, 0}}, *charges, {}, {});
    } else if (const auto* gcharges = any_cast<gaussian_charges_type>(&params)) {
        store_gaussian_charges(ParamsKind::charges, {{0, 0, 0}}, *gcharges);
    } else if (const auto* nc = any_cast<number_charges>(&params)) {
        store(ParamsKind::number_charges, {{std::get<0>(*nc), 0, 0}}, std::get<1>(*nc), {}, {});
    } else if (const auto* ngc = any_cast<number_gcharges>(&params)) {
        store_gaussian_charges(ParamsKind::number_charges, {{std::get<0>(*ngc), 0, 0}},
                               std::get<1>(*ngc));
    } else if (const auto* tc = any_cast<triple_charges>(&params)) {
        store(ParamsKind::triple_charges, std::get<0>(*tc), std::get<1>(*tc), {}, {});
    } else if (const auto* tgc = any_cast<triple_gcharges>(&params)) {
        store_gaussian_charges(ParamsKind::triple_charges, std::get<0>(*tgc), std::get<1>(*tgc));
    } else if (const auto* triple = any_cast<triple_type>(&params)) {
        store(ParamsKind::triple, *triple, {}, {}, {});
    } else if (const auto* geminal = any_cast<ContractedGaussianGeminal>(&params)) {
        store(ParamsKind::geminal, {{0, 0, 0}}, {}, {}, *geminal);
    } else if (params.has_value() &&
               (params.type() == typeid(detail::default_operator_traits::oper_params_type) ||
                params.type() == typeid(empty_pod))) {
        store(ParamsKind::none, {{0, 0, 0}}, {}, {}, {});
    } else {
        store(ParamsKind::other, {{0, 0, 0}}, {}, {}, {});  // an empty `any` included
    }
}

void Engine::store(ParamsKind kind, const triple_type& numbers, point_charges_type charges,
                   std::vector<scalar_type> charge_zetas, ContractedGaussianGeminal geminal)
{
    params_kind_ = kind;
    omega_ = numbers[0];
    triple_ = numbers;
    charges_ = std::move(charges);
    charge_zetas_ = std::move(charge_zetas);
    geminal_ = std::move(geminal);
}

void Engine::store_gaussian_charges(ParamsKind kind, const triple_type& numbers,
                                    const gaussian_charges_type& gcharges)
{
    point_charges_type charges;
    std::vector<scalar_type> zetas;
    charges.reserve(gcharges.size());
    zetas.reserve(gcharges.size());
    bool any_nonzero = false;
    for (const auto& gc : gcharges) {
        charges.emplace_back(gc.charge, gc.center);
        zetas.push_back(gc.zeta);
        if (gc.zeta != 0.0) any_nonzero = true;
    }
    if (!any_nonzero) zetas.clear();
    store(kind, numbers, std::move(charges), std::move(zetas), {});
}

void Engine::store_default_params()
{
    switch (oper_) {
    case Operator::nuclear:
    case Operator::opVop:
        store(ParamsKind::charges, {{0, 0, 0}}, {}, {}, {});
        break;
    case Operator::erf_nuclear:
    case Operator::erfc_nuclear:
        store(ParamsKind::number_charges, {{0, 0, 0}}, {}, {}, {});
        break;
    case Operator::erfx_nuclear:
        store(ParamsKind::triple_charges, {{0, 0, 0}}, {}, {}, {});
        break;
    case Operator::emultipole1:
    case Operator::emultipole2:
    case Operator::emultipole3:
    case Operator::sphemultipole:
    case Operator::erfx_coulomb:
        store(ParamsKind::triple, {{0, 0, 0}}, {}, {}, {});
        break;
    case Operator::erf_coulomb:
    case Operator::erfc_coulomb:
    case Operator::stg:
    case Operator::stg_x_coulomb:
        store(ParamsKind::number, {{0, 0, 0}}, {}, {}, {});
        break;
    case Operator::cgtg:
    case Operator::cgtg_x_coulomb:
    case Operator::delcgtg2:
        store(ParamsKind::geminal, {{0, 0, 0}}, {}, {}, {});
        break;
    default:
        break;
    }
}

void Engine::params_changed()
{
    targets_.assign(nshellsets(), nullptr);
}

void Engine::check_params(bool for_compute) const
{
    if (for_compute && !std::isfinite(prescale_)) {
        throw std::invalid_argument("libaoint::Engine: prescale must be finite");
    }
    const char* held = "a value of another type";
    switch (params_kind_) {
    case ParamsKind::none: held = "no parameters"; break;
    case ParamsKind::number: held = "a number"; break;
    case ParamsKind::charges: held = "point charges"; break;
    case ParamsKind::number_charges: held = "a number and point charges"; break;
    case ParamsKind::triple_charges: held = "three numbers and point charges"; break;
    case ParamsKind::triple: held = "three numbers"; break;
    case ParamsKind::geminal: held = "a contracted Gaussian geminal"; break;
    default: break;
    }
    ParamsKind wanted = ParamsKind::none;
    const char* what = nullptr;
    const char* how = nullptr;
    switch (oper_) {
    case Operator::nuclear:
    case Operator::opVop:
        wanted = ParamsKind::charges;
        what = "point charges (Engine::point_charges_type)";
        how = "set_params(make_point_charges(atoms))";
        break;
    case Operator::erf_nuclear:
    case Operator::erfc_nuclear:
        wanted = ParamsKind::number_charges;
        what = "the attenuation parameter omega and point charges "
               "(std::tuple<double, Engine::point_charges_type>)";
        how = "set_params(std::make_tuple(omega, make_point_charges(atoms)))";
        break;
    case Operator::erfx_nuclear:
        wanted = ParamsKind::triple_charges;
        what = "(omega, lambda, sigma) and point charges "
               "(std::tuple<std::array<double, 3>, Engine::point_charges_type>)";
        how = "set_params(std::make_tuple(std::array<double, 3>{omega, lambda, sigma}, "
              "make_point_charges(atoms)))";
        break;
    case Operator::emultipole1:
    case Operator::emultipole2:
    case Operator::emultipole3:
    case Operator::sphemultipole:
        wanted = ParamsKind::triple;
        what = "the origin of the multipole expansion (std::array<double, 3>)";
        how = "set_params(std::array<double, 3>{Ox, Oy, Oz})";
        break;
    case Operator::erf_coulomb:
    case Operator::erfc_coulomb:
        wanted = ParamsKind::number;
        what = "a number, the range-separation parameter omega,";
        how = "set_params(omega)";
        break;
    case Operator::stg:
    case Operator::stg_x_coulomb:
        wanted = ParamsKind::number;
        what = "a number, the exponent zeta of the Slater-type geminal,";
        how = "set_params(zeta)";
        break;
    case Operator::erfx_coulomb:
        wanted = ParamsKind::triple;
        what = "(omega, lambda, sigma) (std::array<double, 3>)";
        how = "set_params(std::array<double, 3>{omega, lambda, sigma})";
        break;
    case Operator::cgtg:
    case Operator::cgtg_x_coulomb:
    case Operator::delcgtg2:
        wanted = ParamsKind::geminal;
        what = "a contracted Gaussian geminal (ContractedGaussianGeminal: exponents and "
               "coefficients)";
        how = "set_params(geminal)";
        break;
    default:
        return;
    }
    const bool empty_is_default =
        detail::is_multipole(oper_) || oper_ == Operator::nuclear || oper_ == Operator::opVop;
    if (params_kind_ != wanted && !(empty_is_default && params_kind_ == ParamsKind::none)) {
        throw bad_params(std::string("libaoint::Engine: this operator takes ") + what +
                         " but was given " + held + "; call " + how);
    }
    if (for_compute && (detail::is_nuclear_family(oper_) || oper_ == Operator::opVop) &&
        charges_.empty()) {
        throw std::logic_error(
            "libaoint::Engine: this operator requires point charges, but none were given; "
            "forgot to call set_params()?");
    }
    if (for_compute) {
        if (detail::is_nuclear_family(oper_) || oper_ == Operator::opVop) {
            for (const auto& q : charges_) {
                if (!std::isfinite(q.first) || !std::isfinite(q.second[0]) ||
                    !std::isfinite(q.second[1]) || !std::isfinite(q.second[2])) {
                    throw std::invalid_argument(
                        "libaoint::Engine: point charges and coordinates must be finite");
                }
            }
            for (const double z : charge_zetas_) {
                if (std::isnan(z) || z < 0.0) {
                    throw std::invalid_argument(
                        "libaoint::Engine: Gaussian nuclear exponent zeta must be non-negative");
                }
            }
        }
        switch (oper_) {
        case Operator::erf_nuclear:
        case Operator::erfc_nuclear:
        case Operator::erf_coulomb:
        case Operator::erfc_coulomb:
            if (std::isnan(omega_)) {
                throw std::invalid_argument("libaoint::Engine: attenuation parameter must not be NaN");
            }
            break;
        case Operator::erfx_nuclear:
        case Operator::erfx_coulomb:
            if (std::isnan(triple_[0]) || !std::isfinite(triple_[1]) ||
                !std::isfinite(triple_[2])) {
                throw std::invalid_argument("libaoint::Engine: invalid erfx parameters");
            }
            break;
        case Operator::emultipole1:
        case Operator::emultipole2:
        case Operator::emultipole3:
        case Operator::sphemultipole:
            if (!std::isfinite(triple_[0]) || !std::isfinite(triple_[1]) ||
                !std::isfinite(triple_[2])) {
                throw std::invalid_argument("libaoint::Engine: multipole origin must be finite");
            }
            break;
        case Operator::stg:
        case Operator::stg_x_coulomb:
            if (!(omega_ >= 0.0) || !std::isfinite(omega_)) {
                throw std::invalid_argument(
                    "libaoint::Engine: Slater/Yukawa exponent must be finite and non-negative");
            }
            break;
        case Operator::cgtg:
        case Operator::cgtg_x_coulomb:
        case Operator::delcgtg2:
            for (const auto& g : geminal_) {
                if (!(g.first >= 0.0) || !std::isfinite(g.first) || !std::isfinite(g.second)) {
                    throw std::invalid_argument(
                        "libaoint::Engine: Gaussian geminal parameters must be finite with "
                        "non-negative exponents");
                }
            }
            break;
        default:
            break;
        }
    }
}

std::array<scalar_type, 3> Engine::origin() const
{
    return params_kind_ == ParamsKind::triple ? triple_ : triple_type{{0, 0, 0}};
}

unsigned int Engine::nopers() const
{
    return detail::operator_components(oper_);
}

unsigned int Engine::nparams() const
{
    if (detail::is_nuclear_family(oper_) || oper_ == Operator::opVop) {
        if (charges_.size() >
            static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
            throw std::overflow_error(
                "libaoint::Engine::nparams: point-charge count exceeds unsigned int limit");
        }
        return static_cast<unsigned int>(charges_.size());
    }
    return 1;
}

unsigned int Engine::nshellsets() const
{
    const std::size_t n =
        detail::checked_nshellsets(oper_, braket_, deriv_order_, charges_.size());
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
    const std::size_t n =
        detail::checked_nshellsets(new_oper, braket, deriv_order_, charges_.size());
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
    const std::size_t n =
        detail::checked_nshellsets(oper_, new_braket, deriv_order_, charges_.size());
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
