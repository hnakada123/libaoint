// SPDX-License-Identifier: Apache-2.0
//
// Table-driven operator metadata, `std::variant`-backed `OperatorParamSlot`
// storage and validation, `IntegralConventions`, and pre-baked
// `BakedOperatorState` translation shared across `Engine`, `Evaluator`,
// `SchwarzBounds`, `GridPotentialEngine`, and `ThreeCenterOverlapEngine`.

#include "engine_params.hpp"

#include "initialize_internal.hpp"

#include "engine/two_body_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <typeinfo>
#include <utility>
#include <variant>

namespace libaoint::detail {

namespace {

enum class SlotKind : std::uint8_t {
    none = 0,
    number,
    charges,
    number_charges,
    triple_charges,
    triple,
    geminal,
    other,
};

struct OperatorDescriptor {
    Operator oper;
    bool one_body;
    bool nuclear_family;
    bool has_charges;
    bool multipole;
    bool coulomb_family;
    unsigned int nopers;
    int multipole_order;
    SlotKind wanted_slot;
    bool empty_is_default;
    const char* task_base_name;
    const char* param_what;
    const char* param_how;
};

constexpr const char* kWhatCharges =
    "point charges (Engine::point_charges_type)";
constexpr const char* kHowCharges =
    "set_params(make_point_charges(atoms))";

constexpr const char* kWhatNumCharges =
    "the attenuation parameter omega and point charges "
    "(std::tuple<double, Engine::point_charges_type>)";
constexpr const char* kHowNumCharges =
    "set_params(std::make_tuple(omega, make_point_charges(atoms)))";

constexpr const char* kWhatTripleCharges =
    "(omega, lambda, sigma) and point charges "
    "(std::tuple<std::array<double, 3>, Engine::point_charges_type>)";
constexpr const char* kHowTripleCharges =
    "set_params(std::make_tuple(std::array<double, 3>{omega, lambda, sigma}, "
    "make_point_charges(atoms)))";

constexpr const char* kWhatOrigin =
    "the origin of the multipole expansion (std::array<double, 3>)";
constexpr const char* kHowOrigin =
    "set_params(std::array<double, 3>{Ox, Oy, Oz})";

constexpr const char* kWhatOmega =
    "a number, the range-separation parameter omega,";
constexpr const char* kHowOmega =
    "set_params(omega)";

constexpr const char* kWhatZeta =
    "a number, the exponent zeta of the Slater-type geminal,";
constexpr const char* kHowZeta =
    "set_params(zeta)";

constexpr const char* kWhatErfx =
    "(omega, lambda, sigma) (std::array<double, 3>)";
constexpr const char* kHowErfx =
    "set_params(std::array<double, 3>{omega, lambda, sigma})";

constexpr const char* kWhatGeminal =
    "a contracted Gaussian geminal (ContractedGaussianGeminal: exponents and coefficients)";
constexpr const char* kHowGeminal =
    "set_params(geminal)";

constexpr std::array<OperatorDescriptor, 22> kOperatorTable{{
    {Operator::overlap,       true,  false, false, false, false, 1u,  0, SlotKind::none,           true,  "overlap",       nullptr,            nullptr},
    {Operator::kinetic,       true,  false, false, false, false, 1u,  0, SlotKind::none,           true,  "kinetic",       nullptr,            nullptr},
    {Operator::nuclear,       true,  true,  true,  false, false, 1u,  0, SlotKind::charges,        true,  "elecpot",       kWhatCharges,       kHowCharges},
    {Operator::erf_nuclear,   true,  true,  true,  false, false, 1u,  0, SlotKind::number_charges, false, "elecpot",       kWhatNumCharges,    kHowNumCharges},
    {Operator::erfc_nuclear,  true,  true,  true,  false, false, 1u,  0, SlotKind::number_charges, false, "elecpot",       kWhatNumCharges,    kHowNumCharges},
    {Operator::erfx_nuclear,  true,  true,  true,  false, false, 1u,  0, SlotKind::triple_charges, false, "elecpot",       kWhatTripleCharges, kHowTripleCharges},
    {Operator::emultipole1,   true,  false, false, true,  false, 4u,  1, SlotKind::triple,         true,  "1emultipole",   kWhatOrigin,        kHowOrigin},
    {Operator::emultipole2,   true,  false, false, true,  false, 10u, 2, SlotKind::triple,         true,  "2emultipole",   kWhatOrigin,        kHowOrigin},
    {Operator::emultipole3,   true,  false, false, true,  false, 20u, 3, SlotKind::triple,         true,  "3emultipole",   kWhatOrigin,        kHowOrigin},
    {Operator::sphemultipole, true,  false, false, true,  false, 25u, 4, SlotKind::triple,         true,  "sphemultipole", kWhatOrigin,        kHowOrigin},
    {Operator::opVop,         true,  false, true,  false, false, 4u,  0, SlotKind::charges,        true,  "opVop",         kWhatCharges,       kHowCharges},
    {Operator::delta,         false, false, false, false, false, 1u,  0, SlotKind::none,           true,  nullptr,         nullptr,            nullptr},
    {Operator::coulomb,       false, false, false, false, true,  1u,  0, SlotKind::none,           true,  nullptr,         nullptr,            nullptr},
    {Operator::cgtg,          false, false, false, false, false, 1u,  0, SlotKind::geminal,        false, nullptr,         kWhatGeminal,       kHowGeminal},
    {Operator::cgtg_x_coulomb,false, false, false, false, false, 1u,  0, SlotKind::geminal,        false, nullptr,         kWhatGeminal,       kHowGeminal},
    {Operator::delcgtg2,      false, false, false, false, false, 1u,  0, SlotKind::geminal,        false, nullptr,         kWhatGeminal,       kHowGeminal},
    {Operator::r12,           false, false, false, false, false, 1u,  0, SlotKind::none,           true,  nullptr,         nullptr,            nullptr},
    {Operator::erf_coulomb,   false, false, false, false, true,  1u,  0, SlotKind::number,         false, nullptr,         kWhatOmega,         kHowOmega},
    {Operator::erfc_coulomb,  false, false, false, false, true,  1u,  0, SlotKind::number,         false, nullptr,         kWhatOmega,         kHowOmega},
    {Operator::erfx_coulomb,  false, false, false, false, true,  1u,  0, SlotKind::triple,         false, nullptr,         kWhatErfx,          kHowErfx},
    {Operator::stg,           false, false, false, false, false, 1u,  0, SlotKind::number,         false, nullptr,         kWhatZeta,          kHowZeta},
    {Operator::stg_x_coulomb, false, false, false, false, false, 1u,  0, SlotKind::number,         false, nullptr,         kWhatZeta,          kHowZeta},
}};

constexpr bool check_operator_table_order() noexcept
{
    for (std::size_t idx = 0; idx < kOperatorTable.size(); ++idx) {
        if (static_cast<std::size_t>(kOperatorTable[idx].oper) != idx) return false;
    }
    return true;
}
static_assert(check_operator_table_order(),
              "kOperatorTable must match libaoint::Operator enum ordinals");

constexpr const OperatorDescriptor* find_operator_desc(Operator oper) noexcept
{
    const int ord = static_cast<int>(oper);
    if (ord < 0 || static_cast<std::size_t>(ord) >= kOperatorTable.size()) return nullptr;
    return &kOperatorTable[static_cast<std::size_t>(ord)];
}

struct InvalidParamTag {};

struct ChargeBundle {
    OperatorParamSlot::gaussian_charges_type gaussian;
    mutable std::once_flag legacy_once;
    mutable OperatorParamSlot::point_charges_type legacy_points;
    mutable std::vector<scalar_type> legacy_zetas;
    mutable bool legacy_ready = false;

    ChargeBundle() = default;

    explicit ChargeBundle(OperatorParamSlot::point_charges_type pts)
        : legacy_points(std::move(pts)), legacy_ready(true)
    {
        gaussian.resize(legacy_points.size());
        for (std::size_t i = 0; i < legacy_points.size(); ++i) {
            gaussian[i] = GaussianCharge{legacy_points[i].first, legacy_points[i].second, 0.0};
        }
    }

    explicit ChargeBundle(const OperatorParamSlot::gaussian_charges_type& gcs)
        : gaussian(gcs), legacy_ready(false)
    {
    }

    const OperatorParamSlot::point_charges_type& points() const
    {
        ensure_legacy();
        return legacy_points;
    }

    const std::vector<scalar_type>& zetas() const
    {
        ensure_legacy();
        return legacy_zetas;
    }

private:
    void ensure_legacy() const
    {
        std::call_once(legacy_once, [this]() {
            if (legacy_ready) return;
            legacy_points.resize(gaussian.size());
            legacy_zetas.resize(gaussian.size());
            bool any_nonzero = false;
            for (std::size_t i = 0; i < gaussian.size(); ++i) {
                legacy_points[i] = {gaussian[i].charge, gaussian[i].center};
                legacy_zetas[i] = gaussian[i].zeta;
                if (gaussian[i].zeta != 0.0) any_nonzero = true;
            }
            if (!any_nonzero) legacy_zetas.clear();
            legacy_ready = true;
        });
    }
};

struct NumberChargesPayload {
    scalar_type omega = 0.0;
    ChargeBundle charges;

    NumberChargesPayload(scalar_type w, OperatorParamSlot::point_charges_type pts)
        : omega(w), charges(std::move(pts))
    {
    }

    NumberChargesPayload(scalar_type w, const OperatorParamSlot::gaussian_charges_type& gcs)
        : omega(w), charges(gcs)
    {
    }
};

struct TripleChargesPayload {
    OperatorParamSlot::triple_type triple{{0.0, 0.0, 0.0}};
    ChargeBundle charges;

    TripleChargesPayload(
        const OperatorParamSlot::triple_type& t, OperatorParamSlot::point_charges_type pts)
        : triple(t), charges(std::move(pts))
    {
    }

    TripleChargesPayload(
        const OperatorParamSlot::triple_type& t,
        const OperatorParamSlot::gaussian_charges_type& gcs)
        : triple(t), charges(gcs)
    {
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// IntegralConventions
// ---------------------------------------------------------------------------

void IntegralConventions::init_from_global() noexcept
{
    solid_harmonics_ordering = ::libaoint::solid_harmonics_ordering();
}

void IntegralConventions::set_cartesian_normalization(
    CartesianShellNormalization norm, const char* caller)
{
    validate_cartesian_normalization(norm, caller);
    cartesian_normalization = norm;
}

void IntegralConventions::set_solid_harmonics_ordering(
    SHGShellOrdering sho, const char* caller)
{
    validate_shg_ordering(sho, caller);
    solid_harmonics_ordering = sho;
}

void IntegralConventions::set_prescale_checked(double sc, const char* caller)
{
    if (!std::isfinite(sc)) {
        throw std::invalid_argument(std::string(caller) + ": scale factor must be finite");
    }
    prescale = sc;
}

// ---------------------------------------------------------------------------
// OperatorParamSlot::Payload & methods
// ---------------------------------------------------------------------------

struct OperatorParamSlot::Payload {
    using Variant = std::variant<
        std::monostate,
        InvalidParamTag,
        scalar_type,
        triple_type,
        ChargeBundle,
        NumberChargesPayload,
        TripleChargesPayload,
        ContractedGaussianGeminal>;

    Variant data;

    template <class T, class... Args>
    explicit Payload(std::in_place_type_t<T> tag, Args&&... args)
        : data(tag, std::forward<Args>(args)...)
    {
    }
};

namespace {

SlotKind slot_kind_of(const OperatorParamSlot& slot) noexcept
{
    const auto* p = slot.payload();
    if (!p) return SlotKind::none;
    return std::visit(
        [](const auto& alt) noexcept -> SlotKind {
            using A = std::decay_t<decltype(alt)>;
            if constexpr (std::is_same_v<A, std::monostate>) return SlotKind::none;
            else if constexpr (std::is_same_v<A, scalar_type>) return SlotKind::number;
            else if constexpr (std::is_same_v<A, OperatorParamSlot::triple_type>) {
                return SlotKind::triple;
            } else if constexpr (std::is_same_v<A, ChargeBundle>) return SlotKind::charges;
            else if constexpr (std::is_same_v<A, NumberChargesPayload>) {
                return SlotKind::number_charges;
            } else if constexpr (std::is_same_v<A, TripleChargesPayload>) {
                return SlotKind::triple_charges;
            } else if constexpr (std::is_same_v<A, ContractedGaussianGeminal>) {
                return SlotKind::geminal;
            } else {
                return SlotKind::other;
            }
        },
        p->data);
}

const ChargeBundle* charge_bundle_of(const OperatorParamSlot::Payload* p) noexcept
{
    if (!p) return nullptr;
    if (const auto* c = std::get_if<ChargeBundle>(&p->data)) return c;
    if (const auto* nc = std::get_if<NumberChargesPayload>(&p->data)) return &nc->charges;
    if (const auto* tc = std::get_if<TripleChargesPayload>(&p->data)) return &tc->charges;
    return nullptr;
}

}  // namespace

void OperatorParamSlot::set_invalid()
{
    payload_ = std::make_shared<Payload>(std::in_place_type<InvalidParamTag>);
}

void OperatorParamSlot::set_number(scalar_type v)
{
    payload_ = std::make_shared<Payload>(std::in_place_type<scalar_type>, v);
}

void OperatorParamSlot::set_triple(const triple_type& t)
{
    payload_ = std::make_shared<Payload>(std::in_place_type<triple_type>, t);
}

void OperatorParamSlot::set_charges(point_charges_type c)
{
    payload_ = std::make_shared<Payload>(std::in_place_type<ChargeBundle>, std::move(c));
}

void OperatorParamSlot::set_gaussian_charges(const gaussian_charges_type& gc)
{
    payload_ = std::make_shared<Payload>(std::in_place_type<ChargeBundle>, gc);
}

void OperatorParamSlot::set_number_charges(scalar_type w, point_charges_type c)
{
    payload_ = std::make_shared<Payload>(
        std::in_place_type<NumberChargesPayload>, w, std::move(c));
}

void OperatorParamSlot::set_number_gaussian_charges(
    scalar_type w, const gaussian_charges_type& gc)
{
    payload_ = std::make_shared<Payload>(std::in_place_type<NumberChargesPayload>, w, gc);
}

void OperatorParamSlot::set_triple_charges(const triple_type& t, point_charges_type c)
{
    payload_ = std::make_shared<Payload>(
        std::in_place_type<TripleChargesPayload>, t, std::move(c));
}

void OperatorParamSlot::set_triple_gaussian_charges(
    const triple_type& t, const gaussian_charges_type& gc)
{
    payload_ = std::make_shared<Payload>(std::in_place_type<TripleChargesPayload>, t, gc);
}

void OperatorParamSlot::set_geminal(ContractedGaussianGeminal g)
{
    payload_ = std::make_shared<Payload>(
        std::in_place_type<ContractedGaussianGeminal>, std::move(g));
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
               (params.type() == typeid(plain_operator_traits::oper_params_type) ||
                params.type() == typeid(default_parameters))) {
        reset();
    } else {
        set_invalid();
    }
}

void OperatorParamSlot::apply_defaults_if_empty(Operator oper)
{
    if (!is_empty()) return;
    const auto* desc = find_operator_desc(oper);
    if (!desc) return;
    switch (desc->wanted_slot) {
    case SlotKind::charges:        set_charges({}); break;
    case SlotKind::number_charges: set_number_charges(0.0, {}); break;
    case SlotKind::triple_charges: set_triple_charges({{0.0, 0.0, 0.0}}, {}); break;
    case SlotKind::triple:         set_triple({{0.0, 0.0, 0.0}}); break;
    case SlotKind::number:         set_number(0.0); break;
    case SlotKind::geminal:        set_geminal({}); break;
    case SlotKind::none:
    case SlotKind::other:          break;
    }
}

std::size_t OperatorParamSlot::ncharges() const noexcept
{
    const auto* cb = charge_bundle_of(payload_.get());
    return cb ? cb->gaussian.size() : 0u;
}

scalar_type OperatorParamSlot::omega() const noexcept
{
    if (!payload_) return 0.0;
    if (const auto* v = std::get_if<scalar_type>(&payload_->data)) return *v;
    if (const auto* tr = std::get_if<triple_type>(&payload_->data)) return (*tr)[0];
    if (const auto* nc = std::get_if<NumberChargesPayload>(&payload_->data)) return nc->omega;
    if (const auto* tc = std::get_if<TripleChargesPayload>(&payload_->data)) return tc->triple[0];
    return 0.0;
}

OperatorParamSlot::triple_type OperatorParamSlot::triple() const noexcept
{
    if (!payload_) return {{0.0, 0.0, 0.0}};
    if (const auto* v = std::get_if<scalar_type>(&payload_->data)) return {{*v, 0.0, 0.0}};
    if (const auto* tr = std::get_if<triple_type>(&payload_->data)) return *tr;
    if (const auto* nc = std::get_if<NumberChargesPayload>(&payload_->data)) {
        return {{nc->omega, 0.0, 0.0}};
    }
    if (const auto* tc = std::get_if<TripleChargesPayload>(&payload_->data)) return tc->triple;
    return {{0.0, 0.0, 0.0}};
}

OperatorParamSlot::triple_type OperatorParamSlot::origin() const noexcept
{
    if (!payload_) return {{0.0, 0.0, 0.0}};
    if (const auto* tr = std::get_if<triple_type>(&payload_->data)) return *tr;
    return {{0.0, 0.0, 0.0}};
}

const OperatorParamSlot::gaussian_charges_type&
OperatorParamSlot::gaussian_charges() const noexcept
{
    static const gaussian_charges_type kEmpty;
    const auto* cb = charge_bundle_of(payload_.get());
    return cb ? cb->gaussian : kEmpty;
}

const OperatorParamSlot::point_charges_type& OperatorParamSlot::point_charges() const noexcept
{
    static const point_charges_type kEmpty;
    const auto* cb = charge_bundle_of(payload_.get());
    return cb ? cb->points() : kEmpty;
}

const std::vector<scalar_type>& OperatorParamSlot::charge_zetas() const noexcept
{
    static const std::vector<scalar_type> kEmpty;
    const auto* cb = charge_bundle_of(payload_.get());
    return cb ? cb->zetas() : kEmpty;
}

const ContractedGaussianGeminal& OperatorParamSlot::geminal() const noexcept
{
    static const ContractedGaussianGeminal kEmpty;
    if (!payload_) return kEmpty;
    if (const auto* g = std::get_if<ContractedGaussianGeminal>(&payload_->data)) return *g;
    return kEmpty;
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

void ParamValidationStatus::rethrow() const
{
    if (kind == ParamErrorKind::bad_params) {
        throw bad_params(message);
    }
    if (kind == ParamErrorKind::missing_charges) {
        throw std::logic_error(message);
    }
    throw std::invalid_argument(message);
}

namespace {

const char* slot_kind_label(SlotKind kind) noexcept
{
    switch (kind) {
    case SlotKind::none:           return "no parameters";
    case SlotKind::number:         return "a number";
    case SlotKind::charges:        return "point charges";
    case SlotKind::number_charges: return "a number and point charges";
    case SlotKind::triple_charges: return "three numbers and point charges";
    case SlotKind::triple:         return "three numbers";
    case SlotKind::geminal:        return "a contracted Gaussian geminal";
    case SlotKind::other:          return "a value of another type";
    }
    return "a value of another type";
}

}  // namespace

ParamValidationStatus validate_operator_params(
    Operator oper,
    const OperatorParamSlot& slot,
    double prescale,
    bool check_values,
    const char* caller,
    bool strict_empty_oper)
{
    if (check_values && !std::isfinite(prescale)) {
        return {ParamErrorKind::invalid_value,
                std::string(caller) + ": prescale must be finite"};
    }

    const auto* desc = find_operator_desc(oper);
    if (!desc) return {};

    const SlotKind actual = slot_kind_of(slot);
    if (desc->wanted_slot == SlotKind::none) {
        if (strict_empty_oper && actual != SlotKind::none) {
            return {ParamErrorKind::bad_params,
                    std::string(caller) + ": this operator takes no parameters, but was given " +
                        slot_kind_label(actual)};
        }
        return {};
    }

    if (actual != desc->wanted_slot &&
        !(desc->empty_is_default && actual == SlotKind::none)) {
        return {ParamErrorKind::bad_params,
                std::string(caller) + ": this operator takes " + desc->param_what +
                    " but was given " + slot_kind_label(actual) + "; call " + desc->param_how};
    }

    if (!check_values) return {};

    if (desc->has_charges) {
        for (const auto& gc : slot.gaussian_charges()) {
            if (!std::isfinite(gc.charge) || !std::isfinite(gc.center[0]) ||
                !std::isfinite(gc.center[1]) || !std::isfinite(gc.center[2])) {
                return {ParamErrorKind::invalid_value,
                        std::string(caller) +
                            ": point charges and coordinates must be finite"};
            }
            if (std::isnan(gc.zeta) || gc.zeta < 0.0) {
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
    case Operator::erfx_coulomb: {
        if (std::isnan(tr[0]) || !std::isfinite(tr[1]) || !std::isfinite(tr[2])) {
            return {ParamErrorKind::invalid_value,
                    std::string(caller) + ": invalid erfx parameters"};
        }
        double full = tr[2];
        double erf = tr[1] - tr[2];
        double om = tr[0];
        normalize_attenuation(full, erf, om);
        if (!std::isfinite(full) || !std::isfinite(erf)) {
            return {ParamErrorKind::invalid_value,
                    std::string(caller) + ": erfx scale combination overflowed"};
        }
        break;
    }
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
    case Operator::delcgtg2: {
        const auto& gem = slot.geminal();
        for (const auto& g : gem) {
            if (!(g.first >= 0.0) || !std::isfinite(g.first) || !std::isfinite(g.second)) {
                return {ParamErrorKind::invalid_value,
                        std::string(caller) +
                            ": Gaussian geminal parameters must be finite with non-negative "
                            "exponents"};
            }
        }
        if (oper == Operator::delcgtg2) {
            constexpr std::size_t kMaxDelcgtg2Terms = 16384;
            if (gem.size() > kMaxDelcgtg2Terms) {
                return {ParamErrorKind::invalid_value,
                        std::string(caller) +
                            ": delcgtg2 geminal term count exceeds safe quadratic expansion limit"};
            }
            for (std::size_t i = 0; i < gem.size(); ++i) {
                for (std::size_t j = i; j < gem.size(); ++j) {
                    const double c = (i == j ? 4.0 : 8.0) *
                                     gem[i].first * gem[j].first *
                                     gem[i].second * gem[j].second;
                    const double p = gem[i].first + gem[j].first;
                    if (!std::isfinite(c) || !std::isfinite(p)) {
                        return {ParamErrorKind::invalid_value,
                                std::string(caller) +
                                    ": delcgtg2 product term overflowed to non-finite value"};
                    }
                }
            }
        }
        break;
    }
    default:
        break;
    }

    if (desc->has_charges && slot.ncharges() == 0u) {
        return {ParamErrorKind::missing_charges,
                std::string(caller) +
                    ": no point charges are set for this operator; give them to the "
                    "constructor or to set_params()"};
    }
    return {};
}

// ---------------------------------------------------------------------------
// Operator classification & config translation
// ---------------------------------------------------------------------------

bool is_1body_operator(Operator oper) noexcept
{
    const auto* d = find_operator_desc(oper);
    return d != nullptr && d->one_body;
}

bool is_nuclear_family(Operator oper) noexcept
{
    const auto* d = find_operator_desc(oper);
    return d != nullptr && d->nuclear_family;
}

unsigned int operator_components(Operator oper) noexcept
{
    const auto* d = find_operator_desc(oper);
    return d != nullptr ? d->nopers : 1u;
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

[[noreturn]] void throw_lmax_exceeded(Operator oper, BraKet braket, int deriv_order,
                                      std::size_t largest_supported, std::size_t requested)
{
    const auto* d = find_operator_desc(oper);
    std::string name;
    if (d && d->task_base_name != nullptr) {
        name = d->task_base_name;
    } else {
        name = braket == BraKet::xs_xs ? "2eri"
             : (braket == BraKet::xs_xx || braket == BraKet::xx_xs) ? "3eri"
                                                                    : "eri";
    }
    if (deriv_order > 0) name += std::to_string(deriv_order);
    throw lmax_exceeded(name.c_str(), largest_supported + 1, requested);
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
    const auto* d = find_operator_desc(oper);
    if (!d || braket == BraKet::invalid) return 0;
    if (deriv_order < 0 || deriv_order > LIBAOINT_MAX_DERIV_ORDER) {
        throw std::invalid_argument("libaoint::Engine: deriv_order must be 0, 1 or 2");
    }
    const auto base_centers = static_cast<std::size_t>(rank(braket));
    const std::size_t extra = d->has_charges ? ncharges : 0;
    if (extra > std::numeric_limits<std::size_t>::max() - base_centers) {
        throw std::overflow_error("libaoint::Engine::nshellsets: too many centres");
    }
    const std::size_t ncenter = base_centers + extra;
    const std::size_t nderiv =
        num_geometrical_derivatives(ncenter, static_cast<std::size_t>(deriv_order));
    return checked_mul(static_cast<std::size_t>(d->nopers), nderiv,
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
    const auto* desc = find_operator_desc(oper);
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
    struct SeqTerm {
        KernelKind kind;
        double coef;
        double param;
        std::size_t seq;
    };
    std::vector<SeqTerm> raw_terms;
    auto push_term = [&](KernelKind kind, double coef, double param) {
        if (coef == 0.0) return;
        raw_terms.push_back({kind, coef, param, raw_terms.size()});
    };
    switch (oper) {
    case Operator::cgtg:
        raw_terms.reserve(geminal_param.size());
        for (const auto& g : geminal_param) {
            push_term(KernelKind::gaussian, g.second, g.first);
        }
        break;
    case Operator::cgtg_x_coulomb:
        raw_terms.reserve(geminal_param.size());
        for (const auto& g : geminal_param) {
            push_term(KernelKind::gaussian_coulomb, g.second, g.first);
        }
        break;
    case Operator::delcgtg2: {
        const std::size_t ng = geminal_param.size();
        raw_terms.reserve(ng * (ng + 1) / 2);
        for (std::size_t i = 0; i < ng; ++i) {
            for (std::size_t j = i; j < ng; ++j) {
                const double c = (i == j ? 4.0 : 8.0) *
                                 geminal_param[i].first * geminal_param[j].first *
                                 geminal_param[i].second * geminal_param[j].second;
                push_term(KernelKind::r2_gaussian, c,
                          geminal_param[i].first + geminal_param[j].first);
            }
        }
        break;
    }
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
    if (!raw_terms.empty()) {
        std::sort(raw_terms.begin(), raw_terms.end(),
                  [](const SeqTerm& a, const SeqTerm& b) {
                      if (a.kind != b.kind) {
                          return static_cast<int>(a.kind) < static_cast<int>(b.kind);
                      }
                      if (a.param != b.param) return a.param < b.param;
                      return a.seq < b.seq;
                  });
        std::vector<SeqTerm> merged;
        merged.reserve(raw_terms.size());
        for (const auto& t : raw_terms) {
            if (!merged.empty() && merged.back().kind == t.kind &&
                merged.back().param == t.param) {
                merged.back().coef += t.coef;
            } else {
                merged.push_back(t);
            }
        }
        std::sort(merged.begin(), merged.end(),
                  [](const SeqTerm& a, const SeqTerm& b) { return a.seq < b.seq; });
        kernel_storage.terms.reserve(merged.size());
        for (const auto& t : merged) {
            if (!std::isfinite(t.coef)) {
                throw std::invalid_argument(
                    "libaoint: merged geminal coefficient overflowed to non-finite value");
            }
            if (t.coef != 0.0) {
                kernel_storage.terms.push_back({t.kind, t.coef, t.param});
            }
        }
    }
    std::erase_if(kernel_storage.terms,
                  [](const engine::KernelTerm& t) { return t.coef == 0.0; });

    const bool general = !(desc && desc->coulomb_family);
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
    const auto* desc = find_operator_desc(oper);
    if (desc && desc->has_charges) {
        const auto& gcharges = slot.gaussian_charges();
        const std::size_t ncharges = gcharges.size();
        charge_storage.resize(ncharges);
        for (std::size_t c = 0; c < ncharges; ++c) {
            charge_storage[c].charge = gcharges[c].charge;
            charge_storage[c].center = gcharges[c].center;
            charge_storage[c].zeta = gcharges[c].zeta;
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
        return desc->nuclear_family ? engine::OneBodyOperator::nuclear
                                    : engine::OneBodyOperator::opVop;
    }
    if (oper == Operator::sphemultipole) {
        params.origin = slot.origin();
        params.multipole_order = 4;
        return engine::OneBodyOperator::sphemultipole;
    }
    if (desc && desc->multipole) {
        params.origin = slot.origin();
        params.multipole_order = desc->multipole_order;
        return engine::OneBodyOperator::multipole;
    }
    if (oper == Operator::kinetic) {
        return engine::OneBodyOperator::kinetic;
    }
    return engine::OneBodyOperator::overlap;
}

void BakedOperatorState::bake(
    Operator oper,
    const OperatorParamSlot& slot,
    double precision,
    double prescale,
    const char* caller)
{
    baked_slot = slot;
    validation_status = validate_operator_params(
        oper, slot, prescale, /*check_values=*/true, caller);
    if (!validation_status) return;

    if (is_1body_operator(oper)) {
        base_one_body_params = engine::OneBodyParams{};
        base_one_body_params.prescale = prescale;
        engine_charges.clear();
        one_body_oper = populate_one_body_operator(
            oper, slot, engine_charges, base_one_body_params);
        base_one_body_params.charges = nullptr;
    } else {
        base_qconfig = engine::QuartetConfig{};
        base_qconfig.precision = precision;
        base_qconfig.prescale = prescale;
        try {
            zero_two_body = populate_two_body_operator(
                oper, slot, two_body_kernel, base_qconfig);
        } catch (const std::invalid_argument& e) {
            validation_status = {ParamErrorKind::invalid_value, e.what()};
            base_qconfig.kernel = nullptr;
            return;
        }
        use_general_two_body_kernel = (base_qconfig.kernel != nullptr);
        base_qconfig.kernel = nullptr;
    }
}

bool same_two_body_baked_kernel(
    const BakedOperatorState& a,
    const BakedOperatorState& b) noexcept
{
    if (a.zero_two_body != b.zero_two_body) return false;
    if (a.zero_two_body) return true;
    if (a.use_general_two_body_kernel != b.use_general_two_body_kernel) return false;
    if (!a.use_general_two_body_kernel) {
        return a.base_qconfig.full_scale == b.base_qconfig.full_scale &&
               a.base_qconfig.erf_scale == b.base_qconfig.erf_scale &&
               a.base_qconfig.omega == b.base_qconfig.omega;
    }
    const auto& ta = a.two_body_kernel.terms;
    const auto& tb = b.two_body_kernel.terms;
    if (ta.size() != tb.size()) return false;
    for (std::size_t idx = 0; idx < ta.size(); ++idx) {
        if (ta[idx].kind != tb[idx].kind ||
            ta[idx].coef != tb[idx].coef ||
            ta[idx].param != tb[idx].param) {
            return false;
        }
    }
    return true;
}

}  // namespace libaoint::detail
