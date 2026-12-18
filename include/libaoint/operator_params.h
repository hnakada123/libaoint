// SPDX-License-Identifier: Apache-2.0
//
// Shared operator-parameter storage, screening method enum, geometrical
// derivative counting, and parameter/angular-momentum exception types used
// across `Engine`, `Evaluator`, `SchwarzBounds`, `GridPotentialEngine`, and
// `ThreeCenterOverlapEngine`.

#pragma once

#include "libaoint/braket.h"
#include "libaoint/config.h"

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace libaoint {

/// How primitive pairs and shell quartets are heuristically screened when
/// precomputed `SchwarzBounds` are not used.
enum class ScreeningMethod {
    /// estimate exp(-rho |AB|^2) times the largest coefficients
    Original = 0x0001,
    /// bound of the integrals over the pair: also the prefactor, the
    /// polynomial part and the number of primitive pairs
    Conservative = 0x0010,
    /// Schwarz bound over the two-norm of the primitive integrals, supplied
    /// by the caller
    Schwarz = 0x0100,
    /// Schwarz bound over the infinity-norm, supplied by the caller
    SchwarzInf = 0x1000,
    Invalid = 0x0000
};

/// The screening method new `Engine` and `ShellPair` objects use unless told
/// otherwise (`ScreeningMethod::Original` until changed).
ScreeningMethod default_screening_method();
void default_screening_method(ScreeningMethod screening_method);

/// Tag type for "the default parameters of the operator" in constructors of
/// `Engine`, `Evaluator`, and `SchwarzBounds`.
struct default_parameters {};

/// Point-charge list `(charge, {x, y, z})` for `Operator::nuclear` / `opVop`
/// and attenuated nuclear attraction operators.
using PointCharges = std::vector<std::pair<scalar_type, std::array<scalar_type, 3>>>;

/// Thrown when a shell's angular momentum exceeds what an engine/evaluator was
/// constructed for (`max_l`) or what `libaoint` supports.
class lmax_exceeded : public std::logic_error {
public:
    /// @param task_name       name of the integral class ("eri", "3eri",
    ///                        "2eri", "overlap", "kinetic", "elecpot",
    ///                        "grid_potential", "overlap_3c", ...), followed
    ///                        by the derivative order if non-zero
    /// @param lmax_limit      smallest angular momentum that is not supported
    /// @param lmax_requested  angular momentum requested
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

/// Thrown when operator parameters do not match the type or domain required
/// by the operator.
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

/// Number of distinct geometrical derivatives of order `deriv_order` with
/// respect to the coordinates of `ncenter` centres:
/// `binomial(3*ncenter + deriv_order - 1, deriv_order)`.
constexpr std::size_t num_geometrical_derivatives(std::size_t ncenter,
                                                  std::size_t deriv_order)
{
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    if (deriv_order == 0) return 1;
    if (ncenter == 0) return 0;
    if (ncenter > kMax / 3u) {
        throw std::overflow_error(
            "libaoint::num_geometrical_derivatives: center count overflow");
    }
    const std::size_t ncoords = 3u * ncenter;
    std::size_t count = 1;
    for (std::size_t k = 1; k <= deriv_order; ++k) {
        if (k - 1u > kMax - ncoords) {
            throw std::overflow_error(
                "libaoint::num_geometrical_derivatives: derivative order overflow");
        }
        const std::size_t num = ncoords + k - 1u;
        const std::size_t q = count / k;
        const std::size_t r = count % k;
        if (q > kMax / num) {
            throw std::overflow_error(
                "libaoint::num_geometrical_derivatives: derivative count overflow");
        }
        const std::size_t p1 = q * num;
        if (r != 0u && r > kMax / num) {
            throw std::overflow_error(
                "libaoint::num_geometrical_derivatives: derivative count overflow");
        }
        const std::size_t p2 = (r * num) / k;
        if (p1 > kMax - p2) {
            throw std::overflow_error(
                "libaoint::num_geometrical_derivatives: derivative count overflow");
        }
        count = p1 + p2;
    }
    return count;
}

namespace detail {

/// Unified value-type storage for the single operator parameter slot shared by
/// `Engine`, `Evaluator`, and `SchwarzBounds`.  Backed by an immutable shared
/// payload so copying a slot or `Engine` is O(1) and header-minimal (C++17).
class OperatorParamSlot {
public:
    using point_charges_type = operator_traits<Operator::nuclear>::oper_params_type;
    using gaussian_charges_type = GaussianCharges;
    using triple_type = std::array<scalar_type, 3>;

    struct Payload;

    OperatorParamSlot() = default;

    template <typename Params>
    void store(const Params& params)
    {
        using P = std::decay_t<Params>;
        if constexpr (std::is_same_v<P, OperatorParamSlot>) {
            *this = params;
        } else if constexpr (std::is_same_v<P, any>) {
            store_any(params);
        } else if constexpr (std::is_arithmetic_v<P>) {
            set_number(static_cast<scalar_type>(params));
        } else if constexpr (std::is_convertible_v<const P&, point_charges_type>) {
            set_charges(point_charges_type(params));
        } else if constexpr (std::is_convertible_v<const P&, gaussian_charges_type>) {
            set_gaussian_charges(gaussian_charges_type(params));
        } else if constexpr (std::is_convertible_v<const P&, ContractedGaussianGeminal>) {
            set_geminal(ContractedGaussianGeminal(params));
        } else if constexpr (std::is_convertible_v<const P&, triple_type>) {
            set_triple(triple_type(params));
        } else if constexpr (std::is_convertible_v<
                                 const P&, std::tuple<scalar_type, point_charges_type>>) {
            std::tuple<scalar_type, point_charges_type> t = params;
            set_number_charges(std::get<0>(t), std::move(std::get<1>(t)));
        } else if constexpr (std::is_convertible_v<
                                 const P&, std::tuple<scalar_type, gaussian_charges_type>>) {
            const std::tuple<scalar_type, gaussian_charges_type> t = params;
            set_number_gaussian_charges(std::get<0>(t), std::get<1>(t));
        } else if constexpr (std::is_convertible_v<
                                 const P&, std::tuple<triple_type, point_charges_type>>) {
            std::tuple<triple_type, point_charges_type> t = params;
            set_triple_charges(std::get<0>(t), std::move(std::get<1>(t)));
        } else if constexpr (std::is_convertible_v<
                                 const P&, std::tuple<triple_type, gaussian_charges_type>>) {
            const std::tuple<triple_type, gaussian_charges_type> t = params;
            set_triple_gaussian_charges(std::get<0>(t), std::get<1>(t));
        } else if constexpr (std::is_empty_v<P>) {
            reset();
        } else {
            set_invalid();
        }
    }

    void reset() noexcept { payload_.reset(); }
    void set_invalid();
    void set_number(scalar_type v);
    void set_triple(const triple_type& t);
    void set_charges(point_charges_type c);
    void set_gaussian_charges(const gaussian_charges_type& gc);
    void set_number_charges(scalar_type w, point_charges_type c);
    void set_number_gaussian_charges(scalar_type w, const gaussian_charges_type& gc);
    void set_triple_charges(const triple_type& t, point_charges_type c);
    void set_triple_gaussian_charges(const triple_type& t, const gaussian_charges_type& gc);
    void set_geminal(ContractedGaussianGeminal g);
    void store_any(const any& params);
    void apply_defaults_if_empty(Operator oper);

    bool is_empty() const noexcept { return !payload_; }
    std::size_t ncharges() const noexcept;
    scalar_type omega() const noexcept;
    triple_type triple() const noexcept;
    triple_type origin() const noexcept;
    const gaussian_charges_type& gaussian_charges() const noexcept;
    const point_charges_type& point_charges() const noexcept;
    const std::vector<scalar_type>& charge_zetas() const noexcept;
    const ContractedGaussianGeminal& geminal() const noexcept;

    const Payload* payload() const noexcept { return payload_.get(); }

private:
    std::shared_ptr<const Payload> payload_;
};

template <typename Params, typename P = std::decay_t<Params>>
struct is_operator_param_impl
    : std::bool_constant<
          std::is_same_v<P, OperatorParamSlot> ||
          std::is_same_v<P, any> ||
          (!std::is_same_v<P, bool> && std::is_arithmetic_v<P>) ||
          std::is_convertible_v<const P&, OperatorParamSlot::point_charges_type> ||
          std::is_convertible_v<const P&, OperatorParamSlot::gaussian_charges_type> ||
          std::is_convertible_v<const P&, ContractedGaussianGeminal> ||
          std::is_convertible_v<const P&, OperatorParamSlot::triple_type> ||
          std::is_convertible_v<
              const P&, std::tuple<scalar_type, OperatorParamSlot::point_charges_type>> ||
          std::is_convertible_v<
              const P&, std::tuple<scalar_type, OperatorParamSlot::gaussian_charges_type>> ||
          std::is_convertible_v<
              const P&,
              std::tuple<OperatorParamSlot::triple_type, OperatorParamSlot::point_charges_type>> ||
          std::is_convertible_v<
              const P&,
              std::tuple<OperatorParamSlot::triple_type, OperatorParamSlot::gaussian_charges_type>> ||
          std::is_empty_v<P>> {};

}  // namespace detail

/// Compile-time trait identifying types accepted as operator parameters by
/// `Engine::set_params_checked`, `Evaluator::set_params_checked`, and
/// `SchwarzBounds`.
template <typename Params>
struct is_operator_param : detail::is_operator_param_impl<Params> {};

template <typename Params>
inline constexpr bool is_operator_param_v = is_operator_param<Params>::value;

}  // namespace libaoint
