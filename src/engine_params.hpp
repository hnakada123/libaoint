// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal helpers for libaoint::Engine operator classification, angular-momentum
// limits, parameter validation, and translation into internal engine configs.

#include "libaoint/engine.h"

#include "engine/engine_types.hpp"
#include "engine/one_electron.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace libaoint::detail {

bool is_coulomb_family(Operator oper) noexcept;
bool is_1body_operator(Operator oper) noexcept;
bool is_nuclear_family(Operator oper) noexcept;
bool is_multipole(Operator oper) noexcept;
int multipole_order(Operator oper) noexcept;
unsigned int operator_components(Operator oper) noexcept;
bool is_2body_braket(BraKet b) noexcept;
bool is_fitting_position(BraKet braket, int pos) noexcept;
int largest_l(Operator oper, BraKet braket, int deriv_order) noexcept;
std::string task_name(Operator oper, BraKet braket, int deriv_order);
[[noreturn]] void throw_lmax_exceeded(Operator oper, BraKet braket, int deriv_order,
                                      std::size_t largest_supported, std::size_t requested);
std::array<bool, 4> unit_positions(BraKet b) noexcept;
std::size_t checked_mul(std::size_t a, std::size_t b, const char* context);
std::size_t checked_nshellsets(Operator oper, BraKet braket, int deriv_order,
                               std::size_t ncharges);

struct ShellConvention {
    bool uniform_cartesian = false;  // CartesianShellNormalization::uniform
    bool gaussian_order = false;     // SHGShellOrdering_Gaussian
};

engine::ShellAxisMode to_shell_axis_mode(int l, bool pure,
                                         const ShellConvention& convention) noexcept;

// Translate a public two-body operator and its parameters into `QuartetConfig`
// (and populate `kernel_storage` when a non-Coulomb kernel is active).
// Returns true if the resulting operator is identically zero.
bool populate_two_body_operator(
    Operator oper,
    scalar_type omega_param,
    const std::array<scalar_type, 3>& triple_param,
    const ContractedGaussianGeminal& geminal_param,
    engine::TwoBodyKernel& kernel_storage,
    engine::QuartetConfig& config);

// Translate a public one-body operator and its parameters into internal
// `OneBodyOperator` + `OneBodyParams`, copying point charges into `charge_storage`.
engine::OneBodyOperator populate_one_body_operator(
    Operator oper,
    scalar_type omega_param,
    const std::array<scalar_type, 3>& triple_param,
    const Engine::point_charges_type& charges_param,
    const std::vector<scalar_type>& charge_zetas_param,
    const std::array<scalar_type, 3>& origin_param,
    std::vector<engine::PointCharge>& charge_storage,
    engine::OneBodyParams& params);

}  // namespace libaoint::detail
