// SPDX-License-Identifier: Apache-2.0
//
// Argument checks used by the shift-and-fold derivative code.
// Extracted from KAGAMI src/integrals/integral_validation.cpp (only the
// InputData-independent helpers are kept).

#pragma once

#include <stdexcept>
#include <string>

namespace gtoint::engine {

inline void validate_derivative_axis(int derivative_axis)
{
    if (derivative_axis < 0 || derivative_axis >= 3) {
        throw std::out_of_range(
            "derivative axis " + std::to_string(derivative_axis) +
            " is outside [0, 3)");
    }
}

inline void validate_eri_derivative_position(int derivative_center, int derivative_axis)
{
    if (derivative_center < 0 || derivative_center >= 4) {
        throw std::out_of_range(
            "ERI derivative center " + std::to_string(derivative_center) +
            " is outside [0, 4)");
    }
    validate_derivative_axis(derivative_axis);
}

}  // namespace gtoint::engine
