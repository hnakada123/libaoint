// SPDX-License-Identifier: Apache-2.0
//
// The chemical elements, modelled on libint2/chemistry/elements.h.

#pragma once

#include <string>
#include <vector>

namespace libaoint::chemistry {

struct element {
    unsigned short Z;    ///< atomic number
    std::string name;    ///< English name, lower case ("hydrogen"); as in
                         ///< libint2, Al is "aluminum" and Cs "cesium"
    std::string symbol;  ///< symbol ("H")
};

/// The elements Z = 1 (hydrogen) to 118 (oganesson), in order:
/// get_element_info()[Z - 1].Z == Z.
const std::vector<element>& get_element_info();

}  // namespace libaoint::chemistry
