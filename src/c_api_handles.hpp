// SPDX-License-Identifier: Apache-2.0

#pragma once

// Pure opaque C ABI handle struct definitions shared between `libaoint`
// (`c_api.cpp`, `c_api_evaluator.cpp`) and `libaoint_gpu` (`c_api_gpu*.cpp`).
// Contains strictly struct definitions over public `libaoint` headers and zero
// `libaoint`-private hidden function declarations so cross-library consumers
// can never accidentally link against private `libaoint` error symbols.

#include "libaoint/c_api.h"
#include "libaoint.hpp"

#include <cstddef>

struct libaoint_shell {
    libaoint::Shell impl;
};

struct libaoint_engine {
    libaoint::Engine impl;
};

struct libaoint_grid_engine {
    libaoint::GridPotentialEngine impl;
    libaoint_grid_engine(int max_l, int deriv_order) : impl(max_l, deriv_order) {}
};

struct libaoint_overlap3c_engine {
    libaoint::ThreeCenterOverlapEngine impl;
    libaoint_overlap3c_engine(int max_l, int deriv_order) : impl(max_l, deriv_order) {}
};

struct libaoint_basis {
    libaoint::BasisContext impl;
};

struct libaoint_workspace {
    libaoint::Workspace impl;
    explicit libaoint_workspace(size_t reserve_doubles) : impl(reserve_doubles) {}
};

struct libaoint_schwarz {
    libaoint::SchwarzBounds impl;
};

struct libaoint_deriv1_screener_scratch {
    libaoint::Deriv1ScreenerScratch impl;
};

struct libaoint_deriv1_screener {
    libaoint::Deriv1Screener impl;
};

struct libaoint_deriv2_screener_scratch {
    libaoint::Deriv2ScreenerScratch impl;
};

struct libaoint_deriv2_screener {
    libaoint::Deriv2Screener impl;
};

struct libaoint_evaluator {
    libaoint::Evaluator impl;
};
