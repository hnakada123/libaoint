// SPDX-License-Identifier: Apache-2.0
//
// 1-pass AVX2 SIMD Hermite nuclear 1st and 2nd derivative evaluator for
// contracted 4-centre shell quartets having an (s, s) charge distribution on
// at least one side: (a, b | s, s), (s, s | c, d), or 3-centre (s, 1 | s, s).

#pragma once

#include "engine_types.hpp"
#include "simd.hpp"

#include <array>
#include <vector>

namespace libaoint::engine::detail {

struct SsPrimPair {
    double alpha = 0.0;
    double beta = 0.0;
    double zeta = 0.0;
    double inv_zeta = 0.0;
    double w1 = 0.0;
    double two_mu = 0.0;
    double scale_over_zeta = 0.0;
    double P[3]{};
};

struct SsKetSimd4 {
    Vec4d eta;
    Vec4d ket_pf;
    Vec4d wC;
    Vec4d two_mu;
    Vec4d Q0;
    Vec4d Q1;
    Vec4d Q2;
};

struct SsSideDerivScratch {
    std::vector<SsPrimPair> bra_buf;
    std::vector<SsPrimPair> ket_buf;
    std::vector<SsKetSimd4> ket_simd_heap;
    std::vector<double> cart_acc;
    std::vector<double> batch_out;
};

bool try_compute_hermite_ss_side_deriv1(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    const std::array<double*, 12>& out,
    SsSideDerivScratch& scr);

bool try_compute_hermite_ss_side_deriv2(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    const std::array<double*, 144>& out,
    SsSideDerivScratch& scr);

}  // namespace libaoint::engine::detail
