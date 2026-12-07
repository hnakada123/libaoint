// SPDX-License-Identifier: Apache-2.0

#pragma once

// Direct Rys quadrature backend (Global Direct, Pople-Hehre Cylindrical Direct,
// cost-envelope selector, compact 2D representative plans, and 1-pass SIMD
// 1st/2nd derivative evaluators).

#include "eri_quartet.hpp"
#include "pair_cache.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace gtoint::engine {

inline constexpr int kMaxPureSo3L = md_eri::kMaxAngularMomentum;

// Compact 2D (r_ab, r_cd) plan (~2-4 KB total, L1D-cache resident).
struct CompactDirectRysPlan {
    int la = 0, lb = 0, lc = 0, ld = 0;
    int na = 0, nb = 0, nc = 0, nd = 0;
    int nAB = 0, nCD = 0;
    int mmax = 0, nmax = 0;
    int nRepAB = 0;
    int nRepCD = 0;
    std::vector<int> rep_of_ab;            // size nAB -> r_ab in [0, nRepAB)
    std::vector<int> rep_of_cd;            // size nCD -> r_cd in [0, nRepCD)
    std::vector<unsigned short> bra_x;     // global X: cb.lx * (la + 1) + ca.lx
    std::vector<unsigned short> bra_xsum;  // PH X:     ca.lx + cb.lx
    std::vector<unsigned short> bra_y;     // global Y: cb.ly * (la + 1) + ca.ly
    std::vector<unsigned short> bra_ysum;  // PH Y:     ca.ly + cb.ly
    std::vector<unsigned short> bra_z;     // Z:        cb.lz * (la + 1) + ca.lz
    std::vector<unsigned short> ket_x;     // global X: (cd.lx * (lc + 1) + cc.lx) * ab_stride
    std::vector<unsigned short> ket_ph_x;  // PH X:     (cd.lx * (lc + 1) + cc.lx) * (mmax + 1)
    std::vector<unsigned short> ket_y;     // global Y: (cd.ly * (lc + 1) + cc.ly) * ab_stride
    std::vector<unsigned short> ket_ph_y;  // PH Y:     (cc.ly + cd.ly) * (mmax + 1)
    std::vector<unsigned short> ket_z;     // Z:        (cd.lz * (lc + 1) + cc.lz) * ab_stride
};

const CompactDirectRysPlan& get_compact_direct_rys_plan(
    int la, int lb, int lc, int ld,
    bool ab_reduce_xy,
    int cd_reduce_mode,
    bool ab_reduce_z,
    bool cd_reduce_z);

inline bool use_ph_direct_rys(int la, int lb, int lc, int ld) noexcept
{
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    const int lsum = la + lb + lc + ld;
    return lmax <= md_eri::kMaxAngularMomentum && (lmax >= 3 || lsum >= 6);
}

inline bool use_full_direct_rys(int la, int lb, int lc, int ld) noexcept
{
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    const int lsum = la + lb + lc + ld;
    return lmax <= md_eri::kMaxAngularMomentum &&
           (lmax >= 3 || lsum >= 6) &&
           lsum >= 3;
}

inline bool rys_uses_direct_backend(
    int la, int lb, int lc, int ld, bool rys_hrr_only) noexcept
{
    return !rys_hrr_only && use_full_direct_rys(la, lb, lc, ld);
}

// (K_bra, K_ket) linear cost-envelope model for Direct Rys
// (Global Direct vs Pople-Hehre Cylindrical Direct + SO(3) Wigner-D, noswap vs swap).
struct RysDirectCostChoice {
    bool use_ph_cyl = false;
    bool swap_braket = false;
    double best_cost_ns = 0.0;
};

RysDirectCostChoice evaluate_rys_direct_cost_envelope(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    int k_bra, int k_ket,
    const std::array<ShellAxisMode, 4>& modes,
    int n_op_passes = 1) noexcept;

void contract_rys_cart_from_pairs_full_direct(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ acc);

void contract_rys_cart_from_pairs_full_direct_ph_cyl(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ global_acc);

bool compute_rys_quartet_deriv1_direct(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, 12>& out);

bool compute_rys_quartet_deriv2_direct(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, 144>& out);

}  // namespace gtoint::engine
