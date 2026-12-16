// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared single-center sparse Hermite tables, primitive extraction, and core
// integral helpers used strictly by `df_2center.cpp` and `df_3center.cpp`.

#include "boys_eval.hpp"
#include "boys_exact_simd.hpp"
#include "engine_types.hpp"
#include "hermite.hpp"
#include "simd.hpp"
#include "two_body_core.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace libaoint::engine::detail_df {

inline constexpr int kMaxDfL = 3 * kGeneralMaxL;      // 24 (covers 2c d0-d2 and 3c d0 up to l=8)
inline constexpr int kMaxDfSlots = 96;                // max Hermite slots for l <= 8 (<= 95)
inline constexpr int kMaxDfDim = 48;                  // max output dim for l <= 8 (ncart(8) = 45)
inline constexpr int kMaxDfSpCount = kGeneralMaxL / 2 + 1;  // 5

inline constexpr int kMaxDfHermite = num_tetrahedral_hermite(kMaxDfL);        // 2925
inline constexpr int kMaxDfSimdHermite = num_tetrahedral_hermite(kBoysMaxM);  // 816

using Df2cHermiteTables = TetrahedralHermiteTables<kMaxDfL>;

const Df2cHermiteTables& df2c_hermite_tables();

struct SingleCenterHermiteShell {
    int dim_out = 1;
    int min_sp = 0;
    int num_sp = 1;
    struct TuvSlot {
        unsigned char t, u, v;
        unsigned char sp_idx;
        unsigned int h_off;
    };
    std::vector<TuvSlot> tuv_slots;
    // CSR row -> slot contractions (bra and ket share identical sparsity)
    std::vector<int> row_ptr;
    std::vector<unsigned short> col_slot;
    std::vector<double> bra_coef;
    std::vector<double> ket_coef;
};

const SingleCenterHermiteShell& single_center_hermite_shell(int l, ShellAxisMode mode);

struct DfPrim1c {
    double exp;
    double pref_sp0;
    double rel_pow[kMaxDfSpCount];
};

int extract_df_primitives(
    const md_eri::Shell& sh,
    const SingleCenterHermiteShell& tab,
    double precision,
    DfPrim1c (&stk_buf)[64],
    std::vector<DfPrim1c>* scratch_buf,
    DfPrim1c*& out_ptr);

inline void eval_df_core_scaled_scalar(
    const TwoBodyKernel* kernel,
    const NormalizedRshOp& rsh,
    double rho, double T, double pref, int L,
    double* __restrict__ G) noexcept
{
    if (kernel != nullptr) {
        kernel_core_integrals(*kernel, rho, T, L, G);
        double fac = pref;
        const double neg2r = -2.0 * rho;
        for (int m = 0; m <= L; ++m) {
            G[m] *= fac;
            fac *= neg2r;
        }
        return;
    }
    if (L <= kBoysMaxM) [[likely]] {
        eval_rsh_boys_scaled<double>(L, rho, T, pref, rsh, G);
        return;
    }
    for (int m = 0; m <= L; ++m) G[m] = 0.0;
    double F_tmp[kMaxDfL + 1];
    const double Tc = std::isnan(T) ? T : std::max(0.0, T);
    if (rsh.has_full) {
        if (std::isnan(Tc)) {
            for (int m = 0; m <= L; ++m) F_tmp[m] = Tc;
        } else {
            boys_core_integrals(Tc, L, F_tmp);
        }
        for (int m = 0; m <= L; ++m) G[m] += rsh.full_scale * F_tmp[m];
    }
    if (rsh.has_lr) {
        const double theta2 = rsh.omega2 / (rsh.omega2 + rho);
        if (std::isnan(Tc)) {
            for (int m = 0; m <= L; ++m) F_tmp[m] = Tc;
        } else {
            boys_core_integrals(theta2 * Tc, L, F_tmp);
        }
        double s = rsh.erf_scale * std::sqrt(theta2);
        for (int m = 0; m <= L; ++m) {
            G[m] += s * F_tmp[m];
            s *= theta2;
        }
    }
    double fac = pref;
    const double neg2r = -2.0 * rho;
    for (int m = 0; m <= L; ++m) {
        G[m] *= fac;
        fac *= neg2r;
    }
}

inline void eval_df_core_scaled_vec4(
    const TwoBodyKernel* kernel,
    const NormalizedRshOp& rsh,
    Vec4d rho_v, Vec4d T_v, Vec4d pref_v, int L,
    Vec4d* __restrict__ G_v) noexcept
{
    if (kernel != nullptr) {
        kernel_core_integrals_phmd4(*kernel, rho_v, T_v, L, G_v);
        Vec4d fac = pref_v;
        const Vec4d neg2r = Vec4d(-2.0) * rho_v;
        for (int m = 0; m <= L; ++m) {
            G_v[m] *= fac;
            fac *= neg2r;
        }
        return;
    }
    eval_rsh_boys_scaled<Vec4d>(L, rho_v, T_v, pref_v, rsh, G_v);
}

}  // namespace libaoint::engine::detail_df
