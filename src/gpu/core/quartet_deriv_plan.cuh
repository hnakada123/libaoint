// SPDX-License-Identifier: Apache-2.0
//
// Operator-independent 4-centre nuclear-derivative bookkeeping shared by the
// Rys / AO-Hermite (`eri4c`) and general isotropic (`general_2body`) kernels:
//   - Quartet atom grouping (including floating centers `atom < 0`) and
//     translational-invariance highest-cost group omission
//   - Recovery of the omitted group's gradient / Hessian blocks and atomic
//     accumulation into `grad_out[3 * natoms]` / `hess_out[(3 * natoms)^2]`.

#pragma once

#include "core/cuda_common.cuh"

#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Unified quartet atom grouping + translational-invariance center omission
// plan shared by both `deriv_order == 1` and `deriv_order == 2` kernels.
// ---------------------------------------------------------------------------
struct GpuQuartetDerivPlan {
    int group_count = 0;
    int skipped_group = -1;
    int kept_group_count = 0;         // K = group_count - 1 in {0..3}
    int n_kept_tri = 0;               // 3*K*(3*K + 1)/2 in {0, 6, 21, 45}
    int atom_of_group[4]{-1, -1, -1, -1};
    int compact_slot_of_group[4]{-1, -1, -1, -1};  // 0..2 for kept groups, -1 for skipped
    int group_of_kept[3]{-1, -1, -1};
    int n_act_pos = 0;
    int act_pos[3]{0, 0, 0};          // active shell slots in 0..3 (`<= 3` slots)
    int act_slot[3]{0, 0, 0};         // compact accumulator slot `0..2` of `act_pos[m]`
    std::uint8_t ext_pos[4]{0, 0, 0, 0};  // `DerivOrder` if differentiated, `0` if omitted
};

using GpuQuartetDeriv1Plan = GpuQuartetDerivPlan;

template <int DerivOrder>
LIBAOINT_GPU_HOST_DEVICE inline GpuQuartetDerivPlan make_quartet_deriv_plan_device(
    const int atoms[4],
    const int l_arr[4]) noexcept
{
    static_assert(DerivOrder == 1 || DerivOrder == 2,
                  "make_quartet_deriv_plan_device supports DerivOrder in {1, 2}");
    GpuQuartetDerivPlan plan{};
    int group_of_pos[4]{-1, -1, -1, -1};
    int score_of_group[4]{0, 0, 0, 0};

    constexpr int kBaseScore = (DerivOrder == 1) ? 16 : 24;
    constexpr int kLShift = (DerivOrder == 1) ? 2 : 3;

    for (int pos = 0; pos < 4; ++pos) {
        const int atom = atoms[pos];
        int g = -1;
        if (atom >= 0) {
            for (int idx = 0; idx < plan.group_count; ++idx) {
                if (plan.atom_of_group[idx] == atom) {
                    g = idx;
                    break;
                }
            }
        }
        if (g < 0) {
            g = plan.group_count++;
            plan.atom_of_group[g] = (atom >= 0) ? atom : (-1 - pos);
        }
        group_of_pos[pos] = g;
        // Prefer omitting multi-center groups, higher-L shells, or floating centers
        const int l = l_arr[pos];
        score_of_group[g] += kBaseScore + l * (l + kLShift) + ((atom < 0) ? 2 : 0);
    }

    if (plan.group_count <= 1) {
        plan.skipped_group = (plan.group_count == 1) ? 0 : -1;
        return plan;
    }

    int best_g = 0;
    int best_score = score_of_group[0];
    for (int g = 1; g < plan.group_count; ++g) {
        if (score_of_group[g] > best_score) {
            best_score = score_of_group[g];
            best_g = g;
        }
    }
    plan.skipped_group = best_g;

    int next_compact = 0;
    for (int g = 0; g < plan.group_count; ++g) {
        if (g == plan.skipped_group) {
            plan.compact_slot_of_group[g] = -1;
        } else {
            plan.group_of_kept[next_compact] = g;
            plan.compact_slot_of_group[g] = next_compact++;
        }
    }
    plan.kept_group_count = next_compact;
    const int ncoord_kept = 3 * next_compact;
    plan.n_kept_tri = ncoord_kept * (ncoord_kept + 1) / 2;

    for (int pos = 0; pos < 4; ++pos) {
        const int g = group_of_pos[pos];
        if (g != plan.skipped_group) {
            const int m = plan.n_act_pos++;
            plan.act_pos[m] = pos;
            plan.act_slot[m] = plan.compact_slot_of_group[g];
            plan.ext_pos[pos] = static_cast<std::uint8_t>(DerivOrder);
        }
    }
    return plan;
}

LIBAOINT_GPU_HOST_DEVICE inline GpuQuartetDeriv1Plan make_quartet_deriv1_plan_device(
    const int atoms[4],
    const int l_arr[4]) noexcept
{
    return make_quartet_deriv_plan_device<1>(atoms, l_arr);
}

using GpuQuartetDeriv2Plan = GpuQuartetDerivPlan;

LIBAOINT_GPU_HOST_DEVICE inline GpuQuartetDeriv2Plan make_quartet_deriv2_plan_device(
    const int atoms[4],
    const int l_arr[4]) noexcept
{
    return make_quartet_deriv_plan_device<2>(atoms, l_arr);
}

inline constexpr int kMaxDeriv2KeptTri = 45;     // 9 * 10 / 2 (`K <= 3` kept groups)

// ---------------------------------------------------------------------------
// Recover `skipped_group` gradient by translational invariance and scatter
// nuclear atom contributions (`atom >= 0`) into `grad_out[3 * natoms]`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void finalize_and_scatter_quartet_deriv1_device(
    const GpuQuartetDeriv1Plan& plan,
    const double kept_acc[3][3],
    int natoms,
    double* __restrict__ grad_out) noexcept
{
    double g_grad[4][3]{};
    double sum_kept[3]{0.0, 0.0, 0.0};

    for (int g = 0; g < plan.group_count; ++g) {
        const int slot = plan.compact_slot_of_group[g];
        if (slot >= 0) {
            for (int ax = 0; ax < 3; ++ax) {
                const double v = kept_acc[slot][ax];
                g_grad[g][ax] = v;
                sum_kept[ax] += v;
            }
        }
    }
    if (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count) {
        for (int ax = 0; ax < 3; ++ax) {
            g_grad[plan.skipped_group][ax] = -sum_kept[ax];
        }
    }

    for (int g = 0; g < plan.group_count; ++g) {
        const int atom = plan.atom_of_group[g];
        if (atom >= 0 && atom < natoms) {
            double* dst = grad_out + 3 * atom;
            if (g_grad[g][0] != 0.0) gpu_atomic_add_f64(dst + 0, g_grad[g][0]);
            if (g_grad[g][1] != 0.0) gpu_atomic_add_f64(dst + 1, g_grad[g][1]);
            if (g_grad[g][2] != 0.0) gpu_atomic_add_f64(dst + 2, g_grad[g][2]);
        }
    }
}

// ---------------------------------------------------------------------------
// Recover omitted atom-group Hessian rows/cols/diagonal via translational
// invariance (exact mirror of `libaoint::engine::recover_skipped_atom_hess`)
// and scatter nuclear atom blocks (`atom >= 0`) into `hess_out`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void recover_skipped_atom_hess_device(
    int group_count,
    int skipped_group,
    double (&h_grp)[12][12]) noexcept
{
    if (skipped_group < 0 || skipped_group >= group_count) return;
    const int ncoord = 3 * group_count;
    for (int p = 0; p < ncoord; ++p) {
        if ((p / 3) == skipped_group) continue;
        for (int ax2 = 0; ax2 < 3; ++ax2) {
            double s = 0.0;
            for (int g2 = 0; g2 < group_count; ++g2) {
                if (g2 != skipped_group) s += h_grp[p][3 * g2 + ax2];
            }
            const int s2 = 3 * skipped_group + ax2;
            h_grp[p][s2] = -s;
            h_grp[s2][p] = -s;
        }
    }
    for (int ax1 = 0; ax1 < 3; ++ax1) {
        const int s1 = 3 * skipped_group + ax1;
        for (int ax2 = ax1; ax2 < 3; ++ax2) {
            const int s2 = 3 * skipped_group + ax2;
            double sum1 = 0.0;
            double sum2 = 0.0;
            for (int g1 = 0; g1 < group_count; ++g1) {
                if (g1 != skipped_group) {
                    sum1 += h_grp[3 * g1 + ax1][s2];
                    sum2 += h_grp[3 * g1 + ax2][s1];
                }
            }
            const double val = -0.5 * (sum1 + sum2);
            h_grp[s1][s2] = val;
            h_grp[s2][s1] = val;
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void finalize_and_scatter_quartet_deriv2_device(
    const GpuQuartetDeriv2Plan& plan,
    const double* __restrict__ kept_hess,
    int natoms,
    double* __restrict__ hess_out) noexcept
{
    double h_grp[12][12]{};

    int in = 0;
    for (int u = 0; u < plan.kept_group_count; ++u) {
        const int g1 = plan.group_of_kept[u];
        const int b1 = 3 * g1;
        const double hxx = kept_hess[in + 0];
        const double hxy = kept_hess[in + 1];
        const double hxz = kept_hess[in + 2];
        const double hyy = kept_hess[in + 3];
        const double hyz = kept_hess[in + 4];
        const double hzz = kept_hess[in + 5];
        in += 6;

        h_grp[b1 + 0][b1 + 0] = hxx;
        h_grp[b1 + 0][b1 + 1] = hxy;
        h_grp[b1 + 1][b1 + 0] = hxy;
        h_grp[b1 + 0][b1 + 2] = hxz;
        h_grp[b1 + 2][b1 + 0] = hxz;
        h_grp[b1 + 1][b1 + 1] = hyy;
        h_grp[b1 + 1][b1 + 2] = hyz;
        h_grp[b1 + 2][b1 + 1] = hyz;
        h_grp[b1 + 2][b1 + 2] = hzz;

        for (int v = u + 1; v < plan.kept_group_count; ++v) {
            const int g2 = plan.group_of_kept[v];
            const int b2 = 3 * g2;
            for (int ax1 = 0; ax1 < 3; ++ax1) {
                for (int ax2 = 0; ax2 < 3; ++ax2) {
                    const double val = kept_hess[in + 3 * ax1 + ax2];
                    h_grp[b1 + ax1][b2 + ax2] = val;
                    h_grp[b2 + ax2][b1 + ax1] = val;
                }
            }
            in += 9;
        }
    }

    recover_skipped_atom_hess_device(plan.group_count, plan.skipped_group, h_grp);

    const std::size_t ncoord_tot = 3u * static_cast<std::size_t>(natoms);
    for (int g1 = 0; g1 < plan.group_count; ++g1) {
        const int a1 = plan.atom_of_group[g1];
        if (a1 < 0 || a1 >= natoms) continue;
        for (int g2 = 0; g2 < plan.group_count; ++g2) {
            const int a2 = plan.atom_of_group[g2];
            if (a2 < 0 || a2 >= natoms) continue;
            for (int ax1 = 0; ax1 < 3; ++ax1) {
                double* dst_row =
                    hess_out +
                    (3u * static_cast<std::size_t>(a1) + static_cast<std::size_t>(ax1)) *
                        ncoord_tot +
                    3u * static_cast<std::size_t>(a2);
                const double* src_row = h_grp[3 * g1 + ax1] + 3 * g2;
                if (src_row[0] != 0.0) gpu_atomic_add_f64(dst_row + 0, src_row[0]);
                if (src_row[1] != 0.0) gpu_atomic_add_f64(dst_row + 1, src_row[1]);
                if (src_row[2] != 0.0) gpu_atomic_add_f64(dst_row + 2, src_row[2]);
            }
        }
    }
}

}  // namespace libaoint::gpu::detail
