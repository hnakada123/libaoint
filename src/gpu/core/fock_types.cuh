// SPDX-License-Identifier: Apache-2.0
//
// Shared POD leaf types for the GPU Fock, 1st-derivative contraction, and
// 2-centre / 3-centre Density-Fitting pipelines (`workspace_gpu`, `fock_kernels`,
// `df_kernels`, and `deriv1_kernels`), kept independent of CUDA runtime handles.

#pragma once

#include "core/device_tables.cuh"

#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

inline constexpr int kNumAmBuckets = (kGpuMaxL + 1) * (kGpuMaxL + 1);  // 49

struct GpuShellData {
    int l = 0;
    int bf_offset = 0;
    int dim_out = 1;
    int atom = -1;               // BasisContext::shell2atom()[s] (-1 if unassigned)
    std::uint8_t axis_mode = 0;  // GpuAxisMode
    std::uint8_t pad[7]{};
    double center[3]{};
};

struct GpuRysPreparedPair {
    double zeta = 0.0;
    double half_inv = 0.0;        // 0.5 / zeta
    double pref = 0.0;            // c_a * c_b * exp(-mu * |AB|^2) / zeta
    double two_alpha_a = 0.0;     // 2 * alpha_a (0 for unit shell)
    double two_alpha_b = 0.0;     // 2 * alpha_b (0 for unit shell)
    double center[3]{};           // P = (alpha * A + beta * B) / zeta
    double minus_first[3]{};      // P - A
    double minus_second[3]{};     // P - B
};

// Compact 48-byte primitive-pair header for McMurchie-Davidson and `(s|ss)`/`(ss|ss)`
// kernels (cuts primitive-pair read bandwidth by 2.67x vs 128-byte `GpuRysPreparedPair`).
struct GpuMdPrimPair {
    double center[3]{};           // P = (alpha * A + beta * B) / zeta
    double zeta = 0.0;
    double half_inv = 0.0;        // 0.5 / zeta
    double pref = 0.0;            // c_a * c_b * exp(-mu * |AB|^2) / zeta
};
static_assert(sizeof(GpuMdPrimPair) == 48, "GpuMdPrimPair must be 48 bytes");

struct GpuShellPairEntry {
    int i = 0;                    // canonical i >= j
    int j = 0;
    int prim_pair_offset = 0;
    int nprim_pairs = 0;
    std::size_t tri_idx = 0;      // i*(i+1)/2 + j
    double ab[3]{};               // A - B
    double schwarz_norm = 0.0;    // sqrt(E_{ij})
    double max_d1_norm = 0.0;     // max_{slot,ax} sqrt(D_{ij}) when d1 bounds available
    double max_d2_norm = 0.0;     // max_{0<=p<=q<6} sqrt(H_{ij,pq}) when d2 bounds available
};

struct GpuAuxShellEntry {
    int l = 0;
    int bf_offset = 0;
    int dim_out = 1;
    int atom = -1;
    int prim_pair_offset = 0;     // into d_prim_pairs (`(P, unit)` pairs)
    int nprim_pairs = 0;
    std::uint8_t axis_mode = 0;   // GpuAxisMode
    std::uint8_t pad[7]{};
    double center[3]{};
};

struct QuartetTask {
    std::uint32_t bra_pair_idx = 0;
    std::uint32_t ket_pair_idx = 0;
};

LIBAOINT_GPU_HOST_DEVICE inline double gpu_canonical_multiplicity(
    int i, int j, int k, int l) noexcept
{
    const int p1 = (i >= j) ? i : j;
    const int q1 = (i >= j) ? j : i;
    const int p2 = (k >= l) ? k : l;
    const int q2 = (k >= l) ? l : k;
    return ((p1 == q1) ? 1.0 : 2.0) *
           ((p2 == q2) ? 1.0 : 2.0) *
           ((p1 == p2 && q1 == q2) ? 1.0 : 2.0);
}

struct Df2cTask {
    int p = 0;
    int q = 0;
    int row_off = 0;
    int col_off = 0;
    int mirror_row_off = -1;
    int mirror_col_off = -1;
};

struct Df3cTask {
    int aux_sh = 0;
    int obs_pair_idx = 0;
    int r1 = 0;
    int r2 = 0;
    int r3 = 0;
    int mirror_r_o1 = -1;
    int mirror_r_o2 = -1;
    std::uint8_t swapped_obs = 0;  // 1 if caller requested `(o1 < o2)` on canonical `(o2, o1)`
    std::uint8_t pad[3]{};
};

struct Df3cContractTask {
    int aux_sh = 0;
    int obs_pair_idx = 0;
};

struct GpuOneBodyPrim {
    double alpha = 0.0;
    double coeff = 0.0;  // x^l-normalized contraction coefficient (non-zero)
};

struct GpuOneBodyShell {
    int l = 0;
    int bf_offset = 0;
    int dim_out = 1;
    int atom = -1;
    int prim_offset = 0;
    int nprims = 0;
    std::uint8_t axis_mode = 0;  // GpuAxisMode
    std::uint8_t pad[7]{};
    double center[3]{};
};

struct GpuCharge1e {
    double center[3]{};
    double mq = 0.0;             // -charge (matching CPU `ChargeBatchPack::from_charges`)
    double zeta = 0.0;           // finite Gaussian exponent (> 0 && finite), else 0
    std::uint8_t is_gauss = 0;   // 1 if finite Gaussian nuclear charge, 0 if bare point charge
    std::uint8_t pad[7]{};
};

struct OneBodyPairTask {
    int i = 0;
    int j = 0;
    int row_off = 0;
    int col_off = 0;
    int mirror_row_off = -1;
    int mirror_col_off = -1;
};

struct Overlap3cTask {
    int s1 = 0;
    int s2 = 0;
    int s3 = 0;
    int r1 = 0;
    int r2 = 0;
    int r3 = 0;
    int mirror_r1 = -1;
    int mirror_r2 = -1;
};

struct Overlap3cContractTask {
    int aux_sh = 0;
    int obs_i = 0;
    int obs_j = 0;  // canonical orbital shell pair `0 <= obs_j <= obs_i`
    int pad = 0;
};

struct GpuGridPrimPhiMeta {
    double zeta = 0.0;
    double wa = 0.0;
    double wb = 0.0;
    double A[3]{};
    double B[3]{};
    int l0 = 0;                 // la + lb
    std::size_t phi_offset = 0; // offset into `Phi0` pool (`nherm(l0)` doubles)
};

}  // namespace libaoint::gpu::detail
