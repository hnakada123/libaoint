// SPDX-License-Identifier: Apache-2.0
//
// Shared POD leaf types for the GPU Fock contraction pipeline (`workspace_gpu`
// and `fock_kernels`), kept independent of CUDA runtime handles.

#pragma once

#include "device_tables.cuh"

#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

inline constexpr int kNumAmBuckets = (kGpuMaxL + 1) * (kGpuMaxL + 1);  // 49

struct GpuShellData {
    int l = 0;
    int bf_offset = 0;
    int dim_out = 1;
    std::uint8_t axis_mode = 0;  // GpuAxisMode
    std::uint8_t pad[3]{};
    double center[3]{};
};

struct GpuRysPreparedPair {
    double zeta = 0.0;
    double half_inv = 0.0;        // 0.5 / zeta
    double pref = 0.0;            // c_a * c_b * exp(-mu * |AB|^2) / zeta
    double center[3]{};           // P = (alpha * A + beta * B) / zeta
    double minus_first[3]{};      // P - A
    double minus_second[3]{};     // P - B
};

struct GpuShellPairEntry {
    int i = 0;                    // canonical i >= j
    int j = 0;
    int prim_pair_offset = 0;
    int nprim_pairs = 0;
    std::size_t tri_idx = 0;      // i*(i+1)/2 + j
    double ab[3]{};               // A - B
    double schwarz_norm = 0.0;    // sqrt(E_{ij})
};

struct QuartetTask {
    std::uint32_t bra_pair_idx = 0;
    std::uint32_t ket_pair_idx = 0;
};

}  // namespace libaoint::gpu::detail
