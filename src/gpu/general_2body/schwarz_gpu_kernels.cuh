// SPDX-License-Identifier: Apache-2.0
//
// Host/device Cauchy-Schwarz diagonal self-bound building blocks (`d0` 4-centre
// orbital shell-pair bounds `upper_sqrt(max |(i j | i j)|)` for `l <= 6` and
// 2-centre auxiliary fitting shell bounds `upper_sqrt(max |(P | P)|)` for
// `l_aux <= 7`) shared between CUDA `__global__` kernels
// (`src/gpu/general_2body/schwarz_gpu.cu`) and host-emulation verification tests.

#pragma once

#include "core/device_tables.cuh"
#include "core/fock_types.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace libaoint::gpu::detail {

struct GpuSchwarzPairTask {
    int i = 0;
    int j = 0;
    int prim_pair_offset = 0;
    int nprim_pairs = 0;
};

// IEEE-754 upward-rounded square root `min { s >= sqrt(val) : s * s >= val }`,
// matching `upper_sqrt` in `src/schwarz.cpp` while propagating non-finite
// overflow (`+inf` / `NaN`) for host overflow detection.
LIBAOINT_GPU_HOST_DEVICE inline double gpu_upper_sqrt_d(double val) noexcept
{
    if (val <= 0.0) return 0.0;
    if (!std::isfinite(val)) return val;
    double s = std::sqrt(val);
    if (s * s < val) {
#if defined(__CUDA_ARCH__)
#if defined(__clang__)
        std::uint64_t u = 0;
        __builtin_memcpy(&u, &s, sizeof(double));
        u += 1ULL;
        __builtin_memcpy(&s, &u, sizeof(double));
#else
        s = __longlong_as_double(__double_as_longlong(s) + 1LL);
#endif
#else
        s = std::nextafter(s, std::numeric_limits<double>::infinity());
#endif
    }
    return s;
}

}  // namespace libaoint::gpu::detail
