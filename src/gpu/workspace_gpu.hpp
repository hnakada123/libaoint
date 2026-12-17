// SPDX-License-Identifier: Apache-2.0
//
// Internal `libaoint::gpu::Workspace` Pimpl state, device `BasisContext` SoA
// cache, pre-screened Rys primitive-pair pool, and `(la, lb)` Schwarz-sorted
// shell-pair bucket tables.

#pragma once

#include "libaoint/context.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/initialize.h"
#include "libaoint/schwarz.h"
#include "libaoint/workspace.h"

#include "cuda_common.cuh"
#include "device_tables.cuh"
#include "fock_types.cuh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace libaoint::gpu::detail {

struct DeviceBasisCache {
    BasisContext cached_basis;
    double cached_precision = -1.0;
    CartesianShellNormalization cached_cart_norm = CartesianShellNormalization::standard;
    bool cached_gaussian_shg = false;
    bool cached_has_schwarz = false;
    const SchwarzBounds* cached_ext_sb = nullptr;
    double cached_rsh_full = 0.0;
    double cached_rsh_erf = 0.0;
    double cached_rsh_omega = 0.0;

    int nshells = 0;
    std::size_t nbf = 0;
    int max_l = -1;

    std::array<int, kNumAmBuckets> bucket_offsets{};
    std::array<int, kNumAmBuckets> bucket_counts{};
    std::vector<double> host_bucket_max_norm;  // [kNumAmBuckets]

    DeviceBuffer<GpuShellData> d_shells;
    DeviceBuffer<GpuRysPreparedPair> d_prim_pairs;
    DeviceBuffer<GpuShellPairEntry> d_shell_pairs;

    explicit DeviceBasisCache(int device_id) noexcept
        : d_shells(device_id),
          d_prim_pairs(device_id),
          d_shell_pairs(device_id)
    {
    }

    void release() noexcept
    {
        cached_basis = BasisContext();
        cached_precision = -1.0;
        cached_has_schwarz = false;
        cached_ext_sb = nullptr;
        nshells = 0;
        nbf = 0;
        max_l = -1;
        bucket_offsets.fill(0);
        bucket_counts.fill(0);
        host_bucket_max_norm.clear();
        d_shells.release();
        d_prim_pairs.release();
        d_shell_pairs.release();
    }

    void prepare(
        const BasisContext& basis,
        double precision,
        CartesianShellNormalization cart_norm,
        SHGShellOrdering shg_order,
        const SchwarzBounds* ext_sb,
        bool want_auto_schwarz,
        double rsh_full,
        double rsh_erf,
        double rsh_omega,
        cudaStream_t stream);
};

struct GpuInternalAccess {
    static Workspace::Impl& impl(Workspace& ws) { return ws.impl(); }
    static const Workspace::Impl& impl(const Workspace& ws) { return ws.impl(); }
};

}  // namespace libaoint::gpu::detail

namespace libaoint::gpu {

struct Workspace::Impl {
    int device_id = 0;
    cudaStream_t stream = nullptr;
    bool owns_stream = true;
    int multi_processor_count = 1;
    FallbackPolicy policy = FallbackPolicy::error;

    std::shared_ptr<const detail::GpuMathTablesView> tables;
    detail::DeviceBasisCache basis_cache;

    // Reusable scratch buffers for `compute_grid_potential`
    detail::DeviceBuffer<double> d_grid_pool;
    detail::DeviceBuffer<double> d_grids_xyz;
    detail::DeviceBuffer<double> d_grid_cart;
    detail::DeviceBuffer<double> d_grid_out;

    // Reusable scratch buffers for `contract_fock`
    detail::DeviceBuffer<double> d_D;
    detail::DeviceBuffer<double> d_J;
    detail::DeviceBuffer<double> d_K;
    detail::DeviceBuffer<double> d_pair_max;
    detail::DeviceBuffer<double> d_row_max;
    detail::DeviceBuffer<double> d_fock_bra_bound;
    detail::DeviceBuffer<detail::QuartetTask> d_tasks;
    detail::DeviceBuffer<unsigned int> d_task_count;
    detail::DeviceBuffer<double> d_block_cart_scratch;
    detail::DeviceBuffer<double> d_block_xform_scratch;
    detail::DeviceBuffer<double> d_block_vrr_scratch;

    // Lazy host workspace used only when `policy == FallbackPolicy::cpu_fallback`
    ::libaoint::Workspace cpu_fallback_ws;

    Impl(int dev_id, cudaStream_t ext_stream, bool own, FallbackPolicy pol);
    ~Impl() noexcept;

    void release_buffers() noexcept;
};

}  // namespace libaoint::gpu
