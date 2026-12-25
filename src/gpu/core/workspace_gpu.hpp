// SPDX-License-Identifier: Apache-2.0
//
// Internal `libaoint::gpu::Workspace` Pimpl state, device `BasisContext` SoA
// caches (orbital shell-pair cache + auxiliary fitting shell cache),
// pre-screened Rys primitive-pair pools, and `(la, lb)` Schwarz-sorted
// shell-pair bucket tables.

#pragma once

#include "libaoint/context.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/initialize.h"
#include "libaoint/schwarz.h"
#include "libaoint/workspace.h"

#include "core/cuda_common.cuh"
#include "core/device_tables.cuh"
#include "core/fock_types.cuh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace libaoint::gpu::detail {

struct GpuETildePrimTask {
    std::int64_t dst_offset = 0;
    int pair_idx = 0;
    int prim_offset = 0;
};

// Automatic 4-centre pair bounds that `DeviceBasisCache::prepare` needs on a cache miss.
struct AutoPairSchwarzRequest {
    const BasisContext* basis = nullptr;
    const std::vector<GpuShellData>* shells = nullptr;  // `basis` in device layout
    CartesianShellNormalization cart_norm = CartesianShellNormalization::standard;
    SHGShellOrdering shg_order = SHGShellOrdering_Standard;
    int max_deriv_order = 0;

    // Kernel: `general_ev` with its terms, or `rsh` when `general_ev == nullptr`.
    const Evaluator* general_ev = nullptr;
    const ::libaoint::detail::GpuKernelTerm* general_terms = nullptr;
    std::size_t general_nterms = 0;
    GpuRshParams rsh;

    int device_id = 0;
    int multi_processor_count = 1;
    const GpuMathTablesView* tables = nullptr;
    cudaStream_t stream = nullptr;
};

// Either d0 norms by triangular pair index, or host bounds whose pair norms are to be
// multiplied by `pair_scale`.
struct AutoPairSchwarz {
    std::vector<double> tri_d0_norms;  // [nshells*(nshells+1)/2] or empty
    std::unique_ptr<SchwarzBounds> host_bounds;
    double pair_scale = 1.0;
};

// Evaluating the bounds takes two-electron kernels, which `core` must not depend on:
// 4-centre drivers pass `eval_auto_pair_schwarz` (`general_2body/schwarz_drivers.hpp`).
using AutoPairSchwarzFn = AutoPairSchwarz (*)(const AutoPairSchwarzRequest&);

struct DeviceBasisCache {
    static constexpr std::size_t kMaxCachedETildeDoubles =
        Workspace::default_e_tilde_cache_limit_bytes / sizeof(double);  // 256 MiB default cap

    struct WindowETildeView {
        int pair_base = 0;
        int pair_count = 0;
        const std::int64_t* d_pair_offsets = nullptr;
        const double* d_e_tilde = nullptr;
        bool low_order_only = false;
        bool valid = false;
    };

    int device_id = 0;
    int multi_processor_count = 1;
    const GpuMathTablesView* tables = nullptr;
    std::size_t max_cached_e_tilde_doubles = kMaxCachedETildeDoubles;

    BasisContext cached_basis;
    double cached_precision = -1.0;
    CartesianShellNormalization cached_cart_norm = CartesianShellNormalization::standard;
    bool cached_gaussian_shg = false;
    bool cached_has_schwarz = false;
    bool cached_has_deriv1_schwarz = false;
    bool cached_has_deriv2_schwarz = false;
    const SchwarzBounds* cached_ext_sb = nullptr;
    Operator cached_ext_sb_oper = Operator::invalid;
    bool cached_ext_sb_has_d1 = false;
    bool cached_ext_sb_has_d2 = false;
    double cached_ext_sb_emax = 0.0;
    double cached_ext_sb_dmax = 0.0;
    double cached_ext_sb_hmax = 0.0;
    double cached_rsh_full = 0.0;
    double cached_rsh_erf = 0.0;
    double cached_rsh_omega = 0.0;
    bool cached_is_general_kernel = false;
    std::vector<::libaoint::detail::GpuKernelTerm> cached_kernel_terms;

    int nshells = 0;
    std::size_t nbf = 0;
    int max_l = -1;

    std::array<int, kNumAmBuckets> bucket_offsets{};
    std::array<int, kNumAmBuckets> bucket_counts{};
    std::vector<double> host_bucket_max_norm;     // [kNumAmBuckets]
    std::vector<double> host_bucket_max_d1_norm;  // [kNumAmBuckets]
    std::vector<double> host_bucket_max_d2_norm;  // [kNumAmBuckets]
    std::vector<int> host_tri_to_pair_idx;        // [nshells*(nshells+1)/2] -> flat index or -1
    std::vector<GpuShellData> host_shells;
    std::vector<GpuShellPairEntry> host_shell_pairs;

    DeviceBuffer<GpuShellData> d_shells;
    DeviceBuffer<GpuRysPreparedPair> d_prim_pairs;
    DeviceBuffer<GpuMdPrimPair> d_md_prim_pairs;
    DeviceBuffer<GpuShellPairEntry> d_shell_pairs;

    // Lazy bounded-VRAM persistent unsigned AO-Hermite `\tilde{E}` cache for `li, lj <= 4`.
    bool e_tilde_ready = false;
    bool e_tilde_available = false;
    std::vector<std::int64_t> host_pair_e_offsets;
    DeviceBuffer<std::int64_t> d_pair_e_offsets;
    DeviceBuffer<GpuETildePrimTask> d_e_tilde_tasks;
    DeviceBuffer<double> d_e_tilde;

    explicit DeviceBasisCache(int dev_id) noexcept
        : device_id(dev_id),
          d_shells(dev_id),
          d_prim_pairs(dev_id),
          d_md_prim_pairs(dev_id),
          d_shell_pairs(dev_id),
          d_pair_e_offsets(dev_id),
          d_e_tilde_tasks(dev_id),
          d_e_tilde(dev_id)
    {
    }

    void release() noexcept
    {
        cached_basis = BasisContext();
        cached_precision = -1.0;
        cached_has_schwarz = false;
        cached_has_deriv1_schwarz = false;
        cached_has_deriv2_schwarz = false;
        cached_ext_sb = nullptr;
        cached_ext_sb_oper = Operator::invalid;
        cached_ext_sb_has_d1 = false;
        cached_ext_sb_has_d2 = false;
        cached_ext_sb_emax = 0.0;
        cached_ext_sb_dmax = 0.0;
        cached_ext_sb_hmax = 0.0;
        cached_is_general_kernel = false;
        cached_kernel_terms.clear();
        nshells = 0;
        nbf = 0;
        max_l = -1;
        bucket_offsets.fill(0);
        bucket_counts.fill(0);
        host_bucket_max_norm.clear();
        host_bucket_max_d1_norm.clear();
        host_bucket_max_d2_norm.clear();
        host_tri_to_pair_idx.clear();
        host_shells.clear();
        host_shell_pairs.clear();
        d_shells.release();
        d_prim_pairs.release();
        d_md_prim_pairs.release();
        d_shell_pairs.release();
        invalidate_e_tilde_cache();
    }

    void invalidate_e_tilde_cache() noexcept
    {
        e_tilde_ready = false;
        e_tilde_available = false;
        host_pair_e_offsets.clear();
        d_pair_e_offsets.release();
        d_e_tilde_tasks.release();
        d_e_tilde.release();
    }

    std::size_t pair_e_tilde_doubles(int pair_idx, bool low_order_only) const noexcept;

    WindowETildeView build_window_e_tilde_scratch(
        int pair_begin,
        int pair_count,
        bool low_order_only,
        const GpuMathTablesView& tables_view,
        GpuScratchScope& scope,
        cudaStream_t stream) const;

    bool ensure_e_tilde_cache(
        const GpuMathTablesView& tables_view,
        cudaStream_t stream);

    // `auto_schwarz` evaluates the bounds that `ext_sb` does not supply; without it
    // (nullptr) those norms are infinite and nothing is screened by them.
    void prepare(
        const BasisContext& basis,
        double precision,
        CartesianShellNormalization cart_norm,
        SHGShellOrdering shg_order,
        const SchwarzBounds* ext_sb,
        AutoPairSchwarzFn auto_schwarz,
        double rsh_full,
        double rsh_erf,
        double rsh_omega,
        cudaStream_t stream,
        int required_schwarz_deriv_order = 0,
        const Evaluator* general_ev = nullptr);
};

struct DeviceAuxBasisCache {
    BasisContext cached_basis;
    double cached_precision = -1.0;
    CartesianShellNormalization cached_cart_norm = CartesianShellNormalization::standard;
    bool cached_gaussian_shg = false;

    int nshells = 0;
    std::size_t nbf = 0;
    int max_l = -1;

    std::vector<GpuAuxShellEntry> host_shells;
    DeviceBuffer<GpuAuxShellEntry> d_shells;
    DeviceBuffer<GpuRysPreparedPair> d_prim_pairs;
    DeviceBuffer<GpuMdPrimPair> d_md_prim_pairs;

    explicit DeviceAuxBasisCache(int device_id) noexcept
        : d_shells(device_id),
          d_prim_pairs(device_id),
          d_md_prim_pairs(device_id)
    {
    }

    void release() noexcept
    {
        cached_basis = BasisContext();
        cached_precision = -1.0;
        nshells = 0;
        nbf = 0;
        max_l = -1;
        host_shells.clear();
        d_shells.release();
        d_prim_pairs.release();
        d_md_prim_pairs.release();
    }

    void prepare(
        const BasisContext& aux_basis,
        double precision,
        CartesianShellNormalization cart_norm,
        SHGShellOrdering shg_order,
        cudaStream_t stream);
};

struct DeviceOneBodyBasisCache {
    BasisContext cached_basis;
    CartesianShellNormalization cached_cart_norm = CartesianShellNormalization::standard;
    bool cached_gaussian_shg = false;

    int nshells = 0;
    std::size_t nbf = 0;
    int max_l = -1;

    std::vector<GpuOneBodyShell> host_shells;
    DeviceBuffer<GpuOneBodyShell> d_shells;
    DeviceBuffer<GpuOneBodyPrim> d_prims;

    explicit DeviceOneBodyBasisCache(int device_id) noexcept
        : d_shells(device_id),
          d_prims(device_id)
    {
    }

    void release() noexcept
    {
        cached_basis = BasisContext();
        nshells = 0;
        nbf = 0;
        max_l = -1;
        host_shells.clear();
        d_shells.release();
        d_prims.release();
    }

    void prepare(
        const BasisContext& basis,
        CartesianShellNormalization cart_norm,
        SHGShellOrdering shg_order,
        cudaStream_t stream);
};

struct DeviceChargeCache {
    std::vector<GaussianCharge> cached_raw;
    std::size_t active_ncharges = 0;
    DeviceBuffer<GpuCharge1e> d_charges;
    DeviceBuffer<GpuCharge1e> d_all_charges;

    explicit DeviceChargeCache(int device_id) noexcept
        : d_charges(device_id),
          d_all_charges(device_id)
    {
    }

    void release() noexcept
    {
        cached_raw.clear();
        active_ncharges = 0;
        d_charges.release();
        d_all_charges.release();
    }

    void prepare(
        const GaussianCharge* charges,
        std::size_t ncharges,
        cudaStream_t stream);
};

struct GpuInternalAccess {
    using Impl = Workspace::Impl;
    static Impl& impl(Workspace& ws) { return ws.impl(); }
    static const Impl& impl(const Workspace& ws) { return ws.impl(); }
};

using GpuWorkspaceImpl = GpuInternalAccess::Impl;

}  // namespace libaoint::gpu::detail

namespace libaoint::gpu {

struct Workspace::Impl {
    int device_id = 0;
    cudaStream_t stream = nullptr;
    bool owns_stream = true;
    int multi_processor_count = 1;
    FallbackPolicy policy = FallbackPolicy::error;
    std::size_t e_tilde_cache_limit_bytes = Workspace::default_e_tilde_cache_limit_bytes;

    std::shared_ptr<const detail::GpuMathTablesView> tables;
    detail::DeviceBasisCache basis_cache;
    detail::DeviceBasisCache basis_cache_b;
    detail::DeviceAuxBasisCache aux_cache_a;
    detail::DeviceAuxBasisCache aux_cache_b;
    detail::DeviceOneBodyBasisCache one_body_cache_a;
    detail::DeviceOneBodyBasisCache one_body_cache_b;
    detail::DeviceOneBodyBasisCache one_body_cache_c;
    detail::DeviceChargeCache charge_cache;

    // Kernel-term table for general isotropic 2-body operators + LIFO scratch arena
    detail::DeviceBuffer<::libaoint::detail::GpuKernelTerm> d_kernel_terms;
    detail::GpuScratchArena scratch_arena;

    // Lazy host workspace used only when `policy == FallbackPolicy::cpu_fallback`
    ::libaoint::Workspace cpu_fallback_ws;

    Impl(int dev_id, cudaStream_t ext_stream, bool own, FallbackPolicy pol);
    ~Impl() noexcept;

    void release_buffers() noexcept;
};

}  // namespace libaoint::gpu
