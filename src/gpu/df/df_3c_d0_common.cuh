// SPDX-License-Identifier: Apache-2.0
//
// Shared constants, bucket metadata, and regime launcher declarations for
// 3-center density-fitting (`BraKet::xs_xx` / `BraKet::xx_xs`, `deriv_order == 0`)
// GPU evaluation TUs.

#pragma once

#include "df/df_kernels.cuh"
#include "core/md_block_kernels.cuh"
#include "core/workspace_gpu.hpp"

#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

inline constexpr int kDfTier2Threads = 128;
inline constexpr std::size_t kMaxDfDeviceDoubles = 16u * 1024u * 1024u;  // 128 MB

inline constexpr int kDfHermiteThreads = 128;
inline constexpr int kDfHermiteCompactPoolDoubles = 1800;
inline constexpr int kDfHermitePoolDoubles = 5180;
inline constexpr int kDfHermiteMaxECdDoubles = 4116;  // 84 * 49 ((f,f) pure)

struct Df3cAuxBucketD0 {
    int lp = 0;
    GpuAxisMode mode_p = GpuAxisMode::xl_cartesian;
    int dim_p = 1;
    int offset = 0;
    int count = 0;
    double max_scr = 0.0;
};

struct Df3cObsBucketD0 {
    int l_hi = 0;
    GpuAxisMode mode_hi = GpuAxisMode::xl_cartesian;
    int l_lo = 0;
    GpuAxisMode mode_lo = GpuAxisMode::xl_cartesian;
    int dim_cd = 1;
    int ncart_cd = 1;
    int offset = 0;
    int count = 0;
    int max_nprim = 0;
    double max_scr = 0.0;
};

// Fast low-L MD kernels (`df_3c_d0_md_low_l.cu`)
void launch_df_3c_d0_sss(
    cudaStream_t stream,
    const Df3cAuxCandD0* d_ab,
    int ab_count,
    const Df3cObsPairCandD0* d_ob,
    int ob_count,
    bool aux_on_bra,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const DeviceAuxBasisCache& aux_cache,
    const DeviceBasisCache& obs_cache,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables_view,
    std::size_t n2,
    std::size_t n3,
    double* d_dst);

bool try_launch_df_3c_d0_low_l_md(
    cudaStream_t stream,
    const Df3cAuxCandD0* d_ab,
    int ab_count,
    int lp,
    GpuAxisMode mode_p,
    const Df3cObsPairCandD0* d_ob,
    int ob_count,
    int l_hi,
    GpuAxisMode mode_hi,
    int l_lo,
    GpuAxisMode mode_lo,
    bool aux_on_bra,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const DeviceAuxBasisCache& aux_cache,
    const DeviceBasisCache& obs_cache,
    const std::int64_t* obs_e_offsets,
    const double* obs_e_tilde,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables_view,
    std::size_t n2,
    std::size_t n3,
    double* d_dst);

// Fast MD & streaming dispatcher (`df_3c_d0_md_stream.cu`)
bool try_launch_df_3c_d0_fast_md(
    GpuScratchArena& scratch_arena,
    cudaStream_t stream,
    const Df3cAuxCandD0* d_ab,
    int ab_count,
    int lp,
    GpuAxisMode mode_p,
    int dim_p,
    const Df3cObsPairCandD0* d_ob,
    int ob_count,
    int ob_max_nprim,
    int l_hi,
    GpuAxisMode mode_hi,
    int l_lo,
    GpuAxisMode mode_lo,
    int dim_cd,
    bool aux_on_bra,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const DeviceAuxBasisCache& aux_cache,
    const DeviceBasisCache& obs_cache,
    const std::int64_t* obs_e_offsets,
    const double* obs_e_tilde,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables_view,
    std::size_t n2,
    std::size_t n3,
    double* d_dst);

// 2-Pass separated batched-DGEMM pipeline (`df_3c_d0_gemm.cu`)
void eval_df3c_d0_batched_gemm_2pass(
    GpuScratchArena& scratch_arena,
    cudaStream_t stream,
    const Df3cAuxCandD0* d_ab,
    int ab_count,
    int lp,
    GpuAxisMode mode_p,
    int dim_p,
    const Df3cObsPairCandD0* d_ob,
    int ob_count,
    int ob_max_nprim,
    int l_hi,
    GpuAxisMode mode_hi,
    int l_lo,
    GpuAxisMode mode_lo,
    int dim_cd,
    bool aux_on_bra,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const DeviceAuxBasisCache& aux_cache,
    const DeviceBasisCache& obs_cache,
    const std::int64_t* obs_e_offsets,
    const double* obs_e_tilde,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables_view,
    std::size_t n2,
    std::size_t n3,
    double* d_dst);

// 2D Aux-Tiled AO-Hermite fallback (`df_3c_d0_hermite.cu`)
void launch_df_3c_d0_hermite_tiled(
    cudaStream_t stream,
    const Df3cAuxBucketD0& ab,
    const Df3cObsBucketD0& ob,
    const Df3cAuxCandD0* d_ab,
    const Df3cObsPairCandD0* d_ob,
    bool aux_on_bra,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const DeviceAuxBasisCache& aux_cache,
    const DeviceBasisCache& obs_cache,
    const std::int64_t* obs_e_offsets,
    const double* obs_e_tilde,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables_view,
    std::size_t n2,
    std::size_t n3,
    double* d_dst);

}  // namespace libaoint::gpu::detail
