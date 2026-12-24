// SPDX-License-Identifier: Apache-2.0
//
// Shared constants, bucket metadata, and regime launcher declarations for
// 4-center ERI (`BraKet::xx_xx`, `deriv_order == 0`) GPU evaluation TUs.

#pragma once

#include "core/md_block_kernels.cuh"
#include "core/workspace_gpu.hpp"

#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

inline constexpr int kEri4cTier2Threads = 256;
inline constexpr std::size_t kMaxEri4cDeviceDoubles = 32u * 1024u * 1024u;  // 256 MB

inline constexpr int kEri4cHermiteThreads = 128;
inline constexpr int kEri4cCompactPoolDoubles = 1800;
inline constexpr int kEri4cTiledPoolDoubles = 5184;
inline constexpr int kEri4cMaxEPairDoubles = 4116;  // 84 * 49 ((f,f) pure)

struct PairBucketInfo4c {
    int l1 = 0;
    GpuAxisMode m1 = GpuAxisMode::xl_cartesian;
    int l2 = 0;
    GpuAxisMode m2 = GpuAxisMode::xl_cartesian;
    int l_sum = 0;
    int dim_pair = 1;
    int ncart_pair = 1;
    int prod_l1 = 1;
    int offset = 0;
    int count = 0;
    int max_nprim = 0;
    double max_scr = 0.0;
    double avg_nprim = 1.0;
};

struct Eri4cD0BucketLaunchCtx {
    cudaStream_t stream = nullptr;
    const DeviceBasisCache* bra_cache = nullptr;
    const DeviceBasisCache* ket_cache = nullptr;
    bool have_bra_e = false;
    bool have_ket_e = false;
    GpuD0ScreenMode scr_mode = GpuD0ScreenMode::none;
    double abs_ps = 0.0;
    double scr_thresh = 0.0;
    GpuRshParams rsh{};
    double prescale = 1.0;
    GpuMathTablesView tables{};
    std::size_t n2 = 0;
    std::size_t n3 = 0;
    std::size_t n4 = 0;
    double* d_dst = nullptr;
};

// Regime 4C-0 / 4C-1-MD / 4C-1-SS / 4C-1-Rys (`eri4c_block_d0_md.cu`)
void launch_eri4c_d0_ssss(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& bb,
    const PairBucketInfo4c& kb,
    const Eri4cPairCandD0* d_bb,
    const Eri4cPairCandD0* d_kb,
    bool braket_sym,
    bool diag_sym);

void launch_eri4c_d0_ss_stream(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& bb,
    const PairBucketInfo4c& kb,
    const Eri4cPairCandD0* d_bb,
    const Eri4cPairCandD0* d_kb,
    bool heavy_is_bra,
    bool braket_sym);

void launch_eri4c_d0_low_l_md(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& bb,
    const PairBucketInfo4c& kb,
    const Eri4cPairCandD0* d_bb,
    const Eri4cPairCandD0* d_kb,
    bool braket_sym,
    bool diag_sym);

void launch_eri4c_d0_low_l_rys(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& bb,
    const PairBucketInfo4c& kb,
    const Eri4cPairCandD0* d_bb,
    const Eri4cPairCandD0* d_kb,
    bool braket_sym,
    bool diag_sym);

// Regime 4C-2A / 4C-2B-MultiOut (`eri4c_block_d0_hermite_tiled.cu`)
void launch_eri4c_d0_hermite_ss_tiled(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& bb,
    const PairBucketInfo4c& kb,
    const Eri4cPairCandD0* d_bb,
    const Eri4cPairCandD0* d_kb,
    bool heavy_is_bra,
    bool braket_sym);

void launch_eri4c_d0_hermite_multi_out(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& ob,
    const PairBucketInfo4c& ib_info,
    const Eri4cPairCandD0* d_oc,
    const Eri4cPairCandD0* d_ic,
    bool outer_is_bra,
    bool braket_sym,
    bool diag_sym,
    int chosen_multi_to,
    int w_per_q);

// Regime 4C-2B-Fast / 4C-2B-Large (`eri4c_block_d0_hermite_large.cu`)
void launch_eri4c_d0_hermite_mid_cached(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& ob,
    const PairBucketInfo4c& ib_info,
    const Eri4cPairCandD0* d_oc,
    const Eri4cPairCandD0* d_ic,
    bool outer_is_bra,
    bool braket_sym,
    bool diag_sym,
    int w_per_q);

void launch_eri4c_d0_hermite_large_quartet(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& ob,
    const PairBucketInfo4c& ib_info,
    const Eri4cPairCandD0* d_oc,
    const Eri4cPairCandD0* d_ic,
    bool outer_is_bra,
    bool braket_sym,
    bool diag_sym,
    int w_per_q);

// Regime 4C-2C-GEMM (`eri4c_block_d0_gemm.cu`)
void eval_eri4c_d0_batched_gemm_2pass(
    GpuScratchArena& scratch_arena,
    cudaStream_t stream,
    const Eri4cPairCandD0* d_oc,
    int out_count,
    int out_max_nprim,
    int lo1,
    GpuAxisMode mo1,
    int lo2,
    GpuAxisMode mo2,
    int dim_out,
    const Eri4cPairCandD0* d_ic,
    int in_count,
    int li1,
    GpuAxisMode mi1,
    int li2,
    GpuAxisMode mi2,
    int dim_in,
    bool outer_is_bra,
    bool braket_sym,
    bool diag_sym,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const DeviceBasisCache& o_cache,
    const std::int64_t* o_e_off,
    const double* o_e_val,
    const DeviceBasisCache& i_cache,
    const std::int64_t* i_e_off,
    const double* i_e_val,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables_view,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* d_dst);

}  // namespace libaoint::gpu::detail
