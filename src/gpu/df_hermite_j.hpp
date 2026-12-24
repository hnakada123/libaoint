// SPDX-License-Identifier: Apache-2.0
//
// Internal declarations for the 3-centre Density-Fitting McMurchie-Davidson
// AO-Hermite J-Engine (`to_aux` & `from_aux`, `lp, li, lj <= 4, L <= 10`) and
// asynchronous device MO-shell L1 norm kernel, implemented in `df_hermite_j.cu`.

#pragma once

#include "cuda_common.cuh"
#include "df_batch_half_kernels.cuh"
#include "workspace_gpu.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace libaoint::gpu::detail {

inline constexpr std::size_t kMaxJEngineHermDoubles = 16u << 20;  // 16M doubles (128 MB)

struct Df3cJEngineObsCand {
    int obs_pair_idx = 0;
    int l_cd = 0;
    std::int64_t herm_offset = 0;
    double scr_val = 0.0;
};

struct Df3cJEngineAuxCand {
    int aux_sh = 0;
    int lp = 0;
    int p_beg = 0;
    int pad = 0;
    std::int64_t herm_offset = 0;
    double scr_val = 0.0;
};

struct Df3cJEngineLcdSlices {
    int off[10]{};  // slice `[off[l_cd], off[l_cd + 1])` for `0 <= l_cd <= 8`
};

struct Df3cJEngineLpSlices {
    int off[6]{};   // slice `[off[lp], off[lp + 1])` for `0 <= lp <= 4`
};

void launch_df3c_compute_device_mo_shell_l1(
    int nshells,
    const GpuShellData* d_shells,
    const double* d_C,
    std::size_t sub_nmo,
    double* d_out_shell_l1,
    cudaStream_t stream);

struct Df3cToAuxHermitePlan {
    std::vector<Df3cJEngineAuxCand> aux_cands;
    std::vector<Df3cJEngineObsCand> obs_cands;
    Df3cJEngineLcdSlices obs_lcd_slices{};
    bool obs_sorted_by_scr = false;
    bool use_sb = false;
    double eff_cutoff = 0.0;
    std::size_t herm_d_per_dens_doubles = 0;
    bool active = false;

    void prepare(
        const BasisContext& obs_basis,
        const ShellBlockNorms* env_ptr,
        const SchwarzBounds* sb,
        double sb_scale,
        bool use_sb_in,
        double eff_cutoff_in,
        double abs_ps,
        const std::vector<Df3cJEngineAuxCand>& aux_cands_in,
        double max_aux_norm,
        std::size_t sub_cap,
        GpuWorkspaceImpl& ws_impl);

    void execute_sub_batch(
        const double* d_D_sub,
        std::size_t sub_nd,
        std::size_t nbf,
        std::size_t naux,
        double prescale,
        const GpuRshParams& rsh,
        bool compute_l1_on_device,
        double* d_v_sub,
        GpuWorkspaceImpl& ws_impl) const;
};

struct Df3cFromAuxHermitePlan {
    bool have_e_cache = false;
    std::vector<Df3cJEngineObsCand> obs_le2;
    std::vector<Df3cJEngineObsCand> obs_36;
    std::vector<Df3cJEngineObsCand> obs_78;

    void prepare_obs(
        const BasisContext& obs_basis,
        const SchwarzBounds* sb,
        double sb_scale,
        bool use_sb_any,
        double abs_ps,
        GpuWorkspaceImpl& ws_impl);

    bool has_obs() const noexcept
    {
        return !obs_le2.empty() || !obs_36.empty() || !obs_78.empty();
    }

    bool execute_sub_batch(
        const std::vector<Df3cJEngineAuxCand>& herm_aux_cands,
        const Df3cJEngineLpSlices& aux_lp_slices,
        std::size_t c_herm_per_vec_doubles,
        bool use_sb_any,
        bool aux_sorted_by_scr,
        double eff_cutoff,
        bool io_is_device,
        const double* d_c_sub,
        std::size_t sub_nv,
        std::size_t nbf,
        std::size_t naux,
        double prescale,
        const GpuRshParams& rsh,
        double* d_J_sub,
        GpuWorkspaceImpl& ws_impl) const;
};

}  // namespace libaoint::gpu::detail
