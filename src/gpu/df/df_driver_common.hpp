// SPDX-License-Identifier: Apache-2.0
//
// Shared host-side orchestration helpers for 2-centre and 3-centre Density-
// Fitting (DF / RI) GPU contraction drivers:
//   - `compute_aux_shell_l1_norms`: finite-checked per-aux-shell L1 norms
//   - `AuxChunkSpan` & `partition_aux_chunks`: bounded-VRAM aux-shell chunking
//   - `Df2cRshContext` & `Df3cRshContext`: RSH parameter, auto-Schwarz, and
//     aux/obs GPU cache preparation
//   - `DfTaskWaveLauncher<TaskT>`: unified Tier-1 / Tier-2 task batching and
//     `GpuScratchScope`-backed wave upload/launch.

#pragma once

#include "core/cuda_common.cuh"
#include "core/driver_common.hpp"
#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu::detail {

// Computes finite-checked L1 norm of `c_aux` per auxiliary shell.
inline std::vector<double> compute_aux_shell_l1_norms(
    const BasisContext& aux_basis,
    const double* c_aux,
    const char* caller)
{
    const int nsh_aux = aux_basis.nshells();
    const auto& sh2bf = aux_basis.shell2bf();
    std::vector<double> norms(static_cast<std::size_t>(nsh_aux), 0.0);
    for (int p = 0; p < nsh_aux; ++p) {
        const auto sp = static_cast<std::size_t>(p);
        const std::size_t bf_p = sh2bf[sp];
        const std::size_t sz_p = aux_basis.shell_size(p);
        double sum = 0.0;
        for (std::size_t a = 0; a < sz_p; ++a) {
            const double v = c_aux[bf_p + a];
            if (!std::isfinite(v)) {
                throw std::invalid_argument(
                    std::string(caller) + ": c_aux contains non-finite values");
            }
            sum += std::abs(v);
        }
        norms[sp] = sum;
    }
    return norms;
}

// Contiguous auxiliary shell range `[sh_begin, sh_end)` fitting within a
// bounded-VRAM budget for `nbf_chunk * ld_row` doubles.
struct AuxChunkSpan {
    int sh_begin = 0;
    int sh_end = 0;
    std::size_t bf_begin = 0;
    std::size_t nbf_chunk = 0;
};

inline std::vector<AuxChunkSpan> partition_aux_chunks(
    const BasisContext& aux_basis,
    int sh_begin,
    int sh_end,
    std::size_t ld_row,
    std::size_t max_doubles)
{
    std::vector<AuxChunkSpan> chunks;
    if (sh_begin >= sh_end) return chunks;
    const auto& sh2bf = aux_basis.shell2bf();
    int cur = sh_begin;
    while (cur < sh_end) {
        int nxt = cur + 1;
        while (nxt < sh_end) {
            const std::size_t cand = aux_basis.shell_range_nbf(cur, nxt + 1);
            if (ld_row > 0 && cand > max_doubles / ld_row) break;
            ++nxt;
        }
        const std::size_t cn = aux_basis.shell_range_nbf(cur, nxt);
        if (cn > 0) {
            chunks.push_back({cur, nxt, sh2bf[static_cast<std::size_t>(cur)], cn});
        }
        cur = nxt;
    }
    return chunks;
}

inline std::vector<AuxChunkSpan> partition_aux_chunks(
    const BasisContext& aux_basis,
    std::size_t ld_row,
    std::size_t max_doubles)
{
    return partition_aux_chunks(aux_basis, 0, aux_basis.nshells(), ld_row, max_doubles);
}

inline std::size_t max_aux_shell_size(
    const BasisContext& aux_basis,
    int sh_begin,
    int sh_end) noexcept
{
    std::size_t best = 1u;
    for (int p = sh_begin; p < sh_end; ++p) {
        best = std::max(best, aux_basis.shell_size(p));
    }
    return best;
}

// Prepared RSH + Schwarz + GPU cache state for 2-centre DF drivers.
struct Df2cRshContext {
    GpuRshParams rsh{};
    double prescale = 1.0;
    double abs_ps = 1.0;
    double eff_cutoff = 0.0;
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = nullptr;
    double sb_scale = 1.0;
    bool use_sb = false;

    // Operator scales, cutoff, and Schwarz bounds; leaves the GPU caches untouched.
    void prepare_screening(
        const Evaluator& ev,
        const BasisContext& aux_basis,
        int deriv_order,
        double cutoff,
        double rsh_full,
        double rsh_erf,
        double rsh_omega,
        bool allow_auto_sb)
    {
        rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
        prescale = ev.prescaled_by();
        abs_ps = std::abs(prescale);
        eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();

        sb = ev.schwarz_bounds();
        sb_scale = 1.0;
        if (allow_auto_sb && sb == nullptr && eff_cutoff > 0.0 &&
            ev.screening_method() != ScreeningMethod::Invalid &&
            rsh_is_definite_sign(rsh)) {
            auto_sb = build_auto_2c_rsh_schwarz_bounds(
                aux_basis, rsh, deriv_order,
                ev.cartesian_shell_normalization(),
                ev.solid_harmonics_ordering(),
                sb_scale);
            sb = auto_sb.get();
        }
        use_sb = (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux() &&
                  ((deriv_order == 0) ? true
                   : ((deriv_order == 1) ? sb->has_aux_deriv1()
                                         : sb->has_aux_deriv2())));
    }

    void prepare(
        const Evaluator& ev,
        const BasisContext& aux_basis,
        int deriv_order,
        double cutoff,
        double rsh_full,
        double rsh_erf,
        double rsh_omega,
        bool allow_auto_sb,
        GpuWorkspaceImpl& ws_impl)
    {
        prepare_screening(
            ev, aux_basis, deriv_order, cutoff,
            rsh_full, rsh_erf, rsh_omega, allow_auto_sb);
        ws_impl.aux_cache_a.prepare(
            aux_basis, ev.precision(),
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            ws_impl.stream);
    }
};

// Prepared RSH + Schwarz + GPU cache state for 3-centre DF drivers.
struct Df3cRshContext {
    GpuRshParams rsh{};
    double prescale = 1.0;
    double abs_ps = 1.0;
    double eff_cutoff = 0.0;
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = nullptr;
    double sb_scale = 1.0;
    bool use_sb = false;

    // Operator scales, cutoff, and Schwarz bounds; leaves the GPU caches untouched.
    void prepare_screening(
        const Evaluator& ev,
        const BasisContext& aux_basis,
        const BasisContext& obs_basis,
        int deriv_order,
        double cutoff,
        double rsh_full,
        double rsh_erf,
        double rsh_omega,
        bool allow_auto_sb)
    {
        rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
        prescale = ev.prescaled_by();
        abs_ps = std::abs(prescale);
        eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();

        sb = ev.schwarz_bounds();
        sb_scale = 1.0;
        if (allow_auto_sb && sb == nullptr && eff_cutoff > 0.0 &&
            ev.screening_method() != ScreeningMethod::Invalid &&
            rsh_is_definite_sign(rsh)) {
            auto_sb = build_auto_3c_rsh_schwarz_bounds(
                obs_basis, aux_basis, rsh, deriv_order,
                ev.cartesian_shell_normalization(),
                ev.solid_harmonics_ordering(),
                sb_scale);
            sb = auto_sb.get();
        }
        use_sb = (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux() &&
                  ((deriv_order == 0) ? true
                   : ((deriv_order == 1)
                          ? (sb->has_deriv1() && sb->has_aux_deriv1())
                          : (sb->has_deriv2() && sb->has_aux_deriv2()))));
    }

    void prepare(
        const Evaluator& ev,
        const BasisContext& aux_basis,
        const BasisContext& obs_basis,
        int deriv_order,
        double cutoff,
        double rsh_full,
        double rsh_erf,
        double rsh_omega,
        bool allow_auto_sb,
        GpuWorkspaceImpl& ws_impl)
    {
        prepare_screening(
            ev, aux_basis, obs_basis, deriv_order, cutoff,
            rsh_full, rsh_erf, rsh_omega, allow_auto_sb);
        ws_impl.aux_cache_a.prepare(
            aux_basis, ev.precision(),
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            ws_impl.stream);
        ws_impl.basis_cache.prepare(
            obs_basis, ev.precision(),
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            ev.schwarz_bounds(), /*auto_schwarz=*/nullptr,
            rsh_full, rsh_erf, rsh_omega,
            ws_impl.stream, /*required_schwarz_deriv_order=*/0);
    }
};

// Batched Tier-1 / Tier-2 task uploader & wave dispatcher backed by
// `GpuScratchScope` (eliminates repeated upload_buf / flush_batch boilerplate).
template <typename TaskT>
struct DfTaskWaveLauncher {
    std::vector<TaskT> tier1;
    std::vector<TaskT> tier2;
    std::vector<TaskT> upload_buf;
    int max_t2_ncart3 = 0;

    void clear() noexcept
    {
        tier1.clear();
        tier2.clear();
        max_t2_ncart3 = 0;
    }

    std::size_t size() const noexcept { return tier1.size() + tier2.size(); }

    void push_tier1(const TaskT& t) { tier1.push_back(t); }

    void push_tier2(const TaskT& t, int ncart3 = 0)
    {
        tier2.push_back(t);
        if (ncart3 > max_t2_ncart3) max_t2_ncart3 = ncart3;
    }

    template <typename LaunchT1Fn, typename LaunchT2Fn>
    void flush(
        GpuScratchArena& arena,
        cudaStream_t stream,
        LaunchT1Fn&& launch_t1,
        LaunchT2Fn&& launch_t2)
    {
        const std::size_t n_t1 = tier1.size();
        const std::size_t n_t2 = tier2.size();
        if (n_t1 + n_t2 == 0) return;

        upload_buf.clear();
        upload_buf.reserve(n_t1 + n_t2);
        upload_buf.insert(upload_buf.end(), tier1.begin(), tier1.end());
        upload_buf.insert(upload_buf.end(), tier2.begin(), tier2.end());

        GpuScratchScope wave_scope(arena, stream);
        TaskT* d_tasks = wave_scope.upload(upload_buf.data(), upload_buf.size());

        if (n_t1 > 0) {
            launch_t1(d_tasks, n_t1, wave_scope);
        }
        if (n_t2 > 0) {
            launch_t2(d_tasks + n_t1, n_t2, max_t2_ncart3, wave_scope);
        }

        clear();
    }
};

}  // namespace libaoint::gpu::detail
