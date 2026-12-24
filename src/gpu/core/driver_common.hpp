// SPDX-License-Identifier: Apache-2.0
//
// Shared host-side driver validation, screening, auto-Schwarz bound builders,
// kernel-term extraction, block-count bounding, and `FallbackPolicy::cpu_fallback`
// dispatch helpers across all `src/gpu/*.cu` translation units.

#pragma once

#include "libaoint/config.h"
#include "libaoint/context.h"
#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/operator_params.h"
#include "libaoint/schwarz.h"
#include "libaoint/shellpair.h"

#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace libaoint::gpu::detail {

inline constexpr std::size_t kDefaultMaxGpuScratchBytes = 64u * 1024u * 1024u;  // 64 MB

inline GpuAxisMode to_gpu_axis_mode(
    int l,
    bool pure,
    CartesianShellNormalization cart_norm,
    bool gaussian_shg) noexcept
{
    if (l <= 0) return GpuAxisMode::xl_cartesian;
    if (pure) {
        return gaussian_shg ? GpuAxisMode::pure_gaussian : GpuAxisMode::pure_standard;
    }
    return (cart_norm == CartesianShellNormalization::uniform)
               ? GpuAxisMode::uniform_cartesian
               : GpuAxisMode::xl_cartesian;
}

inline std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* caller)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(caller) + ": buffer size overflow");
    }
    return a * b;
}

inline std::size_t checked_add_size(std::size_t a, std::size_t b, const char* caller)
{
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error(std::string(caller) + ": size overflow");
    }
    return a + b;
}

template <typename T, typename U>
inline bool buffers_overlap(
    const T* a, std::size_t na,
    const U* b, std::size_t nb) noexcept
{
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) return false;
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    constexpr std::uintptr_t kMaxPtr = std::numeric_limits<std::uintptr_t>::max();
    const std::uintptr_t a_bytes =
        (na > static_cast<std::size_t>(kMaxPtr / sizeof(T)))
            ? kMaxPtr
            : static_cast<std::uintptr_t>(na) * sizeof(T);
    const std::uintptr_t b_bytes =
        (nb > static_cast<std::size_t>(kMaxPtr / sizeof(U)))
            ? kMaxPtr
            : static_cast<std::uintptr_t>(nb) * sizeof(U);
    const std::uintptr_t a_end = (a_bytes > kMaxPtr - a0) ? kMaxPtr : (a0 + a_bytes);
    const std::uintptr_t b_end = (b_bytes > kMaxPtr - b0) ? kMaxPtr : (b0 + b_bytes);
    return (b0 < a_end) && (a0 < b_end);
}

inline void validate_host_finite(
    const double* ptr,
    std::size_t len,
    const char* name,
    const char* caller)
{
    if (len == 0) return;
    if (ptr == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null " + name + " buffer");
    }
    for (std::size_t i = 0; i < len; ++i) {
        if (!std::isfinite(ptr[i])) {
            throw std::invalid_argument(
                std::string(caller) + ": " + name + " contains non-finite values");
        }
    }
}

inline bool is_exact_symmetric_host_matrix(const double* D, std::size_t nbf) noexcept
{
    if (D == nullptr) return true;
    for (std::size_t p = 0; p < nbf; ++p) {
        const double* row_p = D + p * nbf;
        for (std::size_t q = p + 1; q < nbf; ++q) {
            if (row_p[q] != D[q * nbf + p]) return false;
        }
    }
    return true;
}

inline void validate_shell_block_norms_values(
    const ShellBlockNorms& dn,
    const char* caller)
{
    auto ok = [](double v) noexcept { return std::isfinite(v) && v >= 0.0; };
    if (!ok(dn.global_max) || !ok(dn.global_l1_max)) {
        throw std::invalid_argument(
            std::string(caller) + ": ShellBlockNorms contains negative or non-finite values");
    }
    auto check_vec = [&](const std::vector<double>& vec) {
        for (const double v : vec) {
            if (!ok(v)) {
                throw std::invalid_argument(
                    std::string(caller) +
                    ": ShellBlockNorms contains negative or non-finite values");
            }
        }
    };
    check_vec(dn.pair_max);
    check_vec(dn.pair_l1);
    check_vec(dn.row_max);
    check_vec(dn.row_l1_max);
}

inline void validate_shell_block_norms(
    const ShellBlockNorms& dn,
    const BasisContext& basis,
    const char* caller)
{
    const int nsh = basis.nshells();
    const auto n = static_cast<std::size_t>(nsh);
    if (dn.nshells != nsh ||
        dn.nbf != basis.nbf() ||
        dn.pair_max.size() != n * n ||
        dn.pair_l1.size() != n * n ||
        dn.row_max.size() != n ||
        dn.row_l1_max.size() != n) {
        throw std::invalid_argument(
            std::string(caller) + ": ShellBlockNorms dimension mismatch");
    }
    validate_shell_block_norms_values(dn, caller);
}

inline ShellBlockNorms combine_uhf_shell_block_norms(
    const BasisContext& basis,
    const ShellBlockNorms& dn_a,
    const ShellBlockNorms& dn_b,
    const char* caller)
{
    const int nsh = basis.nshells();
    const auto n = static_cast<std::size_t>(nsh);
    ShellBlockNorms dn;
    dn.nshells = nsh;
    dn.nbf = basis.nbf();
    dn.pair_max.resize(n * n);
    dn.pair_l1.resize(n * n);
    dn.row_max.assign(n, 0.0);
    dn.row_l1_max.assign(n, 0.0);
    dn.global_max = 0.0;
    dn.global_l1_max = 0.0;
    for (std::size_t idx = 0; idx < n * n; ++idx) {
        dn.pair_max[idx] = dn_a.pair_max[idx] + dn_b.pair_max[idx];
        dn.pair_l1[idx] = dn_a.pair_l1[idx] + dn_b.pair_l1[idx];
        if (!std::isfinite(dn.pair_max[idx]) || !std::isfinite(dn.pair_l1[idx])) {
            throw std::overflow_error(
                std::string(caller) + ": envelope ShellBlockNorms overflowed");
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        double rmax = 0.0;
        double rl1 = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            rmax = std::max(rmax, dn.pair_max[i * n + j]);
            rl1 = std::max(rl1, dn.pair_l1[i * n + j]);
        }
        dn.row_max[i] = rmax;
        dn.row_l1_max[i] = rl1;
        dn.global_max = std::max(dn.global_max, rmax);
        dn.global_l1_max = std::max(dn.global_l1_max, rl1);
    }
    return dn;
}

struct AmBucketStats {
    std::array<double, kNumAmBuckets> avg_npp{};
    std::array<int, kNumAmBuckets> max_dim{};
    std::array<int, kNumAmBuckets> max_d1{};
    std::array<int, kNumAmBuckets> max_d2{};
    std::array<std::size_t, kNumAmBuckets> min_tri{};
    std::array<std::size_t, kNumAmBuckets> max_tri{};
};

inline AmBucketStats compute_am_bucket_stats(const DeviceBasisCache& bcache) noexcept
{
    AmBucketStats st{};
    st.min_tri.fill(std::numeric_limits<std::size_t>::max());
    st.max_tri.fill(0u);
    for (int b = 0; b < kNumAmBuckets; ++b) {
        const auto ub = static_cast<std::size_t>(b);
        const int cnt = bcache.bucket_counts[ub];
        if (cnt <= 0) continue;
        const int off = bcache.bucket_offsets[ub];
        std::size_t sum_npp = 0;
        int mdim = 1;
        int md1 = 0;
        int md2 = 0;
        std::size_t lo = std::numeric_limits<std::size_t>::max();
        std::size_t hi = 0u;
        for (int idx = 0; idx < cnt; ++idx) {
            const auto& pe = bcache.host_shell_pairs[static_cast<std::size_t>(off + idx)];
            sum_npp += static_cast<std::size_t>(pe.nprim_pairs);
            const int d1 = bcache.host_shells[static_cast<std::size_t>(pe.i)].dim_out;
            const int d2 = bcache.host_shells[static_cast<std::size_t>(pe.j)].dim_out;
            if (d1 > md1) md1 = d1;
            if (d2 > md2) md2 = d2;
            const int d12 = d1 * d2;
            if (d12 > mdim) mdim = d12;
            const auto tr = static_cast<std::size_t>(pe.tri_idx);
            if (tr < lo) lo = tr;
            if (tr > hi) hi = tr;
        }
        st.avg_npp[ub] = static_cast<double>(sum_npp) / static_cast<double>(cnt);
        st.max_dim[ub] = mdim;
        st.max_d1[ub] = md1;
        st.max_d2[ub] = md2;
        st.min_tri[ub] = lo;
        st.max_tri[ub] = hi;
    }
    return st;
}

inline double sq_dist3(const std::array<double, 3>& a, const std::array<double, 3>& b) noexcept
{
    const double dx = a[0] - b[0];
    const double dy = a[1] - b[1];
    const double dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

inline double max_ln_coeff(const Shell& s) noexcept
{
    double best = std::numeric_limits<double>::lowest();
    for (const double v : s.max_ln_coeff) {
        best = std::max(best, v);
    }
    return best;
}

inline double estimate_unit_ln_scr(const Shell& s, ScreeningMethod method)
{
    if (method == ScreeningMethod::Invalid) {
        return std::numeric_limits<double>::infinity();
    }
    if (method != ScreeningMethod::Original) {
        const Shell& u = Shell::unit();
        return ShellPair::max_ln_scr_estimate(s, u, sq_dist3(s.O, u.O), /*conservative=*/true);
    }
    if (s.alpha.empty()) return std::numeric_limits<double>::lowest();
    return max_ln_coeff(s);
}

inline double estimate_pair_ln_scr(const Shell& s1, const Shell& s2, ScreeningMethod method)
{
    if (method == ScreeningMethod::Invalid) {
        return std::numeric_limits<double>::infinity();
    }
    const double ab2 = sq_dist3(s1.O, s2.O);
    if (method != ScreeningMethod::Original) {
        return ShellPair::max_ln_scr_estimate(s1, s2, ab2, /*conservative=*/true);
    }
    const std::size_t n1 = s1.alpha.size();
    const std::size_t n2 = s2.alpha.size();
    if (n1 == 0 || n2 == 0) return std::numeric_limits<double>::lowest();
    if (n1 == 1 && n2 == 1) {
        const double c1 = s1.max_ln_coeff.empty() ? 0.0 : s1.max_ln_coeff[0];
        const double c2 = s2.max_ln_coeff.empty() ? 0.0 : s2.max_ln_coeff[0];
        if (ab2 == 0.0) return c1 + c2;
        const double a1 = s1.alpha[0];
        const double a2 = s2.alpha[0];
        return -a1 * a2 / (a1 + a2) * ab2 + c1 + c2;
    }
    if (ab2 == 0.0) return max_ln_coeff(s1) + max_ln_coeff(s2);
    return ShellPair::max_ln_scr_estimate(s1, s2, ab2, /*conservative=*/false);
}

constexpr bool pass_ln_pair(double bra_est, double ket_est, double ln_cut) noexcept
{
    return bra_est >= ln_cut && ket_est >= ln_cut && (bra_est + ket_est > ln_cut);
}

inline bool rsh_is_definite_sign(const GpuRshParams& rsh) noexcept
{
    if (rsh.is_zero()) return true;
    const double s0 = rsh.full_scale;
    const double s_inf = rsh.full_scale + (rsh.has_lr ? rsh.erf_scale : 0.0);
    return (s0 >= 0.0 && s_inf >= 0.0) || (s0 <= 0.0 && s_inf <= 0.0);
}

inline bool rsh_is_definite_sign(double full_s, double erf_s, double omega) noexcept
{
    return rsh_is_definite_sign(GpuRshParams::from_scales(full_s, erf_s, omega));
}

/// Builds 4-centre orbital auto-Schwarz bounds; `pair_scale_out` scales each
/// per-pair `schwarz_norm(i, j)` (`sqrt(|scale|)` because bra * ket multiplies).
inline std::unique_ptr<SchwarzBounds> build_auto_4c_rsh_schwarz_bounds(
    const BasisContext& basis,
    const GpuRshParams& rsh,
    int max_deriv_order,
    CartesianShellNormalization cart_norm,
    SHGShellOrdering shg_order,
    double& pair_scale_out)
{
    pair_scale_out = 1.0;
    if (!rsh.has_lr && rsh.has_full) {
        pair_scale_out = std::sqrt(std::abs(rsh.full_scale));
        return std::make_unique<SchwarzBounds>(
            basis, Operator::coulomb, max_deriv_order, default_parameters{}, cart_norm, shg_order);
    }
    if (rsh.has_lr && !rsh.has_full) {
        pair_scale_out = std::sqrt(std::abs(rsh.erf_scale));
        return std::make_unique<SchwarzBounds>(
            basis, Operator::erf_coulomb, max_deriv_order, std::sqrt(rsh.omega2),
            cart_norm, shg_order);
    }
    if (rsh.has_lr && rsh.has_full) {
        const double w = std::sqrt(rsh.omega2);
        const std::array<double, 3> triple{{w, rsh.full_scale + rsh.erf_scale, rsh.full_scale}};
        return std::make_unique<SchwarzBounds>(
            basis, Operator::erfx_coulomb, max_deriv_order, triple, cart_norm, shg_order);
    }
    return std::make_unique<SchwarzBounds>(
        basis, Operator::coulomb, max_deriv_order, default_parameters{}, cart_norm, shg_order);
}

/// Builds 3-centre (`obs_basis` + `aux_basis`) auto-Schwarz bounds;
/// `triplet_scale_out` scales the combined `(P | ij)` triplet bound (`|scale|`).
inline std::unique_ptr<SchwarzBounds> build_auto_3c_rsh_schwarz_bounds(
    const BasisContext& obs_basis,
    const BasisContext& aux_basis,
    const GpuRshParams& rsh,
    int max_deriv_order,
    CartesianShellNormalization cart_norm,
    SHGShellOrdering shg_order,
    double& triplet_scale_out)
{
    triplet_scale_out = 1.0;
    if (!rsh.has_lr && rsh.has_full) {
        triplet_scale_out = std::abs(rsh.full_scale);
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::coulomb, max_deriv_order,
            default_parameters{}, cart_norm, shg_order);
    }
    if (rsh.has_lr && !rsh.has_full) {
        triplet_scale_out = std::abs(rsh.erf_scale);
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::erf_coulomb, max_deriv_order,
            std::sqrt(rsh.omega2), cart_norm, shg_order);
    }
    if (rsh.has_lr && rsh.has_full) {
        const double w = std::sqrt(rsh.omega2);
        const std::array<double, 3> triple{{w, rsh.full_scale + rsh.erf_scale, rsh.full_scale}};
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::erfx_coulomb, max_deriv_order,
            triple, cart_norm, shg_order);
    }
    return std::make_unique<SchwarzBounds>(
        obs_basis, aux_basis, Operator::coulomb, max_deriv_order,
        default_parameters{}, cart_norm, shg_order);
}

/// Builds 2-centre auxiliary-only auto-Schwarz bounds (`BasisContext(), aux_basis`);
/// `pair_bound_scale_out` scales the combined `(P | Q)` pair bound (`|scale|`).
inline std::unique_ptr<SchwarzBounds> build_auto_2c_rsh_schwarz_bounds(
    const BasisContext& aux_basis,
    const GpuRshParams& rsh,
    int max_deriv_order,
    CartesianShellNormalization cart_norm,
    SHGShellOrdering shg_order,
    double& pair_bound_scale_out)
{
    pair_bound_scale_out = 1.0;
    if (!rsh.has_lr && rsh.has_full) {
        pair_bound_scale_out = std::abs(rsh.full_scale);
        return std::make_unique<SchwarzBounds>(
            BasisContext(), aux_basis, Operator::coulomb, max_deriv_order,
            default_parameters{}, cart_norm, shg_order);
    }
    if (rsh.has_lr && !rsh.has_full) {
        pair_bound_scale_out = std::abs(rsh.erf_scale);
        return std::make_unique<SchwarzBounds>(
            BasisContext(), aux_basis, Operator::erf_coulomb, max_deriv_order,
            std::sqrt(rsh.omega2), cart_norm, shg_order);
    }
    if (rsh.has_lr && rsh.has_full) {
        const double w = std::sqrt(rsh.omega2);
        const std::array<double, 3> triple{{w, rsh.full_scale + rsh.erf_scale, rsh.full_scale}};
        return std::make_unique<SchwarzBounds>(
            BasisContext(), aux_basis, Operator::erfx_coulomb, max_deriv_order,
            triple, cart_norm, shg_order);
    }
    return std::make_unique<SchwarzBounds>(
        BasisContext(), aux_basis, Operator::coulomb, max_deriv_order,
        default_parameters{}, cart_norm, shg_order);
}

/// Per-shell tight MO column L1 envelope:
/// `bounds[s] = max_{p in [col_begin, col_end)} sum_{a in shell s} |C_mo[(bf0 + a) * row_stride + p]|`.
inline std::vector<double> compute_shell_mo_col_l1_max(
    const BasisContext& basis,
    const double* C_mo,
    std::size_t row_stride,
    std::size_t col_begin,
    std::size_t col_end)
{
    const int nsh = basis.nshells();
    const auto& sh2bf = basis.shell2bf();
    std::vector<double> bounds(static_cast<std::size_t>(nsh), 0.0);
    if (col_end <= col_begin || C_mo == nullptr) return bounds;

    for (int s = 0; s < nsh; ++s) {
        const std::size_t bf0 = sh2bf[static_cast<std::size_t>(s)];
        const std::size_t sz = basis.shell_size(s);
        double max_col_l1 = 0.0;
        for (std::size_t p = col_begin; p < col_end; ++p) {
            double l1 = 0.0;
            for (std::size_t a = 0; a < sz; ++a) {
                l1 += std::abs(C_mo[(bf0 + a) * row_stride + p]);
            }
            if (l1 > max_col_l1) max_col_l1 = l1;
        }
        bounds[static_cast<std::size_t>(s)] = max_col_l1;
    }
    return bounds;
}

inline unsigned int choose_bounded_blocks(
    std::size_t num_tasks,
    int sm_count,
    std::size_t per_block_doubles,
    std::size_t max_scratch_bytes = kDefaultMaxGpuScratchBytes) noexcept
{
    if (num_tasks == 0) return 0u;
    std::size_t cap = static_cast<std::size_t>(std::max(1, 2 * sm_count));
    if (per_block_doubles > 0) {
        const std::size_t max_by_mem =
            std::max<std::size_t>(1u, max_scratch_bytes / (per_block_doubles * sizeof(double)));
        cap = std::min(cap, max_by_mem);
    }
    return static_cast<unsigned int>(std::min(num_tasks, cap));
}

inline void decompose_3c_bases(
    const Evaluator& ev,
    const char* caller,
    bool& p_on_bra_out,
    const BasisContext*& aux_out,
    const BasisContext*& obs_out)
{
    if (ev.braket() == BraKet::xs_xx) {
        p_on_bra_out = true;
        aux_out = &ev.bra_basis();
        obs_out = &ev.ket_basis();
    } else if (ev.braket() == BraKet::xx_xs) {
        p_on_bra_out = false;
        aux_out = &ev.ket_basis();
        obs_out = &ev.bra_basis();
    } else {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xs_xx or BraKet::xx_xs");
    }
}

inline void check_3c_am_limits(
    const BasisContext& aux_basis,
    const BasisContext& obs_basis,
    int deriv_order)
{
    const char* const tag =
        (deriv_order == 0) ? "3eri" : ((deriv_order == 1) ? "3eri1" : "3eri2");
    if (aux_basis.max_l() > max_am_fitting(deriv_order)) {
        throw lmax_exceeded(
            tag,
            static_cast<std::size_t>(max_am_fitting(deriv_order) + 1),
            static_cast<std::size_t>(aux_basis.max_l()));
    }
    if (obs_basis.max_l() > max_am(deriv_order)) {
        throw lmax_exceeded(
            tag,
            static_cast<std::size_t>(max_am(deriv_order) + 1),
            static_cast<std::size_t>(obs_basis.max_l()));
    }
}

/// Extracts and uploads general or RSH kernel terms to `ws_impl.d_kernel_terms`.
template <typename WsImplT>
inline int upload_evaluator_kernel_terms(
    const Evaluator& ev,
    WsImplT& ws_impl,
    bool& definite_sign_out,
    const char* caller)
{
    const ::libaoint::detail::GpuKernelTerm* terms = nullptr;
    std::size_t nterms = 0;
    if (::libaoint::detail::try_get_two_body_kernel_terms(
            ev, terms, nterms, definite_sign_out)) {
        if (nterms == 0) return 0;
        if (nterms > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error(std::string(caller) + ": too many kernel terms");
        }
        ws_impl.d_kernel_terms.upload(terms, nterms, ws_impl.stream);
        return static_cast<int>(nterms);
    }

    double full_s = 0.0, erf_s = 0.0, omega = 0.0;
    if (ev.try_get_rsh_params(full_s, erf_s, omega)) {
        const GpuRshParams rsh = GpuRshParams::from_scales(full_s, erf_s, omega);
        definite_sign_out = rsh_is_definite_sign(rsh);
        ::libaoint::detail::GpuKernelTerm local_terms[2]{};
        int nt = 0;
        if (rsh.has_full) {
            local_terms[nt++] = {
                ::libaoint::detail::GpuKernelKind::coulomb, rsh.full_scale, 0.0};
        }
        if (rsh.has_lr) {
            local_terms[nt++] = {
                ::libaoint::detail::GpuKernelKind::erf_coulomb,
                rsh.erf_scale,
                std::sqrt(rsh.omega2)};
        }
        if (nt > 0) {
            ws_impl.d_kernel_terms.upload(
                local_terms, static_cast<std::size_t>(nt), ws_impl.stream);
        }
        return nt;
    }

    throw unsupported_operation(
        std::string(caller) + ": unsupported operator for two-body GPU driver");
}

/// Executes `cpu_fn(ws_impl.cpu_fallback_ws)` when `ws.fallback_policy() == FallbackPolicy::cpu_fallback`,
/// or throws `unsupported_operation(reason)` under `FallbackPolicy::error`.
template <typename CpuFn>
inline void handle_unsupported_or_cpu_fallback(
    Workspace& ws,
    const std::string& reason,
    CpuFn&& cpu_fn)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ws_impl.policy == FallbackPolicy::cpu_fallback) {
        std::forward<CpuFn>(cpu_fn)(ws_impl.cpu_fallback_ws);
        return;
    }
    throw unsupported_operation(reason);
}

}  // namespace libaoint::gpu::detail
