// SPDX-License-Identifier: Apache-2.0

#include "workspace_gpu.hpp"

#include "libaoint/operator_params.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace libaoint::gpu {

bool is_available() noexcept
{
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return count > 0;
}

int device_count() noexcept
{
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return (count > 0) ? count : 0;
}

namespace detail {

namespace {

GpuAxisMode to_gpu_axis_mode(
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

bool rsh_is_definite_sign(double full_s, double erf_s, double omega) noexcept
{
    const GpuRshParams rsh = GpuRshParams::from_scales(full_s, erf_s, omega);
    if (rsh.is_zero()) return true;
    const double s0 = rsh.full_scale;
    const double s_inf = rsh.full_scale + (rsh.has_lr ? rsh.erf_scale : 0.0);
    return (s0 >= 0.0 && s_inf >= 0.0) || (s0 <= 0.0 && s_inf <= 0.0);
}

std::unique_ptr<SchwarzBounds> build_auto_rsh_schwarz_bounds(
    const BasisContext& basis,
    double full_s,
    double erf_s,
    double omega,
    CartesianShellNormalization cart_norm,
    SHGShellOrdering shg_order)
{
    const GpuRshParams rsh = GpuRshParams::from_scales(full_s, erf_s, omega);
    if (!rsh.has_lr) {
        return std::make_unique<SchwarzBounds>(
            basis, Operator::coulomb, 0, default_parameters{}, cart_norm, shg_order);
    }
    const double w = std::sqrt(rsh.omega2);
    if (!rsh.has_full) {
        return std::make_unique<SchwarzBounds>(
            basis, Operator::erf_coulomb, 0, w, cart_norm, shg_order);
    }
    // In `erfx_coulomb`: kernel = sigma / r + (lambda - sigma) * erf(w * r) / r
    // => sigma = full_scale, lambda = full_scale + erf_scale.
    const std::array<double, 3> triple{{w, rsh.full_scale + rsh.erf_scale, rsh.full_scale}};
    return std::make_unique<SchwarzBounds>(
        basis, Operator::erfx_coulomb, 0, triple, cart_norm, shg_order);
}

}  // namespace

void DeviceBasisCache::prepare(
    const BasisContext& basis,
    double precision,
    CartesianShellNormalization cart_norm,
    SHGShellOrdering shg_order,
    const SchwarzBounds* ext_sb,
    bool want_auto_schwarz,
    double rsh_full,
    double rsh_erf,
    double rsh_omega,
    cudaStream_t stream)
{
    const bool gaussian_shg = (shg_order != SHGShellOrdering_Standard);
    const double eff_prec = (precision > 0.0 && std::isfinite(precision)) ? precision : 0.0;
    const bool can_auto_sb =
        (ext_sb == nullptr) && want_auto_schwarz &&
        rsh_is_definite_sign(rsh_full, rsh_erf, rsh_omega);
    const bool use_schwarz = (ext_sb != nullptr) || can_auto_sb;

    if (!cached_basis.empty() &&
        cached_basis.same_shells(basis) &&
        cached_precision == eff_prec &&
        cached_cart_norm == cart_norm &&
        cached_gaussian_shg == gaussian_shg &&
        cached_has_schwarz == use_schwarz &&
        cached_ext_sb == ext_sb &&
        (!use_schwarz || ext_sb != nullptr ||
         (cached_rsh_full == rsh_full &&
          cached_rsh_erf == rsh_erf &&
          cached_rsh_omega == rsh_omega))) {
        return;
    }

    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double auto_sb_scale = 1.0;
    if (sb == nullptr && can_auto_sb) {
        const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
        if (!rsh.has_lr && rsh.has_full) {
            auto_sb = std::make_unique<SchwarzBounds>(
                basis, Operator::coulomb, 0, default_parameters{}, cart_norm, shg_order);
            auto_sb_scale = std::sqrt(std::abs(rsh.full_scale));
        } else if (rsh.has_lr && !rsh.has_full) {
            auto_sb = std::make_unique<SchwarzBounds>(
                basis, Operator::erf_coulomb, 0, std::sqrt(rsh.omega2), cart_norm, shg_order);
            auto_sb_scale = std::sqrt(std::abs(rsh.erf_scale));
        } else if (rsh.has_lr && rsh.has_full) {
            auto_sb = build_auto_rsh_schwarz_bounds(
                basis, rsh_full, rsh_erf, rsh_omega, cart_norm, shg_order);
        }
        sb = auto_sb.get();
    }

    const int nsh = basis.nshells();
    const auto& shells = basis.shells();
    const auto& shell2bf = basis.shell2bf();

    std::vector<GpuShellData> h_shells(static_cast<std::size_t>(nsh));
    for (int s = 0; s < nsh; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const Shell& sh = shells[su];
        const int l = sh.contr[0].l;
        const bool pure = sh.contr[0].pure;
        const GpuAxisMode mode = to_gpu_axis_mode(l, pure, cart_norm, gaussian_shg);
        GpuShellData gs{};
        gs.l = l;
        gs.bf_offset = static_cast<int>(shell2bf[su]);
        gs.dim_out = gpu_axis_output_dim(l, mode);
        gs.axis_mode = static_cast<std::uint8_t>(mode);
        gs.center[0] = sh.O[0];
        gs.center[1] = sh.O[1];
        gs.center[2] = sh.O[2];
        h_shells[su] = gs;
    }

    std::array<std::vector<GpuShellPairEntry>, kNumAmBuckets> buckets;
    std::vector<GpuRysPreparedPair> h_prim_pairs;
    h_prim_pairs.reserve(static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh));

    std::size_t tri = 0;
    for (int i = 0; i < nsh; ++i) {
        const Shell& si = shells[static_cast<std::size_t>(i)];
        const int li = si.contr[0].l;
        const auto& ai = si.alpha;
        const auto& ci = si.contr[0].coeff;

        for (int j = 0; j <= i; ++j, ++tri) {
            const Shell& sj = shells[static_cast<std::size_t>(j)];
            const int lj = sj.contr[0].l;
            const auto& aj = sj.alpha;
            const auto& cj = sj.contr[0].coeff;

            const double dx = si.O[0] - sj.O[0];
            const double dy = si.O[1] - sj.O[1];
            const double dz = si.O[2] - sj.O[2];
            const double ab2 = dx * dx + dy * dy + dz * dz;

            const int pp_start = static_cast<int>(h_prim_pairs.size());
            for (std::size_t pa = 0; pa < ai.size(); ++pa) {
                const double ex1 = ai[pa];
                const double c1 = ci[pa];
                for (std::size_t pb = 0; pb < aj.size(); ++pb) {
                    const double ex2 = aj[pb];
                    const double c2 = cj[pb];
                    const double zeta = ex1 + ex2;
                    if (!(zeta > 0.0)) continue;
                    const double c_prod = c1 * c2;
                    const double inv_zeta = 1.0 / zeta;
                    const double ea = (ab2 == 0.0) ? 0.0 : (ex1 * ex2 * ab2 * inv_zeta);
                    const double exp_ab = (ea == 0.0) ? 1.0 : std::exp(-ea);
                    if (!(std::abs(c_prod) * exp_ab >= eff_prec)) continue;

                    GpuRysPreparedPair gp{};
                    gp.zeta = zeta;
                    gp.half_inv = 0.5 * inv_zeta;
                    gp.pref = c_prod * exp_ab * inv_zeta;
                    const double w1 = ex1 * inv_zeta;
                    const double w2 = ex2 * inv_zeta;
                    if (ab2 == 0.0) {
                        for (int k = 0; k < 3; ++k) {
                            gp.center[k] = si.O[static_cast<std::size_t>(k)];
                            gp.minus_first[k] = 0.0;
                            gp.minus_second[k] = 0.0;
                        }
                    } else {
                        const double ab_v[3] = {dx, dy, dz};
                        for (int k = 0; k < 3; ++k) {
                            const auto ku = static_cast<std::size_t>(k);
                            gp.center[k] = (ex1 * si.O[ku] + ex2 * sj.O[ku]) * inv_zeta;
                            gp.minus_first[k] = -w2 * ab_v[k];
                            gp.minus_second[k] = w1 * ab_v[k];
                        }
                    }
                    h_prim_pairs.push_back(gp);
                }
            }

            const int npp = static_cast<int>(h_prim_pairs.size()) - pp_start;
            if (npp <= 0) continue;

            double snorm = std::numeric_limits<double>::infinity();
            if (sb != nullptr) {
                snorm = sb->schwarz_norm(i, j) * auto_sb_scale;
                if (!(snorm > 0.0)) continue;
            }

            GpuShellPairEntry entry{};
            entry.i = i;
            entry.j = j;
            entry.prim_pair_offset = pp_start;
            entry.nprim_pairs = npp;
            entry.tri_idx = tri;
            entry.ab[0] = dx;
            entry.ab[1] = dy;
            entry.ab[2] = dz;
            entry.schwarz_norm = snorm;

            buckets[static_cast<std::size_t>(li * (kGpuMaxL + 1) + lj)].push_back(entry);
        }
    }

    std::vector<GpuShellPairEntry> flat_pairs;
    host_bucket_max_norm.assign(kNumAmBuckets, 0.0);
    for (int b = 0; b < kNumAmBuckets; ++b) {
        auto& vec = buckets[static_cast<std::size_t>(b)];
        if (use_schwarz && vec.size() > 1) {
            std::stable_sort(
                vec.begin(), vec.end(),
                [](const GpuShellPairEntry& lhs, const GpuShellPairEntry& rhs) noexcept {
                    return lhs.schwarz_norm > rhs.schwarz_norm;
                });
        }
        bucket_offsets[static_cast<std::size_t>(b)] = static_cast<int>(flat_pairs.size());
        bucket_counts[static_cast<std::size_t>(b)] = static_cast<int>(vec.size());
        if (!vec.empty()) {
            host_bucket_max_norm[static_cast<std::size_t>(b)] = vec.front().schwarz_norm;
            flat_pairs.insert(flat_pairs.end(), vec.begin(), vec.end());
        }
    }

    d_shells.upload(h_shells.data(), h_shells.size(), stream);
    d_prim_pairs.upload(h_prim_pairs.data(), h_prim_pairs.size(), stream);
    d_shell_pairs.upload(flat_pairs.data(), flat_pairs.size(), stream);

    cached_basis = basis;
    cached_precision = eff_prec;
    cached_cart_norm = cart_norm;
    cached_gaussian_shg = gaussian_shg;
    cached_has_schwarz = use_schwarz;
    cached_ext_sb = ext_sb;
    cached_rsh_full = rsh_full;
    cached_rsh_erf = rsh_erf;
    cached_rsh_omega = rsh_omega;
    nshells = nsh;
    nbf = basis.nbf();
    max_l = basis.max_l();
}

}  // namespace detail

Workspace::Impl::Impl(int dev_id, cudaStream_t ext_stream, bool own, FallbackPolicy pol)
    : device_id(dev_id),
      stream(ext_stream),
      owns_stream(own),
      policy(pol),
      basis_cache(dev_id),
      d_grid_pool(dev_id),
      d_grids_xyz(dev_id),
      d_grid_cart(dev_id),
      d_grid_out(dev_id),
      d_D(dev_id),
      d_J(dev_id),
      d_K(dev_id),
      d_pair_max(dev_id),
      d_row_max(dev_id),
      d_fock_bra_bound(dev_id),
      d_tasks(dev_id),
      d_task_count(dev_id),
      d_block_cart_scratch(dev_id),
      d_block_xform_scratch(dev_id),
      d_block_vrr_scratch(dev_id)
{
    int count = 0;
    LIBAOINT_CUDA_CHECK(cudaGetDeviceCount(&count));
    if (dev_id < 0 || dev_id >= count) {
        throw std::invalid_argument(
            "libaoint::gpu::Workspace: invalid CUDA device_id " + std::to_string(dev_id) +
            " (available devices: " + std::to_string(count) + ")");
    }
    detail::ScopedCudaDevice guard(dev_id);
    int sm_count = 1;
    LIBAOINT_CUDA_CHECK(
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id));
    multi_processor_count = (sm_count > 0) ? sm_count : 1;

    if (owns_stream) {
        LIBAOINT_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    try {
        tables = detail::acquire_device_math_tables(dev_id);
    } catch (...) {
        if (owns_stream && stream != nullptr) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
        throw;
    }
}

Workspace::Impl::~Impl() noexcept
{
    release_buffers();
    if (owns_stream && stream != nullptr) {
        int prev = 0;
        const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
        if (!have_prev) (void)cudaGetLastError();
        if (!have_prev || prev != device_id) {
            (void)cudaSetDevice(device_id);
        }
        (void)cudaStreamSynchronize(stream);
        (void)cudaStreamDestroy(stream);
        if (have_prev && prev != device_id) {
            (void)cudaSetDevice(prev);
        }
        stream = nullptr;
    }
}

void Workspace::Impl::release_buffers() noexcept
{
    if (stream != nullptr) {
        int prev = 0;
        const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
        if (!have_prev) (void)cudaGetLastError();
        if (!have_prev || prev != device_id) {
            (void)cudaSetDevice(device_id);
        }
        (void)cudaStreamSynchronize(stream);
        if (have_prev && prev != device_id) {
            (void)cudaSetDevice(prev);
        }
    }
    basis_cache.release();
    d_grid_pool.release();
    d_grids_xyz.release();
    d_grid_cart.release();
    d_grid_out.release();
    d_D.release();
    d_J.release();
    d_K.release();
    d_pair_max.release();
    d_row_max.release();
    d_fock_bra_bound.release();
    d_tasks.release();
    d_task_count.release();
    d_block_cart_scratch.release();
    d_block_xform_scratch.release();
    d_block_vrr_scratch.release();
    cpu_fallback_ws.release();
}

Workspace::Workspace(int device_id, FallbackPolicy policy)
    : impl_(std::make_unique<Impl>(device_id, nullptr, /*own=*/true, policy))
{
}

Workspace::Workspace(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl))
{
}

Workspace Workspace::from_cuda_stream(
    int device_id,
    void* cuda_stream,
    FallbackPolicy policy)
{
    return Workspace(std::make_unique<Impl>(
        device_id, static_cast<cudaStream_t>(cuda_stream), /*own=*/false, policy));
}

Workspace::Workspace(Workspace&&) noexcept = default;
Workspace& Workspace::operator=(Workspace&&) noexcept = default;
Workspace::~Workspace() = default;

Workspace::Impl& Workspace::impl()
{
    if (!impl_) {
        throw std::logic_error("libaoint::gpu::Workspace: operation on moved-from Workspace");
    }
    return *impl_;
}

const Workspace::Impl& Workspace::impl() const
{
    if (!impl_) {
        throw std::logic_error("libaoint::gpu::Workspace: operation on moved-from Workspace");
    }
    return *impl_;
}

int Workspace::device_id() const noexcept
{
    return impl_ ? impl_->device_id : -1;
}

void* Workspace::cuda_stream() const noexcept
{
    return impl_ ? static_cast<void*>(impl_->stream) : nullptr;
}

Workspace& Workspace::set_fallback_policy(FallbackPolicy policy) noexcept
{
    if (impl_) impl_->policy = policy;
    return *this;
}

FallbackPolicy Workspace::fallback_policy() const noexcept
{
    return impl_ ? impl_->policy : FallbackPolicy::error;
}

void Workspace::synchronize()
{
    auto& st = impl();
    detail::ScopedCudaDevice guard(st.device_id);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(st.stream));
}

void Workspace::release() noexcept
{
    if (impl_) impl_->release_buffers();
}

}  // namespace libaoint::gpu
