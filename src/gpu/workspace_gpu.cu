// SPDX-License-Identifier: Apache-2.0

#include "workspace_gpu.hpp"

#include "driver_common.hpp"
#include "md_block_kernels.cuh"
#include "libaoint/config.h"
#include "libaoint/evaluator.h"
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

inline constexpr int kETildeBuildWarps = 4;
inline constexpr int kETildeBuildThreads = 32 * kETildeBuildWarps;

// Warp-parallel AO-Hermite `\tilde{E}` builder (`0 <= li, lj <= 4`):
// 1 warp (32 lanes) builds unsigned `pp.pref * (T_i \otimes T_j) E^{ij}_q`
// (`[nherm_out, dim12]`) for one primitive pair `task`, where `nherm_out` is
// `nherm(li + lj)` (`low_order_only == false`) or `nherm(li + lj - 1)`
// (`low_order_only == true`, omitting top-order rows handled via `C_top`).
// Static shared memory: ~23.2 KB << 49,152 B.
__global__ __launch_bounds__(kETildeBuildThreads) void build_cached_e_tilde_kernel(
    const GpuETildePrimTask* __restrict__ tasks,
    int num_tasks,
    bool low_order_only,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuMathTablesView tables,
    double* __restrict__ d_e_tilde)
{
    __shared__ double s_e_ax[kETildeBuildWarps][3 * kSmallHermiteEAxisStride4];
    __shared__ GpuSmallAxisCsr s_csr1[kETildeBuildWarps];
    __shared__ GpuSmallAxisCsr s_csr2[kETildeBuildWarps];
    __shared__ std::uint8_t s_tuv[165][3];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const auto& H12 = *tables.hermite12;
        for (int ord = 0; ord <= 8; ++ord) {
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    const int h = H12.index[t][u][v];
                    s_tuv[h][0] = static_cast<std::uint8_t>(t);
                    s_tuv[h][1] = static_cast<std::uint8_t>(u);
                    s_tuv[h][2] = static_cast<std::uint8_t>(v);
                }
            }
        }
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = static_cast<int>(blockIdx.x) * kETildeBuildWarps + warp_id;
    const int warp_step = static_cast<int>(gridDim.x) * kETildeBuildWarps;
    constexpr unsigned int kFullMask = 0xffffffffu;
    const auto& ftab = *tables.fused_xform;

    for (int task_idx = global_warp; task_idx < num_tasks; task_idx += warp_step) {
        const GpuETildePrimTask task = tasks[task_idx];
        const GpuShellPairEntry entry = shell_pairs[task.pair_idx];
        const GpuShellData si = shells[entry.i];
        const GpuShellData sj = shells[entry.j];
        const int l_pair = si.l + sj.l;
        const int nherm = low_order_only
            ? ((l_pair > 0) ? gpu_num_hermite(l_pair - 1) : 0)
            : gpu_num_hermite(l_pair);
        if (nherm <= 0) continue;

        const GpuRysPreparedPair pp = prim_pairs[task.prim_offset];

        if (lane == 0) {
            init_small_axis_csr_serial_device(
                si.l, static_cast<GpuAxisMode>(si.axis_mode), ftab, s_csr1[warp_id]);
            init_small_axis_csr_serial_device(
                sj.l, static_cast<GpuAxisMode>(sj.axis_mode), ftab, s_csr2[warp_id]);
        }
        if (lane < 3) {
            build_gen_hermite_e_axis_device(
                si.l, sj.l, pp.half_inv,
                pp.minus_first[lane], pp.minus_second[lane],
                s_e_ax[warp_id] + lane * kSmallHermiteEAxisStride4);
        }
        __syncwarp(kFullMask);

        const GpuSmallAxisCsr& csr1 = s_csr1[warp_id];
        const GpuSmallAxisCsr& csr2 = s_csr2[warp_id];
        const double* Ex = s_e_ax[warp_id];
        const double* Ey = Ex + kSmallHermiteEAxisStride4;
        const double* Ez = Ey + kSmallHermiteEAxisStride4;

        const int dim2 = csr2.dim_out;
        const int dim12 = csr1.dim_out * dim2;
        const int total = nherm * dim12;
        const double pref = pp.pref;
        double* dst = d_e_tilde + task.dst_offset;

        for (int idx = lane; idx < total; idx += 32) {
            const int q = idx / dim12;
            const int ab = idx % dim12;
            const int a = ab / dim2;
            const int b = ab % dim2;
            const int t = static_cast<int>(s_tuv[q][0]);
            const int u = static_cast<int>(s_tuv[q][1]);
            const int v = static_cast<int>(s_tuv[q][2]);

            double sum = 0.0;
            const int p1_end = csr1.row_ptr[a + 1];
            const int p2_beg = csr2.row_ptr[b];
            const int p2_end = csr2.row_ptr[b + 1];
            for (int p1 = csr1.row_ptr[a]; p1 < p1_end; ++p1) {
                const int ix = csr1.lx[p1];
                const int iy = csr1.ly[p1];
                const int iz = csr1.lz[p1];
                const double v1 = csr1.val[p1];
                for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                    const int jx = csr2.lx[p2];
                    const int jy = csr2.ly[p2];
                    const int jz = csr2.lz[p2];
                    if (ix + jx < t || iy + jy < u || iz + jz < v) continue;
                    const double ex = Ex[gen_hermite_e_offset(ix, jx, t)];
                    const double ey = Ey[gen_hermite_e_offset(iy, jy, u)];
                    const double ez = Ez[gen_hermite_e_offset(iz, jz, v)];
                    sum = std::fma((v1 * csr2.val[p2]) * (ex * ey), ez, sum);
                }
            }
            dst[idx] = pref * sum;
        }
        __syncwarp(kFullMask);
    }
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
    cudaStream_t stream,
    int required_schwarz_deriv_order,
    const Evaluator* general_ev)
{
    const bool gaussian_shg = (shg_order != SHGShellOrdering_Standard);
    const double eff_prec = (precision > 0.0 && std::isfinite(precision)) ? precision : 0.0;

    bool is_gen = (general_ev != nullptr);
    const ::libaoint::detail::GpuKernelTerm* gen_terms = nullptr;
    std::size_t gen_nterms = 0;
    bool gen_definite = false;
    if (is_gen) {
        double rf = 0.0, re = 0.0, rw = 0.0;
        if (general_ev->try_get_rsh_params(rf, re, rw)) {
            is_gen = false;
            rsh_full = rf;
            rsh_erf = re;
            rsh_omega = rw;
        } else {
            (void)::libaoint::detail::try_get_two_body_kernel_terms(
                *general_ev, gen_terms, gen_nterms, gen_definite);
        }
    }
    const bool definite_kernel =
        is_gen ? gen_definite : rsh_is_definite_sign(rsh_full, rsh_erf, rsh_omega);

    const bool want_d1 = (required_schwarz_deriv_order >= 1);
    const bool want_d2 = (required_schwarz_deriv_order >= 2);
    const bool can_auto_sb =
        (ext_sb == nullptr) && want_auto_schwarz && definite_kernel;
    const bool can_auto_d1 =
        want_d1 && want_auto_schwarz && definite_kernel &&
        (basis.max_l() <= max_am(1)) &&
        (ext_sb == nullptr || !ext_sb->has_deriv1());
    const bool can_auto_d2 =
        want_d2 && want_auto_schwarz && definite_kernel &&
        (basis.max_l() <= max_am(2)) &&
        (ext_sb == nullptr || !ext_sb->has_deriv2());
    const bool use_schwarz = (ext_sb != nullptr) || can_auto_sb;
    const bool expect_d1 =
        want_d1 && ((ext_sb != nullptr && ext_sb->has_deriv1()) || can_auto_d1);
    const bool expect_d2 =
        want_d2 && ((ext_sb != nullptr && ext_sb->has_deriv2()) || can_auto_d2);

    auto same_gen_terms = [&]() noexcept -> bool {
        if (cached_kernel_terms.size() != gen_nterms) return false;
        for (std::size_t t = 0; t < gen_nterms; ++t) {
            if (cached_kernel_terms[t].kind != gen_terms[t].kind ||
                cached_kernel_terms[t].coef != gen_terms[t].coef ||
                cached_kernel_terms[t].param != gen_terms[t].param) {
                return false;
            }
        }
        return true;
    };

    if (!cached_basis.empty() &&
        cached_basis.same_shells(basis) &&
        cached_basis.shell2atom() == basis.shell2atom() &&
        cached_precision == eff_prec &&
        cached_cart_norm == cart_norm &&
        cached_gaussian_shg == gaussian_shg &&
        cached_has_schwarz == use_schwarz &&
        (!expect_d1 || cached_has_deriv1_schwarz) &&
        (!expect_d2 || cached_has_deriv2_schwarz) &&
        cached_ext_sb == ext_sb &&
        (!use_schwarz ||
         (ext_sb != nullptr &&
          (!expect_d1 || ext_sb->has_deriv1()) &&
          (!expect_d2 || ext_sb->has_deriv2())) ||
         (cached_is_general_kernel == is_gen &&
          (is_gen ? same_gen_terms()
                  : (cached_rsh_full == rsh_full &&
                     cached_rsh_erf == rsh_erf &&
                     cached_rsh_omega == rsh_omega))))) {
        return;
    }

    const int nsh = basis.nshells();
    const auto& shells = basis.shells();
    const auto& shell2bf = basis.shell2bf();
    const auto& shell2atom = basis.shell2atom();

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
        gs.atom = (su < shell2atom.size()) ? shell2atom[su] : -1;
        gs.axis_mode = static_cast<std::uint8_t>(mode);
        gs.center[0] = sh.O[0];
        gs.center[1] = sh.O[1];
        gs.center[2] = sh.O[2];
        h_shells[su] = gs;
    }

    std::vector<double> gpu_auto_d0_norms;
    bool have_gpu_auto_d0 = false;
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb_d0 = ext_sb;
    double d0_scale = 1.0;
    const SchwarzBounds* sb_d1 =
        (ext_sb != nullptr && ext_sb->has_deriv1()) ? ext_sb : nullptr;
    double d1_scale = 1.0;
    const SchwarzBounds* sb_d2 =
        (ext_sb != nullptr && ext_sb->has_deriv2()) ? ext_sb : nullptr;
    double d2_scale = 1.0;

    if (can_auto_sb && !can_auto_d1 && !can_auto_d2 &&
        (basis.empty() || basis.max_l() <= max_am(0))) {
        ::libaoint::detail::GpuKernelTerm rsh_terms[2]{};
        const ::libaoint::detail::GpuKernelTerm* terms_ptr = gen_terms;
        std::size_t nterms_val = gen_nterms;
        if (!is_gen) {
            const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
            std::size_t nt = 0;
            if (rsh.has_full) {
                rsh_terms[nt++] = {
                    ::libaoint::detail::GpuKernelKind::coulomb, rsh.full_scale, 0.0};
            }
            if (rsh.has_lr) {
                rsh_terms[nt++] = {
                    ::libaoint::detail::GpuKernelKind::erf_coulomb,
                    rsh.erf_scale,
                    std::sqrt(rsh.omega2)};
            }
            terms_ptr = (nt > 0) ? rsh_terms : nullptr;
            nterms_val = nt;
        }
        compute_auto_d0_pair_schwarz_norms_gpu(
            device_id, multi_processor_count, stream, tables,
            basis, h_shells, terms_ptr, nterms_val, gpu_auto_d0_norms);
        have_gpu_auto_d0 = true;
    } else if (can_auto_sb || can_auto_d1 || can_auto_d2) {
        int auto_order = 0;
        if (want_d2 && basis.max_l() <= max_am(2)) {
            auto_order = 2;
        } else if (want_d1 && basis.max_l() <= max_am(1)) {
            auto_order = 1;
        }
        double auto_scale = 1.0;
        if (is_gen) {
            auto_sb = ::libaoint::detail::try_make_evaluator_schwarz_bounds(
                *general_ev, basis, BasisContext(), auto_order);
        } else {
            auto_sb = build_auto_4c_rsh_schwarz_bounds(
                basis, GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega),
                auto_order, cart_norm, shg_order, auto_scale);
        }
        if (auto_sb != nullptr) {
            if (sb_d0 == nullptr) {
                sb_d0 = auto_sb.get();
                d0_scale = auto_scale;
            }
            if (sb_d1 == nullptr && auto_sb->has_deriv1()) {
                sb_d1 = auto_sb.get();
                d1_scale = auto_scale;
            }
            if (sb_d2 == nullptr && auto_sb->has_deriv2()) {
                sb_d2 = auto_sb.get();
                d2_scale = auto_scale;
            }
        }
    }

    const std::size_t npair_tri =
        static_cast<std::size_t>(nsh) * (static_cast<std::size_t>(nsh) + 1u) / 2u;
    std::array<std::vector<GpuShellPairEntry>, kNumAmBuckets> buckets;
    std::vector<GpuRysPreparedPair> h_prim_pairs;
    std::vector<GpuMdPrimPair> h_md_prim_pairs;
    h_prim_pairs.reserve(static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh));
    h_md_prim_pairs.reserve(static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh));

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
                    gp.two_alpha_a = 2.0 * ex1;
                    gp.two_alpha_b = 2.0 * ex2;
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
                    GpuMdPrimPair mp{};
                    mp.center[0] = gp.center[0];
                    mp.center[1] = gp.center[1];
                    mp.center[2] = gp.center[2];
                    mp.zeta = gp.zeta;
                    mp.half_inv = gp.half_inv;
                    mp.pref = gp.pref;
                    h_md_prim_pairs.push_back(mp);
                }
            }

            const int npp = static_cast<int>(h_prim_pairs.size()) - pp_start;
            if (npp <= 0) continue;

            double snorm = std::numeric_limits<double>::infinity();
            if (have_gpu_auto_d0) {
                snorm = gpu_auto_d0_norms[tri];
            } else if (sb_d0 != nullptr) {
                snorm = sb_d0->schwarz_norm(i, j) * d0_scale;
            }

            double d1norm = std::numeric_limits<double>::infinity();
            if (sb_d1 != nullptr) {
                double m1 = 0.0;
                for (int ax = 0; ax < 3; ++ax) {
                    m1 = std::max(m1, sb_d1->deriv1_first_norm(i, j, ax));
                    m1 = std::max(m1, sb_d1->deriv1_second_norm(i, j, ax));
                }
                d1norm = m1 * d1_scale;
            }

            double d2norm = std::numeric_limits<double>::infinity();
            if (sb_d2 != nullptr) {
                double m2 = 0.0;
                for (int p = 0; p < 6; ++p) {
                    for (int q = p; q < 6; ++q) {
                        m2 = std::max(m2, sb_d2->deriv2_pair_norm(i, j, p, q));
                    }
                }
                d2norm = m2 * d2_scale;
            }

            if ((have_gpu_auto_d0 || sb_d0 != nullptr) && !(snorm > 0.0) &&
                (sb_d1 == nullptr || !(d1norm > 0.0)) &&
                (sb_d2 == nullptr || !(d2norm > 0.0))) {
                continue;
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
            entry.max_d1_norm = d1norm;
            entry.max_d2_norm = d2norm;

            buckets[static_cast<std::size_t>(li * (kGpuMaxL + 1) + lj)].push_back(entry);
        }
    }

    host_shell_pairs.clear();
    host_tri_to_pair_idx.assign(npair_tri, -1);
    host_bucket_max_norm.assign(kNumAmBuckets, 0.0);
    host_bucket_max_d1_norm.assign(kNumAmBuckets, 0.0);
    host_bucket_max_d2_norm.assign(kNumAmBuckets, 0.0);

    for (int b = 0; b < kNumAmBuckets; ++b) {
        auto& vec = buckets[static_cast<std::size_t>(b)];
        if (use_schwarz && vec.size() > 1) {
            std::stable_sort(
                vec.begin(), vec.end(),
                [](const GpuShellPairEntry& lhs, const GpuShellPairEntry& rhs) noexcept {
                    return lhs.schwarz_norm > rhs.schwarz_norm;
                });
        }
        const int off = static_cast<int>(host_shell_pairs.size());
        bucket_offsets[static_cast<std::size_t>(b)] = off;
        bucket_counts[static_cast<std::size_t>(b)] = static_cast<int>(vec.size());
        if (!vec.empty()) {
            double max_s0 = 0.0;
            double max_s1 = 0.0;
            double max_s2 = 0.0;
            for (std::size_t idx = 0; idx < vec.size(); ++idx) {
                const auto& e = vec[idx];
                max_s0 = std::max(max_s0, e.schwarz_norm);
                max_s1 = std::max(max_s1, e.max_d1_norm);
                max_s2 = std::max(max_s2, e.max_d2_norm);
                host_tri_to_pair_idx[e.tri_idx] = off + static_cast<int>(idx);
            }
            host_bucket_max_norm[static_cast<std::size_t>(b)] = max_s0;
            host_bucket_max_d1_norm[static_cast<std::size_t>(b)] = max_s1;
            host_bucket_max_d2_norm[static_cast<std::size_t>(b)] = max_s2;
            host_shell_pairs.insert(host_shell_pairs.end(), vec.begin(), vec.end());
        }
    }

    d_shells.upload(h_shells.data(), h_shells.size(), stream);
    d_prim_pairs.upload(h_prim_pairs.data(), h_prim_pairs.size(), stream);
    d_md_prim_pairs.upload(h_md_prim_pairs.data(), h_md_prim_pairs.size(), stream);
    d_shell_pairs.upload(host_shell_pairs.data(), host_shell_pairs.size(), stream);
    host_shells = std::move(h_shells);

    e_tilde_ready = false;
    e_tilde_available = false;
    host_pair_e_offsets.clear();

    cached_basis = basis;
    cached_precision = eff_prec;
    cached_cart_norm = cart_norm;
    cached_gaussian_shg = gaussian_shg;
    cached_has_schwarz = use_schwarz;
    cached_has_deriv1_schwarz = (sb_d1 != nullptr);
    cached_has_deriv2_schwarz = (sb_d2 != nullptr);
    cached_ext_sb = ext_sb;
    cached_rsh_full = rsh_full;
    cached_rsh_erf = rsh_erf;
    cached_rsh_omega = rsh_omega;
    cached_is_general_kernel = is_gen;
    if (is_gen && gen_terms != nullptr && gen_nterms > 0) {
        cached_kernel_terms.assign(gen_terms, gen_terms + gen_nterms);
    } else {
        cached_kernel_terms.clear();
    }
    nshells = nsh;
    nbf = basis.nbf();
    max_l = basis.max_l();
}

std::size_t DeviceBasisCache::pair_e_tilde_doubles(
    int pair_idx,
    bool low_order_only) const noexcept
{
    if (pair_idx < 0 || static_cast<std::size_t>(pair_idx) >= host_shell_pairs.size()) {
        return 0u;
    }
    const auto& entry = host_shell_pairs[static_cast<std::size_t>(pair_idx)];
    if (entry.nprim_pairs <= 0) return 0u;
    const auto& si = host_shells[static_cast<std::size_t>(entry.i)];
    const auto& sj = host_shells[static_cast<std::size_t>(entry.j)];
    if (si.l > 4 || sj.l > 4) return 0u;
    const int l_pair = si.l + sj.l;
    const int nherm = low_order_only
        ? ((l_pair > 0) ? gpu_num_hermite(l_pair - 1) : 0)
        : gpu_num_hermite(l_pair);
    if (nherm <= 0) return 0u;
    return static_cast<std::size_t>(entry.nprim_pairs) *
           static_cast<std::size_t>(nherm) *
           static_cast<std::size_t>(si.dim_out * sj.dim_out);
}

DeviceBasisCache::WindowETildeView DeviceBasisCache::build_window_e_tilde_scratch(
    int pair_begin,
    int pair_count,
    bool low_order_only,
    const GpuMathTablesView& tables_view,
    GpuScratchScope& scope,
    cudaStream_t stream) const
{
    WindowETildeView view{};
    view.pair_base = pair_begin;
    view.pair_count = pair_count;
    view.low_order_only = low_order_only;
    if (pair_count <= 0) {
        view.valid = true;
        return view;
    }

    std::vector<std::int64_t> h_offsets(static_cast<std::size_t>(pair_count), -1);
    std::size_t total_doubles = 0;
    std::size_t total_prims = 0;
    for (int rel = 0; rel < pair_count; ++rel) {
        const int p = pair_begin + rel;
        const std::size_t need = pair_e_tilde_doubles(p, low_order_only);
        if (need == 0u) continue;
        h_offsets[static_cast<std::size_t>(rel)] = static_cast<std::int64_t>(total_doubles);
        total_doubles += need;
        total_prims += static_cast<std::size_t>(
            host_shell_pairs[static_cast<std::size_t>(p)].nprim_pairs);
    }

    if (total_doubles == 0u || total_prims == 0u) {
        view.valid = true;
        return view;
    }

    std::vector<GpuETildePrimTask> prim_tasks;
    prim_tasks.reserve(total_prims);
    for (int rel = 0; rel < pair_count; ++rel) {
        const std::int64_t base = h_offsets[static_cast<std::size_t>(rel)];
        if (base < 0) continue;
        const int p = pair_begin + rel;
        const auto& entry = host_shell_pairs[static_cast<std::size_t>(p)];
        const auto& si = host_shells[static_cast<std::size_t>(entry.i)];
        const auto& sj = host_shells[static_cast<std::size_t>(entry.j)];
        const int l_pair = si.l + sj.l;
        const int nherm = low_order_only
            ? ((l_pair > 0) ? gpu_num_hermite(l_pair - 1) : 0)
            : gpu_num_hermite(l_pair);
        const std::int64_t stride =
            static_cast<std::int64_t>(nherm) *
            static_cast<std::int64_t>(si.dim_out * sj.dim_out);
        for (int ip = 0; ip < entry.nprim_pairs; ++ip) {
            GpuETildePrimTask t{};
            t.dst_offset = base + static_cast<std::int64_t>(ip) * stride;
            t.pair_idx = p;
            t.prim_offset = entry.prim_pair_offset + ip;
            prim_tasks.push_back(t);
        }
    }

    std::int64_t* d_off = scope.upload(h_offsets.data(), h_offsets.size());
    double* d_e = scope.alloc<double>(total_doubles);
    GpuETildePrimTask* d_tasks = scope.upload(prim_tasks.data(), prim_tasks.size());

    const unsigned int max_blocks =
        static_cast<unsigned int>(std::max(1, 64 * multi_processor_count));
    const unsigned int needed_blocks = static_cast<unsigned int>(
        (prim_tasks.size() + static_cast<std::size_t>(kETildeBuildWarps) - 1u) /
        static_cast<std::size_t>(kETildeBuildWarps));
    const unsigned int grid = std::min(needed_blocks, max_blocks);

    build_cached_e_tilde_kernel<<<grid, kETildeBuildThreads, 0, stream>>>(
        d_tasks,
        static_cast<int>(prim_tasks.size()),
        low_order_only,
        d_shells.data(),
        d_shell_pairs.data(),
        d_prim_pairs.data(),
        tables_view,
        d_e);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());

    view.d_pair_offsets = d_off;
    view.d_e_tilde = d_e;
    view.valid = true;
    return view;
}

bool DeviceBasisCache::ensure_e_tilde_cache(
    const GpuMathTablesView& tables_view,
    cudaStream_t stream)
{
    if (e_tilde_ready) {
        return e_tilde_available;
    }
    e_tilde_ready = true;
    e_tilde_available = false;

    const std::size_t npairs = host_shell_pairs.size();
    if (npairs == 0) {
        host_pair_e_offsets.clear();
        e_tilde_available = true;
        return true;
    }
    if (max_cached_e_tilde_doubles == 0u) {
        host_pair_e_offsets.clear();
        return false;
    }

    host_pair_e_offsets.assign(npairs, -1);
    std::size_t total_doubles = 0;
    std::size_t total_prims = 0;

    for (std::size_t p = 0; p < npairs; ++p) {
        const auto& entry = host_shell_pairs[p];
        if (entry.nprim_pairs <= 0) continue;
        const auto& si = host_shells[static_cast<std::size_t>(entry.i)];
        const auto& sj = host_shells[static_cast<std::size_t>(entry.j)];
        if (si.l > 4 || sj.l > 4) continue;

        const int nherm = gpu_num_hermite(si.l + sj.l);
        const std::size_t stride =
            static_cast<std::size_t>(nherm) *
            static_cast<std::size_t>(si.dim_out * sj.dim_out);
        const std::size_t need =
            static_cast<std::size_t>(entry.nprim_pairs) * stride;
        if (need > max_cached_e_tilde_doubles - total_doubles) {
            host_pair_e_offsets.clear();
            return false;
        }
        host_pair_e_offsets[p] = static_cast<std::int64_t>(total_doubles);
        total_doubles += need;
        total_prims += static_cast<std::size_t>(entry.nprim_pairs);
    }

    d_pair_e_offsets.upload(host_pair_e_offsets.data(), host_pair_e_offsets.size(), stream);
    if (total_prims == 0) {
        e_tilde_available = true;
        return true;
    }

    std::vector<GpuETildePrimTask> prim_tasks;
    prim_tasks.reserve(total_prims);
    for (std::size_t p = 0; p < npairs; ++p) {
        const std::int64_t base = host_pair_e_offsets[p];
        if (base < 0) continue;
        const auto& entry = host_shell_pairs[p];
        const auto& si = host_shells[static_cast<std::size_t>(entry.i)];
        const auto& sj = host_shells[static_cast<std::size_t>(entry.j)];
        const std::int64_t stride =
            static_cast<std::int64_t>(gpu_num_hermite(si.l + sj.l)) *
            static_cast<std::int64_t>(si.dim_out * sj.dim_out);
        for (int ip = 0; ip < entry.nprim_pairs; ++ip) {
            GpuETildePrimTask t{};
            t.dst_offset = base + static_cast<std::int64_t>(ip) * stride;
            t.pair_idx = static_cast<int>(p);
            t.prim_offset = entry.prim_pair_offset + ip;
            prim_tasks.push_back(t);
        }
    }

    ScopedCudaDevice dev_guard(device_id);
    d_e_tilde.ensure(total_doubles, stream);
    d_e_tilde_tasks.upload(prim_tasks.data(), prim_tasks.size(), stream);

    const unsigned int max_blocks =
        static_cast<unsigned int>(std::max(1, 64 * multi_processor_count));
    const unsigned int needed_blocks = static_cast<unsigned int>(
        (prim_tasks.size() + static_cast<std::size_t>(kETildeBuildWarps) - 1u) /
        static_cast<std::size_t>(kETildeBuildWarps));
    const unsigned int grid = std::min(needed_blocks, max_blocks);

    build_cached_e_tilde_kernel<<<grid, kETildeBuildThreads, 0, stream>>>(
        d_e_tilde_tasks.data(),
        static_cast<int>(prim_tasks.size()),
        /*low_order_only=*/false,
        d_shells.data(),
        d_shell_pairs.data(),
        d_prim_pairs.data(),
        tables_view,
        d_e_tilde.data());
    LIBAOINT_CUDA_CHECK(cudaGetLastError());

    e_tilde_available = true;
    return true;
}

void DeviceAuxBasisCache::prepare(
    const BasisContext& aux_basis,
    double precision,
    CartesianShellNormalization cart_norm,
    SHGShellOrdering shg_order,
    cudaStream_t stream)
{
    const bool gaussian_shg = (shg_order != SHGShellOrdering_Standard);
    const double eff_prec = (precision > 0.0 && std::isfinite(precision)) ? precision : 0.0;

    if (!cached_basis.empty() &&
        cached_basis.same_shells(aux_basis) &&
        cached_basis.shell2atom() == aux_basis.shell2atom() &&
        cached_precision == eff_prec &&
        cached_cart_norm == cart_norm &&
        cached_gaussian_shg == gaussian_shg) {
        return;
    }

    const int nsh = aux_basis.nshells();
    const auto& shells = aux_basis.shells();
    const auto& shell2bf = aux_basis.shell2bf();
    const auto& shell2atom = aux_basis.shell2atom();

    host_shells.resize(static_cast<std::size_t>(nsh));
    std::vector<GpuRysPreparedPair> h_prim_pairs;
    std::vector<GpuMdPrimPair> h_md_prim_pairs;
    h_prim_pairs.reserve(static_cast<std::size_t>(nsh) * 4u);
    h_md_prim_pairs.reserve(static_cast<std::size_t>(nsh) * 4u);

    for (int s = 0; s < nsh; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const Shell& sh = shells[su];
        const int l = sh.contr[0].l;
        const bool pure = sh.contr[0].pure;
        const GpuAxisMode mode = to_gpu_axis_mode(l, pure, cart_norm, gaussian_shg);
        const auto& alpha = sh.alpha;
        const auto& coeff = sh.contr[0].coeff;

        const int pp_start = static_cast<int>(h_prim_pairs.size());
        for (std::size_t p = 0; p < alpha.size(); ++p) {
            const double ex = alpha[p];
            const double c = coeff[p];
            if (!(ex > 0.0)) continue;
            if (!(std::abs(c) >= eff_prec)) continue;

            const double inv_zeta = 1.0 / ex;
            GpuRysPreparedPair gp{};
            gp.zeta = ex;
            gp.half_inv = 0.5 * inv_zeta;
            gp.pref = c * inv_zeta;
            gp.two_alpha_a = 2.0 * ex;
            gp.two_alpha_b = 0.0;
            for (int k = 0; k < 3; ++k) {
                gp.center[k] = sh.O[static_cast<std::size_t>(k)];
                gp.minus_first[k] = 0.0;
                gp.minus_second[k] = 0.0;
            }
            h_prim_pairs.push_back(gp);
            GpuMdPrimPair mp{};
            mp.center[0] = gp.center[0];
            mp.center[1] = gp.center[1];
            mp.center[2] = gp.center[2];
            mp.zeta = gp.zeta;
            mp.half_inv = gp.half_inv;
            mp.pref = gp.pref;
            h_md_prim_pairs.push_back(mp);
        }

        GpuAuxShellEntry gs{};
        gs.l = l;
        gs.bf_offset = static_cast<int>(shell2bf[su]);
        gs.dim_out = gpu_axis_output_dim(l, mode);
        gs.atom = (su < shell2atom.size()) ? shell2atom[su] : -1;
        gs.prim_pair_offset = pp_start;
        gs.nprim_pairs = static_cast<int>(h_prim_pairs.size()) - pp_start;
        gs.axis_mode = static_cast<std::uint8_t>(mode);
        gs.center[0] = sh.O[0];
        gs.center[1] = sh.O[1];
        gs.center[2] = sh.O[2];
        host_shells[su] = gs;
    }

    d_shells.upload(host_shells.data(), host_shells.size(), stream);
    d_prim_pairs.upload(h_prim_pairs.data(), h_prim_pairs.size(), stream);
    d_md_prim_pairs.upload(h_md_prim_pairs.data(), h_md_prim_pairs.size(), stream);

    cached_basis = aux_basis;
    cached_precision = eff_prec;
    cached_cart_norm = cart_norm;
    cached_gaussian_shg = gaussian_shg;
    nshells = nsh;
    nbf = aux_basis.nbf();
    max_l = aux_basis.max_l();
}

void DeviceOneBodyBasisCache::prepare(
    const BasisContext& basis,
    CartesianShellNormalization cart_norm,
    SHGShellOrdering shg_order,
    cudaStream_t stream)
{
    const bool gaussian_shg = (shg_order != SHGShellOrdering_Standard);
    if (!cached_basis.empty() &&
        cached_basis.same_shells(basis) &&
        cached_basis.shell2atom() == basis.shell2atom() &&
        cached_cart_norm == cart_norm &&
        cached_gaussian_shg == gaussian_shg) {
        return;
    }

    const int nsh = basis.nshells();
    const auto& shells = basis.shells();
    const auto& shell2bf = basis.shell2bf();
    const auto& shell2atom = basis.shell2atom();

    host_shells.resize(static_cast<std::size_t>(nsh));
    std::vector<GpuOneBodyPrim> h_prims;
    h_prims.reserve(static_cast<std::size_t>(nsh) * 4u);

    for (int s = 0; s < nsh; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const Shell& sh = shells[su];
        const int l = sh.contr[0].l;
        const bool pure = sh.contr[0].pure;
        const GpuAxisMode mode = to_gpu_axis_mode(l, pure, cart_norm, gaussian_shg);
        const auto& alpha = sh.alpha;
        const auto& coeff = sh.contr[0].coeff;

        const int p_start = static_cast<int>(h_prims.size());
        for (std::size_t p = 0; p < alpha.size(); ++p) {
            const double ex = alpha[p];
            const double c = coeff[p];
            if (!(ex > 0.0) || c == 0.0) continue;
            GpuOneBodyPrim gp{};
            gp.alpha = ex;
            gp.coeff = c;
            h_prims.push_back(gp);
        }

        GpuOneBodyShell gs{};
        gs.l = l;
        gs.bf_offset = static_cast<int>(shell2bf[su]);
        gs.dim_out = gpu_axis_output_dim(l, mode);
        gs.atom = (su < shell2atom.size()) ? shell2atom[su] : -1;
        gs.prim_offset = p_start;
        gs.nprims = static_cast<int>(h_prims.size()) - p_start;
        gs.axis_mode = static_cast<std::uint8_t>(mode);
        gs.center[0] = sh.O[0];
        gs.center[1] = sh.O[1];
        gs.center[2] = sh.O[2];
        host_shells[su] = gs;
    }

    d_shells.upload(host_shells.data(), host_shells.size(), stream);
    d_prims.upload(h_prims.data(), h_prims.size(), stream);

    cached_basis = basis;
    cached_cart_norm = cart_norm;
    cached_gaussian_shg = gaussian_shg;
    nshells = nsh;
    nbf = basis.nbf();
    max_l = basis.max_l();
}

void DeviceChargeCache::prepare(
    const GaussianCharge* charges,
    std::size_t ncharges,
    cudaStream_t stream)
{
    if (ncharges == 0 || charges == nullptr) {
        cached_raw.clear();
        active_ncharges = 0;
        return;
    }

    if (cached_raw.size() == ncharges) {
        bool same = true;
        for (std::size_t i = 0; i < ncharges; ++i) {
            const auto& a = cached_raw[i];
            const auto& b = charges[i];
            if (a.charge != b.charge ||
                a.center[0] != b.center[0] ||
                a.center[1] != b.center[1] ||
                a.center[2] != b.center[2] ||
                a.zeta != b.zeta) {
                same = false;
                break;
            }
        }
        if (same) return;
    }

    cached_raw.assign(charges, charges + ncharges);
    std::vector<GpuCharge1e> h_charges;
    std::vector<GpuCharge1e> h_all_charges;
    h_charges.reserve(ncharges);
    h_all_charges.reserve(ncharges);
    for (std::size_t i = 0; i < ncharges; ++i) {
        const auto& c = charges[i];
        const bool g = (c.zeta > 0.0 && std::isfinite(c.zeta));
        GpuCharge1e gc{};
        gc.center[0] = c.center[0];
        gc.center[1] = c.center[1];
        gc.center[2] = c.center[2];
        gc.mq = (c.charge == 0.0) ? 0.0 : (-c.charge);
        gc.zeta = g ? c.zeta : 0.0;
        gc.is_gauss = g ? 1u : 0u;
        h_all_charges.push_back(gc);
        if (c.charge != 0.0) {
            h_charges.push_back(gc);
        }
    }

    active_ncharges = h_charges.size();
    if (active_ncharges > 0) {
        d_charges.upload(h_charges.data(), active_ncharges, stream);
    }
    if (ncharges > 0) {
        d_all_charges.upload(h_all_charges.data(), ncharges, stream);
    }
}

}  // namespace detail

Workspace::Impl::Impl(int dev_id, cudaStream_t ext_stream, bool own, FallbackPolicy pol)
    : device_id(dev_id),
      stream(ext_stream),
      owns_stream(own),
      policy(pol),
      basis_cache(dev_id),
      basis_cache_b(dev_id),
      aux_cache_a(dev_id),
      aux_cache_b(dev_id),
      one_body_cache_a(dev_id),
      one_body_cache_b(dev_id),
      one_body_cache_c(dev_id),
      charge_cache(dev_id),
      d_kernel_terms(dev_id),
      scratch_arena(dev_id)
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
    basis_cache.multi_processor_count = multi_processor_count;
    basis_cache.tables = tables.get();
    basis_cache_b.multi_processor_count = multi_processor_count;
    basis_cache_b.tables = tables.get();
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
    basis_cache_b.release();
    aux_cache_a.release();
    aux_cache_b.release();
    one_body_cache_a.release();
    one_body_cache_b.release();
    one_body_cache_c.release();
    charge_cache.release();
    d_kernel_terms.release();
    scratch_arena.release();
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

Workspace& Workspace::set_e_tilde_cache_limit_bytes(std::size_t max_bytes) noexcept
{
    if (!impl_) return *this;
    if (impl_->e_tilde_cache_limit_bytes == max_bytes) return *this;
    impl_->e_tilde_cache_limit_bytes = max_bytes;
    const std::size_t max_doubles = max_bytes / sizeof(double);
    impl_->basis_cache.max_cached_e_tilde_doubles = max_doubles;
    impl_->basis_cache_b.max_cached_e_tilde_doubles = max_doubles;
    if (impl_->basis_cache.e_tilde_ready || impl_->basis_cache_b.e_tilde_ready) {
        if (impl_->stream != nullptr) {
            int prev = 0;
            const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
            if (!have_prev) (void)cudaGetLastError();
            if (!have_prev || prev != impl_->device_id) {
                (void)cudaSetDevice(impl_->device_id);
            }
            (void)cudaStreamSynchronize(impl_->stream);
            if (have_prev && prev != impl_->device_id) {
                (void)cudaSetDevice(prev);
            }
        }
        impl_->basis_cache.invalidate_e_tilde_cache();
        impl_->basis_cache_b.invalidate_e_tilde_cache();
    }
    return *this;
}

std::size_t Workspace::e_tilde_cache_limit_bytes() const noexcept
{
    return impl_ ? impl_->e_tilde_cache_limit_bytes : default_e_tilde_cache_limit_bytes;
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
