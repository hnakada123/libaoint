// SPDX-License-Identifier: Apache-2.0
//
// Persistent and scratch-window AO-Hermite `\tilde{E}` GPU builder kernel and
// `DeviceBasisCache` cache-management methods, extracted from `workspace_gpu.cu`
// so core workspace lifecycle does not depend on AO-Hermite MD kernel headers.

#include "core/workspace_gpu.hpp"

#include "core/csr_tables.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace libaoint::gpu::detail {

namespace {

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
        if (need > std::numeric_limits<std::size_t>::max() - total_doubles) {
            throw std::overflow_error(
                "libaoint::gpu::DeviceBasisCache::build_window_e_tilde_scratch: size overflow");
        }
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

    ScopedCudaDevice dev_guard(device_id);
    std::int64_t* d_off = scope.upload(h_offsets.data(), h_offsets.size());
    double* d_e = scope.alloc<double>(total_doubles);
    GpuETildePrimTask* d_tasks = scope.upload(prim_tasks.data(), prim_tasks.size());

    const std::size_t max_blocks =
        static_cast<std::size_t>(std::max(1, 64 * multi_processor_count));
    constexpr std::size_t kMaxETildeTasksPerLaunch = 16u * 1024u * 1024u;
    for (std::size_t t0 = 0; t0 < prim_tasks.size(); t0 += kMaxETildeTasksPerLaunch) {
        const std::size_t sub = std::min(kMaxETildeTasksPerLaunch, prim_tasks.size() - t0);
        const std::size_t needed_blocks =
            (sub + static_cast<std::size_t>(kETildeBuildWarps) - 1u) /
            static_cast<std::size_t>(kETildeBuildWarps);
        const unsigned int grid =
            static_cast<unsigned int>(std::min<std::size_t>(needed_blocks, max_blocks));

        build_cached_e_tilde_kernel<<<grid, kETildeBuildThreads, 0, stream>>>(
            d_tasks + t0,
            static_cast<int>(sub),
            low_order_only,
            d_shells.data(),
            d_shell_pairs.data(),
            d_prim_pairs.data(),
            tables_view,
            d_e);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }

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

    const std::size_t max_blocks =
        static_cast<std::size_t>(std::max(1, 64 * multi_processor_count));
    constexpr std::size_t kMaxETildeTasksPerLaunch = 16u * 1024u * 1024u;
    for (std::size_t t0 = 0; t0 < prim_tasks.size(); t0 += kMaxETildeTasksPerLaunch) {
        const std::size_t sub = std::min(kMaxETildeTasksPerLaunch, prim_tasks.size() - t0);
        const std::size_t needed_blocks =
            (sub + static_cast<std::size_t>(kETildeBuildWarps) - 1u) /
            static_cast<std::size_t>(kETildeBuildWarps);
        const unsigned int grid =
            static_cast<unsigned int>(std::min<std::size_t>(needed_blocks, max_blocks));

        build_cached_e_tilde_kernel<<<grid, kETildeBuildThreads, 0, stream>>>(
            d_e_tilde_tasks.data() + t0,
            static_cast<int>(sub),
            /*low_order_only=*/false,
            d_shells.data(),
            d_shell_pairs.data(),
            d_prim_pairs.data(),
            tables_view,
            d_e_tilde.data());
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }

    e_tilde_available = true;
    return true;
}

}  // namespace libaoint::gpu::detail
