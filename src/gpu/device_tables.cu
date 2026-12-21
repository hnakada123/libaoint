// SPDX-License-Identifier: Apache-2.0

#include "device_tables.cuh"
#include "md_block_kernels.cuh"

#include <mutex>
#include <unordered_map>
#include <vector>

namespace libaoint::gpu::detail {

namespace {

struct OwnedDeviceMathTables {
    DeviceBuffer<double> boys_grid;
    DeviceBuffer<int> rys_tmax;
    DeviceBuffer<double> rys_m_over_tmax;
    DeviceBuffer<double> rys_r2_hermite;
    DeviceBuffer<double> rys_w_hermite;
    DeviceBuffer<int> rys_off_u;
    DeviceBuffer<int> rys_off_w;
    DeviceBuffer<double> rys_dat_u;
    DeviceBuffer<double> rys_dat_w;
    DeviceBuffer<::libaoint::detail::GpuFusedTransformTables> fused_xform;
    DeviceBuffer<::libaoint::detail::GpuHermiteTables12> hermite12;
    DeviceBuffer<::libaoint::detail::GpuSpheMultipoleCsr> sphe_multipole_csr;
    DeviceBuffer<::libaoint::detail::GpuHermiteTables24> hermite24;
    DeviceBuffer<double> erfcx_grid_cheb;
    DeviceBuffer<double> erfcx_asymp_cheb;
    DeviceBuffer<double> gl28_x;
    DeviceBuffer<double> gl28_w;
    DeviceBuffer<GpuPairTopCsr> pair_top_csr;
    DeviceBuffer<GpuAuxSparseEHat> aux_sparse_ehat;
    DeviceBuffer<std::uint8_t> hermite_tuv165;
    GpuMathTablesView view{};

    explicit OwnedDeviceMathTables(int device_id)
        : boys_grid(device_id),
          rys_tmax(device_id),
          rys_m_over_tmax(device_id),
          rys_r2_hermite(device_id),
          rys_w_hermite(device_id),
          rys_off_u(device_id),
          rys_off_w(device_id),
          rys_dat_u(device_id),
          rys_dat_w(device_id),
          fused_xform(device_id),
          hermite12(device_id),
          sphe_multipole_csr(device_id),
          hermite24(device_id),
          erfcx_grid_cheb(device_id),
          erfcx_asymp_cheb(device_id),
          gl28_x(device_id),
          gl28_w(device_id),
          pair_top_csr(device_id),
          aux_sparse_ehat(device_id),
          hermite_tuv165(device_id)
    {
        ScopedCudaDevice guard(device_id);
        const auto& src = ::libaoint::detail::builtin_gpu_table_views();

        auto upload_sync = [](auto& buf, const auto* host_ptr, std::size_t count) {
            buf.ensure(count);
            LIBAOINT_CUDA_CHECK(cudaMemcpy(
                buf.data(), host_ptr, count * sizeof(*host_ptr), cudaMemcpyHostToDevice));
        };

        upload_sync(boys_grid, src.boys_grid_cheb, src.boys_grid_doubles);
        upload_sync(rys_tmax, src.rys_tmax_table, src.rys_row_count);

        std::vector<double> m_over_tmax(src.rys_row_count, 0.0);
        for (std::size_t r = 0; r < src.rys_row_count; ++r) {
            const int tm = src.rys_tmax_table[r];
            m_over_tmax[r] =
                (tm > 0) ? (static_cast<double>(kGpuRysMSub) / static_cast<double>(tm)) : 0.0;
        }
        upload_sync(rys_m_over_tmax, m_over_tmax.data(), m_over_tmax.size());

        upload_sync(rys_r2_hermite, src.rys_r2_hermite, src.rys_row_count);
        upload_sync(rys_w_hermite, src.rys_w_hermite, src.rys_row_count);
        upload_sync(rys_off_u, src.rys_off_u, src.rys_off_count);
        upload_sync(rys_off_w, src.rys_off_w, src.rys_off_count);
        upload_sync(rys_dat_u, src.rys_dat_u, src.rys_dat_u_count);
        upload_sync(rys_dat_w, src.rys_dat_w, src.rys_dat_w_count);
        upload_sync(fused_xform, src.fused_transform_tables, 1);
        upload_sync(hermite12, src.hermite_tables_12, 1);
        upload_sync(sphe_multipole_csr, src.sphe_multipole_csr, 1);
        upload_sync(hermite24, src.hermite_tables_24, 1);
        upload_sync(erfcx_grid_cheb, src.erfcx_grid_cheb, src.erfcx_grid_doubles);
        upload_sync(erfcx_asymp_cheb, src.erfcx_asymp_cheb, src.erfcx_asymp_doubles);
        upload_sync(gl28_x, src.gl28_x, src.gl28_count);
        upload_sync(gl28_w, src.gl28_w, src.gl28_count);

        {
            const auto& ftab = *src.fused_transform_tables;
            std::vector<GpuSmallAxisCsr> host_csrs(20);
            std::vector<GpuAuxSparseEHat> host_ehats(20);
            double e1d_scratch[kGenHermiteEAxisSize]{};
            for (int l = 0; l <= 4; ++l) {
                for (int m = 0; m < 4; ++m) {
                    const auto mode = static_cast<GpuAxisMode>(m);
                    const auto idx = static_cast<std::size_t>(gpu_aux_sparse_ehat_table_index(l, mode));
                    init_small_axis_csr_serial_device(l, mode, ftab, host_csrs[idx]);
                    init_aux_sparse_ehat_serial_device(host_csrs[idx], e1d_scratch, host_ehats[idx]);
                }
            }
            upload_sync(aux_sparse_ehat, host_ehats.data(), host_ehats.size());

            std::vector<GpuPairTopCsr> host_top_csrs(400);
            double top_scratch[64]{};
            for (int l1 = 0; l1 <= 4; ++l1) {
                for (int m1 = 0; m1 < 4; ++m1) {
                    const auto mode1 = static_cast<GpuAxisMode>(m1);
                    const auto idx1 = static_cast<std::size_t>(gpu_aux_sparse_ehat_table_index(l1, mode1));
                    for (int l2 = 0; l2 <= 4; ++l2) {
                        for (int m2 = 0; m2 < 4; ++m2) {
                            const auto mode2 = static_cast<GpuAxisMode>(m2);
                            const auto idx2 = static_cast<std::size_t>(gpu_aux_sparse_ehat_table_index(l2, mode2));
                            const auto pair_idx = static_cast<std::size_t>(
                                gpu_pair_top_csr_table_index(l1, mode1, l2, mode2));
                            init_pair_top_csr_serial_device(
                                host_csrs[idx1], host_csrs[idx2], 1.0, top_scratch, host_top_csrs[pair_idx]);
                        }
                    }
                }
            }
            upload_sync(pair_top_csr, host_top_csrs.data(), host_top_csrs.size());

            std::vector<std::uint8_t> host_tuv(165 * 3, 0u);
            for (int ord = 0; ord <= 8; ++ord) {
                for (int t = ord; t >= 0; --t) {
                    for (int u = ord - t; u >= 0; --u) {
                        const int v = ord - t - u;
                        const int h = gpu_hermite_index(t, u, v);
                        host_tuv[static_cast<std::size_t>(3 * h + 0)] = static_cast<std::uint8_t>(t);
                        host_tuv[static_cast<std::size_t>(3 * h + 1)] = static_cast<std::uint8_t>(u);
                        host_tuv[static_cast<std::size_t>(3 * h + 2)] = static_cast<std::uint8_t>(v);
                    }
                }
            }
            upload_sync(hermite_tuv165, host_tuv.data(), host_tuv.size());
        }

        view.boys_grid_cheb = boys_grid.data();
        view.rys_tmax = rys_tmax.data();
        view.rys_m_over_tmax = rys_m_over_tmax.data();
        view.rys_r2_hermite = rys_r2_hermite.data();
        view.rys_w_hermite = rys_w_hermite.data();
        view.rys_off_u = rys_off_u.data();
        view.rys_off_w = rys_off_w.data();
        view.rys_dat_u = rys_dat_u.data();
        view.rys_dat_w = rys_dat_w.data();
        view.fused_xform = fused_xform.data();
        view.hermite12 = hermite12.data();
        view.sphe_multipole_csr = sphe_multipole_csr.data();
        view.hermite24 = hermite24.data();
        view.erfcx_grid_cheb = erfcx_grid_cheb.data();
        view.erfcx_asymp_cheb = erfcx_asymp_cheb.data();
        view.gl28_x = gl28_x.data();
        view.gl28_w = gl28_w.data();
        view.pair_top_csr = pair_top_csr.data();
        view.aux_sparse_ehat = aux_sparse_ehat.data();
        view.hermite_tuv165 = hermite_tuv165.data();
    }
};

}  // namespace

std::shared_ptr<const GpuMathTablesView> acquire_device_math_tables(int device_id)
{
    static std::mutex mu;
    static std::unordered_map<int, std::weak_ptr<OwnedDeviceMathTables>> cache;

    std::lock_guard<std::mutex> lock(mu);
    auto& wp = cache[device_id];
    auto sp = wp.lock();
    if (!sp) {
        sp = std::make_shared<OwnedDeviceMathTables>(device_id);
        wp = sp;
    }
    return std::shared_ptr<const GpuMathTablesView>(sp, &sp->view);
}

}  // namespace libaoint::gpu::detail
