// SPDX-License-Identifier: Apache-2.0

#include "device_tables.cuh"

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
          gl28_w(device_id)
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
