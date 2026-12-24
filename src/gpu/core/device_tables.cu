// SPDX-License-Identifier: Apache-2.0

#include "core/csr_tables.cuh"
#include "core/device_tables.cuh"
#include "core/ph_wigner_transform.cuh"

#include <cmath>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace libaoint::gpu::detail {

namespace {

inline double even_dfact_so3_host(int n) noexcept
{
    if ((n & 1) != 0) return 0.0;
    return ::libaoint::engine::odd_double_factorial_d(n / 2);
}

GpuWignerSo3Tables build_host_wigner_so3_tables(
    const ::libaoint::detail::GpuFusedTransformTables& ftab)
{
    GpuWignerSo3Tables t{};
    // A = R_x(pi/2) = [[1,0,0],[0,0,-1],[0,1,0]], rot = A^T
    const double rot_rx[3][3] = {
        {1.0,  0.0, 0.0},
        {0.0,  0.0, 1.0},
        {0.0, -1.0, 0.0},
    };
    double d_raw_pool[1600]{};
    double* d_ptrs[7]{};
    build_d_raw_matrices_serial_device(rot_rx, GpuWignerSo3Tables::kMaxL, ftab, d_raw_pool, d_ptrs);

    t.J_dense[0][0] = 1.0;
    t.J_even[0][0] = 1.0;
    t.even_idx[0][0] = 0u;
    t.neven[0] = 1u;
    t.nodd[0] = 0u;

    for (int l = 1; l <= GpuWignerSo3Tables::kMaxL; ++l) {
        const int nc = gpu_ncart(l);
        const int np = 2 * l + 1;
        const double norm_xl = even_dfact_so3_host(2 * l);

        std::vector<GpuCcaComp> comps(static_cast<std::size_t>(nc));
        for (int j = 0; j < nc; ++j) {
            comps[static_cast<std::size_t>(j)] = gpu_cca_component(l, j);
        }

        std::vector<double> G(static_cast<std::size_t>(nc * nc), 0.0);
        for (int j = 0; j < nc; ++j) {
            for (int k = 0; k < nc; ++k) {
                G[static_cast<std::size_t>(j * nc + k)] =
                    even_dfact_so3_host(static_cast<int>(comps[static_cast<std::size_t>(j)].lx) +
                                        static_cast<int>(comps[static_cast<std::size_t>(k)].lx)) *
                    even_dfact_so3_host(static_cast<int>(comps[static_cast<std::size_t>(j)].ly) +
                                        static_cast<int>(comps[static_cast<std::size_t>(k)].ly)) *
                    even_dfact_so3_host(static_cast<int>(comps[static_cast<std::size_t>(j)].lz) +
                                        static_cast<int>(comps[static_cast<std::size_t>(k)].lz)) /
                    norm_xl;
            }
        }

        const auto& csr = ftab.csr_std[static_cast<std::size_t>(l)];
        std::vector<double> C(static_cast<std::size_t>(np * nc), 0.0);
        for (int row = 0; row < np; ++row) {
            for (int p = csr.row_ptr[static_cast<std::size_t>(row)];
                 p < csr.row_ptr[static_cast<std::size_t>(row + 1)]; ++p) {
                C[static_cast<std::size_t>(row * nc + csr.cols[static_cast<std::size_t>(p)])] =
                    csr.vals[static_cast<std::size_t>(p)];
            }
        }

        std::vector<double> DualC(static_cast<std::size_t>(np * nc), 0.0);
        for (int mp = 0; mp < np; ++mp) {
            for (int j = 0; j < nc; ++j) {
                double s = 0.0;
                for (int k = 0; k < nc; ++k) {
                    s += G[static_cast<std::size_t>(j * nc + k)] *
                         C[static_cast<std::size_t>(mp * nc + k)];
                }
                DualC[static_cast<std::size_t>(mp * nc + j)] = s;
            }
        }

        double* J = t.J_dense[l];
        const double* d_raw = d_ptrs[l];
        for (int m = 0; m < np; ++m) {
            for (int mp = 0; mp < np; ++mp) {
                double sum = 0.0;
                for (int i = 0; i < nc; ++i) {
                    const double ci = C[static_cast<std::size_t>(m * nc + i)];
                    if (ci == 0.0) continue;
                    double inner = 0.0;
                    for (int j = 0; j < nc; ++j) {
                        inner += d_raw[i * nc + j] *
                                 DualC[static_cast<std::size_t>(mp * nc + j)];
                    }
                    sum += ci * inner;
                }
                if (std::abs(sum) < 1.0e-15) sum = 0.0;
                J[m * np + mp] = sum;
            }
        }

        int ne = 0;
        int no = 0;
        for (int row = 0; row < np; ++row) {
            const int m = row - l;
            const bool x_odd = (m >= 0) ? ((m & 1) != 0) : (((-m) & 1) == 0);
            if (x_odd) {
                t.odd_idx[l][no++] = static_cast<std::uint8_t>(row);
            } else {
                t.even_idx[l][ne++] = static_cast<std::uint8_t>(row);
            }
        }
        t.neven[l] = static_cast<std::uint8_t>(ne);
        t.nodd[l] = static_cast<std::uint8_t>(no);
        for (int i = 0; i < ne; ++i) {
            for (int j = 0; j < ne; ++j) {
                t.J_even[l][i * ne + j] =
                    J[static_cast<int>(t.even_idx[l][i]) * np + static_cast<int>(t.even_idx[l][j])];
            }
        }
        for (int i = 0; i < no; ++i) {
            for (int j = 0; j < no; ++j) {
                t.J_odd[l][i * no + j] =
                    J[static_cast<int>(t.odd_idx[l][i]) * np + static_cast<int>(t.odd_idx[l][j])];
            }
        }
    }
    return t;
}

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
    DeviceBuffer<GpuWignerSo3Tables> wigner_so3;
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
          hermite_tuv165(device_id),
          wigner_so3(device_id)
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
            bool all_top_valid = true;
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
                            if ((l1 + l2) >= 1 && host_top_csrs[pair_idx].valid == 0) {
                                all_top_valid = false;
                            }
                        }
                    }
                }
            }
            upload_sync(pair_top_csr, host_top_csrs.data(), host_top_csrs.size());
            view.all_pair_top_valid = all_top_valid;

            const GpuWignerSo3Tables host_wigner = build_host_wigner_so3_tables(ftab);
            upload_sync(wigner_so3, &host_wigner, 1u);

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
        view.wigner_so3 = wigner_so3.data();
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
