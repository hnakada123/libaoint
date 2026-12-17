// SPDX-License-Identifier: Apache-2.0

#include "gpu_table_bridge.hpp"

#include "engine/axis_transform.hpp"
#include "engine/boys_eval.hpp"
#include "engine/hermite.hpp"
#include "engine/math_tables.hpp"
#include "engine/rys_cheb_coeffs.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace libaoint::detail {

namespace {

using EngineHermite12 = engine::TetrahedralHermiteTables<12, true>;

static_assert(sizeof(GpuPureCsrMatrix) == sizeof(engine::PureCsrMatrix),
              "GpuPureCsrMatrix size mismatch");
static_assert(offsetof(GpuPureCsrMatrix, row_ptr) == offsetof(engine::PureCsrMatrix, row_ptr));
static_assert(offsetof(GpuPureCsrMatrix, cols) == offsetof(engine::PureCsrMatrix, cols));
static_assert(offsetof(GpuPureCsrMatrix, vals) == offsetof(engine::PureCsrMatrix, vals));
static_assert(offsetof(GpuPureCsrMatrix, mat_T) == offsetof(engine::PureCsrMatrix, mat_T));

static_assert(sizeof(GpuFusedTransformTables) == sizeof(engine::FusedTransformTables),
              "GpuFusedTransformTables size mismatch");
static_assert(offsetof(GpuFusedTransformTables, csr_std) ==
              offsetof(engine::FusedTransformTables, csr_std));
static_assert(offsetof(GpuFusedTransformTables, csr_gauss) ==
              offsetof(engine::FusedTransformTables, csr_gauss));
static_assert(offsetof(GpuFusedTransformTables, corr) ==
              offsetof(engine::FusedTransformTables, corr));
static_assert(offsetof(GpuFusedTransformTables, inv_corr) ==
              offsetof(engine::FusedTransformTables, inv_corr));

static_assert(sizeof(GpuHermiteTables12) == sizeof(EngineHermite12),
              "GpuHermiteTables12 size mismatch");
static_assert(offsetof(GpuHermiteTables12, lower1) == offsetof(EngineHermite12, lower1));
static_assert(offsetof(GpuHermiteTables12, lower2) == offsetof(EngineHermite12, lower2));
static_assert(offsetof(GpuHermiteTables12, axis) == offsetof(EngineHermite12, axis));
static_assert(offsetof(GpuHermiteTables12, coef) == offsetof(EngineHermite12, coef));
static_assert(offsetof(GpuHermiteTables12, index) == offsetof(EngineHermite12, index));
static_assert(offsetof(GpuHermiteTables12, shift1) == offsetof(EngineHermite12, shift1));
static_assert(offsetof(GpuHermiteTables12, shift2) == offsetof(EngineHermite12, shift2));

const GpuSpheMultipoleCsr& gpu_spherical_multipole_csr()
{
    static const GpuSpheMultipoleCsr csr = [] {
        GpuSpheMultipoleCsr c{};
        constexpr double factorial[9] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320};
        int oper = 0;
        int first_moment = 0;
        int nnz = 0;
        c.row_ptr[0] = 0;
        for (int l = 0; l <= 4; ++l) {
            const int nc = engine::ncart(l);
            const auto& C = engine::cart2pure_standard(l);
            const double racah = 1.0 / C[static_cast<std::size_t>(l * nc + nc - 1)];
            for (int m = -l; m <= l; ++m, ++oper) {
                const int am = m < 0 ? -m : m;
                const double norm = std::sqrt((m == 0 ? 1.0 : 2.0) * factorial[l + am] *
                                              factorial[l - am]);
                const double scale = (am % 2 == 0 ? 1.0 : -1.0) * racah / norm;
                for (int col = 0; col < nc; ++col) {
                    const double v = C[static_cast<std::size_t>((m + l) * nc + col)];
                    if (v != 0.0) {
                        c.moment[static_cast<std::size_t>(nnz)] = first_moment + col;
                        c.coef[static_cast<std::size_t>(nnz)] = scale * v;
                        ++nnz;
                    }
                }
                c.row_ptr[static_cast<std::size_t>(oper + 1)] = nnz;
            }
            first_moment += nc;
        }
        return c;
    }();
    return csr;
}

}  // namespace

const BuiltinGpuTableViews& builtin_gpu_table_views()
{
    static const BuiltinGpuTableViews views = [] {
        BuiltinGpuTableViews v{};
        v.boys_grid_cheb = &engine::boys_grid_cheb[0][0][0];
        v.boys_grid_doubles =
            static_cast<std::size_t>(engine::kBoysNGrid) *
            static_cast<std::size_t>(engine::kBoysMaxM + 1) *
            static_cast<std::size_t>(engine::kBoysOrder + 1);

        constexpr std::size_t kRysRows =
            static_cast<std::size_t>(engine::rys::cheb::N_MAX + 1) *
            static_cast<std::size_t>(engine::rys::cheb::N_MAX);
        constexpr std::size_t kRysOffs =
            kRysRows * static_cast<std::size_t>(engine::rys::cheb::M_SUB + 1);

        v.rys_tmax_table = engine::rys::cheb::T_MAX_TABLE;
        v.rys_r2_hermite = engine::rys::cheb::R2_HERMITE;
        v.rys_w_hermite = engine::rys::cheb::W_HERMITE;
        v.rys_row_count = kRysRows;

        v.rys_off_u = engine::rys::cheb::OFF_U;
        v.rys_off_w = engine::rys::cheb::OFF_W;
        v.rys_off_count = kRysOffs;

        int max_u = 0;
        int max_w = 0;
        for (std::size_t i = 0; i < kRysOffs; ++i) {
            max_u = std::max(max_u, engine::rys::cheb::OFF_U[i]);
            max_w = std::max(max_w, engine::rys::cheb::OFF_W[i]);
        }
        v.rys_dat_u = engine::rys::cheb::DAT_U;
        v.rys_dat_u_count = static_cast<std::size_t>(max_u);
        v.rys_dat_w = engine::rys::cheb::DAT_W;
        v.rys_dat_w_count = static_cast<std::size_t>(max_w);

        const auto& ftab = engine::fused_transform_tables();
        v.fused_transform_tables =
            reinterpret_cast<const GpuFusedTransformTables*>(&ftab);
        v.fused_transform_bytes = sizeof(engine::FusedTransformTables);

        const auto& htab = engine::tetrahedral_hermite_tables<12, true>();
        v.hermite_tables_12 =
            reinterpret_cast<const GpuHermiteTables12*>(&htab);
        v.hermite_tables_12_bytes = sizeof(EngineHermite12);

        const auto& sm_csr = gpu_spherical_multipole_csr();
        v.sphe_multipole_csr = &sm_csr;
        v.sphe_multipole_csr_bytes = sizeof(GpuSpheMultipoleCsr);

        return v;
    }();
    return views;
}

}  // namespace libaoint::detail
