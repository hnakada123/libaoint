// SPDX-License-Identifier: Apache-2.0

#include "gpu_table_bridge.hpp"

#include "evaluator_internal.hpp"
#include "schwarz_internal.hpp"

#include "engine/boys_eval.hpp"
#include "engine/rys_cheb_coeffs.hpp"

#include <algorithm>
#include <cstddef>

namespace libaoint::detail {

namespace {

#include "engine/generated/fast_yukawa_tables.inc"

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

        v.fused_transform_tables = &engine::fused_transform_tables();
        v.fused_transform_bytes = sizeof(GpuFusedTransformTables);

        v.hermite_tables_12 = &engine::tetrahedral_hermite_tables<12, true>();
        v.hermite_tables_12_bytes = sizeof(GpuHermiteTables12);

        v.sphe_multipole_csr = &engine::spherical_multipole_csr();
        v.sphe_multipole_csr_bytes = sizeof(GpuSpheMultipoleCsr);

        v.hermite_tables_24 = &engine::tetrahedral_hermite_tables<24, true>();
        v.hermite_tables_24_bytes = sizeof(GpuHermiteTables24);

        v.erfcx_grid_cheb = &kErfcxGrid[0][0];
        v.erfcx_grid_doubles =
            static_cast<std::size_t>(kErfcxNGrid) *
            static_cast<std::size_t>(kErfcxGridOrder + 1);
        v.erfcx_asymp_cheb = &kErfcxAsymp[0];
        v.erfcx_asymp_doubles = static_cast<std::size_t>(kErfcxAsympOrder + 1);

        const auto& gl28 = engine::gauss_legendre_rule<28>();
        v.gl28_x = gl28.x;
        v.gl28_w = gl28.w;
        v.gl28_count = 28u;

        return v;
    }();
    return views;
}

bool try_get_two_body_kernel_terms(
    const Evaluator& ev,
    const GpuKernelTerm*& terms_out,
    std::size_t& nterms_out,
    bool& is_definite_sign_out)
{
    terms_out = nullptr;
    nterms_out = 0;
    is_definite_sign_out = false;

    const auto& impl = impl_of(ev);
    impl.ensure_ready_for_compute();
    if (is_1body_operator(impl.oper) || !impl.baked.use_general_two_body_kernel) {
        return false;
    }
    nterms_out = impl.baked.two_body_kernel.terms.size();
    terms_out = (nterms_out > 0) ? impl.baked.two_body_kernel.terms.data() : nullptr;
    is_definite_sign_out = is_psd_two_body_operator_slot(impl.oper, impl.params);
    return true;
}

std::unique_ptr<SchwarzBounds> try_make_evaluator_schwarz_bounds(
    const Evaluator& ev,
    const BasisContext& obs_basis,
    const BasisContext& aux_basis,
    int max_deriv_order)
{
    const auto& impl = impl_of(ev);
    impl.ensure_ready_for_compute();
    if (is_1body_operator(impl.oper)) {
        return nullptr;
    }
    return try_make_schwarz_bounds_from_slot(
        obs_basis, aux_basis, impl.oper, max_deriv_order,
        impl.params,
        impl.conv.cartesian_normalization,
        impl.conv.solid_harmonics_ordering);
}

}  // namespace libaoint::detail
