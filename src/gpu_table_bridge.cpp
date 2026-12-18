// SPDX-License-Identifier: Apache-2.0

#include "gpu_table_bridge.hpp"

#include "evaluator_internal.hpp"

#include "engine/axis_transform.hpp"
#include "engine/boys_eval.hpp"
#include "engine/hermite.hpp"
#include "engine/math_tables.hpp"
#include "engine/rys_cheb_coeffs.hpp"
#include "engine/two_body_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace libaoint::detail {

namespace {

#include "engine/generated/fast_yukawa_tables.inc"

using EngineHermite12 = engine::TetrahedralHermiteTables<12, true>;
using EngineHermite24 = engine::TetrahedralHermiteTables<24, true>;

static_assert(sizeof(GpuKernelKind) == sizeof(engine::KernelKind),
              "GpuKernelKind size mismatch");
static_assert(static_cast<int>(GpuKernelKind::coulomb) ==
              static_cast<int>(engine::KernelKind::coulomb));
static_assert(static_cast<int>(GpuKernelKind::erf_coulomb) ==
              static_cast<int>(engine::KernelKind::erf_coulomb));
static_assert(static_cast<int>(GpuKernelKind::gaussian) ==
              static_cast<int>(engine::KernelKind::gaussian));
static_assert(static_cast<int>(GpuKernelKind::gaussian_coulomb) ==
              static_cast<int>(engine::KernelKind::gaussian_coulomb));
static_assert(static_cast<int>(GpuKernelKind::r2_gaussian) ==
              static_cast<int>(engine::KernelKind::r2_gaussian));
static_assert(static_cast<int>(GpuKernelKind::delta) ==
              static_cast<int>(engine::KernelKind::delta));
static_assert(static_cast<int>(GpuKernelKind::r12) ==
              static_cast<int>(engine::KernelKind::r12));
static_assert(static_cast<int>(GpuKernelKind::yukawa) ==
              static_cast<int>(engine::KernelKind::yukawa));
static_assert(static_cast<int>(GpuKernelKind::slater) ==
              static_cast<int>(engine::KernelKind::slater));

static_assert(sizeof(GpuKernelTerm) == sizeof(engine::KernelTerm),
              "GpuKernelTerm size mismatch");
static_assert(offsetof(GpuKernelTerm, kind) == offsetof(engine::KernelTerm, kind));
static_assert(offsetof(GpuKernelTerm, coef) == offsetof(engine::KernelTerm, coef));
static_assert(offsetof(GpuKernelTerm, param) == offsetof(engine::KernelTerm, param));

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

static_assert(sizeof(GpuHermiteTables24) == sizeof(EngineHermite24),
              "GpuHermiteTables24 size mismatch");
static_assert(offsetof(GpuHermiteTables24, lower1) == offsetof(EngineHermite24, lower1));
static_assert(offsetof(GpuHermiteTables24, lower2) == offsetof(EngineHermite24, lower2));
static_assert(offsetof(GpuHermiteTables24, axis) == offsetof(EngineHermite24, axis));
static_assert(offsetof(GpuHermiteTables24, coef) == offsetof(EngineHermite24, coef));
static_assert(offsetof(GpuHermiteTables24, index) == offsetof(EngineHermite24, index));
static_assert(offsetof(GpuHermiteTables24, shift1) == offsetof(EngineHermite24, shift1));
static_assert(offsetof(GpuHermiteTables24, shift2) == offsetof(EngineHermite24, shift2));

struct GpuGl28Rule {
    std::array<double, 28> x{};
    std::array<double, 28> w{};
};

const GpuGl28Rule& gpu_gl28_rule()
{
    static const GpuGl28Rule rule = [] {
        GpuGl28Rule g{};
        constexpr int N = 28;
        const long double pi = 3.141592653589793238462643383279502884L;
        for (int i = 0; i < N; ++i) {
            long double z = std::cos(pi * (i + 0.75L) / (N + 0.5L));
            long double dp = 0;
            for (int it = 0; it < 100; ++it) {
                long double p0 = 1, p1 = z;
                for (int k = 2; k <= N; ++k) {
                    const long double p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
                    p0 = p1;
                    p1 = p2;
                }
                dp = N * (z * p1 - p0) / (z * z - 1);
                const long double dz = p1 / dp;
                z -= dz;
                if (std::abs(dz) < 1e-19L) break;
            }
            g.x[static_cast<std::size_t>(i)] = static_cast<double>(0.5L * (1 + z));
            g.w[static_cast<std::size_t>(i)] =
                static_cast<double>(1 / ((1 - z * z) * dp * dp));
        }
        return g;
    }();
    return rule;
}

bool is_definite_sign_general_two_body(
    Operator oper,
    const OperatorParamSlot& slot) noexcept
{
    switch (oper) {
    case Operator::delta:
    case Operator::stg:
    case Operator::stg_x_coulomb:
        return true;
    case Operator::cgtg:
    case Operator::cgtg_x_coulomb: {
        bool has_pos = false;
        bool has_neg = false;
        for (const auto& g : slot.geminal()) {
            if (g.second > 0.0) has_pos = true;
            if (g.second < 0.0) has_neg = true;
        }
        return !(has_pos && has_neg);
    }
    default:
        return false;
    }
}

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

        const auto& htab24 = engine::tetrahedral_hermite_tables<24, true>();
        v.hermite_tables_24 =
            reinterpret_cast<const GpuHermiteTables24*>(&htab24);
        v.hermite_tables_24_bytes = sizeof(EngineHermite24);

        v.erfcx_grid_cheb = &kErfcxGrid[0][0];
        v.erfcx_grid_doubles =
            static_cast<std::size_t>(kErfcxNGrid) *
            static_cast<std::size_t>(kErfcxGridOrder + 1);
        v.erfcx_asymp_cheb = &kErfcxAsymp[0];
        v.erfcx_asymp_doubles = static_cast<std::size_t>(kErfcxAsympOrder + 1);

        const auto& gl28 = gpu_gl28_rule();
        v.gl28_x = gl28.x.data();
        v.gl28_w = gl28.w.data();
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
    terms_out = (nterms_out > 0)
                    ? reinterpret_cast<const GpuKernelTerm*>(
                          impl.baked.two_body_kernel.terms.data())
                    : nullptr;
    is_definite_sign_out = is_definite_sign_general_two_body(impl.oper, impl.params);
    return true;
}

std::unique_ptr<SchwarzBounds> try_make_evaluator_schwarz_bounds(
    const Evaluator& ev,
    const BasisContext& obs_basis,
    const BasisContext& aux_basis,
    int max_deriv_order)
{
    if (max_deriv_order < 0 || max_deriv_order > 2) return nullptr;
    const auto& impl = impl_of(ev);
    impl.ensure_ready_for_compute();
    if (is_1body_operator(impl.oper)) {
        return nullptr;
    }
    if (!obs_basis.empty() && obs_basis.max_l() > max_am(max_deriv_order)) {
        return nullptr;
    }
    if (!aux_basis.empty() && aux_basis.max_l() > max_am_fitting(0)) {
        return nullptr;
    }

    switch (impl.oper) {
    case Operator::coulomb:
    case Operator::delta:
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, impl.oper, max_deriv_order,
            default_parameters{}, impl.cartesian_norm, impl.shg_ordering);
    case Operator::erf_coulomb:
    case Operator::erfc_coulomb:
    case Operator::stg:
    case Operator::stg_x_coulomb:
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, impl.oper, max_deriv_order,
            impl.params.omega(), impl.cartesian_norm, impl.shg_ordering);
    case Operator::erfx_coulomb: {
        const auto tr = impl.params.triple();
        const double w = tr[0];
        const double lam = tr[1];
        const double sig = tr[2];
        if (w != 0.0 && !std::isinf(w)) {
            const double erf_s = (w >= 0.0) ? (lam - sig) : (sig - lam);
            const double lim_inf = sig;
            const double lim_zero = sig + erf_s;
            if (!((lim_inf >= 0.0 && lim_zero >= 0.0) ||
                  (lim_inf <= 0.0 && lim_zero <= 0.0))) {
                return nullptr;
            }
        }
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::erfx_coulomb, max_deriv_order,
            tr, impl.cartesian_norm, impl.shg_ordering);
    }
    case Operator::cgtg:
    case Operator::cgtg_x_coulomb:
        if (!is_definite_sign_general_two_body(impl.oper, impl.params)) {
            return nullptr;
        }
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, impl.oper, max_deriv_order,
            impl.params.geminal(), impl.cartesian_norm, impl.shg_ordering);
    default:
        return nullptr;
    }
}

}  // namespace libaoint::detail
