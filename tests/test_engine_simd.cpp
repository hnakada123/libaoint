// SPDX-License-Identifier: Apache-2.0
//
// White-box unit tests for internal `libaoint::engine` SIMD primitives
// (`Vec4d` / `Vec8d`, `vec4_exp` / `vec8_exp` / `fast_exp_scalar`),
// `boys_func_vec8` / `boys_func_exact_vec8` / `boys_func_maybe_lr_{t,phmd}`,
// `contraction_kernels` SIMD dot/scatter helpers, and `TwoBodyKernel` RSH symmetry.

#include "boys_exact_simd.hpp"
#include "contraction_kernels.hpp"
#include "md_eri_simd.hpp"
#include "simd512.hpp"
#include "two_body_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

int g_failed = 0;

void expect(bool ok, const char* msg)
{
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_failed;
    }
}

void test_simd512_and_boys8()
{
    using namespace libaoint::engine;

    alignas(64) const double a_in[8] = {1.5, -2.25, 3.0, 0.125, 4.5, -0.75, 2.0, 8.0};
    alignas(64) const double b_in[8] = {2.0, 4.0, -1.5, 8.0, 0.5, -2.0, 3.5, 0.25};
    alignas(64) const double c_in[8] = {0.5, 1.0, 2.5, -0.5, 1.25, 0.25, -1.0, 3.0};
    const Vec8d va = Vec8d::load(a_in);
    const Vec8d vb = Vec8d::load(b_in);
    const Vec8d vc = Vec8d::load(c_in);

    alignas(64) double fma_out[8], fms_out[8], fnma_out[8], sq_out[8];
    vec8_fmadd(va, vb, vc).store(fma_out);
    vec8_fmsub(va, vb, vc).store(fms_out);
    vec8_fnmadd(va, vb, vc).store(fnma_out);
    vec8_sqrt(Vec8d::make(1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0, 64.0)).store(sq_out);

    double max_arith_err = 0.0;
    double ref_sum = 0.0;
    for (int i = 0; i < 8; ++i) {
        ref_sum += a_in[i];
        max_arith_err = std::max(max_arith_err, std::abs(fma_out[i] - (a_in[i] * b_in[i] + c_in[i])));
        max_arith_err = std::max(max_arith_err, std::abs(fms_out[i] - (a_in[i] * b_in[i] - c_in[i])));
        max_arith_err = std::max(max_arith_err, std::abs(fnma_out[i] - (-a_in[i] * b_in[i] + c_in[i])));
        max_arith_err = std::max(max_arith_err, std::abs(sq_out[i] - static_cast<double>(i + 1)));
    }
    max_arith_err = std::max(max_arith_err, std::abs(hsum(va) - ref_sum));
    expect(max_arith_err < 1e-14, "Vec8d arithmetic, FMA, sqrt, and hsum");

    double max_exp_rel = 0.0;
    const double test_x[16] = {
        -750.0, -700.0, -120.5, -35.25, -10.1, -1.73, -1e-7, 0.0,
        1e-7, 0.42, 2.718, 12.3, 45.6, 88.0, -0.6931471805599453, 1.3862943611198906};
    for (int base = 0; base < 16; base += 8) {
        const Vec8d vx = Vec8d::loadu(test_x + base);
        alignas(64) double e8[8];
        vec8_exp(vx).store(e8);
        for (int i = 0; i < 8; ++i) {
            const double x = test_x[base + i];
            const double ref = std::exp(x);
            const double sc = std::max(1e-300, std::abs(ref));
            max_exp_rel = std::max(max_exp_rel, std::abs(e8[i] - ref) / sc);
            max_exp_rel = std::max(
                max_exp_rel, std::abs(fast_exp_scalar(x) - ref) / sc);
        }
    }
    expect(max_exp_rel < 1e-14, "vec8_exp and fast_exp_scalar relative accuracy");

    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        const double edge_x[8] = {nan, inf, -inf, 1.0e25, -1.0e25, 709.7, 710.0, -800.0};
        alignas(64) double e8_edge[8];
        alignas(32) double e4_edge0[4], e4_edge1[4];
        vec8_exp(Vec8d::loadu(edge_x)).store(e8_edge);
        vec4_exp(Vec4d::loadu(edge_x)).store(e4_edge0);
        vec4_exp(Vec4d::loadu(edge_x + 4)).store(e4_edge1);
        expect(std::isnan(e8_edge[0]) && std::isnan(e4_edge0[0]) &&
               std::isnan(fast_exp_scalar(nan)),
               "SIMD/scalar fast_exp preserves NaN");
        expect(std::isinf(e8_edge[1]) && e8_edge[1] > 0.0 &&
               std::isinf(e4_edge0[1]) &&
               std::isinf(e8_edge[3]) && std::isinf(e4_edge0[3]) &&
               std::isinf(e8_edge[6]) && std::isinf(e4_edge1[2]) &&
               std::isinf(fast_exp_scalar(inf)) && std::isinf(fast_exp_scalar(1.0e25)) &&
               std::isinf(fast_exp_scalar(710.0)),
               "SIMD/scalar fast_exp overflows cleanly to +Inf above 709.78");
        expect(e8_edge[2] == 0.0 && e4_edge0[2] == 0.0 &&
               e8_edge[4] == 0.0 && e4_edge1[0] == 0.0 &&
               e8_edge[7] == 0.0 && e4_edge1[3] == 0.0 &&
               std::isfinite(e8_edge[5]) && std::isfinite(e4_edge1[1]) &&
               std::isfinite(fast_exp_scalar(709.7)),
               "SIMD/scalar fast_exp underflows to 0 and evaluates finite 709.7 without Inf*0=NaN");
    }

    double max_boys8_err = 0.0;
    double max_boys8_exact_rel = 0.0;
    const double T_grid[8] = {0.0, 1e-6, 0.17, 1.85, 7.4, 15.9, 23.8, 29.5};
    const double T_asym[8] = {40.05, 45.5, 50.0, 62.3, 78.1, 95.0, 140.0, 210.0};
    const double T_mix[8]  = {0.05, 3.2, 29.9, 35.0, 40.1, 55.0, 80.0, 130.0};
    for (const double* T_set : {T_grid, T_asym, T_mix}) {
        Vec8d F8[kBoysMaxM + 1];
        Vec8d F8_exact[kBoysMaxM + 1];
        boys_func_vec8(Vec8d::loadu(T_set), 12, F8);
        boys_func_exact_vec8(Vec8d::loadu(T_set), 12, F8_exact);
        double F_ref[8][kBoysMaxM + 1];
        for (int l = 0; l < 8; ++l) boys_func_exact_scalar(T_set[l], 12, F_ref[l]);
        for (int m = 0; m <= 12; ++m) {
            alignas(64) double got[8], got_exact[8];
            F8[m].store(got);
            F8_exact[m].store(got_exact);
            for (int l = 0; l < 8; ++l) {
                max_boys8_err = std::max(max_boys8_err, std::abs(got[l] - F_ref[l][m]));
                max_boys8_exact_rel = std::max(
                    max_boys8_exact_rel,
                    std::abs(got_exact[l] - F_ref[l][m]) / std::max(1e-300, std::abs(F_ref[l][m])));
            }
        }
    }
    expect(max_boys8_err < 1e-14, "boys_func_vec8 vs boys_func_exact_scalar");
    expect(max_boys8_exact_rel < 1e-14, "boys_func_exact_vec8 relative accuracy across [40, 72)");

    {
        PhmdCoreParams core_default{};
        double f_sc[kBoysMaxM + 1], f_ref[kBoysMaxM + 1];
        boys_func_maybe_lr_t<double>(40.25, 1.5, 12, f_sc, core_default);
        boys_func_exact_scalar(40.25, 12, f_ref);
        double max_phmd_mid_rel = 0.0;
        for (int m = 0; m <= 12; ++m) {
            max_phmd_mid_rel = std::max(
                max_phmd_mid_rel,
                std::abs(f_sc[m] - f_ref[m]) / std::max(1e-300, std::abs(f_ref[m])));
        }
        Vec4d fv[kBoysMaxM + 1];
        boys_func_maybe_lr_phmd(Vec4d::make(40.25, 48.0, 65.0, 12.0),
                                Vec4d(1.5), 12, fv, core_default);
        alignas(32) double lane0[4];
        fv[12].store(lane0);
        max_phmd_mid_rel = std::max(
            max_phmd_mid_rel,
            std::abs(lane0[0] - f_ref[12]) / std::max(1e-300, std::abs(f_ref[12])));
        expect(max_phmd_mid_rel < 1e-14,
               "boys_func_maybe_lr_{t,phmd} exact midrange accuracy across [40, 72)");

        TwoBodyKernel k_pos{{{KernelKind::erf_coulomb, 1.3, +0.65}}};
        TwoBodyKernel k_neg{{{KernelKind::erf_coulomb, 1.3, -0.65}}};
        TwoBodyKernel k_pinf{{{KernelKind::erf_coulomb, 1.3, +std::numeric_limits<double>::infinity()}}};
        TwoBodyKernel k_ninf{{{KernelKind::erf_coulomb, 1.3, -std::numeric_limits<double>::infinity()}}};
        double gp[9], gn[9], gpi[9], gni[9];
        kernel_core_integrals(k_pos, 1.8, 2.4, 8, gp);
        kernel_core_integrals(k_neg, 1.8, 2.4, 8, gn);
        kernel_core_integrals(k_pinf, 1.8, 2.4, 8, gpi);
        kernel_core_integrals(k_ninf, 1.8, 2.4, 8, gni);
        Vec4d vp[9], vn[9];
        kernel_core_integrals_phmd4(k_pos, Vec4d(1.8), Vec4d(2.4), 8, vp);
        kernel_core_integrals_phmd4(k_neg, Vec4d(1.8), Vec4d(2.4), 8, vn);
        double max_odd_err = 0.0;
        for (int n = 0; n <= 8; ++n) {
            max_odd_err = std::max(max_odd_err, std::abs(gp[n] + gn[n]));
            max_odd_err = std::max(max_odd_err, std::abs(gpi[n] + gni[n]));
            alignas(32) double lp[4], ln[4];
            vp[n].store(lp);
            vn[n].store(ln);
            for (int l = 0; l < 4; ++l) {
                max_odd_err = std::max(max_odd_err, std::abs(lp[l] + ln[l]));
            }
        }
        expect(max_odd_err < 1e-15,
               "erf_coulomb TwoBodyKernel odd symmetry for negative and -inf omega");
    }

    // Spot-check extracted contraction_kernels dot_contiguous_simd across odd tail lengths
    {
        std::vector<double> u(19), v(19);
        double ref = 0.0;
        for (std::size_t idx = 0; idx < u.size(); ++idx) {
            u[idx] = 0.37 * static_cast<double>(idx + 1) - 1.25;
            v[idx] = -0.19 * static_cast<double>(idx) + 2.5;
            ref += u[idx] * v[idx];
        }
        expect(std::abs(dot_contiguous_simd(u.data(), v.data(), u.size()) - ref) < 1e-14,
               "dot_contiguous_simd matches scalar dot product with odd tail");
    }
}

}  // namespace

int main()
{
    test_simd512_and_boys8();
    if (g_failed == 0) {
        std::printf("test_engine_simd: ALL PASSED\n");
        return 0;
    }
    std::printf("test_engine_simd: %d FAILED\n", g_failed);
    return 1;
}
