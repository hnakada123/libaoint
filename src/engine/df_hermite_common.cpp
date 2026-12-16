// SPDX-License-Identifier: Apache-2.0
//
// Shared single-center sparse Hermite tables and primitive extraction helpers
// consumed by both `df_2center.cpp` and `df_3center.cpp`.

#include "df_hermite_internal.hpp"

#include "axis_transform.hpp"
#include "math_tables.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace libaoint::engine::detail_df {

const Df2cHermiteTables& df2c_hermite_tables()
{
    return tetrahedral_hermite_tables<kMaxDfL>();
}

const SingleCenterHermiteShell& single_center_hermite_shell(int l, ShellAxisMode mode)
{
    static const auto all_tables = [] {
        std::array<std::array<SingleCenterHermiteShell, 4>, kGeneralMaxL + 1> tbl{};
        double e1d[kGeneralMaxL + 1][kGeneralMaxL + 1]{};
        e1d[0][0] = 1.0;
        for (int i = 0; i < kGeneralMaxL; ++i) {
            for (int t = 0; t <= i + 1; ++t) {
                double val = 0.0;
                if (t > 0) val += e1d[i][t - 1];
                if (t + 1 <= i) val += static_cast<double>(t + 1) * e1d[i][t + 1];
                e1d[i + 1][t] = val;
            }
        }

        const auto& ftab = fused_transform_tables();
        const ShellAxisMode modes[4] = {
            ShellAxisMode::uniform_cartesian,
            ShellAxisMode::xl_cartesian,
            ShellAxisMode::pure_standard,
            ShellAxisMode::pure_gaussian,
        };
        for (int am = 0; am <= kGeneralMaxL; ++am) {
            const int nc = ncart(am);
            const auto comps = cca_components(am);
            for (int mi = 0; mi < 4; ++mi) {
                const ShellAxisMode m = modes[mi];
                auto& sh = tbl[static_cast<std::size_t>(am)][static_cast<std::size_t>(mi)];
                sh.dim_out = axis_output_dim(am, m);
                sh.row_ptr.resize(static_cast<std::size_t>(sh.dim_out + 1), 0);

                int slot_of_tuv[kGeneralMaxL + 1][kGeneralMaxL + 1][kGeneralMaxL + 1];
                for (int a = 0; a <= am; ++a)
                    for (int b = 0; b <= am; ++b)
                        for (int c = 0; c <= am; ++c) slot_of_tuv[a][b][c] = -1;

                for (int row = 0; row < sh.dim_out; ++row) {
                    sh.row_ptr[static_cast<std::size_t>(row)] =
                        static_cast<int>(sh.col_slot.size());
                    double acc[kGeneralMaxL + 1][kGeneralMaxL + 1][kGeneralMaxL + 1]{};
                    for (int c = 0; c < nc; ++c) {
                        double w = 0.0;
                        if (m == ShellAxisMode::xl_cartesian) {
                            w = (row == c) ? 1.0 : 0.0;
                        } else if (m == ShellAxisMode::uniform_cartesian) {
                            w = (row == c)
                                    ? ftab.corr[static_cast<std::size_t>(am)][static_cast<std::size_t>(c)]
                                    : 0.0;
                        } else if (m == ShellAxisMode::pure_standard) {
                            w = ftab.csr_std[static_cast<std::size_t>(am)].at(row, c);
                        } else {
                            w = ftab.csr_gauss[static_cast<std::size_t>(am)].at(row, c);
                        }
                        if (w == 0.0) continue;
                        const int lx = comps[static_cast<std::size_t>(c)].lx;
                        const int ly = comps[static_cast<std::size_t>(c)].ly;
                        const int lz = comps[static_cast<std::size_t>(c)].lz;
                        for (int t = lx & 1; t <= lx; t += 2) {
                            const double wt = w * e1d[lx][t];
                            for (int u = ly & 1; u <= ly; u += 2) {
                                const double wtu = wt * e1d[ly][u];
                                for (int v = lz & 1; v <= lz; v += 2) {
                                    acc[t][u][v] += wtu * e1d[lz][v];
                                }
                            }
                        }
                    }
                    for (int t = 0; t <= am; ++t) {
                        for (int u = 0; t + u <= am; ++u) {
                            for (int v = 0; t + u + v <= am; ++v) {
                                const double val = acc[t][u][v];
                                if (std::abs(val) < 1.0e-15) continue;
                                const auto sp = static_cast<unsigned char>((am + t + u + v) / 2);
                                int sl = slot_of_tuv[t][u][v];
                                if (sl < 0) {
                                    sl = static_cast<int>(sh.tuv_slots.size());
                                    slot_of_tuv[t][u][v] = sl;
                                    const unsigned int hoff =
                                        static_cast<unsigned int>(
                                            (t * (kMaxDfL + 1) + u) * (kMaxDfL + 1) + v);
                                    sh.tuv_slots.push_back({
                                        static_cast<unsigned char>(t),
                                        static_cast<unsigned char>(u),
                                        static_cast<unsigned char>(v),
                                        sp,
                                        hoff});
                                }
                                const double ksign = (((t + u + v) & 1) != 0) ? -1.0 : 1.0;
                                sh.col_slot.push_back(static_cast<unsigned short>(sl));
                                sh.bra_coef.push_back(val);
                                sh.ket_coef.push_back(ksign * val);
                            }
                        }
                    }
                }
                sh.row_ptr[static_cast<std::size_t>(sh.dim_out)] =
                    static_cast<int>(sh.col_slot.size());

                if (sh.tuv_slots.empty()) {
                    sh.min_sp = 0;
                    sh.num_sp = 1;
                } else {
                    int lo = am, hi = 0;
                    for (const auto& sl : sh.tuv_slots) {
                        lo = std::min(lo, static_cast<int>(sl.sp_idx));
                        hi = std::max(hi, static_cast<int>(sl.sp_idx));
                    }
                    sh.min_sp = lo;
                    sh.num_sp = hi - lo + 1;
                    for (auto& sl : sh.tuv_slots) {
                        sl.sp_idx = static_cast<unsigned char>(sl.sp_idx - lo);
                    }
                }
            }
        }
        return tbl;
    }();
    if (l < 0 || l > kGeneralMaxL) {
        throw std::out_of_range(
            "libaoint: single_center_hermite_shell angular momentum out of range");
    }
    return all_tables[static_cast<std::size_t>(l)][static_cast<std::size_t>(mode)];
}

namespace {

inline double pow_half_inv(double coef, double inv, int min_sp) noexcept
{
    double pref = coef * inv;
    const double h = 0.5 * inv;
    switch (min_sp) {
    case 0: return pref;
    case 1: return pref * h;
    case 2: { const double h2 = h * h; return pref * h2; }
    case 3: { const double h2 = h * h; return pref * (h2 * h); }
    case 4: { const double h2 = h * h; return pref * (h2 * h2); }
    default:
        for (int k = 0; k < min_sp; ++k) pref *= h;
        return pref;
    }
}

}  // namespace

int extract_df_primitives(
    const md_eri::Shell& sh,
    const SingleCenterHermiteShell& tab,
    double precision,
    DfPrim1c (&stk_buf)[64],
    std::vector<DfPrim1c>* scratch_buf,
    DfPrim1c*& out_ptr)
{
    out_ptr = stk_buf;
    if (sh.primitives.size() > 64u) [[unlikely]] {
        if (scratch_buf == nullptr) {
            throw std::logic_error("libaoint: missing scratch buffer for >64 DF primitives");
        }
        scratch_buf->resize(sh.primitives.size());
        out_ptr = scratch_buf->data();
    }
    const bool single_inv = (sh.primitives.size() == 1u && sh.single_prim_inv_exp > 0.0);
    int n = 0;
    for (const auto& pr : sh.primitives) {
        if (!(pr.exponent > 0.0) || std::abs(pr.coefficient) < precision) continue;
        const double inv = single_inv ? sh.single_prim_inv_exp : (1.0 / pr.exponent);
        const double half_inv = 0.5 * inv;
        auto& dst = out_ptr[n++];
        dst.exp = pr.exponent;
        dst.pref_sp0 = pow_half_inv(pr.coefficient, inv, tab.min_sp);
        dst.rel_pow[0] = 1.0;
        for (int k = 1; k < tab.num_sp; ++k) dst.rel_pow[k] = dst.rel_pow[k - 1] * half_inv;
    }
    return n;
}

}  // namespace libaoint::engine::detail_df
