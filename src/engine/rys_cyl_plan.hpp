// SPDX-License-Identifier: Apache-2.0
//
// Compact 2-shell / 4-shell Cartesian & Pople-Hehre cylindrical representative
// plans, view indexing, expansion, and SO(3) Wigner-D finalization declarations.

#pragma once

#include "engine_types.hpp"
#include "math_tables.hpp"
#include "ph_frame.hpp"
#include "rys_op_roots.hpp"

#include <array>
#include <cstddef>
#include <cstring>
#include <vector>

namespace libaoint::engine::detail {

inline constexpr int kRysMaxPairCart = ncart(kGeneralMaxL) * ncart(kGeneralMaxL);  // 2025

struct BraRepPlan {
    int la = 0, lb = 0;
    int na = 0, nb = 0, nAB = 0;
    int mmax = 0, nRepAB = 0;
    std::vector<int> rep_of_ab;
    std::vector<unsigned char> bra_y_odd;
    std::vector<unsigned short> bra_x;
    std::vector<unsigned short> bra_xsum;
    std::vector<unsigned short> bra_y;
    std::vector<unsigned short> bra_ysum;
    std::vector<unsigned short> bra_z;
};

struct KetRepPlan {
    int lc = 0, ld = 0;
    int nc = 0, nd = 0, nCD = 0;
    int nmax = 0, nRepCD = 0, nRepCD_even_y = 0;
    bool cd_y_partitioned = false;
    std::vector<int> rep_of_cd;
    std::vector<unsigned short> kx_2d;
    std::vector<unsigned short> kx_sum;
    std::vector<unsigned short> ky_2d;
    std::vector<unsigned short> ky_sum;
    std::vector<unsigned short> kz_2d;
};

const BraRepPlan& get_bra_rep_plan(int la, int lb, bool reduce_xy, bool reduce_z);
const KetRepPlan& get_ket_rep_plan(
    int lc, int ld, int cd_reduce_mode, bool reduce_z, bool ab_reduce_xy);

struct QuartetRepView {
    const BraRepPlan& bra;
    const KetRepPlan& ket;
    unsigned short ket_x_off[kRysMaxPairCart];
    unsigned short ket_y_off[kRysMaxPairCart];
    unsigned short ket_z_off[kRysMaxPairCart];

    QuartetRepView(const BraRepPlan& b, const KetRepPlan& k, bool ph_frame, bool cd_zero_x) noexcept
        : bra(b), ket(k)
    {
        const auto ab_s = static_cast<unsigned short>((b.lb + 1) * (b.la + 1));
        const auto ph_s = static_cast<unsigned short>(b.mmax + 1);
        const int nRepCD = k.nRepCD;
        if (ph_frame) {
            const unsigned short* kx = cd_zero_x ? k.kx_sum.data() : k.kx_2d.data();
            const unsigned short* ky = k.ky_sum.data();
            const unsigned short* kz = k.kz_2d.data();
            for (int r = 0; r < nRepCD; ++r) {
                ket_x_off[r] = static_cast<unsigned short>(kx[r] * ph_s);
                ket_y_off[r] = static_cast<unsigned short>(ky[r] * ph_s);
                ket_z_off[r] = static_cast<unsigned short>(kz[r] * ab_s);
            }
        } else {
            const unsigned short* kx = k.kx_2d.data();
            const unsigned short* ky = k.ky_2d.data();
            const unsigned short* kz = k.kz_2d.data();
            for (int r = 0; r < nRepCD; ++r) {
                ket_x_off[r] = static_cast<unsigned short>(kx[r] * ab_s);
                ket_y_off[r] = static_cast<unsigned short>(ky[r] * ab_s);
                ket_z_off[r] = static_cast<unsigned short>(kz[r] * ab_s);
            }
        }
    }
};

void finalize_cyl_via_so3_wigner(
    const PhRotation& ph,
    const BraRepPlan& bplan,
    const KetRepPlan& kplan,
    bool reduce_ab_z,
    int cd_reduce_mode,
    bool reduce_cd_z,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* __restrict__ rep_buf,
    DirectRysScratch& scr,
    double* __restrict__ global_acc,
    int batch_count = 1);

inline void expand_compact_rys_representatives(
    const BraRepPlan& bplan,
    const KetRepPlan& kplan,
    const double* __restrict__ rep_buf,
    double* __restrict__ full_buf) noexcept
{
    const bool cd_identity = (!kplan.cd_y_partitioned && kplan.nRepCD >= kplan.nCD);
    if (bplan.nRepAB >= bplan.nAB && cd_identity) {
        if (rep_buf != full_buf) {
            std::memcpy(full_buf, rep_buf,
                        static_cast<std::size_t>(bplan.nAB) * kplan.nCD * sizeof(double));
        }
        return;
    }
    if (cd_identity) {
        for (int ab = 0; ab < bplan.nAB; ++ab) {
            const int rab = bplan.rep_of_ab[static_cast<std::size_t>(ab)];
            std::memcpy(
                full_buf + static_cast<std::size_t>(ab) * kplan.nCD,
                rep_buf + static_cast<std::size_t>(rab) * kplan.nCD,
                static_cast<std::size_t>(kplan.nCD) * sizeof(double));
        }
        return;
    }
    for (int ab = 0; ab < bplan.nAB; ++ab) {
        const double* __restrict__ srow =
            rep_buf + static_cast<std::size_t>(bplan.rep_of_ab[static_cast<std::size_t>(ab)]) * kplan.nRepCD;
        double* __restrict__ drow = full_buf + static_cast<std::size_t>(ab) * kplan.nCD;
        for (int cd = 0; cd < kplan.nCD; ++cd) {
            drow[cd] = srow[kplan.rep_of_cd[static_cast<std::size_t>(cd)]];
        }
    }
}

}  // namespace libaoint::engine::detail
