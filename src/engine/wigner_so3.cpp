// SPDX-License-Identifier: Apache-2.0

#include "wigner_so3.hpp"

#include "axis_transform.hpp"
#include "math_tables.hpp"
#include "ph_frame.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <vector>

namespace gtoint::engine {

namespace {

struct PinchonHogganTables {
    static constexpr int kMaxL = kMaxPureSo3L;
    std::array<std::vector<double>, kMaxL + 1> J_dense;
    std::array<std::vector<int>, kMaxL + 1> even_idx;
    std::array<std::vector<int>, kMaxL + 1> odd_idx;
    std::array<std::vector<double>, kMaxL + 1> J_even;
    std::array<std::vector<double>, kMaxL + 1> J_odd;
};

inline double even_dfact_so3(int n) noexcept
{
    if ((n & 1) != 0) return 0.0;
    return odd_double_factorial_d(n / 2);
}

const PinchonHogganTables& ph_wigner_tables()
{
    static const PinchonHogganTables tab = [] {
        PinchonHogganTables t;
        // A = R_x(pi/2) = [[1,0,0],[0,0,-1],[0,1,0]], rot = A^T
        const double rot_rx[3][3] = {
            {1.0,  0.0, 0.0},
            {0.0,  0.0, 1.0},
            {0.0, -1.0, 0.0},
        };
        double d_raw[FusedTransformTables::kMaxL + 1]
                    [FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart]{};
        build_d_raw_matrices(rot_rx, PinchonHogganTables::kMaxL, d_raw);

        const auto& ftab = fused_transform_tables();
        for (int l = 1; l <= PinchonHogganTables::kMaxL; ++l) {
            const int nc = ncart(l);
            const int np = 2 * l + 1;
            const auto& comps = md_eri::cartesian_components(l);
            const double norm_xl = even_dfact_so3(2 * l);

            std::vector<double> G(static_cast<std::size_t>(nc * nc), 0.0);
            for (int j = 0; j < nc; ++j) {
                for (int k = 0; k < nc; ++k) {
                    G[static_cast<std::size_t>(j * nc + k)] =
                        even_dfact_so3(comps[static_cast<std::size_t>(j)].lx +
                                       comps[static_cast<std::size_t>(k)].lx) *
                        even_dfact_so3(comps[static_cast<std::size_t>(j)].ly +
                                       comps[static_cast<std::size_t>(k)].ly) *
                        even_dfact_so3(comps[static_cast<std::size_t>(j)].lz +
                                       comps[static_cast<std::size_t>(k)].lz) / norm_xl;
                }
            }

            const auto& C = ftab.dense_std[static_cast<std::size_t>(l)];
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

            auto& J = t.J_dense[static_cast<std::size_t>(l)];
            J.assign(static_cast<std::size_t>(np * np), 0.0);
            for (int m = 0; m < np; ++m) {
                for (int mp = 0; mp < np; ++mp) {
                    double sum = 0.0;
                    for (int i = 0; i < nc; ++i) {
                        const double ci = C[static_cast<std::size_t>(m * nc + i)];
                        if (ci == 0.0) continue;
                        double inner = 0.0;
                        for (int j = 0; j < nc; ++j) {
                            inner += d_raw[l][i * nc + j] *
                                     DualC[static_cast<std::size_t>(mp * nc + j)];
                        }
                        sum += ci * inner;
                    }
                    if (std::abs(sum) < 1.0e-15) sum = 0.0;
                    J[static_cast<std::size_t>(m * np + mp)] = sum;
                }
            }

            auto& ev = t.even_idx[static_cast<std::size_t>(l)];
            auto& od = t.odd_idx[static_cast<std::size_t>(l)];
            for (int row = 0; row < np; ++row) {
                const int m = row - l;
                const bool x_odd = (m >= 0) ? ((m & 1) != 0) : (((-m) & 1) == 0);
                if (x_odd) od.push_back(row);
                else ev.push_back(row);
            }
            const int ne = static_cast<int>(ev.size());
            const int no = static_cast<int>(od.size());
            t.J_even[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(ne * ne));
            t.J_odd[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(no * no));
            for (int i = 0; i < ne; ++i) {
                for (int j = 0; j < ne; ++j) {
                    t.J_even[static_cast<std::size_t>(l)][static_cast<std::size_t>(i * ne + j)] =
                        J[static_cast<std::size_t>(ev[static_cast<std::size_t>(i)] * np +
                                                   ev[static_cast<std::size_t>(j)])];
                }
            }
            for (int i = 0; i < no; ++i) {
                for (int j = 0; j < no; ++j) {
                    t.J_odd[static_cast<std::size_t>(l)][static_cast<std::size_t>(i * no + j)] =
                        J[static_cast<std::size_t>(od[static_cast<std::size_t>(i)] * np +
                                                   od[static_cast<std::size_t>(j)])];
                }
            }
        }
        return t;
    }();
    return tab;
}

struct BraCylEntry {
    int rep_ab;
    double coef;
};

struct BraCylTable {
    int np_ab = 0;
    int n_rep_ab = 0;
    std::vector<BraCylEntry> entries;
    std::vector<int> row_ptr;
};

const BraCylTable& get_bra_cyl_table(int la, int lb, bool reduce_ab_z)
{
    constexpr int kLBase = kMaxPureSo3L + 1;
    constexpr int kCount = 2 * kLBase * kLBase;
    static std::array<BraCylTable, kCount> cache{};
    static std::array<std::once_flag, kCount> once{};
    const std::size_t idx =
        static_cast<std::size_t>(((reduce_ab_z ? 1 : 0) * kLBase + la) * kLBase + lb);
    std::call_once(once[idx], [&] {
        BraCylTable tbl;
        const CompactDirectRysPlan& plan = get_compact_direct_rys_plan(
            la, lb, 0, 0, /*ab_reduce_xy=*/true, /*cd_reduce_mode=*/0, reduce_ab_z, false);
        const int na = ncart(la), nb = ncart(lb);
        const int np_a = 2 * la + 1, np_b = 2 * lb + 1;
        const int np_ab = np_a * np_b;
        const int nRep = plan.nRepAB;
        tbl.np_ab = np_ab;
        tbl.n_rep_ab = nRep;
        tbl.row_ptr.assign(static_cast<std::size_t>(np_ab + 1), 0);

        static const double kOne = 1.0;
        const auto& ftab = fused_transform_tables();
        const double* Ca =
            (la == 0) ? &kOne : ftab.dense_std[static_cast<std::size_t>(la)].data();
        const double* Cb =
            (lb == 0) ? &kOne : ftab.dense_std[static_cast<std::size_t>(lb)].data();

        std::vector<double> row_acc(static_cast<std::size_t>(nRep), 0.0);
        for (int ma = 0; ma < np_a; ++ma) {
            for (int mb = 0; mb < np_b; ++mb) {
                const int pab = ma * np_b + mb;
                std::fill(row_acc.begin(), row_acc.end(), 0.0);
                for (int ia = 0; ia < na; ++ia) {
                    const double ca = Ca[static_cast<std::size_t>(ma * na + ia)];
                    if (ca == 0.0) continue;
                    for (int ib = 0; ib < nb; ++ib) {
                        const double cb = Cb[static_cast<std::size_t>(mb * nb + ib)];
                        if (cb == 0.0) continue;
                        const int rep = plan.rep_of_ab[static_cast<std::size_t>(ia * nb + ib)];
                        row_acc[static_cast<std::size_t>(rep)] += ca * cb;
                    }
                }
                for (int r = 0; r < nRep; ++r) {
                    const double v = row_acc[static_cast<std::size_t>(r)];
                    if (std::abs(v) > 1.0e-15) {
                        tbl.entries.push_back({r, v});
                    }
                }
                tbl.row_ptr[static_cast<std::size_t>(pab + 1)] =
                    static_cast<int>(tbl.entries.size());
            }
        }
        cache[idx] = std::move(tbl);
    });
    return cache[idx];
}

struct ZyzTrig {
    double ca, sa;
    double cb, sb;
    double cg, sg;
};

// Trig-free, gimbal-lock-free ZYZ Euler cos/sin extraction for A = rot^T in SO(3).
inline ZyzTrig extract_zyz_from_ph(const double rot[3][3]) noexcept
{
    const double a00 = rot[0][0], a01 = rot[1][0], a02 = rot[2][0];
    const double a10 = rot[0][1], a11 = rot[1][1], a12 = rot[2][1];
    const double a20 = rot[0][2], a21 = rot[1][2], a22 = rot[2][2];

    const double sb_a = std::sqrt(a02 * a02 + a12 * a12);
    const double sb_g = std::sqrt(a20 * a20 + a21 * a21);
    ZyzTrig z{};

    if (sb_a >= 1.0e-6 && sb_g >= 1.0e-6) {
        z.ca = a02 / sb_a;
        z.sa = a12 / sb_a;
        z.cg = -a20 / sb_g;
        z.sg = a21 / sb_g;
        z.sb = 0.5 * (sb_a + sb_g);
        z.cb = (std::abs(a22) <= 0.7)
                   ? a22
                   : std::copysign(std::sqrt(std::max(0.0, 1.0 - z.sb * z.sb)), a22);
        return z;
    }

    if (a22 >= 0.0) {
        const double sum_c = a00 + a11;
        const double sum_s = a10 - a01;
        const double sum_n = std::sqrt(sum_c * sum_c + sum_s * sum_s);
        const double uc = (sum_n > 0.0) ? (sum_c / sum_n) : 1.0;
        const double us = (sum_n > 0.0) ? (sum_s / sum_n) : 0.0;
        if (sb_a > 1.0e-16) {
            z.ca = a02 / sb_a;
            z.sa = a12 / sb_a;
            z.sb = 0.5 * (sb_a + sb_g);
            z.cb = std::sqrt(std::max(0.0, 1.0 - z.sb * z.sb));
        } else {
            z.ca = 1.0;
            z.sa = 0.0;
            z.sb = 0.0;
            z.cb = 1.0;
        }
        z.cg = uc * z.ca + us * z.sa;
        z.sg = us * z.ca - uc * z.sa;
    } else {
        const double dif_c = -(a00 - a11);
        const double dif_s = -(a10 + a01);
        const double dif_n = std::sqrt(dif_c * dif_c + dif_s * dif_s);
        const double dc = (dif_n > 0.0) ? (dif_c / dif_n) : 1.0;
        const double ds = (dif_n > 0.0) ? (dif_s / dif_n) : 0.0;
        if (sb_a > 1.0e-16) {
            z.ca = a02 / sb_a;
            z.sa = a12 / sb_a;
            z.sb = 0.5 * (sb_a + sb_g);
            z.cb = -std::sqrt(std::max(0.0, 1.0 - z.sb * z.sb));
        } else {
            z.ca = 1.0;
            z.sa = 0.0;
            z.sb = 0.0;
            z.cb = -1.0;
        }
        z.cg = z.ca * dc + z.sa * ds;
        z.sg = z.sa * dc - z.ca * ds;
    }
    return z;
}

inline void apply_rz_left_so3(int l, int cols, double c1, double s1, double* M) noexcept
{
    double cm = c1, sm = s1;
    for (int m = 1; m <= l; ++m) {
        double* rp = M + (l + m) * cols;
        double* rm = M + (l - m) * cols;
        for (int j = 0; j < cols; ++j) {
            const double vp = rp[j];
            const double vm = rm[j];
            rp[j] = cm * vp - sm * vm;
            rm[j] = sm * vp + cm * vm;
        }
        const double next_c = cm * c1 - sm * s1;
        const double next_s = sm * c1 + cm * s1;
        cm = next_c;
        sm = next_s;
    }
}

inline void apply_rz_right_so3(int l, int rows, double c1, double s1, double* M) noexcept
{
    const int np = 2 * l + 1;
    double cm = c1, sm = s1;
    for (int m = 1; m <= l; ++m) {
        const int cp = l + m;
        const int cm_idx = l - m;
        for (int i = 0; i < rows; ++i) {
            double* row = M + i * np;
            const double vp = row[cp];
            const double vm = row[cm_idx];
            row[cp]     =  cm * vp + sm * vm;
            row[cm_idx] = -sm * vp + cm * vm;
        }
        const double next_c = cm * c1 - sm * s1;
        const double next_s = sm * c1 + cm * s1;
        cm = next_c;
        sm = next_s;
    }
}

inline void build_wigner_d_pinchon_hoggan(const ZyzTrig& z, int l, double* D_out) noexcept
{
    if (l <= 0) {
        D_out[0] = 1.0;
        return;
    }
    const int np = 2 * l + 1;
    const auto& tab = ph_wigner_tables();

    double T1[13 * 13];
    std::memcpy(T1, tab.J_dense[static_cast<std::size_t>(l)].data(),
                static_cast<std::size_t>(np * np) * sizeof(double));
    apply_rz_left_so3(l, np, z.cb, z.sb, T1);

    const auto& ev = tab.even_idx[static_cast<std::size_t>(l)];
    const auto& od = tab.odd_idx[static_cast<std::size_t>(l)];
    const int ne = static_cast<int>(ev.size());
    const int no = static_cast<int>(od.size());
    const double* Je = tab.J_even[static_cast<std::size_t>(l)].data();
    const double* Jo = tab.J_odd[static_cast<std::size_t>(l)].data();

    for (int i = 0; i < ne; ++i) {
        double* drow = D_out + ev[static_cast<std::size_t>(i)] * np;
        std::memset(drow, 0, static_cast<std::size_t>(np) * sizeof(double));
        for (int k = 0; k < ne; ++k) {
            const double jval = Je[k * ne + i];
            if (jval == 0.0) continue;
            const double* srow = T1 + ev[static_cast<std::size_t>(k)] * np;
            for (int col = 0; col < np; ++col) drow[col] += jval * srow[col];
        }
    }
    for (int i = 0; i < no; ++i) {
        double* drow = D_out + od[static_cast<std::size_t>(i)] * np;
        std::memset(drow, 0, static_cast<std::size_t>(np) * sizeof(double));
        for (int k = 0; k < no; ++k) {
            const double jval = Jo[k * no + i];
            if (jval == 0.0) continue;
            const double* srow = T1 + od[static_cast<std::size_t>(k)] * np;
            for (int col = 0; col < np; ++col) drow[col] += jval * srow[col];
        }
    }

    apply_rz_left_so3(l, np, z.ca, z.sa, D_out);
    apply_rz_right_so3(l, np, z.cg, z.sg, D_out);
}

inline void project_axis_sparse_cart2pure(
    int l,
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner) noexcept
{
    if (l <= 0) {
        const std::size_t total = static_cast<std::size_t>(outer) * inner;
        if (src != dst) std::memcpy(dst, src, total * sizeof(double));
        return;
    }
    const int nc = ncart(l);
    const int np = 2 * l + 1;
    const auto& ftab = fused_transform_tables();
    if (inner == 1) {
        contract_axis_rect(src, dst, outer, nc, np, 1,
                           ftab.dense_std[static_cast<std::size_t>(l)].data());
        return;
    }
    const auto& sp = ftab.sparse_std[static_cast<std::size_t>(l)];
    const std::size_t in_block = static_cast<std::size_t>(nc) * inner;
    const std::size_t out_block = static_cast<std::size_t>(np) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        std::memset(db, 0, out_block * sizeof(double));
        for (const auto& e : sp) {
            const double c = e.coef;
            const double* __restrict__ srow = sb + static_cast<std::size_t>(e.col) * inner;
            double* __restrict__ drow = db + static_cast<std::size_t>(e.row) * inner;
            int idx = 0;
#if defined(__AVX2__)
            const __m256d cv = _mm256_set1_pd(c);
            for (; idx + 4 <= inner; idx += 4) {
                _mm256_storeu_pd(
                    drow + idx,
                    gtoint_mm256_fmadd_pd(cv, _mm256_loadu_pd(srow + idx),
                                          _mm256_loadu_pd(drow + idx)));
            }
#endif
            for (; idx < inner; ++idx) drow[idx] += c * srow[idx];
        }
    }
}

}  // namespace

void finalize_cyl_via_so3_wigner(
    const PhRotation& ph,
    const CompactDirectRysPlan& plan,
    bool reduce_ab_z,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* __restrict__ rep_buf,
    double* __restrict__ global_acc)
{
    const int la = plan.la, lb = plan.lb, lc = plan.lc, ld = plan.ld;
    const int nc_c = plan.nc;
    const int nCD = plan.nCD;
    const int nRepAB = plan.nRepAB;
    const int nRepCD = plan.nRepCD;
    const int np_a = 2 * la + 1, np_b = 2 * lb + 1;
    const int np_c = 2 * lc + 1, np_d = 2 * ld + 1;
    const int np_ab = np_a * np_b;
    const int np_cd = np_c * np_d;

    static thread_local std::vector<double> k1, k2, rot_pure;
    rot_pure.resize(static_cast<std::size_t>(np_ab) * np_cd);

    // 1. Project ket representatives -> ket rotated solid harmonics [nRepAB x np_cd]
    const double* ket_ptr = rep_buf;
    if (nRepCD == nCD) {
        if (lc == 0 && ld == 0) {
            ket_ptr = rep_buf;
        } else if (ld == 0) {
            k2.resize(static_cast<std::size_t>(nRepAB) * np_c);
            project_axis_sparse_cart2pure(lc, rep_buf, k2.data(), nRepAB, 1);
            ket_ptr = k2.data();
        } else if (lc == 0) {
            k2.resize(static_cast<std::size_t>(nRepAB) * np_d);
            project_axis_sparse_cart2pure(ld, rep_buf, k2.data(), nRepAB, 1);
            ket_ptr = k2.data();
        } else {
            k1.resize(static_cast<std::size_t>(nRepAB) * nc_c * np_d);
            k2.resize(static_cast<std::size_t>(nRepAB) * np_cd);
            project_axis_sparse_cart2pure(ld, rep_buf, k1.data(), nRepAB * nc_c, 1);
            project_axis_sparse_cart2pure(lc, k1.data(), k2.data(), nRepAB, np_d);
            ket_ptr = k2.data();
        }
    } else {
        k2.resize(static_cast<std::size_t>(nRepAB) * np_cd);
        double cd_cart[28 * 28];
        double cd_tmp[28 * 13];
        for (int rab = 0; rab < nRepAB; ++rab) {
            const double* srow = rep_buf + static_cast<std::size_t>(rab) * nRepCD;
            for (int cd = 0; cd < nCD; ++cd) {
                cd_cart[cd] = srow[plan.rep_of_cd[static_cast<std::size_t>(cd)]];
            }
            double* drow = k2.data() + static_cast<std::size_t>(rab) * np_cd;
            if (lc == 0 && ld == 0) {
                drow[0] = cd_cart[0];
            } else if (ld == 0) {
                project_axis_sparse_cart2pure(lc, cd_cart, drow, 1, 1);
            } else if (lc == 0) {
                project_axis_sparse_cart2pure(ld, cd_cart, drow, 1, 1);
            } else {
                project_axis_sparse_cart2pure(ld, cd_cart, cd_tmp, nc_c, 1);
                project_axis_sparse_cart2pure(lc, cd_tmp, drow, 1, np_d);
            }
        }
        ket_ptr = k2.data();
    }

    // 2. CSR-grouped Bra CYL -> (m_a, m_b) contraction into rot_pure [np_ab x np_cd]
    const BraCylTable& btab = get_bra_cyl_table(la, lb, reduce_ab_z);
    const auto& sp_bra = btab.entries;
    const auto& rptr = btab.row_ptr;
    for (int pab = 0; pab < np_ab; ++pab) {
        double* __restrict__ drow = rot_pure.data() + static_cast<std::size_t>(pab) * np_cd;
        const int b0 = rptr[static_cast<std::size_t>(pab)];
        const int b1 = rptr[static_cast<std::size_t>(pab + 1)];
        if (b0 == b1) {
            std::memset(drow, 0, static_cast<std::size_t>(np_cd) * sizeof(double));
            continue;
        }
        int idx = 0;
#if defined(__AVX2__)
        for (; idx + 16 <= np_cd; idx += 16) {
            const auto& e0 = sp_bra[static_cast<std::size_t>(b0)];
            const double* s0 = ket_ptr + static_cast<std::size_t>(e0.rep_ab) * np_cd + idx;
            const __m256d c0 = _mm256_set1_pd(e0.coef);
            __m256d a0 = _mm256_mul_pd(c0, _mm256_loadu_pd(s0));
            __m256d a1 = _mm256_mul_pd(c0, _mm256_loadu_pd(s0 + 4));
            __m256d a2 = _mm256_mul_pd(c0, _mm256_loadu_pd(s0 + 8));
            __m256d a3 = _mm256_mul_pd(c0, _mm256_loadu_pd(s0 + 12));
            for (int b = b0 + 1; b < b1; ++b) {
                const auto& e = sp_bra[static_cast<std::size_t>(b)];
                const double* s = ket_ptr + static_cast<std::size_t>(e.rep_ab) * np_cd + idx;
                const __m256d cv = _mm256_set1_pd(e.coef);
                a0 = gtoint_mm256_fmadd_pd(cv, _mm256_loadu_pd(s), a0);
                a1 = gtoint_mm256_fmadd_pd(cv, _mm256_loadu_pd(s + 4), a1);
                a2 = gtoint_mm256_fmadd_pd(cv, _mm256_loadu_pd(s + 8), a2);
                a3 = gtoint_mm256_fmadd_pd(cv, _mm256_loadu_pd(s + 12), a3);
            }
            _mm256_storeu_pd(drow + idx, a0);
            _mm256_storeu_pd(drow + idx + 4, a1);
            _mm256_storeu_pd(drow + idx + 8, a2);
            _mm256_storeu_pd(drow + idx + 12, a3);
        }
        for (; idx + 4 <= np_cd; idx += 4) {
            const auto& e0 = sp_bra[static_cast<std::size_t>(b0)];
            __m256d a0 = _mm256_mul_pd(
                _mm256_set1_pd(e0.coef),
                _mm256_loadu_pd(ket_ptr + static_cast<std::size_t>(e0.rep_ab) * np_cd + idx));
            for (int b = b0 + 1; b < b1; ++b) {
                const auto& e = sp_bra[static_cast<std::size_t>(b)];
                a0 = gtoint_mm256_fmadd_pd(
                    _mm256_set1_pd(e.coef),
                    _mm256_loadu_pd(ket_ptr + static_cast<std::size_t>(e.rep_ab) * np_cd + idx),
                    a0);
            }
            _mm256_storeu_pd(drow + idx, a0);
        }
#endif
        for (; idx < np_cd; ++idx) {
            double acc = 0.0;
            for (int b = b0; b < b1; ++b) {
                const auto& e = sp_bra[static_cast<std::size_t>(b)];
                acc += e.coef * ket_ptr[static_cast<std::size_t>(e.rep_ab) * np_cd + idx];
            }
            drow[idx] = acc;
        }
    }

    // 3. Rotate rotated solid harmonics [np_a, np_b, np_c, np_d] in SO(3) via Pinchon-Hoggan Wigner-D
    const std::array<int, 4> l_arr{la, lb, lc, ld};
    const bool is_id = ph_rotation_is_identity(ph.rot);
    const ZyzTrig z = is_id ? ZyzTrig{1.0, 0.0, 1.0, 0.0, 1.0, 0.0}
                            : extract_zyz_from_ph(ph.rot);

    alignas(32) double d_mats[4][13 * 13];
    alignas(32) double d_std_tmp[13 * 13];
    std::array<FusedAxisStep, 4> steps{};

    for (int k = 0; k < 4; ++k) {
        const int l = l_arr[static_cast<std::size_t>(k)];
        const ShellAxisMode m = modes[static_cast<std::size_t>(k)];
        const int np = 2 * l + 1;
        auto& st = steps[static_cast<std::size_t>(k)];
        st.dim_in = np;
        st.dim_out = np;
        if (l <= 0 || (is_id && m == ShellAxisMode::pure_standard)) {
            st.kind = FusedAxisStep::Kind::identity;
            continue;
        }
        st.kind = FusedAxisStep::Kind::matrix;
        bool reused = false;
        for (int prev = 0; prev < k; ++prev) {
            if (l_arr[static_cast<std::size_t>(prev)] == l &&
                modes[static_cast<std::size_t>(prev)] == m) {
                st.ptr = steps[static_cast<std::size_t>(prev)].ptr;
                reused = true;
                break;
            }
        }
        if (reused) continue;

        double* dst_m = d_mats[k];
        if (m == ShellAxisMode::pure_standard) {
            build_wigner_d_pinchon_hoggan(z, l, dst_m);
        } else {
            build_wigner_d_pinchon_hoggan(z, l, d_std_tmp);
            for (int row = 0; row < np; ++row) {
                const int grow = standard_to_gaussian_row(l, row);
                std::memcpy(dst_m + grow * np, d_std_tmp + row * np,
                            static_cast<std::size_t>(np) * sizeof(double));
            }
        }
        st.ptr = dst_m;
    }

    execute_4axis_steps(steps, prescale, rot_pure.data(), global_acc);
}

}  // namespace gtoint::engine
