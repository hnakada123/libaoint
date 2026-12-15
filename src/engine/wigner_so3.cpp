// SPDX-License-Identifier: Apache-2.0

#include "wigner_so3.hpp"

#include "axis_transform.hpp"
#include "math_tables.hpp"
#include "simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

namespace libaoint::engine {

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

struct ZyzTrig {
    double ca, sa;
    double cb, sb;
    double cg, sg;
};

// Trig-free, gimbal-lock-free ZYZ Euler cos/sin extraction for A = rot^T in SO(3).
inline ZyzTrig extract_zyz_from_rot(const double rot[3][3]) noexcept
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

    constexpr int kMaxPureDim = 2 * kMaxPureSo3L + 1;
    double T1[kMaxPureDim * kMaxPureDim];
    std::memcpy(T1, tab.J_dense[static_cast<std::size_t>(l)].data(),
                static_cast<std::size_t>(np * np) * sizeof(double));
    apply_rz_left_so3(l, np, z.cb, z.sb, T1);

    const auto& ev = tab.even_idx[static_cast<std::size_t>(l)];
    const auto& od = tab.odd_idx[static_cast<std::size_t>(l)];
    const int ne = static_cast<int>(ev.size());
    const int no = static_cast<int>(od.size());
    const double* Je = tab.J_even[static_cast<std::size_t>(l)].data();
    const double* Jo = tab.J_odd[static_cast<std::size_t>(l)].data();

    auto mul_subblock = [&](const std::vector<int>& idx_vec, int nsub, const double* Jsub) noexcept {
        for (int i = 0; i < nsub; ++i) {
            double* __restrict__ drow = D_out + idx_vec[static_cast<std::size_t>(i)] * np;
            int col = 0;
            for (; col + 4 <= np; col += 4) {
                Vec4d acc(0.0);
                for (int k = 0; k < nsub; ++k) {
                    const double jval = Jsub[k * nsub + i];
                    if (jval == 0.0) continue;
                    const double* __restrict__ srow =
                        T1 + idx_vec[static_cast<std::size_t>(k)] * np + col;
                    acc = vec4_fmadd(Vec4d(jval), Vec4d::loadu(srow), acc);
                }
                acc.storeu(drow + col);
            }
            for (; col < np; ++col) {
                double acc = 0.0;
                for (int k = 0; k < nsub; ++k) {
                    const double jval = Jsub[k * nsub + i];
                    if (jval == 0.0) continue;
                    acc += jval * T1[idx_vec[static_cast<std::size_t>(k)] * np + col];
                }
                drow[col] = acc;
            }
        }
    };
    mul_subblock(ev, ne, Je);
    mul_subblock(od, no, Jo);

    apply_rz_left_so3(l, np, z.ca, z.sa, D_out);
    apply_rz_right_so3(l, np, z.cg, z.sg, D_out);
}

}  // namespace

void rotate_pure_quartet_so3(
    const double rot[3][3],
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* __restrict__ rot_pure,
    double* __restrict__ global_acc)
{
    rotate_pure_quartet_so3_batch(rot, l_arr, modes, 1, prescale, rot_pure, global_acc);
}

void rotate_pure_quartet_so3_batch(
    const double rot[3][3],
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    int batch_count,
    double prescale,
    const double* __restrict__ rot_pure,
    double* __restrict__ global_acc)
{
    if (batch_count <= 0) return;
    const bool is_id = rotation_is_identity(rot);
    const ZyzTrig z = is_id ? ZyzTrig{1.0, 0.0, 1.0, 0.0, 1.0, 0.0}
                            : extract_zyz_from_rot(rot);

    constexpr int kMaxPureDim = 2 * kMaxPureSo3L + 1;
    alignas(32) double d_mats[4][kMaxPureDim * kMaxPureDim];
    alignas(32) double d_std_tmp[kMaxPureDim * kMaxPureDim];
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

    execute_4axis_steps_batch(steps, batch_count, prescale, rot_pure, global_acc);
}

}  // namespace libaoint::engine
