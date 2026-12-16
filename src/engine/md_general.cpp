// SPDX-License-Identifier: Apache-2.0
//
// General-kernel two-electron shell-quartet evaluation by the McMurchie-Davidson
// scheme with compact tetrahedral Hermite recurrence, 4-ket-pair AVX2 SIMD core
// integrals, and 3-stage sum-factorization (plus 1D-factorized Gaussian overlap
// for KernelKind::delta).
// Kernel-specific core integrals G_n(rho, T) live in two_body_core.{hpp,cpp}.

#include "md_general.hpp"

#include "axis_transform.hpp"
#include "engine_scratch.hpp"
#include "hermite.hpp"
#include "math_tables.hpp"
#include "simd.hpp"
#include "two_body_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace libaoint::engine {

namespace {

constexpr int kMaxGenL = 4 * kGeneralMaxL + 2;  // 34 (covers d0/d1/d2 up to kGeneralMaxL)

using GenHermiteTables = TetrahedralHermiteTables<kMaxGenL>;

const GenHermiteTables& gen_hermite_tables()
{
    return tetrahedral_hermite_tables<kMaxGenL>();
}

struct PrimPair4c {
    double zeta;
    double scale;
    double P[3];
};

struct QuartetScratch {
    HermitePairExpansion bra, ket;
    std::vector<double> R, Rnext, Y, Y_ket, K1, B1, u_row, block;
    std::vector<double> xl_bra, xl_ket, d1_swap_out;
    std::vector<Vec4d> R_v, Rnext_v;
    std::array<std::vector<double>, 4> R_lanes;
    std::vector<PrimPair4c> delta_bra, delta_ket;
    double delta_I_ax[3][kGeneralMaxL + 1][kGeneralMaxL + 1][kGeneralMaxL + 1][kGeneralMaxL + 1];
};

QuartetScratch& quartet_scratch()
{
    return engine_scratch_slot<ScratchSlot::MdGeneral, QuartetScratch>();
}

void apply_quartet_component_corrections(int la, int lb, int lc, int ld, double* out)
{
    if (la < 2 && lb < 2 && lc < 2 && ld < 2) return;
    const double* na_p = cartesian_component_corrections(la);
    const double* nb_p = cartesian_component_corrections(lb);
    const double* nc_p = cartesian_component_corrections(lc);
    const double* nd_p = cartesian_component_corrections(ld);
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    std::size_t idx = 0;
    for (int i = 0; i < na; ++i) {
        const double ca = na_p[i];
        for (int j = 0; j < nb; ++j) {
            const double nij = ca * nb_p[j];
            for (int k = 0; k < nc; ++k) {
                const double nijk = nij * nc_p[k];
                for (int l = 0; l < nd; ++l) out[idx++] *= nijk * nd_p[l];
            }
        }
    }
}

inline double estimate_3stage_side_cost(int l1, int l2) noexcept
{
    const double n12 = static_cast<double>(ncart(l1)) * static_cast<double>(ncart(l2));
    const double lsum = static_cast<double>(l1 + l2);
    return n12 * (1.0 + 0.65 * lsum + 0.18 * lsum * lsum);
}

inline double hermite_count_approx(int l) noexcept
{
    return (l + 1.0) * (l + 2.0) * (l + 3.0) / 6.0;
}

inline void eval_general_core_scaled_scalar(
    const TwoBodyKernel& kernel, double rho, double T, double pref, int L,
    double* __restrict__ G) noexcept
{
    kernel_core_integrals(kernel, rho, T, L, G);
    double fac = pref;
    const double neg2r = -2.0 * rho;
    for (int n = 0; n <= L; ++n) {
        G[n] *= fac;
        fac *= neg2r;
    }
}

inline void eval_general_core_scaled_vec4(
    const TwoBodyKernel& kernel, Vec4d rho_v, Vec4d T_v, Vec4d pref_v, int L,
    Vec4d* __restrict__ G_v) noexcept
{
    kernel_core_integrals_phmd4(kernel, rho_v, T_v, L, G_v);
    Vec4d fac = pref_v;
    const Vec4d neg2r = Vec4d(-2.0) * rho_v;
    for (int n = 0; n <= L; ++n) {
        G_v[n] *= fac;
        fac *= neg2r;
    }
}

void ensure_hermite_r_scratch(int nh_tot, std::size_t ket_npair, QuartetScratch& scr)
{
    const auto nht = static_cast<std::size_t>(nh_tot);
    if (scr.R.size() < nht) {
        scr.R.resize(nht);
        scr.Rnext.resize(nht);
    }
    if (ket_npair >= 2 && scr.R_v.size() < nht) {
        scr.R_v.resize(nht);
        scr.Rnext_v.resize(nht);
        for (int l = 0; l < 4; ++l) scr.R_lanes[static_cast<std::size_t>(l)].resize(nht);
    }
}

void accumulate_quartet(
    const TwoBodyKernel& kernel,
    const HermitePairExpansion& bra,
    const HermitePairExpansion& ket,
    QuartetScratch& scr,
    double* out)
{
    const int la = bra.l1, lb = bra.l2;
    const int lc = ket.l1, ld = ket.l2;
    const int lab = la + lb;
    const int lcd = lc + ld;
    const int L = lab + lcd;
    const std::size_t ncd =
        static_cast<std::size_t>(ncart(lc)) * static_cast<std::size_t>(ncart(ld));

    const GenHermiteTables& H = gen_hermite_tables();
    const int nh_bra = num_tetrahedral_hermite(lab);
    const int nh_tot = num_tetrahedral_hermite(L);

    const std::size_t y_size = static_cast<std::size_t>(nh_bra) * ncd;
    if (scr.Y.size() < y_size) scr.Y.resize(y_size);
    const std::size_t k1_size = static_cast<std::size_t>(lab + 1) * (L + 1) * (L + 1);
    if (scr.K1.size() < k1_size) scr.K1.resize(k1_size);
    const std::size_t b1_size = static_cast<std::size_t>((lab + 1) * (lab + 1)) * ncd;
    if (scr.B1.size() < b1_size) scr.B1.resize(b1_size);
    if (scr.u_row.size() < ncd) scr.u_row.resize(ncd);
    ensure_hermite_r_scratch(nh_tot, ket.npair, scr);

    for (std::size_t ib = 0; ib < bra.npair; ++ib) {
        std::memset(scr.Y.data(), 0, y_size * sizeof(double));
        const double bra_pref = kTwoPi52 * bra.inv_p[ib] * bra.coef[ib];

        for_each_ket_hermite_r(
            L, bra.p[ib],
            bra.centre[3 * ib], bra.centre[3 * ib + 1], bra.centre[3 * ib + 2],
            bra_pref, ket, H, /*force_scalar=*/false,
            scr.R.data(), scr.Rnext.data(), scr.R_v.data(), scr.Rnext_v.data(), scr.R_lanes,
            [&](double rho, double T, double pref, double* G) noexcept {
                eval_general_core_scaled_scalar(kernel, rho, T, pref, L, G);
            },
            [&](Vec4d rho_v, Vec4d T_v, Vec4d pref_v, Vec4d* G_v) noexcept {
                eval_general_core_scaled_vec4(kernel, rho_v, T_v, pref_v, L, G_v);
            },
            [&](std::size_t ik, const double* R_ptr) noexcept {
                contract_hermite_ket_3stage(
                    lab, lc, ld, ncd,
                    ket.e_neg(ik, 0), ket.e_neg(ik, 1), ket.e_neg(ik, 2),
                    R_ptr, H, scr.K1.data(), scr.Y.data());
            });

        contract_hermite_bra_3stage_ext(
            la, lb, -1, ncd,
            bra.e(ib, 0), bra.e(ib, 1), bra.e(ib, 2),
            scr.Y.data(), H, scr.B1.data(), scr.u_row.data(), out);
    }
}

// Exact 1D-factorized 4-centre Gaussian overlap for KernelKind::delta:
//   (ab|delta(r12)|cd) = int phi_a(r) phi_b(r) phi_c(r) phi_d(r) d^3r.
void compute_quartet_delta_1d(
    double delta_coef, double precision,
    const md_eri::Shell& a, const md_eri::Shell& b,
    const md_eri::Shell& c, const md_eri::Shell& d,
    double* __restrict__ out)
{
    const auto ca = cca_components(a.l);
    const auto cb = cca_components(b.l);
    const auto cc = cca_components(c.l);
    const auto cd = cca_components(d.l);
    const std::size_t n_total = ca.size() * cb.size() * cc.size() * cd.size();
    std::fill_n(out, n_total, 0.0);
    if (delta_coef == 0.0) return;

    QuartetScratch& scr = quartet_scratch();
    auto build_pairs = [precision](const md_eri::Shell& s1, const md_eri::Shell& s2,
                                   std::vector<PrimPair4c>& dst) {
        dst.clear();
        const double dx = s1.center[0] - s2.center[0];
        const double dy = s1.center[1] - s2.center[1];
        const double dz = s1.center[2] - s2.center[2];
        const double ab2 = dx * dx + dy * dy + dz * dz;
        for (const auto& p1 : s1.primitives) {
            for (const auto& p2 : s2.primitives) {
                const double p = p1.exponent + p2.exponent;
                if (!(p > 0.0)) {
                    throw std::invalid_argument(
                        "libaoint: two unit shells cannot form a charge distribution");
                }
                const double inv_p = 1.0 / p;
                const double mu = p1.exponent * p2.exponent * inv_p;
                const double exp_ab = (ab2 == 0.0) ? 1.0 : fast_exp_scalar(-mu * ab2);
                const double c12 = p1.coefficient * p2.coefficient;
                if (std::abs(c12) * exp_ab < precision) continue;
                PrimPair4c pp{};
                pp.zeta = p;
                pp.scale = c12 * exp_ab;
                for (int k = 0; k < 3; ++k) {
                    const auto ks = static_cast<std::size_t>(k);
                    pp.P[k] = (p1.exponent * s1.center[ks] + p2.exponent * s2.center[ks]) * inv_p;
                }
                dst.push_back(pp);
            }
        }
    };
    build_pairs(a, b, scr.delta_bra);
    build_pairs(c, d, scr.delta_ket);
    if (scr.delta_bra.empty() || scr.delta_ket.empty()) return;

    const int la = a.l, lb = b.l, lc = c.l, ld = d.l;
    const int L = la + lb + lc + ld;
    constexpr int kD = kGeneralMaxL + 1;
    constexpr int kMaxM = 4 * kGeneralMaxL + 1;
    auto& I_ax = scr.delta_I_ax;

    auto build_axis_1d = [&](int ax, double seed, double half_inv_g, double W) {
        double M[kMaxM]{};
        M[0] = seed;
        for (int m = 2; m <= L; m += 2) {
            M[m] = static_cast<double>(m - 1) * half_inv_g * M[m - 2];
        }
        const auto axs = static_cast<std::size_t>(ax);
        const double d0 = W - a.center[axs];
        const double d1 = W - b.center[axs];
        const double d2 = W - c.center[axs];
        const double d3 = W - d.center[axs];

        double T1[kD][kMaxM];
        for (int m = 0; m <= L; ++m) T1[0][m] = M[m];
        for (int i0 = 1; i0 <= la; ++i0) {
            for (int m = 0; m <= L - i0; ++m) {
                T1[i0][m] = T1[i0 - 1][m + 1] + d0 * T1[i0 - 1][m];
            }
        }
        const int l_bcd = lb + lc + ld;
        double T2[kD][kMaxM];
        double T3[kD][kMaxM];
        double T4[kMaxM];
        for (int i0 = 0; i0 <= la; ++i0) {
            for (int m = 0; m <= l_bcd; ++m) T2[0][m] = T1[i0][m];
            for (int i1 = 1; i1 <= lb; ++i1) {
                for (int m = 0; m <= l_bcd - i1; ++m) {
                    T2[i1][m] = T2[i1 - 1][m + 1] + d1 * T2[i1 - 1][m];
                }
            }
            const int l_cd = lc + ld;
            for (int i1 = 0; i1 <= lb; ++i1) {
                for (int m = 0; m <= l_cd; ++m) T3[0][m] = T2[i1][m];
                for (int i2 = 1; i2 <= lc; ++i2) {
                    for (int m = 0; m <= l_cd - i2; ++m) {
                        T3[i2][m] = T3[i2 - 1][m + 1] + d2 * T3[i2 - 1][m];
                    }
                }
                for (int i2 = 0; i2 <= lc; ++i2) {
                    for (int m = 0; m <= ld; ++m) T4[m] = T3[i2][m];
                    I_ax[ax][i0][i1][i2][0] = T4[0];
                    for (int i3 = 1; i3 <= ld; ++i3) {
                        for (int m = 0; m <= ld - i3; ++m) {
                            T4[m] = T4[m + 1] + d3 * T4[m];
                        }
                        I_ax[ax][i0][i1][i2][i3] = T4[0];
                    }
                }
            }
        }
    };

    for (const auto& bp : scr.delta_bra) {
        for (const auto& kp : scr.delta_ket) {
            const double gamma = bp.zeta + kp.zeta;
            const double inv_g = 1.0 / gamma;
            const double rho = bp.zeta * kp.zeta * inv_g;
            const double pq0 = bp.P[0] - kp.P[0];
            const double pq1 = bp.P[1] - kp.P[1];
            const double pq2 = bp.P[2] - kp.P[2];
            const double T = rho * (pq0 * pq0 + pq1 * pq1 + pq2 * pq2);
            if (T > 90.0) continue;
            const double ratio = std::numbers::pi * inv_g;
            const double pref =
                delta_coef * bp.scale * kp.scale * fast_exp_scalar(-T) *
                ratio * std::sqrt(ratio);
            const double half_inv_g = 0.5 * inv_g;
            build_axis_1d(0, 1.0, half_inv_g, (bp.zeta * bp.P[0] + kp.zeta * kp.P[0]) * inv_g);
            build_axis_1d(1, 1.0, half_inv_g, (bp.zeta * bp.P[1] + kp.zeta * kp.P[1]) * inv_g);
            build_axis_1d(2, pref, half_inv_g, (bp.zeta * bp.P[2] + kp.zeta * kp.P[2]) * inv_g);

            std::size_t dst_idx = 0;
            for (const auto& fai : ca) {
                for (const auto& fbj : cb) {
                    const auto& ix_ab = I_ax[0][fai.lx][fbj.lx];
                    const auto& iy_ab = I_ax[1][fai.ly][fbj.ly];
                    const auto& iz_ab = I_ax[2][fai.lz][fbj.lz];
                    for (const auto& fck : cc) {
                        const double* ix_abc = ix_ab[fck.lx];
                        const double* iy_abc = iy_ab[fck.ly];
                        const double* iz_abc = iz_ab[fck.lz];
                        for (const auto& fdl : cd) {
                            out[dst_idx++] += ix_abc[fdl.lx] * iy_abc[fdl.ly] * iz_abc[fdl.lz];
                        }
                    }
                }
            }
        }
    }

    apply_quartet_component_corrections(a.l, b.l, c.l, d.l, out);
}

struct GenD1BlockReq {
    int which_shell;  // 0 or 1 within side
    int axis;         // 0, 1, or 2
    double* dst_out;
};

void accumulate_quartet_deriv1(
    const TwoBodyKernel& kernel,
    const HermitePairExpansion& bra,
    const HermitePairExpansion& ket,
    const GenD1BlockReq* bra_reqs, int n_bra_blk,
    const GenD1BlockReq* ket_reqs, int n_ket_blk,
    QuartetScratch& scr)
{
    const int la = bra.l1, lb = bra.l2;
    const int lc = ket.l1, ld = ket.l2;
    const int lab = la + lb;
    const int lcd = lc + ld;
    const int L_ext = lab + lcd + 1;
    const std::size_t nab =
        static_cast<std::size_t>(ncart(la)) * static_cast<std::size_t>(ncart(lb));
    const std::size_t ncd =
        static_cast<std::size_t>(ncart(lc)) * static_cast<std::size_t>(ncart(ld));
    const std::size_t n_cart = nab * ncd;

    const GenHermiteTables& H = gen_hermite_tables();
    const int nh_bra0 = num_tetrahedral_hermite(lab);
    const int nh_bra1 = num_tetrahedral_hermite(lab + 1);
    const int nh_tot = num_tetrahedral_hermite(L_ext);

    const std::size_t y_base_size =
        (n_bra_blk > 0) ? (static_cast<std::size_t>(nh_bra1) * ncd) : 0u;
    if (scr.Y.size() < y_base_size) scr.Y.resize(y_base_size);

    const std::size_t ket_row_w = static_cast<std::size_t>(n_ket_blk) * ncd;
    const std::size_t y_ket_size = static_cast<std::size_t>(nh_bra0) * ket_row_w;
    if (scr.Y_ket.size() < y_ket_size) scr.Y_ket.resize(y_ket_size);

    const std::size_t max_row_w = std::max(ncd, ket_row_w);
    const std::size_t k1_size = static_cast<std::size_t>(lab + 2) * (L_ext + 1) * (L_ext + 1);
    if (scr.K1.size() < k1_size) scr.K1.resize(k1_size);
    const std::size_t b1_size = static_cast<std::size_t>((lab + 2) * (lab + 2)) * max_row_w;
    if (scr.B1.size() < b1_size) scr.B1.resize(b1_size);
    if (scr.u_row.size() < max_row_w) scr.u_row.resize(max_row_w);
    ensure_hermite_r_scratch(nh_tot, ket.npair, scr);

    scr.xl_bra.assign(static_cast<std::size_t>(n_bra_blk) * n_cart, 0.0);
    scr.xl_ket.assign(nab * ket_row_w, 0.0);

    for (std::size_t ib = 0; ib < bra.npair; ++ib) {
        if (y_base_size > 0) std::memset(scr.Y.data(), 0, y_base_size * sizeof(double));
        if (y_ket_size > 0) std::memset(scr.Y_ket.data(), 0, y_ket_size * sizeof(double));
        const double bra_pref = kTwoPi52 * bra.inv_p[ib] * bra.coef[ib];

        for_each_ket_hermite_r(
            L_ext, bra.p[ib],
            bra.centre[3 * ib], bra.centre[3 * ib + 1], bra.centre[3 * ib + 2],
            bra_pref, ket, H, /*force_scalar=*/false,
            scr.R.data(), scr.Rnext.data(), scr.R_v.data(), scr.Rnext_v.data(), scr.R_lanes,
            [&](double rho, double T, double pref, double* G) noexcept {
                eval_general_core_scaled_scalar(kernel, rho, T, pref, L_ext, G);
            },
            [&](Vec4d rho_v, Vec4d T_v, Vec4d pref_v, Vec4d* G_v) noexcept {
                eval_general_core_scaled_vec4(kernel, rho_v, T_v, pref_v, L_ext, G_v);
            },
            [&](std::size_t ik, const double* R_ptr) noexcept {
                const double* kx0 = ket.e_neg(ik, 0);
                const double* ky0 = ket.e_neg(ik, 1);
                const double* kz0 = ket.e_neg(ik, 2);
                if (n_bra_blk > 0) {
                    contract_hermite_ket_3stage_ext(
                        lab + 1, lc, ld, -1, ncd, 0,
                        kx0, ky0, kz0, R_ptr, H, scr.K1.data(), scr.Y.data());
                }
                for (int kb = 0; kb < n_ket_blk; ++kb) {
                    const auto& req = ket_reqs[kb];
                    const double* kx = (req.axis == 0) ? ket.ed_neg(req.which_shell, ik, 0) : kx0;
                    const double* ky = (req.axis == 1) ? ket.ed_neg(req.which_shell, ik, 1) : ky0;
                    const double* kz = (req.axis == 2) ? ket.ed_neg(req.which_shell, ik, 2) : kz0;
                    contract_hermite_ket_3stage_ext(
                        lab, lc, ld, req.axis,
                        ket_row_w, static_cast<std::size_t>(kb) * ncd,
                        kx, ky, kz, R_ptr, H, scr.K1.data(), scr.Y_ket.data());
                }
            });

        const double* bx0 = bra.e(ib, 0);
        const double* by0 = bra.e(ib, 1);
        const double* bz0 = bra.e(ib, 2);
        for (int bb = 0; bb < n_bra_blk; ++bb) {
            const auto& req = bra_reqs[bb];
            const double* bx = (req.axis == 0) ? bra.ed(req.which_shell, ib, 0) : bx0;
            const double* by = (req.axis == 1) ? bra.ed(req.which_shell, ib, 1) : by0;
            const double* bz = (req.axis == 2) ? bra.ed(req.which_shell, ib, 2) : bz0;
            contract_hermite_bra_3stage_ext(
                la, lb, req.axis, ncd, bx, by, bz,
                scr.Y.data(), H, scr.B1.data(), scr.u_row.data(),
                scr.xl_bra.data() + static_cast<std::size_t>(bb) * n_cart);
        }
        if (n_ket_blk > 0) {
            contract_hermite_bra_3stage_ext(
                la, lb, -1, ket_row_w, bx0, by0, bz0,
                scr.Y_ket.data(), H, scr.B1.data(), scr.u_row.data(),
                scr.xl_ket.data());
        }
    }
}

}  // namespace

void compute_quartet_general(
    const TwoBodyKernel& kernel, double precision,
    const md_eri::Shell& a, const md_eri::Shell& b,
    const md_eri::Shell& c, const md_eri::Shell& d, double* out)
{
    const int lmax = std::max(std::max(a.l, b.l), std::max(c.l, d.l));
    if (lmax > kGeneralMaxL || std::min(std::min(a.l, b.l), std::min(c.l, d.l)) < 0) {
        throw am_limit_exceeded("libaoint: shell angular momentum exceeds the engine limit " +
                                std::to_string(kGeneralMaxL));
    }
    if (kernel.terms.size() == 1 && kernel.terms[0].kind == KernelKind::delta) {
        compute_quartet_delta_1d(kernel.terms[0].coef, precision, a, b, c, d, out);
        return;
    }
    const std::size_t nab =
        static_cast<std::size_t>(ncart(a.l)) * static_cast<std::size_t>(ncart(b.l));
    const std::size_t ncd =
        static_cast<std::size_t>(ncart(c.l)) * static_cast<std::size_t>(ncart(d.l));
    std::fill_n(out, nab * ncd, 0.0);

    QuartetScratch& scr = quartet_scratch();
    build_hermite_pair_expansion(
        a, b, precision, /*keep_unsigned_e=*/true, /*reject_zero_exp_sum=*/true, scr.bra);
    build_hermite_pair_expansion(
        c, d, precision, /*keep_unsigned_e=*/true, /*reject_zero_exp_sum=*/true, scr.ket);
    if (scr.bra.npair == 0 || scr.ket.npair == 0 || kernel.terms.empty()) return;

    const double kb = static_cast<double>(scr.bra.npair);
    const double kk = static_cast<double>(scr.ket.npair);
    const double nq_no = kb * ((kk >= 2.0) ? (0.45 * kk + 0.55) : kk);
    const double nq_sw = kk * ((kb >= 2.0) ? (0.45 * kb + 0.55) : kb);
    const double c_ab = estimate_3stage_side_cost(a.l, b.l);
    const double c_cd = estimate_3stage_side_cost(c.l, d.l);
    const double cost = nq_no * hermite_count_approx(a.l + b.l) * c_cd +
                        kb * c_ab * static_cast<double>(ncd);
    const double cost_swapped = nq_sw * hermite_count_approx(c.l + d.l) * c_ab +
                                kk * c_cd * static_cast<double>(nab);
    if (cost <= cost_swapped) {
        accumulate_quartet(kernel, scr.bra, scr.ket, scr, out);
    } else {
        scr.block.assign(nab * ncd, 0.0);
        accumulate_quartet(kernel, scr.ket, scr.bra, scr, scr.block.data());
        for (std::size_t ab = 0; ab < nab; ++ab) {
            for (std::size_t k = 0; k < ncd; ++k) out[ab * ncd + k] = scr.block[k * nab + ab];
        }
    }
    apply_quartet_component_corrections(a.l, b.l, c.l, d.l, out);
}

void compute_quartet_general_deriv1(
    const TwoBodyKernel& kernel,
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    const std::array<double*, 12>& out)
{
    const int la = shells[0]->l, lb = shells[1]->l, lc = shells[2]->l, ld = shells[3]->l;
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    if (lmax > kGeneralMaxL || std::min(std::min(la, lb), std::min(lc, ld)) < 0) {
        throw am_limit_exceeded("libaoint: shell angular momentum exceeds the engine limit " +
                                std::to_string(kGeneralMaxL));
    }
    for (int c = 0; c < 4; ++c) {
        if ((eval_mask & (1u << c)) == 0) continue;
        if (shells[static_cast<std::size_t>(c)]->l + 1 > kGeneralMaxL) {
            throw am_limit_exceeded(
                "libaoint: ERI derivative of angular momentum " +
                std::to_string(shells[static_cast<std::size_t>(c)]->l) +
                " requires l+1 support beyond the engine limit " +
                std::to_string(kGeneralMaxL));
        }
    }

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const std::size_t out_size = dims_size(out_dims);
    auto zero_requested = [&]() {
        for (int c = 0; c < 4; ++c) {
            if ((eval_mask & (1u << c)) == 0) continue;
            for (int ax = 0; ax < 3; ++ax) {
                double* p = out[static_cast<std::size_t>(3 * c + ax)];
                if (p != nullptr) std::fill_n(p, out_size, 0.0);
            }
        }
    };

    GenD1BlockReq ab_reqs[6]{};
    GenD1BlockReq cd_reqs[6]{};
    int n_ab_blk = 0, n_cd_blk = 0;
    bool need_d[4]{false, false, false, false};

    for (int c = 0; c < 4; ++c) {
        if ((eval_mask & (1u << c)) == 0) continue;
        if (is_unit_shell(*shells[static_cast<std::size_t>(c)])) {
            for (int ax = 0; ax < 3; ++ax) {
                double* p = out[static_cast<std::size_t>(3 * c + ax)];
                if (p != nullptr) std::fill_n(p, out_size, 0.0);
            }
            continue;
        }
        for (int ax = 0; ax < 3; ++ax) {
            double* p = out[static_cast<std::size_t>(3 * c + ax)];
            if (p == nullptr) continue;
            need_d[c] = true;
            if (c < 2) {
                ab_reqs[n_ab_blk++] = {c, ax, p};
            } else {
                cd_reqs[n_cd_blk++] = {c - 2, ax, p};
            }
        }
    }
    if (n_ab_blk == 0 && n_cd_blk == 0) return;
    if (kernel.terms.empty()) {
        zero_requested();
        return;
    }

    QuartetScratch& scr = quartet_scratch();
    build_hermite_pair_expansion(
        *shells[0], *shells[1], config.precision,
        /*keep_unsigned_e=*/true, /*reject_zero_exp_sum=*/true, scr.bra,
        need_d[0], need_d[1]);
    build_hermite_pair_expansion(
        *shells[2], *shells[3], config.precision,
        /*keep_unsigned_e=*/true, /*reject_zero_exp_sum=*/true, scr.ket,
        need_d[2], need_d[3]);
    if (scr.bra.npair == 0 || scr.ket.npair == 0) {
        zero_requested();
        return;
    }

    const std::size_t nab_cart =
        static_cast<std::size_t>(ncart(la)) * static_cast<std::size_t>(ncart(lb));
    const std::size_t ncd_cart =
        static_cast<std::size_t>(ncart(lc)) * static_cast<std::size_t>(ncart(ld));
    const double kb = static_cast<double>(scr.bra.npair);
    const double kk = static_cast<double>(scr.ket.npair);
    const double nq_no = kb * ((kk >= 2.0) ? (0.45 * kk + 0.55) : kk);
    const double nq_sw = kk * ((kb >= 2.0) ? (0.45 * kb + 0.55) : kb);
    const double c_ab = estimate_3stage_side_cost(la, lb);
    const double c_cd = estimate_3stage_side_cost(lc, ld);

    const double ket_mult_no =
        (n_ab_blk > 0 ? hermite_count_approx(la + lb + 1) : 0.0) +
        static_cast<double>(n_cd_blk) * hermite_count_approx(la + lb);
    const double ket_mult_sw =
        (n_cd_blk > 0 ? hermite_count_approx(lc + ld + 1) : 0.0) +
        static_cast<double>(n_ab_blk) * hermite_count_approx(lc + ld);
    const double cost_no =
        nq_no * ket_mult_no * c_cd +
        kb * c_ab * static_cast<double>((n_ab_blk + n_cd_blk) * ncd_cart);
    const double cost_sw =
        nq_sw * ket_mult_sw * c_ab +
        kk * c_cd * static_cast<double>((n_ab_blk + n_cd_blk) * nab_cart);

    if (cost_no <= cost_sw) {
        accumulate_quartet_deriv1(
            kernel, scr.bra, scr.ket,
            ab_reqs, n_ab_blk, cd_reqs, n_cd_blk, scr);

        const std::array<int, 4> l_arr{la, lb, lc, ld};
        const std::size_t n_cart = nab_cart * ncd_cart;
        for (int bb = 0; bb < n_ab_blk; ++bb) {
            apply_global_xl_transform_to_modes(
                l_arr, config.axis_modes, config.prescale,
                scr.xl_bra.data() + static_cast<std::size_t>(bb) * n_cart,
                ab_reqs[bb].dst_out);
        }
        if (n_cd_blk > 0) {
            if (scr.block.size() < n_cart) scr.block.resize(n_cart);
            const std::size_t ket_row_w = static_cast<std::size_t>(n_cd_blk) * ncd_cart;
            for (int kb_i = 0; kb_i < n_cd_blk; ++kb_i) {
                for (std::size_t ab = 0; ab < nab_cart; ++ab) {
                    std::memcpy(
                        scr.block.data() + ab * ncd_cart,
                        scr.xl_ket.data() + ab * ket_row_w + static_cast<std::size_t>(kb_i) * ncd_cart,
                        ncd_cart * sizeof(double));
                }
                apply_global_xl_transform_to_modes(
                    l_arr, config.axis_modes, config.prescale,
                    scr.block.data(), cd_reqs[kb_i].dst_out);
            }
        }
    } else {
        accumulate_quartet_deriv1(
            kernel, scr.ket, scr.bra,
            cd_reqs, n_cd_blk, ab_reqs, n_ab_blk, scr);

        const std::array<int, 4> l_sw{lc, ld, la, lb};
        const std::array<ShellAxisMode, 4> modes_sw{
            config.axis_modes[2], config.axis_modes[3],
            config.axis_modes[0], config.axis_modes[1],
        };
        const std::size_t out_ab =
            static_cast<std::size_t>(out_dims[0]) * static_cast<std::size_t>(out_dims[1]);
        const std::size_t out_cd =
            static_cast<std::size_t>(out_dims[2]) * static_cast<std::size_t>(out_dims[3]);
        if (scr.d1_swap_out.size() < out_size) scr.d1_swap_out.resize(out_size);
        const std::size_t n_cart = ncd_cart * nab_cart;

        auto finish_swapped = [&](const double* xl_cdab, double* final_dst) {
            apply_global_xl_transform_to_modes(
                l_sw, modes_sw, config.prescale, xl_cdab, scr.d1_swap_out.data());
            const double* __restrict__ s = scr.d1_swap_out.data();
            for (std::size_t ab = 0; ab < out_ab; ++ab) {
                double* __restrict__ drow = final_dst + ab * out_cd;
                for (std::size_t cd = 0; cd < out_cd; ++cd) {
                    drow[cd] = s[cd * out_ab + ab];
                }
            }
        };

        for (int bb = 0; bb < n_cd_blk; ++bb) {
            finish_swapped(
                scr.xl_bra.data() + static_cast<std::size_t>(bb) * n_cart,
                cd_reqs[bb].dst_out);
        }
        if (n_ab_blk > 0) {
            if (scr.block.size() < n_cart) scr.block.resize(n_cart);
            const std::size_t ket_row_w = static_cast<std::size_t>(n_ab_blk) * nab_cart;
            for (int kb_i = 0; kb_i < n_ab_blk; ++kb_i) {
                for (std::size_t cd = 0; cd < ncd_cart; ++cd) {
                    std::memcpy(
                        scr.block.data() + cd * nab_cart,
                        scr.xl_ket.data() + cd * ket_row_w + static_cast<std::size_t>(kb_i) * nab_cart,
                        nab_cart * sizeof(double));
                }
                finish_swapped(scr.block.data(), ab_reqs[kb_i].dst_out);
            }
        }
    }
}

}  // namespace libaoint::engine
