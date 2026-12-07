// SPDX-License-Identifier: Apache-2.0

// rys_eri.cpp
//
// Reference implementation of the Rys-quadrature based two-electron integral
// engine.  Supports any la, lb, lc, ld in [0, 6] (up to (ii|ii)).
//
// Method: HGP scheme.
//   1. For each Rys root alpha: build the 1D recurrence I~_lambda(n, m, t_alpha)
//      on each axis (eqs. 164-166).
//   2. Sum over alpha to get the contracted-Cartesian integrals
//      [a, 0 | c, 0] for ALL  Cartesian a with sum(a) in [0, la+lb] and ALL
//      Cartesian c with sum(c) in [0, lc+ld].  (This full ladder is needed
//      because HRR consumes lower-sum entries.)
//   3. Apply HRR (eq. 77-78) on the bra to shift to (la, lb), then on the
//      ket to shift to (lc, ld).

#include "rys_eri.hpp"
#include "rys_quad.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <algorithm>
#include <mutex>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace gtoint::engine::rys {

// ----------------------------------------------------------------------
// Cartesian table helpers
// ----------------------------------------------------------------------
namespace {
struct CartIdx { int lx, ly, lz; };

struct LowLQuartetData {
    struct OutTerm {
        unsigned char basis_pair;
        double coeff;
    };

    struct OutList {
        unsigned char n = 0;
        OutTerm term[4] = {};
    };

    int la = -1;
    int lb = -1;
    int lc = -1;
    int ld = -1;
    double AB[3] = {};
    double CD[3] = {};
    unsigned char basis_idx_x[81] = {};
    unsigned char basis_idx_y[81] = {};
    unsigned char basis_idx_z[81] = {};
    OutList out_combo[81] = {};
    unsigned char n_basis_pairs = 0;
    unsigned char nAB = 0;
    unsigned char nCD = 0;
    unsigned char dispatch = 0;
};

constexpr int kCartTableCount = (L_MAX * 2 + 1) * (L_MAX * 2 + 2) * (L_MAX * 2 + 3) / 6;

struct CartTablesData {
    std::array<CartIdx, kCartTableCount> idx{};
    std::array<int, L_MAX * 2 + 2> off{};
};

constexpr CartTablesData make_cart_tables() {
    CartTablesData data{};
    int pos = 0;
    for (int L = 0; L <= L_MAX * 2; ++L) {
        data.off[L] = pos;
        for (int lx = L; lx >= 0; --lx) {
            for (int ly = L - lx; ly >= 0; --ly) {
                const int lz = L - lx - ly;
                data.idx[pos++] = CartIdx{lx, ly, lz};
            }
        }
    }
    data.off[L_MAX * 2 + 1] = pos;
    return data;
}

constexpr CartTablesData kCartTables = make_cart_tables();
constexpr double kPiPow2p5 = 17.493418327624862846262821679871554;

// Index of (lx, ly, lz) within ncart(L).  Uses the canonical "lx desc"
// ordering (must match cart_table).
//   For sum L, the index of (lx, ly, lz) is
//     idx = sum_{x = lx+1}^{L} (L - x + 1)  +  (L - lx - ly)
//         = (L - lx)(L - lx + 1)/2  +  lz
inline int cart_index_canon(int L, int lx, int ly, int lz) {
    (void)ly;
    int t = L - lx;
    return t * (t + 1) / 2 + lz;
}
const CartIdx* cart_table(int L) {
    assert(L >= 0 && L <= L_MAX * 2);
    return kCartTables.idx.data() + kCartTables.off[L];
}
} // namespace

// ----------------------------------------------------------------------
// 1D recurrence (eqs. 164, 165, 166)
//   c00 = (P_lambda - A_lambda) + (rho t^2 / zeta) * (Q_lambda - P_lambda)
//   cp0 = (Q_lambda - C_lambda) + (rho t^2 / eta ) * (P_lambda - Q_lambda)
//   b10 = 1/(2 zeta) * (1 - rho t^2 / zeta)
//   b01 = 1/(2 eta ) * (1 - rho t^2 / eta )
//   b00 = rho t^2 / (2 zeta eta)
//
//   I~(n+1, 0) = c00 I~(n, 0) + n*b10 I~(n-1, 0)
//   I~(n,   m+1) = cp0 I~(n, m) + m*b01 I~(n, m-1) + n*b00 I~(n-1, m)
// Build I[n*(m_max+1) + m] for n=0..n_max, m=0..m_max.
// ----------------------------------------------------------------------
static void build_I_axis(int n_max, int m_max,
                          double PA, double QC, double PQ,
                          double zeta, double eta, double rho_t2,
                          double* I /* size (n_max+1)*(m_max+1) */) {
    const int M = m_max + 1;
    auto IDX = [&](int n, int m) { return n * M + m; };

    const double c00 = PA + (rho_t2 / zeta) * (-PQ);
    const double cp0 = QC + (rho_t2 / eta ) * ( PQ);
    const double b10 = 0.5 / zeta * (1.0 - rho_t2 / zeta);
    const double b01 = 0.5 / eta  * (1.0 - rho_t2 / eta );
    const double b00 = rho_t2 / (2.0 * zeta * eta);

    if (n_max <= 2 && m_max <= 2) {
        I[IDX(0, 0)] = 1.0;
        if (n_max >= 1) {
            I[IDX(1, 0)] = c00;
            if (n_max >= 2) {
                I[IDX(2, 0)] = c00 * I[IDX(1, 0)] + b10 * I[IDX(0, 0)];
            }
        }
        if (m_max >= 1) {
            I[IDX(0, 1)] = cp0 * I[IDX(0, 0)];
            if (n_max >= 1) {
                I[IDX(1, 1)] = cp0 * I[IDX(1, 0)] + b00 * I[IDX(0, 0)];
                if (n_max >= 2) {
                    I[IDX(2, 1)] = cp0 * I[IDX(2, 0)] + 2.0 * b00 * I[IDX(1, 0)];
                }
            }
            if (m_max >= 2) {
                I[IDX(0, 2)] = cp0 * I[IDX(0, 1)] + b01 * I[IDX(0, 0)];
                if (n_max >= 1) {
                    I[IDX(1, 2)] =
                        cp0 * I[IDX(1, 1)] + b01 * I[IDX(1, 0)] + b00 * I[IDX(0, 1)];
                    if (n_max >= 2) {
                        I[IDX(2, 2)] =
                            cp0 * I[IDX(2, 1)] + b01 * I[IDX(2, 0)] + 2.0 * b00 * I[IDX(1, 1)];
                    }
                }
            }
        }
        return;
    }

    I[IDX(0, 0)] = 1.0;
    if (n_max >= 1) I[IDX(1, 0)] = c00;
    for (int n = 1; n < n_max; ++n)
        I[IDX(n + 1, 0)] = c00 * I[IDX(n, 0)] + (double)n * b10 * I[IDX(n - 1, 0)];

    for (int m = 0; m < m_max; ++m) {
        for (int n = 0; n <= n_max; ++n) {
            double v = cp0 * I[IDX(n, m)];
            if (m >= 1) v += (double)m * b01 * I[IDX(n, m - 1)];
            if (n >= 1) v += (double)n * b00 * I[IDX(n - 1, m)];
            I[IDX(n, m + 1)] = v;
        }
    }
}

// ----------------------------------------------------------------------
// Thread-local workspace used by primitive_eri_impl. Keeps all scratch
// buffers alive between calls so the hot quartet loop only pays heap
// allocation cost during the first few invocations; std::vector::resize
// does not shrink, so once the buffers are big enough every subsequent
// call is allocation-free.
// ----------------------------------------------------------------------
namespace {
struct SideTerm {
    unsigned char s;
    unsigned char idx;
    double coeff;
};

struct SideTermList {
    unsigned char n = 0;
    SideTerm term[2] = {};
};

struct SideBasisState {
    unsigned char s;
    unsigned char idx;
};

struct SideComboTerm {
    unsigned char basis;
    double coeff;
};

struct SideComboList {
    unsigned char n = 0;
    SideComboTerm term[2] = {};
};

struct Workspace {
    // I~_lambda(n, m) buffers, one per axis. Flat: aidx * n_per_axis + n*(Lq+1)+m.
    std::vector<double> Ix, Iy, Iz;
    // Transposed root-major -> component-major view used by SIMD root sums:
    // axis_rt[idx * N + root]
    std::vector<double> Ix_rt, Iy_rt, Iz_rt;
    // Reduced-multiplication assembly scratch: Zw[idx * N + root] = W * Iz,
    // Pxy[pair * N + root] = Ix * Iy for each distinct (ix, iy) pair.
    std::vector<double> Zw, Pxy;

    // [sa, 0 | sc, 0] HGP ladder, flat. Stored ci-major so the subsequent
    // bra-HRR gather for a fixed ci can memcpy one contiguous ai-slab:
    //   hgp_off[sa*(Lq+1)+sc] + ci*ncart(sa) + ai
    std::vector<double> hgp;
    std::vector<int>    hgp_off;

    // After HRR on the bra side: bra_done_off[sc] + abi*ncart(sc) + ci
    std::vector<double> bra_done;
    std::vector<int>    bra_done_off;

    // HRR-only per-(ci/abi) scratch: level0_off[s] + ai
    std::vector<double> level0;
    std::vector<int>    level0_off;

    // HRR ping-pong tables. Each block: ncart(sa)*ncart(step) doubles
    // at cur/next_off[sa].
    std::vector<double> hrr_cur, hrr_next;
    std::vector<int>    hrr_cur_off, hrr_next_off;

    // Output of a single HRR call (ncart(la)*ncart(lb) or ncart(lc)*ncart(ld)).
    std::vector<double> hrr_out;
};

struct HgpPairPlan {
    std::vector<int> block_off;
    std::vector<unsigned char> ix;
    std::vector<unsigned char> iy;
    std::vector<unsigned char> iz;
    std::vector<unsigned char> ix_ci;
    std::vector<unsigned char> iy_ci;
    std::vector<unsigned char> iz_ci;
    // Reduced-multiplication (LRL-style) assembly tables for the contracted
    // ladder path: the distinct (ix, iy) index pairs occurring across the
    // ladder, and the per-component pair id in ci-major order (aligned with
    // ix_ci/iy_ci/iz_ci). Many components share the same (ix, iy), so the
    // product Ix*Iy can be formed once per pair and reused.
    std::vector<unsigned short> pair_id_ci;
    std::vector<unsigned char> pair_ix;
    std::vector<unsigned char> pair_iy;
    int n_pairs = 0;
};

struct HrrStepPlan {
    struct Block {
        int cur_same_off = 0;
        int cur_plus_off = 0;
        int next_off = 0;
        unsigned char nA = 0;
        unsigned char nB_old = 0;
        unsigned char nB_new = 0;
        std::array<unsigned char, 3> src_begin = {};
        std::array<unsigned char, 3> dst_begin = {};
        std::array<unsigned char, 3> len = {};
        std::array<std::vector<unsigned char>, 3> a_plus;
    };

    int next_size = 0;
    std::vector<Block> blocks;
};

struct HrrPlan {
    std::vector<int> init_off;
    int init_size = 0;
    int out_offset = 0;
    int out_size = 0;
    std::vector<HrrStepPlan> steps;
};

struct HrrLb1Plan {
    int nA = 0;
    std::array<std::vector<int>, 3> a_plus;
};

struct HrrLb2RowPlan {
    int lambda = 0;
    int mu = 0;
    std::vector<int> a_lam;
    std::vector<int> a_mu;
    std::vector<int> a_lam_mu;
};

struct HrrLb2Plan {
    int nA = 0;
    std::array<HrrLb2RowPlan, 6> row;
};

struct HrrLb3RowPlan {
    int lambda = 0;
    int mu = 0;
    int nu = 0;
    std::vector<unsigned char> a_lam;
    std::vector<unsigned char> a_mu;
    std::vector<unsigned char> a_nu;
    std::vector<unsigned char> a_lam_mu;
    std::vector<unsigned char> a_lam_nu;
    std::vector<unsigned char> a_mu_nu;
    std::vector<unsigned char> a_lam_mu_nu;
};

struct HrrLb3Plan {
    int nA = 0;
    std::array<HrrLb3RowPlan, 10> row;
};

#if defined(__AVX2__)
inline __m256d rys_fmadd_pd(__m256d a, __m256d b, __m256d c) noexcept
{
#if defined(__FMA__) || defined(_MSC_VER)
    return _mm256_fmadd_pd(a, b, c);
#else
    return _mm256_add_pd(_mm256_mul_pd(a, b), c);
#endif
}

inline double hsum_pd(__m256d v)
{
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d sum2 = _mm_add_pd(lo, hi);
    const __m128d sum1 = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
    return _mm_cvtsd_f64(sum1);
}

inline __m128i load_u8x4_as_i32(const unsigned char* src)
{
    unsigned int packed = 0;
    std::memcpy(&packed, src, sizeof(packed));
    return _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(packed)));
}
#endif

// Dot product over roots for the reduced-multiplication assembly:
// s = sum_a P[a] * Zw[a], with P = Ix*Iy (shared across components with the
// same (ix, iy)) and Zw = W*Iz (shared across components with the same iz).
inline double root_sum_dot(const double* __restrict__ P,
                           const double* __restrict__ Zw,
                           int N)
{
#if defined(__AVX2__)
    if (N >= 4) {
        int aidx = 0;
        __m256d acc = _mm256_setzero_pd();
        for (; aidx + 3 < N; aidx += 4) {
            acc = rys_fmadd_pd(_mm256_loadu_pd(P + aidx),
                               _mm256_loadu_pd(Zw + aidx), acc);
        }
        double s = hsum_pd(acc);
        for (; aidx < N; ++aidx) s += P[aidx] * Zw[aidx];
        return s;
    }
#endif
    double s = 0.0;
    for (int aidx = 0; aidx < N; ++aidx) s += P[aidx] * Zw[aidx];
    return s;
}

inline double root_sum_weighted_xyz_root_major(const double* W,
                                               const double* Ix,
                                               const double* Iy,
                                               const double* Iz,
                                               int idx_x,
                                               int idx_y,
                                               int idx_z,
                                               int N,
                                               int n_per_axis)
{
    double s = 0.0;
    for (int aidx = 0; aidx < N; ++aidx) {
        const std::size_t base = static_cast<std::size_t>(aidx) * n_per_axis;
        s += W[aidx] * Ix[base + idx_x] * Iy[base + idx_y] * Iz[base + idx_z];
    }
    return s;
}

inline void transpose_root_axes(const double* Ix,
                                const double* Iy,
                                const double* Iz,
                                int N,
                                int n_per_axis,
                                double* Ix_rt,
                                double* Iy_rt,
                                double* Iz_rt)
{
    for (int idx = 0; idx < n_per_axis; ++idx) {
        double* __restrict__ dst_x = Ix_rt + static_cast<std::size_t>(idx) * N;
        double* __restrict__ dst_y = Iy_rt + static_cast<std::size_t>(idx) * N;
        double* __restrict__ dst_z = Iz_rt + static_cast<std::size_t>(idx) * N;
        for (int aidx = 0; aidx < N; ++aidx) {
            const std::size_t src = static_cast<std::size_t>(aidx) * n_per_axis + idx;
            dst_x[aidx] = Ix[src];
            dst_y[aidx] = Iy[src];
            dst_z[aidx] = Iz[src];
        }
    }
}

const HgpPairPlan& get_hgp_pair_plan(int Lp, int Lq)
{
    static std::array<std::array<HgpPairPlan, L_MAX * 2 + 1>, L_MAX * 2 + 1> cache;
    static std::array<std::array<std::once_flag, L_MAX * 2 + 1>, L_MAX * 2 + 1> once{};

    HgpPairPlan& plan = cache[Lp][Lq];
    std::call_once(once[Lp][Lq], [&] {

        const int Lq1 = Lq + 1;
        const int nblock = (Lp + 1) * (Lq + 1);
        plan.block_off.resize(nblock);

        int total = 0;
        for (int sa = 0; sa <= Lp; ++sa) {
            for (int sc = 0; sc <= Lq; ++sc) {
                const int blk = sa * Lq1 + sc;
                plan.block_off[blk] = total;
                total += ncart(sa) * ncart(sc);
            }
        }
        plan.ix.resize(total);
        plan.iy.resize(total);
        plan.iz.resize(total);
        plan.ix_ci.resize(total);
        plan.iy_ci.resize(total);
        plan.iz_ci.resize(total);
        plan.pair_id_ci.resize(total);

        const int n_per_axis = (Lp + 1) * (Lq + 1);
        std::vector<int> pair_slot(
            static_cast<std::size_t>(n_per_axis) * n_per_axis, -1);

        for (int sa = 0; sa <= Lp; ++sa) {
            const CartIdx* tA = cart_table(sa);
            const int nA = ncart(sa);
            for (int sc = 0; sc <= Lq; ++sc) {
                const CartIdx* tC = cart_table(sc);
                const int nC = ncart(sc);
                const int off = plan.block_off[sa * Lq1 + sc];
                for (int ai = 0; ai < nA; ++ai) {
                    for (int ci = 0; ci < nC; ++ci) {
                        const unsigned char ix =
                            static_cast<unsigned char>(tA[ai].lx * Lq1 + tC[ci].lx);
                        const unsigned char iy =
                            static_cast<unsigned char>(tA[ai].ly * Lq1 + tC[ci].ly);
                        const unsigned char iz =
                            static_cast<unsigned char>(tA[ai].lz * Lq1 + tC[ci].lz);
                        const int idx = off + ai * nC + ci;
                        const int idx_ci = off + ci * nA + ai;
                        plan.ix[idx] = ix;
                        plan.iy[idx] = iy;
                        plan.iz[idx] = iz;
                        plan.ix_ci[idx_ci] = ix;
                        plan.iy_ci[idx_ci] = iy;
                        plan.iz_ci[idx_ci] = iz;
                        int& slot = pair_slot[static_cast<std::size_t>(ix) * n_per_axis + iy];
                        if (slot < 0) {
                            slot = plan.n_pairs++;
                            plan.pair_ix.push_back(ix);
                            plan.pair_iy.push_back(iy);
                        }
                        plan.pair_id_ci[idx_ci] = static_cast<unsigned short>(slot);
                    }
                }
            }
        }

    });
    return plan;
}

const HrrPlan& get_hrr_plan(int la, int lb)
{
    static std::array<std::array<HrrPlan, L_MAX + 1>, L_MAX + 1> cache;
    static std::array<std::array<std::once_flag, L_MAX + 1>, L_MAX + 1> once{};

    HrrPlan& plan = cache[la][lb];
    std::call_once(once[la][lb], [&] {

        const int L = la + lb;
        plan.init_off.resize(L + 1);
        int init_size = 0;
        for (int sa = 0; sa <= L; ++sa) {
            plan.init_off[sa] = init_size;
            init_size += ncart(sa);
        }
        plan.init_size = init_size;
        plan.out_size = ncart(la) * ncart(lb);
        plan.steps.reserve(lb);

        for (int k = 0; k < lb; ++k) {
        const int nB_old = ncart(k);
        const int nB_new = ncart(k + 1);
        const int sa_top = L - k - 1;

        std::vector<int> cur_off(sa_top + 2, 0);
        int cur_size = 0;
        for (int sa = 0; sa <= sa_top + 1; ++sa) {
            cur_off[sa] = cur_size;
            cur_size += ncart(sa) * nB_old;
        }

        std::vector<int> next_off(sa_top + 1, 0);
        int next_size = 0;
        for (int sa = 0; sa <= sa_top; ++sa) {
            next_off[sa] = next_size;
            next_size += ncart(sa) * nB_new;
        }

        HrrStepPlan step;
        step.next_size = next_size;
        for (int sa = 0; sa <= sa_top; ++sa) {
            HrrStepPlan::Block block;
            block.cur_same_off = cur_off[sa];
            block.cur_plus_off = cur_off[sa + 1];
            block.next_off = next_off[sa];
            const CartIdx* tA = cart_table(sa);
            const int nA = ncart(sa);
            block.nA = static_cast<unsigned char>(nA);
            block.nB_old = static_cast<unsigned char>(nB_old);
            block.nB_new = static_cast<unsigned char>(nB_new);
            block.src_begin = {
                static_cast<unsigned char>(0),
                static_cast<unsigned char>(nB_old - (k + 1)),
                static_cast<unsigned char>(nB_old - 1)
            };
            block.dst_begin = {
                static_cast<unsigned char>(0),
                static_cast<unsigned char>(nB_old),
                static_cast<unsigned char>(nB_old + (k + 1))
            };
            block.len = {
                static_cast<unsigned char>(nB_old),
                static_cast<unsigned char>(k + 1),
                static_cast<unsigned char>(1)
            };
            for (int axis = 0; axis < 3; ++axis) {
                block.a_plus[axis].resize((std::size_t)nA);
            }
            for (int ai = 0; ai < nA; ++ai) {
                const int alx = tA[ai].lx;
                const int aly = tA[ai].ly;
                const int alz = tA[ai].lz;
                for (int axis = 0; axis < 3; ++axis) {
                    block.a_plus[axis][ai] = static_cast<unsigned char>(
                        cart_index_canon(sa + 1,
                            alx + (axis == 0),
                            aly + (axis == 1),
                            alz + (axis == 2)));
                }
            }
            step.blocks.push_back(std::move(block));
        }

        if (k == lb - 1) {
            plan.out_offset = next_off[la];
        }
            plan.steps.push_back(std::move(step));
        }

    });
    return plan;
}

const HrrLb1Plan& get_hrr_lb1_plan(int la)
{
    static std::array<HrrLb1Plan, L_MAX + 1> cache;
    static std::array<std::once_flag, L_MAX + 1> once{};

    HrrLb1Plan& plan = cache[la];
    std::call_once(once[la], [&] {

        const int nA = ncart(la);
        const CartIdx* tA = cart_table(la);
        plan.nA = nA;
        for (int axis = 0; axis < 3; ++axis) {
            plan.a_plus[axis].resize((std::size_t)nA);
        }
        for (int ai = 0; ai < nA; ++ai) {
            const int alx = tA[ai].lx;
            const int aly = tA[ai].ly;
            const int alz = tA[ai].lz;
            for (int axis = 0; axis < 3; ++axis) {
                plan.a_plus[axis][ai] = cart_index_canon(
                    la + 1,
                    alx + (axis == 0),
                    aly + (axis == 1),
                    alz + (axis == 2));
            }
        }

    });
    return plan;
}

const HrrLb2Plan& get_hrr_lb2_plan(int la)
{
    static std::array<HrrLb2Plan, L_MAX + 1> cache;
    static std::array<std::once_flag, L_MAX + 1> once{};

    HrrLb2Plan& plan = cache[la];
    std::call_once(once[la], [&] {

        const int nA = ncart(la);
        const CartIdx* tA = cart_table(la);
        const CartIdx* tB = cart_table(2);
        plan.nA = nA;
        for (int bi = 0; bi < 6; ++bi) {
        int lambda;
        if      (tB[bi].lx > 0) lambda = 0;
        else if (tB[bi].ly > 0) lambda = 1;
        else                    lambda = 2;

        int bx = tB[bi].lx - (lambda == 0);
        int by = tB[bi].ly - (lambda == 1);
        int mu;
        if      (bx > 0) mu = 0;
        else if (by > 0) mu = 1;
        else             mu = 2;

        auto& row = plan.row[bi];
        row.lambda = lambda;
        row.mu = mu;
        row.a_lam.resize((std::size_t)nA);
        row.a_mu.resize((std::size_t)nA);
        row.a_lam_mu.resize((std::size_t)nA);
        for (int ai = 0; ai < nA; ++ai) {
            const int alx = tA[ai].lx;
            const int aly = tA[ai].ly;
            const int alz = tA[ai].lz;
            row.a_lam[ai] = cart_index_canon(la + 1,
                alx + (lambda == 0),
                aly + (lambda == 1),
                alz + (lambda == 2));
            row.a_mu[ai] = cart_index_canon(la + 1,
                alx + (mu == 0),
                aly + (mu == 1),
                alz + (mu == 2));
            row.a_lam_mu[ai] = cart_index_canon(la + 2,
                alx + (lambda == 0) + (mu == 0),
                aly + (lambda == 1) + (mu == 1),
                alz + (lambda == 2) + (mu == 2));
        }
        }

    });
    return plan;
}

const HrrLb3Plan& get_hrr_lb3_plan(int la)
{
    static std::array<HrrLb3Plan, L_MAX + 1> cache;
    static std::array<std::once_flag, L_MAX + 1> once{};

    HrrLb3Plan& plan = cache[la];
    std::call_once(once[la], [&] {

        const int nA = ncart(la);
        const CartIdx* tA = cart_table(la);
        const CartIdx* tB = cart_table(3);
        plan.nA = nA;
        for (int bi = 0; bi < 10; ++bi) {
        int bx = tB[bi].lx;
        int by = tB[bi].ly;
        // lx + ly + lz = 3: the steps left after x and y are along z
        int axis_seq[3];
        for (int t = 0; t < 3; ++t) {
            if      (bx > 0) { axis_seq[t] = 0; --bx; }
            else if (by > 0) { axis_seq[t] = 1; --by; }
            else             { axis_seq[t] = 2; }
        }

        auto& row = plan.row[bi];
        row.lambda = axis_seq[0];
        row.mu = axis_seq[1];
        row.nu = axis_seq[2];
        row.a_lam.resize((std::size_t)nA);
        row.a_mu.resize((std::size_t)nA);
        row.a_nu.resize((std::size_t)nA);
        row.a_lam_mu.resize((std::size_t)nA);
        row.a_lam_nu.resize((std::size_t)nA);
        row.a_mu_nu.resize((std::size_t)nA);
        row.a_lam_mu_nu.resize((std::size_t)nA);

        for (int ai = 0; ai < nA; ++ai) {
            const int alx = tA[ai].lx;
            const int aly = tA[ai].ly;
            const int alz = tA[ai].lz;
            row.a_lam[ai] = static_cast<unsigned char>(cart_index_canon(la + 1,
                alx + (row.lambda == 0),
                aly + (row.lambda == 1),
                alz + (row.lambda == 2)));
            row.a_mu[ai] = static_cast<unsigned char>(cart_index_canon(la + 1,
                alx + (row.mu == 0),
                aly + (row.mu == 1),
                alz + (row.mu == 2)));
            row.a_nu[ai] = static_cast<unsigned char>(cart_index_canon(la + 1,
                alx + (row.nu == 0),
                aly + (row.nu == 1),
                alz + (row.nu == 2)));
            row.a_lam_mu[ai] = static_cast<unsigned char>(cart_index_canon(la + 2,
                alx + (row.lambda == 0) + (row.mu == 0),
                aly + (row.lambda == 1) + (row.mu == 1),
                alz + (row.lambda == 2) + (row.mu == 2)));
            row.a_lam_nu[ai] = static_cast<unsigned char>(cart_index_canon(la + 2,
                alx + (row.lambda == 0) + (row.nu == 0),
                aly + (row.lambda == 1) + (row.nu == 1),
                alz + (row.lambda == 2) + (row.nu == 2)));
            row.a_mu_nu[ai] = static_cast<unsigned char>(cart_index_canon(la + 2,
                alx + (row.mu == 0) + (row.nu == 0),
                aly + (row.mu == 1) + (row.nu == 1),
                alz + (row.mu == 2) + (row.nu == 2)));
            row.a_lam_mu_nu[ai] = static_cast<unsigned char>(cart_index_canon(la + 3,
                alx + (row.lambda == 0) + (row.mu == 0) + (row.nu == 0),
                aly + (row.lambda == 1) + (row.mu == 1) + (row.nu == 1),
                alz + (row.lambda == 2) + (row.mu == 2) + (row.nu == 2)));
        }
        }

    });
    return plan;
}

inline int d_index_from_axes(int a_axis, int b_axis) {
    const int lx = (a_axis == 0) + (b_axis == 0);
    const int ly = (a_axis == 1) + (b_axis == 1);
    const int lz = (a_axis == 2) + (b_axis == 2);
    return cart_index_canon(2, lx, ly, lz);
}

void build_sp_side_terms(int l_left, int l_right, const double delta[3],
                         SideTermList* out) {
    if (l_right == 0) {
        if (l_left == 0) {
            out[0].n = 1;
            out[0].term[0] = SideTerm{0, 0, 1.0};
            return;
        }
        for (int i = 0; i < 3; ++i) {
            out[i].n = 1;
            out[i].term[0] = SideTerm{1, static_cast<unsigned char>(i), 1.0};
        }
        return;
    }

    if (l_left == 0) {
        for (int i = 0; i < 3; ++i) {
            out[i].n = 2;
            out[i].term[0] = SideTerm{1, static_cast<unsigned char>(i), 1.0};
            out[i].term[1] = SideTerm{0, 0, delta[i]};
        }
        return;
    }

    for (int ia = 0; ia < 3; ++ia) {
        for (int ib = 0; ib < 3; ++ib) {
            SideTermList& terms = out[ia * 3 + ib];
            terms.n = 2;
            terms.term[0] = SideTerm{
                2,
                static_cast<unsigned char>(d_index_from_axes(ia, ib)),
                1.0
            };
            terms.term[1] = SideTerm{1, static_cast<unsigned char>(ia), delta[ib]};
        }
    }
}

unsigned char get_or_add_sp_basis(SideBasisState* basis, unsigned char& n_basis,
                                  unsigned char s, unsigned char idx) {
    for (unsigned char i = 0; i < n_basis; ++i) {
        if (basis[i].s == s && basis[i].idx == idx) return i;
    }
    basis[n_basis] = SideBasisState{s, idx};
    return n_basis++;
}

void build_low_l_quartet_data(int la, int lb, int lc, int ld,
                              const double AB[3], const double CD[3],
                              LowLQuartetData& prep) {
    SideTermList bra_terms[9]{};
    SideTermList ket_terms[9]{};
    build_sp_side_terms(la, lb, AB, bra_terms);
    build_sp_side_terms(lc, ld, CD, ket_terms);

    SideBasisState bra_basis[9]{};
    SideBasisState ket_basis[9]{};
    SideComboList bra_combo[9]{};
    SideComboList ket_combo[9]{};
    unsigned char n_bra_basis = 0;
    unsigned char n_ket_basis = 0;
    const int nAB = ncart(la) * ncart(lb);
    const int nCD = ncart(lc) * ncart(ld);
    prep.nAB = static_cast<unsigned char>(nAB);
    prep.nCD = static_cast<unsigned char>(nCD);
    prep.dispatch = static_cast<unsigned char>((la + lb) * 3 + (lc + ld));
    for (int abi = 0; abi < nAB; ++abi) {
        bra_combo[abi].n = bra_terms[abi].n;
        for (int t = 0; t < bra_terms[abi].n; ++t) {
            const unsigned char basis =
                get_or_add_sp_basis(bra_basis, n_bra_basis,
                                    bra_terms[abi].term[t].s,
                                    bra_terms[abi].term[t].idx);
            bra_combo[abi].term[t] = SideComboTerm{
                basis, bra_terms[abi].term[t].coeff
            };
        }
    }
    for (int cdi = 0; cdi < nCD; ++cdi) {
        ket_combo[cdi].n = ket_terms[cdi].n;
        for (int t = 0; t < ket_terms[cdi].n; ++t) {
            const unsigned char basis =
                get_or_add_sp_basis(ket_basis, n_ket_basis,
                                    ket_terms[cdi].term[t].s,
                                    ket_terms[cdi].term[t].idx);
            ket_combo[cdi].term[t] = SideComboTerm{
                basis, ket_terms[cdi].term[t].coeff
            };
        }
    }

    prep.n_basis_pairs = static_cast<unsigned char>(n_bra_basis * n_ket_basis);
    unsigned char pair_idx = 0;
    for (unsigned char bi = 0; bi < n_bra_basis; ++bi) {
        const SideBasisState bstate = bra_basis[bi];
        const CartIdx bcart = cart_table(bstate.s)[bstate.idx];
        for (unsigned char ki = 0; ki < n_ket_basis; ++ki) {
            const SideBasisState kstate = ket_basis[ki];
            const CartIdx kcart = cart_table(kstate.s)[kstate.idx];
            prep.basis_idx_x[pair_idx] =
                static_cast<unsigned char>(bcart.lx * 3 + kcart.lx);
            prep.basis_idx_y[pair_idx] =
                static_cast<unsigned char>(bcart.ly * 3 + kcart.ly);
            prep.basis_idx_z[pair_idx] =
                static_cast<unsigned char>(bcart.lz * 3 + kcart.lz);
            ++pair_idx;
        }
    }

    for (int abi = 0; abi < nAB; ++abi) {
        const SideComboList& bcombo = bra_combo[abi];
        for (int cdi = 0; cdi < nCD; ++cdi) {
            const SideComboList& kcombo = ket_combo[cdi];
            LowLQuartetData::OutList& out = prep.out_combo[abi * nCD + cdi];
            out.n = 0;
            for (int bt = 0; bt < bcombo.n; ++bt) {
                for (int kt = 0; kt < kcombo.n; ++kt) {
                    out.term[out.n++] = LowLQuartetData::OutTerm{
                        static_cast<unsigned char>(
                            bcombo.term[bt].basis * n_ket_basis +
                            kcombo.term[kt].basis),
                        bcombo.term[bt].coeff * kcombo.term[kt].coeff
                    };
                }
            }
        }
    }

    prep.la = la; prep.lb = lb; prep.lc = lc; prep.ld = ld;
    std::memcpy(prep.AB, AB, sizeof prep.AB);
    std::memcpy(prep.CD, CD, sizeof prep.CD);
}

bool low_l_quartet_matches(const LowLQuartetData& prep,
                           int la, int lb, int lc, int ld,
                           const double AB[3], const double CD[3]) {
    return prep.la == la && prep.lb == lb && prep.lc == lc && prep.ld == ld &&
           prep.AB[0] == AB[0] && prep.AB[1] == AB[1] && prep.AB[2] == AB[2] &&
           prep.CD[0] == CD[0] && prep.CD[1] == CD[1] && prep.CD[2] == CD[2];
}

void ensure_low_l_quartet_data(int la, int lb, int lc, int ld,
                               const double AB[3], const double CD[3],
                               LowLQuartetData& prep) {
    if (low_l_quartet_matches(prep, la, lb, lc, ld, AB, CD)) return;
    build_low_l_quartet_data(la, lb, lc, ld, AB, CD, prep);
}

inline void scatter_low_l_basis_matrix(const double* basis_mat,
                                       const LowLQuartetData& prep,
                                       double* eri_out,
                                       const bool* skip_ab,
                                       bool accumulate) {
    const int nAB = prep.nAB;
    const int nCD = prep.nCD;

    for (int abi = 0; abi < nAB; ++abi) {
        if (skip_ab && skip_ab[abi]) continue;
        double* __restrict__ dst_row = eri_out + static_cast<std::size_t>(abi) * nCD;
        const LowLQuartetData::OutList* __restrict__ row_terms =
            prep.out_combo + static_cast<std::size_t>(abi) * nCD;
        for (int cdi = 0; cdi < nCD; ++cdi) {
            const LowLQuartetData::OutList& out = row_terms[cdi];
            double v = out.term[0].coeff * basis_mat[out.term[0].basis_pair];
            switch (out.n) {
                case 4:
                    v += out.term[3].coeff * basis_mat[out.term[3].basis_pair];
                    [[fallthrough]];
                case 3:
                    v += out.term[2].coeff * basis_mat[out.term[2].basis_pair];
                    [[fallthrough]];
                case 2:
                    v += out.term[1].coeff * basis_mat[out.term[1].basis_pair];
                    [[fallthrough]];
                case 1:
                    break;
                default:
                    for (int t = 1; t < out.n; ++t) {
                        v += out.term[t].coeff * basis_mat[out.term[t].basis_pair];
                    }
                    break;
            }
            if (accumulate) dst_row[cdi] += v;
            else dst_row[cdi] = v;
        }
    }
}

template <int N_MAX, int M_MAX>
inline void build_I_axis_small_ct(double PA, double QC, double PQ,
                                  double inv_zeta, double inv_eta,
                                  double rho_t2,
                                  double* I /* size 9, index n*3 + m */) {
    const double rho_t2_zeta = rho_t2 * inv_zeta;
    const double rho_t2_eta  = rho_t2 * inv_eta;
    const double c00 = PA - PQ * rho_t2_zeta;
    const double cp0 = QC + PQ * rho_t2_eta;
    const double b10 = 0.5 * inv_zeta * (1.0 - rho_t2_zeta);
    const double b01 = 0.5 * inv_eta  * (1.0 - rho_t2_eta);
    const double b00 = 0.5 * rho_t2 * inv_zeta * inv_eta;

    I[0] = 1.0;
    if constexpr (N_MAX >= 1) {
        I[3] = c00;
        if constexpr (N_MAX >= 2) I[6] = c00 * I[3] + b10;
    }
    if constexpr (M_MAX >= 1) {
        I[1] = cp0;
        if constexpr (N_MAX >= 1) {
            I[4] = cp0 * I[3] + b00;
            if constexpr (N_MAX >= 2) I[7] = cp0 * I[6] + 2.0 * b00 * I[3];
        }
        if constexpr (M_MAX >= 2) {
            I[2] = cp0 * I[1] + b01;
            if constexpr (N_MAX >= 1) {
                I[5] = cp0 * I[4] + b01 * I[3] + b00 * I[1];
                if constexpr (N_MAX >= 2) {
                    I[8] = cp0 * I[7] + b01 * I[6] + 2.0 * b00 * I[4];
                }
            }
        }
    }
}

template <int LP, int LQ>
void primitive_eri_low_l_impl_ct(const LowLQuartetData& prep,
                                 const PrimitivePairData& bra,
                                 const PrimitivePairData& ket,
                                 double scale, double* eri_out,
                                 const bool* skip_ab, bool accumulate,
                                 double omega) {
    const double zeta = bra.zeta;
    const double eta  = ket.zeta;
    double PQ[3];
    for (int k = 0; k < 3; ++k) {
        PQ[k] = bra.center[k] - ket.center[k];
    }

    const double rho = zeta * eta / (zeta + eta);
    // Range-separated (long-range, erf(omega*r12)/r12) attenuation
    // (King-Dupuis): scale the Rys argument/node by
    // theta2 = omega^2/(omega^2+rho) and the overall integral by theta.
    // omega == 0 gives theta2 == 1, i.e. the unmodified full Coulomb
    // operator, so all existing full-Coulomb callers are bit-for-bit
    // unchanged. Because theta2 depends on rho (the primitive-pair reduced
    // exponent), the attenuation must be applied per primitive-pair product,
    // which is exactly what this per-pair template kernel does.
    const double theta2 =
        (omega > 0.0) ? (omega * omega) / (omega * omega + rho) : 1.0;
    const double rho_sr = rho * theta2;
    const double T = rho_sr * (PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2]);
    const double pref = scale * 2.0 * kPiPow2p5 /
                        (zeta * eta * std::sqrt(zeta + eta))
                        * bra.exp_scale * ket.exp_scale
                        * ((omega > 0.0) ? std::sqrt(theta2) : 1.0);

    constexpr int N = (LP + LQ) / 2 + 1;
    double t2[N_RYS_MAX], W[N_RYS_MAX];
    if constexpr (N == 1) rys::roots_weights_1(T, t2, W);
    else if constexpr (N == 2) rys::roots_weights_2(T, t2, W);
    else rys::roots_weights_3(T, t2, W);

    const int nBasisPairs = prep.n_basis_pairs;
    const double inv_zeta = 1.0 / zeta;
    const double inv_eta  = 1.0 / eta;
    double basis_mat[81];
    std::fill_n(basis_mat, nBasisPairs, 0.0);
    for (int aidx = 0; aidx < N; ++aidx) {
        const double rho_t2 = rho_sr * t2[aidx];
        const double wa = pref * W[aidx];
        double Ix[9], Iy[9], Iz[9];
        build_I_axis_small_ct<LP, LQ>(bra.shift[0], ket.shift[0], PQ[0],
                                      inv_zeta, inv_eta, rho_t2, Ix);
        build_I_axis_small_ct<LP, LQ>(bra.shift[1], ket.shift[1], PQ[1],
                                      inv_zeta, inv_eta, rho_t2, Iy);
        build_I_axis_small_ct<LP, LQ>(bra.shift[2], ket.shift[2], PQ[2],
                                      inv_zeta, inv_eta, rho_t2, Iz);

        for (int pi = 0; pi < nBasisPairs; ++pi) {
            basis_mat[pi] += wa
                           * Ix[prep.basis_idx_x[pi]]
                           * Iy[prep.basis_idx_y[pi]]
                           * Iz[prep.basis_idx_z[pi]];
        }
    }

    scatter_low_l_basis_matrix(basis_mat, prep, eri_out, skip_ab, accumulate);
}

void primitive_eri_low_l_dispatch(const LowLQuartetData& prep,
                                  const PrimitivePairData& bra,
                                  const PrimitivePairData& ket,
                                  double scale, double* eri_out,
                                  const bool* skip_ab, bool accumulate,
                                  double omega = 0.0) {
    switch (prep.dispatch) {
        case 0:
            primitive_eri_low_l_impl_ct<0, 0>(
                prep, bra, ket, scale, eri_out, skip_ab, accumulate, omega);
            return;
        case 1:
            primitive_eri_low_l_impl_ct<0, 1>(
                prep, bra, ket, scale, eri_out, skip_ab, accumulate, omega);
            return;
        case 2:
            primitive_eri_low_l_impl_ct<0, 2>(
                prep, bra, ket, scale, eri_out, skip_ab, accumulate, omega);
            return;
        case 3:
            primitive_eri_low_l_impl_ct<1, 0>(
                prep, bra, ket, scale, eri_out, skip_ab, accumulate, omega);
            return;
        case 4:
            primitive_eri_low_l_impl_ct<1, 1>(
                prep, bra, ket, scale, eri_out, skip_ab, accumulate, omega);
            return;
        case 5:
            primitive_eri_low_l_impl_ct<1, 2>(
                prep, bra, ket, scale, eri_out, skip_ab, accumulate, omega);
            return;
        case 6:
            primitive_eri_low_l_impl_ct<2, 0>(
                prep, bra, ket, scale, eri_out, skip_ab, accumulate, omega);
            return;
        case 7:
            primitive_eri_low_l_impl_ct<2, 1>(
                prep, bra, ket, scale, eri_out, skip_ab, accumulate, omega);
            return;
        case 8:
            primitive_eri_low_l_impl_ct<2, 2>(
                prep, bra, ket, scale, eri_out, skip_ab, accumulate, omega);
            return;
        default:
            assert(false && "invalid low-L Rys dispatch");
            return;
    }
}
} // namespace

// ----------------------------------------------------------------------
// HRR for a single side (bra or ket).  Flat-buffer workspace variant.
//
//   level0[sa] (flat: level0_arr + level0_off[sa]) holds ncart(sa) doubles
//              for a Cartesian index in cart_table(sa). This is the
//              "(a, 0)" ladder at the start of the HRR.
//   out        -- ncart(la) * ncart(lb) doubles (a major, b minor).
//
// Ping-pongs ws.hrr_cur and ws.hrr_next so no heap traffic is incurred
// after the first call grows the buffers.
// ----------------------------------------------------------------------
namespace {
void hrr_one_side_ws(int la, int lb, const double AB[3],
                     const double* level0_arr, const int* level0_off,
                     double* out, Workspace& ws)
{
    if (lb == 0) {
        const int nA = ncart(la);
        const double* src = level0_arr + level0_off[la];
        std::memcpy(out, src, sizeof(double) * (std::size_t)nA);
        return;
    }
    if (lb == 1) {
        constexpr int kMaxCart = ncart(L_MAX);
        const HrrLb1Plan& plan = get_hrr_lb1_plan(la);
        const int nA = plan.nA;
        const double* __restrict__ lvl_la = level0_arr + level0_off[la];
        const double* __restrict__ lvl_lap1 = level0_arr + level0_off[la + 1];
        alignas(32) double tmp[3 * kMaxCart];
        for (int axis = 0; axis < 3; ++axis) {
            const int* __restrict__ a_plus = plan.a_plus[axis].data();
            double* __restrict__ row = tmp + axis * kMaxCart;
#if defined(__AVX2__)
            if (nA >= 4) {
                const __m256d abv = _mm256_set1_pd(AB[axis]);
                int ai = 0;
                for (; ai + 3 < nA; ai += 4) {
                    const __m128i idx =
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_plus + ai));
                    const __m256d plus = _mm256_i32gather_pd(lvl_lap1, idx, 8);
                    const __m256d same = _mm256_loadu_pd(lvl_la + ai);
                    _mm256_storeu_pd(row + ai, rys_fmadd_pd(abv, same, plus));
                }
                for (; ai < nA; ++ai) row[ai] = lvl_lap1[a_plus[ai]] + AB[axis] * lvl_la[ai];
            } else
#endif
            {
                for (int ai = 0; ai < nA; ++ai) row[ai] = lvl_lap1[a_plus[ai]] + AB[axis] * lvl_la[ai];
            }
        }
        for (int ai = 0; ai < nA; ++ai) {
            for (int bi = 0; bi < 3; ++bi) {
                out[ai * 3 + bi] = tmp[bi * kMaxCart + ai];
            }
        }
        return;
    }
    if (lb == 2) {
        constexpr int kMaxCart = ncart(L_MAX);
        const HrrLb2Plan& plan = get_hrr_lb2_plan(la);
        const int nA = plan.nA;
        const double* __restrict__ lvl_la = level0_arr + level0_off[la];
        const double* __restrict__ lvl_lap1 = level0_arr + level0_off[la + 1];
        const double* __restrict__ lvl_lap2 = level0_arr + level0_off[la + 2];
        alignas(32) double tmp[6 * kMaxCart];
        for (int bi = 0; bi < 6; ++bi) {
            const auto& row_plan = plan.row[bi];
            const int* __restrict__ a_lam = row_plan.a_lam.data();
            const int* __restrict__ a_mu = row_plan.a_mu.data();
            const int* __restrict__ a_lam_mu = row_plan.a_lam_mu.data();
            const double ab_lam = AB[row_plan.lambda];
            const double ab_mu = AB[row_plan.mu];
            double* __restrict__ row = tmp + bi * kMaxCart;
#if defined(__AVX2__)
            if (nA >= 4) {
                const __m256d ab_lam_v = _mm256_set1_pd(ab_lam);
                const __m256d ab_mu_v = _mm256_set1_pd(ab_mu);
                const __m256d ab_lam_mu_v = _mm256_set1_pd(ab_lam * ab_mu);
                int ai = 0;
                for (; ai + 3 < nA; ai += 4) {
                    const __m128i idx_lam =
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_lam + ai));
                    const __m128i idx_mu =
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_mu + ai));
                    const __m128i idx_lam_mu =
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_lam_mu + ai));
                    __m256d acc = _mm256_i32gather_pd(lvl_lap2, idx_lam_mu, 8);
                    acc = rys_fmadd_pd(
                        ab_mu_v,
                        _mm256_i32gather_pd(lvl_lap1, idx_lam, 8),
                        acc);
                    acc = rys_fmadd_pd(
                        ab_lam_v,
                        _mm256_i32gather_pd(lvl_lap1, idx_mu, 8),
                        acc);
                    acc = rys_fmadd_pd(
                        ab_lam_mu_v,
                        _mm256_loadu_pd(lvl_la + ai),
                        acc);
                    _mm256_storeu_pd(row + ai, acc);
                }
                for (; ai < nA; ++ai) {
                    row[ai] =
                        lvl_lap2[a_lam_mu[ai]]
                      + ab_mu * lvl_lap1[a_lam[ai]]
                      + ab_lam * lvl_lap1[a_mu[ai]]
                      + (ab_lam * ab_mu) * lvl_la[ai];
                }
            } else
#endif
            {
                for (int ai = 0; ai < nA; ++ai) {
                    row[ai] =
                        lvl_lap2[a_lam_mu[ai]]
                      + ab_mu * lvl_lap1[a_lam[ai]]
                      + ab_lam * lvl_lap1[a_mu[ai]]
                      + (ab_lam * ab_mu) * lvl_la[ai];
                }
            }
        }
        for (int ai = 0; ai < nA; ++ai) {
            for (int bi = 0; bi < 6; ++bi) {
                out[ai * 6 + bi] = tmp[bi * kMaxCart + ai];
            }
        }
        return;
    }
    if (lb == 3) {
        constexpr int kMaxCart = ncart(L_MAX);
        const HrrLb3Plan& plan = get_hrr_lb3_plan(la);
        const int nA = plan.nA;
        const double* __restrict__ lvl_la = level0_arr + level0_off[la];
        const double* __restrict__ lvl_lap1 = level0_arr + level0_off[la + 1];
        const double* __restrict__ lvl_lap2 = level0_arr + level0_off[la + 2];
        const double* __restrict__ lvl_lap3 = level0_arr + level0_off[la + 3];
        alignas(32) double tmp[10 * kMaxCart];
        for (int bi = 0; bi < 10; ++bi) {
            const auto& row_plan = plan.row[bi];
            const unsigned char* __restrict__ a_lam = row_plan.a_lam.data();
            const unsigned char* __restrict__ a_mu = row_plan.a_mu.data();
            const unsigned char* __restrict__ a_nu = row_plan.a_nu.data();
            const unsigned char* __restrict__ a_lam_mu = row_plan.a_lam_mu.data();
            const unsigned char* __restrict__ a_lam_nu = row_plan.a_lam_nu.data();
            const unsigned char* __restrict__ a_mu_nu = row_plan.a_mu_nu.data();
            const unsigned char* __restrict__ a_lam_mu_nu = row_plan.a_lam_mu_nu.data();
            const double ab_lam = AB[row_plan.lambda];
            const double ab_mu = AB[row_plan.mu];
            const double ab_nu = AB[row_plan.nu];
            double* __restrict__ row = tmp + bi * kMaxCart;
#if defined(__AVX2__)
            if (nA >= 4) {
                const __m256d ab_nu_v = _mm256_set1_pd(ab_nu);
                const __m256d ab_mu_v = _mm256_set1_pd(ab_mu);
                const __m256d ab_lam_v = _mm256_set1_pd(ab_lam);
                const __m256d ab_mu_nu_v = _mm256_set1_pd(ab_mu * ab_nu);
                const __m256d ab_lam_nu_v = _mm256_set1_pd(ab_lam * ab_nu);
                const __m256d ab_lam_mu_v = _mm256_set1_pd(ab_lam * ab_mu);
                const __m256d ab_lam_mu_nu_v = _mm256_set1_pd(ab_lam * ab_mu * ab_nu);
                int ai = 0;
                for (; ai + 3 < nA; ai += 4) {
                    const __m128i idx_lam = load_u8x4_as_i32(a_lam + ai);
                    const __m128i idx_mu = load_u8x4_as_i32(a_mu + ai);
                    const __m128i idx_nu = load_u8x4_as_i32(a_nu + ai);
                    const __m128i idx_lam_mu = load_u8x4_as_i32(a_lam_mu + ai);
                    const __m128i idx_lam_nu = load_u8x4_as_i32(a_lam_nu + ai);
                    const __m128i idx_mu_nu = load_u8x4_as_i32(a_mu_nu + ai);
                    const __m128i idx_lam_mu_nu = load_u8x4_as_i32(a_lam_mu_nu + ai);
                    __m256d acc = _mm256_i32gather_pd(lvl_lap3, idx_lam_mu_nu, 8);
                    acc = rys_fmadd_pd(
                        ab_nu_v,
                        _mm256_i32gather_pd(lvl_lap2, idx_lam_mu, 8),
                        acc);
                    acc = rys_fmadd_pd(
                        ab_mu_v,
                        _mm256_i32gather_pd(lvl_lap2, idx_lam_nu, 8),
                        acc);
                    acc = rys_fmadd_pd(
                        ab_lam_v,
                        _mm256_i32gather_pd(lvl_lap2, idx_mu_nu, 8),
                        acc);
                    acc = rys_fmadd_pd(
                        ab_mu_nu_v,
                        _mm256_i32gather_pd(lvl_lap1, idx_lam, 8),
                        acc);
                    acc = rys_fmadd_pd(
                        ab_lam_nu_v,
                        _mm256_i32gather_pd(lvl_lap1, idx_mu, 8),
                        acc);
                    acc = rys_fmadd_pd(
                        ab_lam_mu_v,
                        _mm256_i32gather_pd(lvl_lap1, idx_nu, 8),
                        acc);
                    acc = rys_fmadd_pd(
                        ab_lam_mu_nu_v,
                        _mm256_loadu_pd(lvl_la + ai),
                        acc);
                    _mm256_storeu_pd(row + ai, acc);
                }
                for (; ai < nA; ++ai) {
                    row[ai] =
                        lvl_lap3[a_lam_mu_nu[ai]]
                      + ab_nu * lvl_lap2[a_lam_mu[ai]]
                      + ab_mu * lvl_lap2[a_lam_nu[ai]]
                      + ab_lam * lvl_lap2[a_mu_nu[ai]]
                      + (ab_mu * ab_nu) * lvl_lap1[a_lam[ai]]
                      + (ab_lam * ab_nu) * lvl_lap1[a_mu[ai]]
                      + (ab_lam * ab_mu) * lvl_lap1[a_nu[ai]]
                      + (ab_lam * ab_mu * ab_nu) * lvl_la[ai];
                }
            } else
#endif
            {
                for (int ai = 0; ai < nA; ++ai) {
                    row[ai] =
                        lvl_lap3[a_lam_mu_nu[ai]]
                      + ab_nu * lvl_lap2[a_lam_mu[ai]]
                      + ab_mu * lvl_lap2[a_lam_nu[ai]]
                      + ab_lam * lvl_lap2[a_mu_nu[ai]]
                      + (ab_mu * ab_nu) * lvl_lap1[a_lam[ai]]
                      + (ab_lam * ab_nu) * lvl_lap1[a_mu[ai]]
                      + (ab_lam * ab_mu) * lvl_lap1[a_nu[ai]]
                      + (ab_lam * ab_mu * ab_nu) * lvl_la[ai];
                }
            }
        }
        for (int ai = 0; ai < nA; ++ai) {
            for (int bi = 0; bi < 10; ++bi) {
                out[ai * 10 + bi] = tmp[bi * kMaxCart + ai];
            }
        }
        return;
    }
    const HrrPlan& plan = get_hrr_plan(la, lb);
    const int L = la + lb;
    if ((int)ws.hrr_cur.size() < plan.init_size) {
        ws.hrr_cur.resize((std::size_t)plan.init_size);
    }
    for (int sa = 0; sa <= L; ++sa) {
        const int nA = ncart(sa);
        const double* src = level0_arr + level0_off[sa];
        double* dst = ws.hrr_cur.data() + plan.init_off[sa];
        std::memcpy(dst, src, sizeof(double) * (std::size_t)nA);
    }

    const double ab0 = AB[0];
    const double ab1 = AB[1];
    const double ab2 = AB[2];
    for (const auto& step : plan.steps) {
        if ((int)ws.hrr_next.size() < step.next_size) {
            ws.hrr_next.resize((std::size_t)step.next_size);
        }
        const double* __restrict__ cur = ws.hrr_cur.data();
        double* __restrict__ next = ws.hrr_next.data();
        for (const auto& block : step.blocks) {
            const int nA = block.nA;
            const int nB_old = block.nB_old;
            const int nB_new = block.nB_new;
            const double* __restrict__ cur_same = cur + block.cur_same_off;
            const double* __restrict__ cur_plus = cur + block.cur_plus_off;
            double* __restrict__ next_block = next + block.next_off;

            for (int ai = 0; ai < nA; ++ai) {
                const double* __restrict__ same_row =
                    cur_same + static_cast<std::size_t>(ai) * nB_old;
                double* __restrict__ next_row =
                    next_block + static_cast<std::size_t>(ai) * nB_new;

                {
                    const int len = block.len[0];
                    const double* __restrict__ plus_row =
                        cur_plus + static_cast<std::size_t>(ai) * nB_old;
                    const double* __restrict__ same_bucket = same_row;
                    double* __restrict__ dst = next_row;
#if defined(__AVX2__)
                    if (len >= 4) {
                        const __m256d abv = _mm256_set1_pd(ab0);
                        int bi = 0;
                        for (; bi + 3 < len; bi += 4) {
                            const __m256d plus = _mm256_loadu_pd(plus_row + bi);
                            const __m256d same = _mm256_loadu_pd(same_bucket + bi);
                            _mm256_storeu_pd(dst + bi, rys_fmadd_pd(abv, same, plus));
                        }
                        for (; bi < len; ++bi) dst[bi] = plus_row[bi] + ab0 * same_bucket[bi];
                    } else
#endif
                    {
                        for (int bi = 0; bi < len; ++bi) dst[bi] = plus_row[bi] + ab0 * same_bucket[bi];
                    }
                }

                for (int axis = 1; axis < 3; ++axis) {
                    const int len = block.len[axis];
                    const double ab = (axis == 1) ? ab1 : ab2;
                    const int ai_p = block.a_plus[axis][ai];
                    const double* __restrict__ plus_row =
                        cur_plus + static_cast<std::size_t>(ai_p) * nB_old + block.src_begin[axis];
                    const double* __restrict__ same_bucket =
                        same_row + block.src_begin[axis];
                    double* __restrict__ dst =
                        next_row + block.dst_begin[axis];
                    for (int bi = 0; bi < len; ++bi) dst[bi] = plus_row[bi] + ab * same_bucket[bi];
                }
            }
        }
        std::swap(ws.hrr_cur, ws.hrr_next);
    }

    const double* src = ws.hrr_cur.data() + plan.out_offset;
    std::memcpy(out, src, sizeof(double) * (std::size_t)plan.out_size);
}
} // namespace

void contracted_eri_pair_hrr(int la, int lb,
                             const PrimitivePairContraction* bra_pairs,
                             int n_bra_pairs,
                             int lc, int ld,
                             const PrimitivePairContraction* ket_pairs,
                             int n_ket_pairs,
                             const double AB[3], const double CD[3],
                             double* eri_out,
                             double omega) {
    static thread_local Workspace ws;

    assert(la >= 0 && la <= L_MAX);
    assert(lb >= 0 && lb <= L_MAX);
    assert(lc >= 0 && lc <= L_MAX);
    assert(ld >= 0 && ld <= L_MAX);

    const int nA = ncart(la), nB = ncart(lb);
    const int nC = ncart(lc), nD = ncart(ld);
    const int nAB = nA * nB;
    const int nCD = nC * nD;
    const std::size_t total =
        static_cast<std::size_t>(nAB) * static_cast<std::size_t>(nCD);
    std::fill(eri_out, eri_out + total, 0.0);
    if (n_bra_pairs <= 0 || n_ket_pairs <= 0) return;

    // Low-L (all shells s/p) reduced-multiplication fast path. The generic HGP
    // ladder + HRR machinery below is a liability at low total angular momentum
    // (Lindh-Ryu-Liu, JCP 95, 5889 (1991)): for (ss|ss)..(pp|pp) the
    // factorization overhead dominates. Route these quartets to the specialized
    // per-pair template kernel instead, which folds the s/p HRR into a compact
    // contracted scatter and skips the redundant unit 2D-integral products.
    // In gtoint this path is taken by erf_coulomb / erfc_coulomb (omega != 0,
    // every quartet goes through Rys+HRR); theta2 attenuation is threaded
    // through so attenuated low-L quartets are handled here too.
    // Setting this to false falls back to the generic HGP+HRR assembly below
    // (useful only for A/B diagnostics).
    constexpr bool low_l_template_enabled = true;
    if (low_l_template_enabled &&
        la <= 1 && lb <= 1 && lc <= 1 && ld <= 1) {
        static thread_local LowLQuartetData low_l_prep;
        ensure_low_l_quartet_data(la, lb, lc, ld, AB, CD, low_l_prep);
        for (int ibp = 0; ibp < n_bra_pairs; ++ibp) {
            const auto& bp = bra_pairs[ibp];
            if (bp.coef == 0.0) continue;
            for (int ikp = 0; ikp < n_ket_pairs; ++ikp) {
                const auto& kp = ket_pairs[ikp];
                const double scale = bp.coef * kp.coef;
                if (scale == 0.0) continue;
                primitive_eri_low_l_dispatch(low_l_prep, bp.pair, kp.pair,
                                             scale, eri_out,
                                             /*skip_ab=*/nullptr,
                                             /*accumulate=*/true, omega);
            }
        }
        return;
    }

    const int Lp = la + lb;
    const int Lq = lc + ld;
    const int L_tot = Lp + Lq;
    int N = L_tot / 2 + 1;
    if (N < 1) N = 1;
    if (N > N_RYS_MAX) N = N_RYS_MAX;

    const int Lq1 = Lq + 1;
    const HgpPairPlan& hgp_plan = get_hgp_pair_plan(Lp, Lq);

    const int hgp_off_size = (Lp + 1) * (Lq + 1);
    if ((int)ws.hgp_off.size() < hgp_off_size) ws.hgp_off.resize(hgp_off_size);
    int hgp_total = 0;
    for (int sa = 0; sa <= Lp; ++sa) {
        const int nA_sa = ncart(sa);
        for (int sc = 0; sc <= Lq; ++sc) {
            ws.hgp_off[sa * Lq1 + sc] = hgp_total;
            hgp_total += nA_sa * ncart(sc);
        }
    }
    if ((int)ws.hgp.size() < hgp_total) ws.hgp.resize((std::size_t)hgp_total);
    std::fill(ws.hgp.begin(), ws.hgp.begin() + hgp_total, 0.0);

    const int n_per_axis = (Lp + 1) * (Lq + 1);
    const std::size_t I_size = static_cast<std::size_t>(N) * n_per_axis;
    if (ws.Ix.size() < I_size) ws.Ix.resize(I_size);
    if (ws.Iy.size() < I_size) ws.Iy.resize(I_size);
    if (ws.Iz.size() < I_size) ws.Iz.resize(I_size);

    constexpr int kRootSumSimdHgpThreshold = 64;
    const bool use_simd_root_sum =
        (N >= 4 && ncart(Lp) * ncart(Lq) >= kRootSumSimdHgpThreshold);
    // Reduced-multiplication assembly (LRL-style): fold W into Iz once and
    // form Ix*Iy once per distinct (ix, iy) pair, so each ladder component
    // is a single dot product over roots instead of a triple product.
    // Same gating as the SIMD root sum (that is where it was benchmarked:
    // ladder stage 1.35-1.39x on (dd|dd), 1.57-1.61x on (ff|ff)); the
    // reassociation changes results by <= 1-2 ulp relative to the direct
    // W*x*y*z sum. Setting this to false restores the direct assembly.
    constexpr bool xy_reuse_enabled = true;
    const bool use_reuse_assembly = use_simd_root_sum && xy_reuse_enabled;
    if (use_simd_root_sum) {
        if (ws.Ix_rt.size() < I_size) ws.Ix_rt.resize(I_size);
        if (ws.Iy_rt.size() < I_size) ws.Iy_rt.resize(I_size);
        if (ws.Iz_rt.size() < I_size) ws.Iz_rt.resize(I_size);
    }
    if (use_reuse_assembly) {
        const std::size_t P_size =
            static_cast<std::size_t>(hgp_plan.n_pairs) * N;
        if (ws.Zw.size() < I_size) ws.Zw.resize(I_size);
        if (ws.Pxy.size() < P_size) ws.Pxy.resize(P_size);
    }

    double t2[N_RYS_MAX], W[N_RYS_MAX];
    for (int ibp = 0; ibp < n_bra_pairs; ++ibp) {
        const auto& bp = bra_pairs[ibp];
        if (bp.coef == 0.0) continue;
        for (int ikp = 0; ikp < n_ket_pairs; ++ikp) {
            const auto& kp = ket_pairs[ikp];
            const double scale = bp.coef * kp.coef;
            if (scale == 0.0) continue;

            const double zeta = bp.pair.zeta;
            const double eta  = kp.pair.zeta;
            double PQ[3];
            for (int k = 0; k < 3; ++k) {
                PQ[k] = bp.pair.center[k] - kp.pair.center[k];
            }
            const double rho = zeta * eta / (zeta + eta);
            const double R2 = PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2];
            // Range-separated (long-range, erf(omega*r12)/r12) attenuation
            // (King-Dupuis): scale the Boys/Rys argument and node by
            // theta2 = omega^2/(omega^2+rho) and the overall integral by theta.
            // omega == 0 gives theta2 == 1, i.e. the unmodified full Coulomb
            // operator, so all existing callers are bit-for-bit unchanged.
            const double theta2 =
                (omega > 0.0) ? (omega * omega) / (omega * omega + rho) : 1.0;
            const double rho_sr = rho * theta2;
            const double T = rho_sr * R2;
            const double pref = scale * 2.0 * kPiPow2p5 /
                                (zeta * eta * std::sqrt(zeta + eta)) *
                                bp.pair.exp_scale * kp.pair.exp_scale *
                                ((omega > 0.0) ? std::sqrt(theta2) : 1.0);

            rys::roots_weights(N, T, t2, W);
            for (int aidx = 0; aidx < N; ++aidx) {
                const double rt2 = rho_sr * t2[aidx];
                build_I_axis(Lp, Lq,
                             bp.pair.shift[0], kp.pair.shift[0], PQ[0],
                             zeta, eta, rt2,
                             ws.Ix.data() + aidx * n_per_axis);
                build_I_axis(Lp, Lq,
                             bp.pair.shift[1], kp.pair.shift[1], PQ[1],
                             zeta, eta, rt2,
                             ws.Iy.data() + aidx * n_per_axis);
                build_I_axis(Lp, Lq,
                             bp.pair.shift[2], kp.pair.shift[2], PQ[2],
                             zeta, eta, rt2,
                             ws.Iz.data() + aidx * n_per_axis);
            }

            const double* __restrict__ Ix = ws.Ix.data();
            const double* __restrict__ Iy = ws.Iy.data();
            const double* __restrict__ Iz = ws.Iz.data();
            const double* __restrict__ Ix_rt = nullptr;
            const double* __restrict__ Iy_rt = nullptr;
            const double* __restrict__ Iz_rt = nullptr;
            if (use_simd_root_sum) {
                transpose_root_axes(Ix, Iy, Iz, N, n_per_axis,
                                    ws.Ix_rt.data(), ws.Iy_rt.data(), ws.Iz_rt.data());
                Ix_rt = ws.Ix_rt.data();
                Iy_rt = ws.Iy_rt.data();
                Iz_rt = ws.Iz_rt.data();
            }

            if (use_reuse_assembly) {
                // Zw = W * Iz for every z index (shared across components).
                double* __restrict__ Zw = ws.Zw.data();
                for (int idx = 0; idx < n_per_axis; ++idx) {
                    const double* __restrict__ z =
                        Iz_rt + static_cast<std::size_t>(idx) * N;
                    double* __restrict__ zw =
                        Zw + static_cast<std::size_t>(idx) * N;
                    for (int aidx = 0; aidx < N; ++aidx) zw[aidx] = W[aidx] * z[aidx];
                }
                // Pxy = Ix * Iy once per distinct (ix, iy) pair.
                double* __restrict__ Pxy = ws.Pxy.data();
                for (int p = 0; p < hgp_plan.n_pairs; ++p) {
                    const double* __restrict__ x =
                        Ix_rt + static_cast<std::size_t>(hgp_plan.pair_ix[p]) * N;
                    const double* __restrict__ y =
                        Iy_rt + static_cast<std::size_t>(hgp_plan.pair_iy[p]) * N;
                    double* __restrict__ pxy =
                        Pxy + static_cast<std::size_t>(p) * N;
                    for (int aidx = 0; aidx < N; ++aidx) pxy[aidx] = x[aidx] * y[aidx];
                }
                for (int sa = 0; sa <= Lp; ++sa) {
                    const int nA_sa = ncart(sa);
                    for (int sc = 0; sc <= Lq; ++sc) {
                        const int nC_sc = ncart(sc);
                        double* __restrict__ dst =
                            ws.hgp.data() + ws.hgp_off[sa * Lq1 + sc];
                        const int off = hgp_plan.block_off[sa * Lq1 + sc];
                        const unsigned short* __restrict__ pid =
                            hgp_plan.pair_id_ci.data() + off;
                        const unsigned char* __restrict__ iz =
                            hgp_plan.iz_ci.data() + off;
                        const int n_blk = nC_sc * nA_sa;
                        for (int k = 0; k < n_blk; ++k) {
                            const double s = root_sum_dot(
                                Pxy + static_cast<std::size_t>(pid[k]) * N,
                                Zw + static_cast<std::size_t>(iz[k]) * N, N);
                            dst[k] += pref * s;
                        }
                    }
                }
                continue;
            }

            for (int sa = 0; sa <= Lp; ++sa) {
                const int nA_sa = ncart(sa);
                for (int sc = 0; sc <= Lq; ++sc) {
                    const int nC_sc = ncart(sc);
                    double* __restrict__ dst =
                        ws.hgp.data() + ws.hgp_off[sa * Lq1 + sc];
                    const int off = hgp_plan.block_off[sa * Lq1 + sc];
                    const unsigned char* __restrict__ ix =
                        hgp_plan.ix_ci.data() + off;
                    const unsigned char* __restrict__ iy =
                        hgp_plan.iy_ci.data() + off;
                    const unsigned char* __restrict__ iz =
                        hgp_plan.iz_ci.data() + off;
                    for (int ci = 0; ci < nC_sc; ++ci) {
                        double* __restrict__ dst_ci =
                            dst + static_cast<std::size_t>(ci) * nA_sa;
                        const unsigned char* __restrict__ ix_ci =
                            ix + static_cast<std::size_t>(ci) * nA_sa;
                        const unsigned char* __restrict__ iy_ci =
                            iy + static_cast<std::size_t>(ci) * nA_sa;
                        const unsigned char* __restrict__ iz_ci =
                            iz + static_cast<std::size_t>(ci) * nA_sa;
                        for (int ai = 0; ai < nA_sa; ++ai) {
                            const double s = root_sum_weighted_xyz_root_major(
                                W, Ix, Iy, Iz,
                                ix_ci[ai], iy_ci[ai], iz_ci[ai],
                                N, n_per_axis);
                            dst_ci[ai] += pref * s;
                        }
                    }
                }
            }
        }
    }

    auto hgp_value = [&](int sa, int ai, int sc, int ci) -> double {
        const double* block =
            ws.hgp.data() + ws.hgp_off[sa * Lq1 + sc];
        return block[static_cast<std::size_t>(ci) * ncart(sa) + ai];
    };

    if (lb == 0 && ld == 0) {
        for (int ai = 0; ai < nA; ++ai) {
            double* row = eri_out + static_cast<std::size_t>(ai) * nC;
            for (int ci = 0; ci < nC; ++ci) {
                row[ci] = hgp_value(la, ai, lc, ci);
            }
        }
        return;
    }

    if ((int)ws.level0_off.size() < std::max(Lp, Lq) + 1) {
        ws.level0_off.resize(std::max(Lp, Lq) + 1);
    }

    if (lb == 0) {
        int lvl_total = 0;
        for (int sc = 0; sc <= Lq; ++sc) {
            ws.level0_off[sc] = lvl_total;
            lvl_total += ncart(sc);
        }
        if ((int)ws.level0.size() < lvl_total) ws.level0.resize((std::size_t)lvl_total);
        if ((int)ws.hrr_out.size() < nCD) ws.hrr_out.resize((std::size_t)nCD);

        for (int ai = 0; ai < nA; ++ai) {
            for (int sc = 0; sc <= Lq; ++sc) {
                const int nCsc = ncart(sc);
                double* lvl_sc = ws.level0.data() + ws.level0_off[sc];
                for (int ci = 0; ci < nCsc; ++ci) {
                    lvl_sc[ci] = hgp_value(la, ai, sc, ci);
                }
            }
            hrr_one_side_ws(lc, ld, CD,
                            ws.level0.data(), ws.level0_off.data(),
                            ws.hrr_out.data(), ws);
            std::memcpy(eri_out + static_cast<std::size_t>(ai) * nCD,
                        ws.hrr_out.data(), sizeof(double) * (std::size_t)nCD);
        }
        return;
    }

    if (ld == 0) {
        int lvl_total = 0;
        for (int sa = 0; sa <= Lp; ++sa) {
            ws.level0_off[sa] = lvl_total;
            lvl_total += ncart(sa);
        }
        if ((int)ws.level0.size() < lvl_total) ws.level0.resize((std::size_t)lvl_total);
        if ((int)ws.hrr_out.size() < nAB) ws.hrr_out.resize((std::size_t)nAB);

        for (int ci = 0; ci < nC; ++ci) {
            for (int sa = 0; sa <= Lp; ++sa) {
                const int nAsa = ncart(sa);
                double* lvl_sa = ws.level0.data() + ws.level0_off[sa];
                for (int ai = 0; ai < nAsa; ++ai) {
                    lvl_sa[ai] = hgp_value(sa, ai, lc, ci);
                }
            }
            hrr_one_side_ws(la, lb, AB,
                            ws.level0.data(), ws.level0_off.data(),
                            ws.hrr_out.data(), ws);
            for (int abi = 0; abi < nAB; ++abi) {
                eri_out[static_cast<std::size_t>(abi) * nC + ci] = ws.hrr_out[abi];
            }
        }
        return;
    }

    if ((int)ws.bra_done_off.size() < Lq + 1) ws.bra_done_off.resize(Lq + 1);
    int bd_total = 0;
    for (int sc = 0; sc <= Lq; ++sc) {
        ws.bra_done_off[sc] = bd_total;
        bd_total += nAB * ncart(sc);
    }
    if ((int)ws.bra_done.size() < bd_total) ws.bra_done.resize((std::size_t)bd_total);

    int lvl_bra_total = 0;
    for (int sa = 0; sa <= Lp; ++sa) {
        ws.level0_off[sa] = lvl_bra_total;
        lvl_bra_total += ncart(sa);
    }
    if ((int)ws.level0.size() < lvl_bra_total) ws.level0.resize((std::size_t)lvl_bra_total);
    if ((int)ws.hrr_out.size() < std::max(nAB, nCD)) {
        ws.hrr_out.resize((std::size_t)std::max(nAB, nCD));
    }

    for (int sc = 0; sc <= Lq; ++sc) {
        const int nCsc = ncart(sc);
        double* bra_done_sc = ws.bra_done.data() + ws.bra_done_off[sc];
        for (int ci = 0; ci < nCsc; ++ci) {
            for (int sa = 0; sa <= Lp; ++sa) {
                const int nAsa = ncart(sa);
                double* lvl_sa = ws.level0.data() + ws.level0_off[sa];
                for (int ai = 0; ai < nAsa; ++ai) {
                    lvl_sa[ai] = hgp_value(sa, ai, sc, ci);
                }
            }
            hrr_one_side_ws(la, lb, AB,
                            ws.level0.data(), ws.level0_off.data(),
                            ws.hrr_out.data(), ws);
            for (int abi = 0; abi < nAB; ++abi) {
                bra_done_sc[static_cast<std::size_t>(abi) * nCsc + ci] =
                    ws.hrr_out[abi];
            }
        }
    }

    int lvl_ket_total = 0;
    for (int sc = 0; sc <= Lq; ++sc) {
        ws.level0_off[sc] = lvl_ket_total;
        lvl_ket_total += ncart(sc);
    }
    if ((int)ws.level0.size() < lvl_ket_total) ws.level0.resize((std::size_t)lvl_ket_total);

    for (int abi = 0; abi < nAB; ++abi) {
        for (int sc = 0; sc <= Lq; ++sc) {
            const int nCsc = ncart(sc);
            const double* bra_done_sc =
                ws.bra_done.data() + ws.bra_done_off[sc];
            double* lvl_sc = ws.level0.data() + ws.level0_off[sc];
            const double* row = bra_done_sc + static_cast<std::size_t>(abi) * nCsc;
            for (int ci = 0; ci < nCsc; ++ci) lvl_sc[ci] = row[ci];
        }
        hrr_one_side_ws(lc, ld, CD,
                        ws.level0.data(), ws.level0_off.data(),
                        ws.hrr_out.data(), ws);
        std::memcpy(eri_out + static_cast<std::size_t>(abi) * nCD,
                    ws.hrr_out.data(), sizeof(double) * (std::size_t)nCD);
    }
}

}  // namespace gtoint::engine::rys
