// SPDX-License-Identifier: Apache-2.0

// rys_eri.hpp
//
// Two-electron repulsion integral engine using Rys quadrature.
// Supports any angular momentum la, lb, lc, ld in [0, L_MAX] = [0, 6]
// (i.e. up to (ii|ii)).  Internally:
//   - Rys quadrature order N = (la + lb + lc + ld) / 2 + 1, capped at 13.
//   - Roots/weights via the branched Hermite/Chebyshev table (rys::roots_weights).
//   - 1D recurrence I~_lambda(n, m) on each axis (eqs. 164-166).
//   - HGP scheme: build [(la+lb), 0, (lc+ld), 0] primitive integrals,
//     contract over primitives, then apply HRR (eq. 77, 78) to shift
//     angular momentum to (la, lb, lc, ld).
//
// Two layers of API:
//   - primitive_eri(...): single primitive shell quartet, no contraction
//   - contracted_eri(...): contracted shells (sums over primitives)

#pragma once
#include <cstddef>
#include <vector>

namespace gtoint::engine::rys {

inline constexpr int L_MAX = 6;       // i shells supported
inline constexpr int LSUM_MAX = 4 * L_MAX;       // 24
inline constexpr int N_RYS_MAX = (LSUM_MAX) / 2 + 1;  // 13

// ----------------------------------------------------------------------
// Cartesian-shell helpers
// ----------------------------------------------------------------------
// Number of Cartesian components for shell of angular momentum L:
// ncart(L) = (L+1)(L+2)/2.  L=0:1, L=1:3, L=2:6, L=3:10, L=4:15,
// L=5:21, L=6:28.
constexpr int ncart(int L) { return (L + 1) * (L + 2) / 2; }

// Cartesian index: enumerate (lx, ly, lz) with lx + ly + lz = L.
// Standard order: lx descending, then ly descending, then lz.
// idx = ly + lz * (something) -- we just generate the list.
struct CartIdx { int lx, ly, lz; };
const CartIdx* cart_table(int L);    // points to ncart(L) entries

// ----------------------------------------------------------------------
// Primitive shell (Cartesian Gaussian primitive)
// ----------------------------------------------------------------------
struct PrimShell {
    double A[3];    // center
    double zeta;    // exponent
    int    L;       // angular momentum, 0..L_MAX
};

// Primitive-pair data for the low-level Rys entry points.
// For a pair (x, y):
//   zeta      = exponent sum
//   center    = weighted product center P or Q
//   shift     = center - first_center (PA on bra, QC on ket)
//   exp_scale = exp(-ax*ay/zeta * |X - Y|^2)
//
// The primitive-pair entry points fold exp_scale into the Rys prefactor,
// but do not include contraction coefficients; callers keep those outside
// if they need strict control over accumulation order.
struct PrimitivePairData {
    double zeta;
    double center[3];
    double shift[3];
    double exp_scale;
};

// Primitive-pair data plus its contraction coefficient. This lets callers
// pass prebuilt shell-pair pools and apply the angular-momentum HRR after
// accumulating the contracted HGP ladder, instead of repeating HRR for every
// primitive-pair product.
struct PrimitivePairContraction {
    PrimitivePairData pair;
    double coef = 0.0;
    double ex1 = 0.0;
    double ex2 = 0.0;
};

// Fixed-order SP shell-pair primitive data.  The two shells of the pair are
// kept in caller order; coef is [s/s, s/p, p/s, p/p] without exp_scale.
struct SpPrimitivePairContraction {
    PrimitivePairData pair;
    double coef[4] = {};
};

inline constexpr int SP_MIXED_MAX_PAIR_COMPONENTS = 36;

struct SpMixedPairComponent {
    unsigned char first_l = 0;
    unsigned char first_cart = 0;
    unsigned char second_l = 0;
    unsigned char second_cart = 0;
};

struct SpMixedPrimitivePairContraction {
    PrimitivePairData pair;
    double coef[SP_MIXED_MAX_PAIR_COMPONENTS] = {};
};

// Prepared low-L (s/p only) shell-quartet metadata for the specialized
// primitive-pair kernel. Valid only when la, lb, lc, ld are all <= 1.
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

// Compute *all* primitive 2e ERIs [a^i b^j | c^k d^l] for one (a, b, c, d)
// primitive quartet, where (i, j, k, l) range over ncart(la)*ncart(lb)*
// ncart(lc)*ncart(ld) Cartesian components.
//
// Output buffer `eri` must have size ncart(a.L)*ncart(b.L)*ncart(c.L)*ncart(d.L).
// Layout (row-major, slowest -> fastest): a, b, c, d.
//
// The integrals do NOT include the contraction coefficients.  They include
// the standard Boys-function prefactors so that the result is directly
// comparable to other engines' primitive integrals.
void primitive_eri(const PrimShell& a, const PrimShell& b,
                   const PrimShell& c, const PrimShell& d,
                   double* eri);

// Low-level variant operating on precomputed primitive-pair data.
// `bra` corresponds to the (a,b) pair, `ket` to (c,d).
// `AB` and `CD` are the center differences in the same frame as the pair
// centers (global or PH-rotated).
void primitive_eri_pair(int la, int lb, const PrimitivePairData& bra,
                        int lc, int ld, const PrimitivePairData& ket,
                        const double AB[3], const double CD[3],
                        double* eri);

// Primitive-pair variant that adds scaled primitive ERIs directly into
// `eri_accum` instead of overwriting it.
void primitive_eri_pair_accumulate(int la, int lb, const PrimitivePairData& bra,
                                   int lc, int ld, const PrimitivePairData& ket,
                                   const double AB[3], const double CD[3],
                                   double scale, double* eri_accum);

// Variant that accepts an (la, lb) skip-mask over bra-pair indices.
// `skip_ab` is an array of ncart(la)*ncart(lb) flags; where true, the
// HRR-on-ket step is skipped for that (ia, ib) and the corresponding
// ncart(lc)*ncart(ld) block of `eri_out` is left untouched. The caller is
// expected to fill those blocks from their cylindrical-symmetry
// representative afterwards. Pass nullptr to disable skipping (equivalent
// to primitive_eri).
void primitive_eri_skip_ab(const PrimShell& a, const PrimShell& b,
                            const PrimShell& c, const PrimShell& d,
                            double* eri, const bool* skip_ab);

// Primitive-pair variant of primitive_eri_skip_ab.
void primitive_eri_pair_skip_ab(int la, int lb, const PrimitivePairData& bra,
                                int lc, int ld, const PrimitivePairData& ket,
                                const double AB[3], const double CD[3],
                                double* eri, const bool* skip_ab);

// Scaled-accumulate variant of primitive_eri_pair_skip_ab.
void primitive_eri_pair_skip_ab_accumulate(int la, int lb, const PrimitivePairData& bra,
                                           int lc, int ld, const PrimitivePairData& ket,
                                           const double AB[3], const double CD[3],
                                           double scale, double* eri_accum,
                                           const bool* skip_ab);

// Prepare low-L shell-quartet metadata once and reuse it across primitive
// pairs. Only valid when all four shells are s/p (L <= 1).
void prepare_low_l_quartet(int la, int lb, int lc, int ld,
                           const double AB[3], const double CD[3],
                           LowLQuartetData& out);

// Low-L primitive-pair accumulate path using precomputed shell-quartet
// metadata. `skip_ab` follows the same convention as
// primitive_eri_pair_skip_ab_accumulate.
void primitive_eri_low_l_pair_accumulate(const LowLQuartetData& prep,
                                         const PrimitivePairData& bra,
                                         const PrimitivePairData& ket,
                                         double scale, double* eri_accum,
                                         const bool* skip_ab = nullptr);

// Contracted primitive-pair variant that accumulates the HGP ladder over all
// primitive pair products first, then applies HRR once to the contracted
// ladder. This is intended for highly contracted shells where repeating HRR
// for every primitive-pair product is wasteful.
// omega > 0 selects the long-range erf(omega*r12)/r12 operator (range-separated
// hybrids); omega == 0 (default) is the unmodified full 1/r12 Coulomb operator.
void contracted_eri_pair_hrr(int la, int lb,
                             const PrimitivePairContraction* bra_pairs,
                             int n_bra_pairs,
                             int lc, int ld,
                             const PrimitivePairContraction* ket_pairs,
                             int n_ket_pairs,
                             const double AB[3], const double CD[3],
                             double* eri,
                             double omega = 0.0);

// Contract a full grouped (SP|SP|SP|SP) Cartesian tensor in one Rys primitive
// loop.  Output layout is 4x4x4x4 in caller shell order, with axis component
// 0=s and 1..3=p Cartesian components.
void contracted_sp4_eri_pair(
    const SpPrimitivePairContraction* bra_pairs,
    int n_bra_pairs,
    const SpPrimitivePairContraction* ket_pairs,
    int n_ket_pairs,
    const double AB[3], const double CD[3],
    double* eri);

// Contract a grouped SP-mixed Cartesian tensor in one Rys primitive loop.
// Pair components are ordered as first-shell component major, second-shell
// component minor.  Normal shells use their Cartesian components; SP shells
// use component 0=s and 1..3=p Cartesian components.
void contracted_sp_mixed_eri_pair(
    const SpMixedPairComponent* bra_components,
    int n_bra_components,
    const SpMixedPrimitivePairContraction* bra_pairs,
    int n_bra_pairs,
    const SpMixedPairComponent* ket_components,
    int n_ket_components,
    const SpMixedPrimitivePairContraction* ket_pairs,
    int n_ket_pairs,
    const double AB[3], const double CD[3],
    double* eri);

// ----------------------------------------------------------------------
// Contracted shell (sum of Gaussian primitives)
// ----------------------------------------------------------------------
struct ContractedShell {
    double A[3];                       // center
    int    L;                          // angular momentum, 0..L_MAX
    std::vector<double> zeta;          // primitive exponents
    std::vector<double> coef;          // contraction coefficients (same length)
};

// Compute all contracted 2e ERIs.  Buffer size and layout same as
// primitive_eri.
void contracted_eri(const ContractedShell& a, const ContractedShell& b,
                    const ContractedShell& c, const ContractedShell& d,
                    double* eri);

}  // namespace gtoint::engine::rys
