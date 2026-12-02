// SPDX-License-Identifier: Apache-2.0
//
// Shell-quartet ERI engine extracted from KAGAMI.
//
// Provenance (KAGAMI, Apache-2.0, Copyright 2026 Hiroshi Nakada):
//   * src/scf/scf_fock_build.cpp
//       - Cartesian helper tables (cart_comps, quartet_l_index, ...)
//       - Pople-Hehre frame (compute_ph_rotation), shell rotation matrices
//         and the rotated->global back-transform (apply_ph_rotation_back)
//       - compute_quartet_phmd_d (PH+MD quartet driver; adapted, see below)
//       - Rys backend selection (use_full_direct_rys,
//         select_ph_direct_rys_backend, ...) and the "direct" Rys backends
//         (contract_rys_cart_from_pairs_full_direct / _ph_full / _ph_cyl /
//         _hrr) with their plans and SIMD accumulation kernels
//   * src/scf/scf_shell_pair_cache.cpp   append_rys_primitive_pair_pool
//   * src/scf/scf_eri_compute.cpp        compute_quartet / compute_quartet_rys
//                                        / contract_rys_cart_from_quartet
//   * src/scf/scf_phmd_dispatch.cpp      f-shell PH+MD gate
//   * src/scf/scf_eri_derivative_context.cpp,
//     src/integrals/eri/eri_second_derivatives.cpp
//                                        shift-and-fold derivative assembly
//
// liberi changes: KAGAMI's debug timers, self-checks and RHF_* environment
// knobs were removed (every heuristic is pinned to KAGAMI's default), the
// SCF caches and SP-shell paths were dropped, results are written into
// caller-owned buffers, and the derivative drivers evaluate all centres and
// axes of a quartet in one call.

#include "eri_quartet.hpp"

#include "derivative_shift.hpp"
#include "md_eri.hpp"
#include "md_eri_simd.hpp"
#include "rys_eri.hpp"
#include "rys_quad.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Disabled experimental term-block path of the direct Rys accumulation
// (KAGAMI builds it with RHF_ENABLE_DIRECT_RYS_TERM_BLOCKS=0 as well).
#ifndef RHF_ENABLE_DIRECT_RYS_TERM_BLOCKS
#define RHF_ENABLE_DIRECT_RYS_TERM_BLOCKS 0
#endif

namespace liberi::kagami {

namespace {

// KAGAMI reads RHF_* environment variables to tune a few heuristics; liberi
// pins all of them to KAGAMI's defaults.
inline bool env_flag_enabled(const char*) { return false; }
inline bool env_flag_enabled_default(const char*, bool default_value)
{
    return default_value;
}

using Lxyz = md_eri::AngularIndex;
constexpr Lxyz cart_comps[20] = {
    {0,0,0},                                                               // s (offset 0)
    {1,0,0}, {0,1,0}, {0,0,1},                                             // p (offset 1)
    {2,0,0}, {1,1,0}, {1,0,1}, {0,2,0}, {0,1,1}, {0,0,2},                  // d (offset 4)
    {3,0,0}, {2,1,0}, {2,0,1}, {1,2,0}, {1,1,1}, {1,0,2},                  // f (offset 10)
    {0,3,0}, {0,2,1}, {0,1,2}, {0,0,3}
};
constexpr int cart_offset[4] = {0, 1, 4, 10};

constexpr int kQuartetLBase = md_eri::kMaxAngularMomentum + 1;
constexpr int kQuartetTypeCount =
    kQuartetLBase * kQuartetLBase * kQuartetLBase * kQuartetLBase;
constexpr int kPolyStride = md_eri::kMaxAngularMomentum + 1;
constexpr int kPolySize = kPolyStride * kPolyStride * kPolyStride;

inline int quartet_l_index(int la, int lb, int lc, int ld)
{
    return ((la * kQuartetLBase + lb) * kQuartetLBase + lc) * kQuartetLBase + ld;
}

}  // namespace

namespace {

inline const Lxyz& cart_component(int l, int idx)
{
    if (l <= 3) {
        return cart_comps[cart_offset[l] + idx];
    }
    return md_eri::cartesian_components(l)[idx];
}

inline int poly_index(int lx, int ly, int lz)
{
    return (lx * kPolyStride + ly) * kPolyStride + lz;
}

// Normalization for a Cartesian Gaussian primitive with angular exponents
// (L, 0, 0). Higher-symmetry components on the same shell are related by
// cart_comp_corr() below. The base form (L,0,0) is what the PH+MD
// generator emits per-component; apply_ph_rotation_back applies the
// corr() factor so the output matches the canonical CGTO convention.
inline double cart_norm_base(double alpha, int l) {
    // liberi: a zero exponent only occurs for the "unit" shell of 3- and
    // 2-centre integrals (the constant function 1); it carries no
    // normalization.
    if (alpha == 0.0) return 1.0;
    return md_eri::primitive_cartesian_normalization(alpha, {l, 0, 0});
}

// liberi: primitive-pair screening.  KAGAMI drops a pair when
// mu*|AB|^2 > 30 regardless of its coefficients, which costs up to ~1e-10
// (absolute) for tight high-l primitives.  liberi follows libint2 instead:
// a pair is dropped when its estimated magnitude
//     |c_a N_a| |c_b N_b| exp(-mu |AB|^2)
// (coefficients of the x^l-normalized primitives) is below the engine
// precision.  The builders below apply this test.

// ---------------------------------------------------------------------------
// liberi: primitive-pair data cache.
//
// KAGAMI's SCF keeps the PH+MD primitive-pair pools of every shell pair in
// a PhmdPrimPoolCache indexed by shell number (and the derivative code in a
// DerivativePhmdPairCache indexed by shell / shift variant).  A libint2-style
// Engine only sees shells, not shell numbers, so liberi keys a per-thread
// cache on the *content* of the two shells (l, centre, exponents,
// coefficients), the screening threshold and, for the raised/lowered pair
// kernels, the angular momenta used for the joint screening.  A hit is
// verified field by field, so a changed shell (e.g. a moved centre) can
// never reuse stale data.  Pairs with fewer than kMinCachedPairs primitive
// pairs are rebuilt every time (cheaper than the lookup).  Once a cache
// holds kMaxBytes it stops inserting (further pairs are built on the fly):
// clearing it instead would make large basis sets churn.
// ---------------------------------------------------------------------------

inline std::uint64_t double_bits(double x)
{
    std::uint64_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

inline std::uint64_t hash_mix(std::uint64_t h, std::uint64_t v)
{
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h *= 0xff51afd7ed558ccdULL;
    return h ^ (h >> 33);
}

inline std::uint64_t hash_shell(std::uint64_t h, const md_eri::Shell& s)
{
    h = hash_mix(h, static_cast<std::uint64_t>(s.l));
    for (int k = 0; k < 3; ++k) h = hash_mix(h, double_bits(s.center[static_cast<std::size_t>(k)]));
    h = hash_mix(h, s.primitives.size());
    for (const auto& p : s.primitives) {
        h = hash_mix(h, double_bits(p.exponent));
        h = hash_mix(h, double_bits(p.coefficient));
    }
    return h;
}

inline bool same_shell(const md_eri::Shell& a, const md_eri::Shell& b)
{
    if (a.l != b.l || a.center != b.center || a.primitives.size() != b.primitives.size()) {
        return false;
    }
    for (std::size_t p = 0; p < a.primitives.size(); ++p) {
        if (a.primitives[p].exponent != b.primitives[p].exponent ||
            a.primitives[p].coefficient != b.primitives[p].coefficient) {
            return false;
        }
    }
    return true;
}

template <class PairT>
class PrimitivePairCache {
public:
    // Returns the pool of the ordered shell pair (s1, s2).  `build(pool)`
    // fills an empty vector.  The reference stays valid until the next
    // begin() call.
    template <class Build>
    const std::vector<PairT>& get(const md_eri::Shell& s1, const md_eri::Shell& s2,
                                  int alt_l1, int alt_l2, double precision, Build&& build)
    {
        if (s1.primitives.size() * s2.primitives.size() < kMinCachedPairs) {
            auto& buf = scratch();
            build(buf);
            return buf;
        }
        std::uint64_t key = hash_shell(hash_shell(0x51ed270b2f3c4a1dULL, s1), s2);
        key = hash_mix(key, static_cast<std::uint64_t>(alt_l1 + 1));
        key = hash_mix(key, static_cast<std::uint64_t>(alt_l2 + 1));
        key = hash_mix(key, double_bits(precision));
        auto it = map_.find(key);
        if (it != map_.end()) {
            const Entry& e = it->second;
            if (e.alt_l1 == alt_l1 && e.alt_l2 == alt_l2 && e.precision == precision &&
                same_shell(e.s1, s1) && same_shell(e.s2, s2)) {
                return e.pool;
            }
            // hash collision: compute without caching
            auto& buf = scratch();
            build(buf);
            return buf;
        }
        if (bytes_ >= kMaxBytes) {
            auto& buf = scratch();
            build(buf);
            return buf;
        }
        Entry e;
        e.s1 = s1;
        e.s2 = s2;
        e.alt_l1 = alt_l1;
        e.alt_l2 = alt_l2;
        e.precision = precision;
        build(e.pool);
        bytes_ += sizeof(Entry) + e.pool.size() * sizeof(PairT) +
                  (s1.primitives.size() + s2.primitives.size()) * sizeof(md_eri::Primitive);
        return map_.emplace(key, std::move(e)).first->second.pool;
    }

    // Call once per quartet before the lookups (recycles the scratch pools).
    void begin() { next_scratch_ = 0; }

private:
    static constexpr std::size_t kMinCachedPairs = 4;
    static constexpr std::size_t kMaxBytes = std::size_t{32} << 20;  // per cache and thread

    struct Entry {
        md_eri::Shell s1;
        md_eri::Shell s2;
        int alt_l1 = -1;
        int alt_l2 = -1;
        double precision = 0.0;
        std::vector<PairT> pool;
    };

    std::vector<PairT>& scratch()
    {
        auto& buf = scratch_[next_scratch_ % scratch_.size()];
        ++next_scratch_;
        buf.clear();
        return buf;
    }

    std::unordered_map<std::uint64_t, Entry> map_;
    std::size_t bytes_ = 0;
    std::array<std::vector<PairT>, 4> scratch_;
    std::size_t next_scratch_ = 0;
};

// PH+MD primitive-pair pool (KAGAMI compute_quartet_phmd_d build_pool).
// alt_l1 / alt_l2 >= 0 request joint screening with a second angular-momentum
// assignment (the other member of a raised/lowered pair), so that both
// members keep exactly the same primitive pairs, as the batched pair kernels
// require.
void build_phmd_pool(const md_eri::Shell& s1, const md_eri::Shell& s2,
                     int alt_l1, int alt_l2, double precision,
                     std::vector<PrimPairD>& pool)
{
    const int la = s1.l;
    const int lb = s2.l;
    const bool joint = alt_l1 >= 0;
    const double ab2 = (s1.center[0]-s2.center[0])*(s1.center[0]-s2.center[0])
                     + (s1.center[1]-s2.center[1])*(s1.center[1]-s2.center[1])
                     + (s1.center[2]-s2.center[2])*(s1.center[2]-s2.center[2]);
    pool.reserve(s1.primitives.size() * s2.primitives.size());
    static thread_local std::vector<double> norm_b, norm_b_alt;
    norm_b.resize(s2.primitives.size());
    norm_b_alt.resize(s2.primitives.size());
    for (std::size_t q = 0; q < s2.primitives.size(); ++q) {
        norm_b[q] = cart_norm_base(s2.primitives[q].exponent, lb);
        norm_b_alt[q] = joint ? cart_norm_base(s2.primitives[q].exponent, alt_l2) : 0.0;
    }
    for (const auto& pa : s1.primitives) {
        const double norm_a = cart_norm_base(pa.exponent, la);
        const double ca = std::abs(pa.coefficient * norm_a);
        const double ca_alt =
            joint ? std::abs(pa.coefficient * cart_norm_base(pa.exponent, alt_l1)) : 0.0;
        for (std::size_t q = 0; q < s2.primitives.size(); ++q) {
            const auto& pb = s2.primitives[q];
            const double zeta = pa.exponent + pb.exponent;
            const double ea = pa.exponent * pb.exponent / zeta * ab2;
            const double exp_ab = std::exp(-ea);
            const double cb = std::abs(pb.coefficient);
            const double size = std::max(ca * norm_b[q], ca_alt * norm_b_alt[q]) * cb * exp_ab;
            if (size < precision) continue;
            PrimPairD pp{};
            pp.zeta = zeta;
            pp.exi = pa.exponent;
            pp.exj = pb.exponent;
            pp.scale = pa.coefficient * pb.coefficient * exp_ab;
            pp.norm_ab_base = norm_a * norm_b[q];
            finalize_prim_pair_d(pp);
            pool.push_back(pp);
        }
    }
}


// Per-Cartesian-component normalization correction:
//   corr(lx,ly,lz) = N(lx,ly,lz) / N(L,0,0)
//                  = sqrt( lx! ly! lz! * (2L)! / ( (2lx)! (2ly)! (2lz)! * L! ) )
// Used when transforming rotated-frame integrals (which the PH+MD kernel
// emits with the per-component base (L,0,0) normalization) into the
// canonical per-component-normalized Cartesian basis.
inline double cart_comp_corr(int lx, int ly, int lz) {
    static constexpr long long kFact[13] = {
        1LL, 1LL, 2LL, 6LL, 24LL, 120LL, 720LL,
        5040LL, 40320LL, 362880LL, 3628800LL,
        39916800LL, 479001600LL
    };
    const int L = lx + ly + lz;
    const double num = static_cast<double>(kFact[lx]) * kFact[ly]
                     * kFact[lz] * kFact[2 * L];
    const double den = static_cast<double>(kFact[2 * lx]) * kFact[2 * ly]
                     * kFact[2 * lz] * kFact[L];
    return std::sqrt(num / den);
}

// ========================================================================
// Phase B: Pople-Hehre (PH) coordinate rotation setup.
//
// For a shell quartet (i,j|k,l) the bra IJ axis is chosen as the rotated
// z-axis, and y is placed perpendicular to both IJ and KL so that KL lies
// in the xz-plane. After rotation:
//   - I at (0,0,0), J at (0,0,rij)  (both on z-axis)
//   - K at xyzik (general; y-component nonzero)
//   - L at xyzik + (xzkl[0], 0, xzkl[1])  (in the same y-plane as K)
// and hence P (midpoint of I,J weighted by exponents) lies on the z-axis,
// so PA_x = PA_y = PB_x = PB_y = 0; QC_y = QD_y = 0 (since K,L share a y).
//
// Independent implementation of the Pople-Hehre (PH) rotation used by the
// PH+MD ERI path.  Derived from the geometric definition of the PH frame:
// align the bra pair axis IJ with the new z axis and place the ket pair
// vector KL in the +xz half-plane, so that KL has no y component in the
// rotated frame.  This is a clean-room implementation from that definition
// (see the clean-room PH+MD notes in docs/PHMD_PAPER_NOTES_CLEANROOM.md;
// Ishimura & Nagase, Theor Chem Acc 120:185, 2008), consistent with this
// repository's clean-room PH+MD policy.
//
// out.rot is stored as the global->rotated matrix (its rows are the new x,
// y, z axes), so v_rotated[a] = sum_b out.rot[a][b] * v_global[b].
// ========================================================================
template <class T>
inline void compute_ph_rotation(
    const T& xyz_i, const T& xyz_j,
    const T& xyz_k, const T& xyz_l,
    PhRotation& out)
{
    // Pair-axis and I->K vectors in the global frame.
    double ij[3], kl[3], ik[3];
    for (int a = 0; a < 3; ++a) {
        ij[a] = xyz_j[a] - xyz_i[a];
        kl[a] = xyz_l[a] - xyz_k[a];
        ik[a] = xyz_k[a] - xyz_i[a];
    }

    // New z axis = unit IJ; a zero-length bra pair falls back to global z.
    const double len_ij2 = ij[0]*ij[0] + ij[1]*ij[1] + ij[2]*ij[2];
    double zx, zy, zz, rij;
    if (len_ij2 > 0.0) {
        rij = std::sqrt(len_ij2);
        const double inv = 1.0 / rij;
        zx = ij[0]*inv; zy = ij[1]*inv; zz = ij[2]*inv;
    } else {
        rij = 0.0;
        zx = 0.0; zy = 0.0; zz = 1.0;
    }

    // Unit KL direction; a zero-length ket pair falls back to global z.
    const double len_kl2 = kl[0]*kl[0] + kl[1]*kl[1] + kl[2]*kl[2];
    double kx, ky, kz, rkl;
    if (len_kl2 > 0.0) {
        rkl = std::sqrt(len_kl2);
        const double inv = 1.0 / rkl;
        kx = kl[0]*inv; ky = kl[1]*inv; kz = kl[2]*inv;
    } else {
        rkl = 0.0;
        kx = 0.0; ky = 0.0; kz = 1.0;
    }

    // Azimuth of KL about z: cosph = z.kl, and the unnormalized y axis is the
    // cross product z x kl (length = sinph, direction perpendicular to both).
    double cosph = zx*kx + zy*ky + zz*kz;
    if (cosph >  1.0) cosph =  1.0;
    if (cosph < -1.0) cosph = -1.0;

    double yx = zy*kz - zz*ky;
    double yy = zz*kx - zx*kz;
    double yz = zx*ky - zy*kx;

    // Near the z axis (|cosph|~1) the cross-product norm is the accurate small
    // quantity; away from it, sqrt(1-cos^2) is cleaner.  sinph is >= 0.
    const double cross_len = std::sqrt(yx*yx + yy*yy + yz*yz);
    const bool near_axis = std::fabs(cosph) > 0.9;
    double sinph = near_axis ? cross_len : std::sqrt(1.0 - cosph*cosph);

    if (!near_axis || cross_len >= 1.0e-12) {
        // KL is off the z axis: normalize y = (z x kl)/sinph.
        const double inv = 1.0 / sinph;
        yx *= inv; yy *= inv; yz *= inv;
    } else {
        // KL is (anti)parallel to z: the azimuth is undefined, so build a
        // fixed y perpendicular to z by zeroing z's dominant component.
        sinph = 0.0;
        if (std::fabs(zx) <= 0.7) {
            const double inv = 1.0 / std::sqrt(1.0 - zx*zx);
            yx = 0.0;      yy = zz*inv;   yz = -zy*inv;
        } else {
            const double inv = 1.0 / std::sqrt(1.0 - zz*zz);
            yx = zy*inv;   yy = -zx*inv;  yz = 0.0;
        }
    }

    // New x axis completes the right-handed frame: x = y x z.
    const double xx  = yy*zz - yz*zy;
    const double xhy = yz*zx - yx*zz;
    const double xhz = yx*zy - yy*zx;

    // Express I->K in the rotated frame (projection onto each new axis).
    out.xyzik[0] = ik[0]*xx  + ik[1]*xhy + ik[2]*xhz;
    out.xyzik[1] = ik[0]*yx  + ik[1]*yy  + ik[2]*yz;
    out.xyzik[2] = ik[0]*zx  + ik[1]*zy  + ik[2]*zz;

    // KL in the rotated frame: x component = rkl*sinph, z component = rkl*cosph,
    // y component = 0 by construction.
    out.xzkl[0] = rkl * sinph;
    out.xzkl[1] = rkl * cosph;

    // Global->rotated matrix: rows are the new x, y, z axes.
    out.rot[0][0] = xx;  out.rot[0][1] = xhy; out.rot[0][2] = xhz;
    out.rot[1][0] = yx;  out.rot[1][1] = yy;  out.rot[1][2] = yz;
    out.rot[2][0] = zx;  out.rot[2][1] = zy;  out.rot[2][2] = zz;

    out.rij = rij;
    out.rkl = rkl;
}

// Build the 6x6 Cartesian d-shell rotation matrix `rot2` from the 3x3
// rotation `rot` (global→rotated; `rot[i][j]` = i-th rotated-axis's j-th
// global component).
//
// Both axes of rot2 use cart_comps[4..9] ordering:
//   0=xx (2,0,0), 1=xy (1,1,0), 2=xz (1,0,1),
//   3=yy (0,2,0), 4=yz (0,1,1), 5=zz (0,0,2)
//
// The transformation rule:
//   global[i_out] = sum_{j_in} rot2[i_out][j_in] * rotated_raw[j_in]
//
// where rotated_raw holds RAW rotated-frame integrals (no per-component
// Cartesian d normalization) and global[i_out] has the "N_xy = sqrt(3) *
// N_xx" per-component convention used by the existing MD kernel output.
//
// rot2 has two roles packed in:
//   (a) geometric tensor rotation: expand (r_out_axis)^2 or (r_out_a*r_out_b)
//       in rotated basis, where r_out_axis_k = sum_j rot[j][k] * rotated_j.
//       The 2x cross-coefficient comes from symmetric expansion of squares.
//   (b) output per-component norm: apply sqrt(3) to cross outputs (xy, xz,
//       yz) so the rotated-back values inherit the proper Cartesian d norm.
inline void build_d_rotation_matrix(const double rot[3][3], double rot2[6][6])
{
    const double sqrt3 = std::sqrt(3.0);
    // axes[ia] = (lx, ly, lz) defines which global axes the output monomial
    // combines. For pure outputs (ia in {0,3,5}) the axis is single. For
    // cross outputs (ia in {1,2,4}) two axes are used; we apply sqrt(3).
    static const int comp[6][3] = {
        {2,0,0}, {1,1,0}, {1,0,1}, {0,2,0}, {0,1,1}, {0,0,2}
    };
    // For each row (output ia), pick the two axes (ax1, ax2) such that the
    // monomial equals r_out_ax1 * r_out_ax2. Axis indices: 0=x, 1=y, 2=z.
    static const int axis1[6] = {0, 0, 0, 1, 1, 2};
    static const int axis2[6] = {0, 1, 2, 1, 2, 2};
    // COMP_CORR for each global output: 1 for pure (xx,yy,zz), sqrt3 for cross.
    const double corr[6] = {1.0, sqrt3, sqrt3, 1.0, sqrt3, 1.0};
    (void)comp;

    for (int i = 0; i < 6; ++i) {
        const int a = axis1[i];
        const int b = axis2[i];
        const double c = corr[i];
        // Coefficient of rotated_xx (pure r_rx * r_rx) in (r_Ga * r_Gb) is
        //   rot[0][a] * rot[0][b]  (rotated x = global ?; see derivation above)
        // More generally: coefficient of rotated pure r_ri * r_ri = rot[i][a]*rot[i][b]
        //                 coefficient of rotated cross r_ri * r_rj (i<j) =
        //                     rot[i][a]*rot[j][b] + rot[j][a]*rot[i][b]
        // Column ordering (j_in, cart_comps): 0=xx, 1=xy, 2=xz, 3=yy, 4=yz, 5=zz.
        rot2[i][0] = c *  rot[0][a] * rot[0][b];                              // xx
        rot2[i][1] = c * (rot[0][a] * rot[1][b] + rot[1][a] * rot[0][b]);      // xy
        rot2[i][2] = c * (rot[0][a] * rot[2][b] + rot[2][a] * rot[0][b]);      // xz
        rot2[i][3] = c *  rot[1][a] * rot[1][b];                              // yy
        rot2[i][4] = c * (rot[1][a] * rot[2][b] + rot[2][a] * rot[1][b]);      // yz
        rot2[i][5] = c *  rot[2][a] * rot[2][b];                              // zz
    }
}

// Build the 10x10 Cartesian f-shell rotation matrix `rot3` from the 3x3
// rotation `rot`. Same role as build_d_rotation_matrix: the PH+MD kernel
// emits rotated-frame integrals with every Cartesian component sharing the
// base (3,0,0) normalization, and rot3 performs both the tensor-cube
// geometric rotation and the per-component normalization correction
// (factor 1 / sqrt(5) / sqrt(15) depending on output monomial).
//
// The column ordering of rot3 matches cart_comps[10..19]:
//   0 = xxx=(3,0,0), 1 = xxy=(2,1,0), 2 = xxz=(2,0,1), 3 = xyy=(1,2,0),
//   4 = xyz=(1,1,1), 5 = xzz=(1,0,2), 6 = yyy=(0,3,0), 7 = yyz=(0,2,1),
//   8 = yzz=(0,1,2), 9 = zzz=(0,0,3).
//
// Transformation rule:
//   global[i_out] = sum_{j_in} rot3[i_out][j_in] * rotated_raw[j_in]
// where rotated_raw holds RAW rotated-frame integrals (all components under
// base (3,0,0) normalization).
inline void build_f_rotation_matrix(const double rot[3][3], double rot3[10][10])
{
    static constexpr int f_comp[10][3] = {
        {3,0,0}, {2,1,0}, {2,0,1}, {1,2,0}, {1,1,1}, {1,0,2},
        {0,3,0}, {0,2,1}, {0,1,2}, {0,0,3}
    };

    double corr[10];
    for (int i = 0; i < 10; ++i) {
        corr[i] = cart_comp_corr(f_comp[i][0], f_comp[i][1], f_comp[i][2]);
    }

    for (int i = 0; i < 10; ++i) {
        // Ordered output axes: expand (l_a, l_b, l_c) into a tuple of 3 axis
        // indices. Any order works (the product is commutative) so we use
        // x-repeat, y-repeat, z-repeat.
        int out_axes[3], p = 0;
        for (int k = 0; k < f_comp[i][0]; ++k) out_axes[p++] = 0;
        for (int k = 0; k < f_comp[i][1]; ++k) out_axes[p++] = 1;
        for (int k = 0; k < f_comp[i][2]; ++k) out_axes[p++] = 2;
        const int a0 = out_axes[0], a1 = out_axes[1], a2 = out_axes[2];

        for (int j = 0; j < 10; ++j) {
            const int m0 = f_comp[j][0];
            const int m1 = f_comp[j][1];
            const int m2 = f_comp[j][2];
            double sum = 0.0;
            // Sum over ordered triples (s0, s1, s2) in {0,1,2}^3 whose
            // multiplicities match (m0, m1, m2). Each contributes
            //     rot[s0][a0] * rot[s1][a1] * rot[s2][a2].
            for (int s0 = 0; s0 < 3; ++s0) {
                for (int s1 = 0; s1 < 3; ++s1) {
                    for (int s2 = 0; s2 < 3; ++s2) {
                        int c[3] = {0, 0, 0};
                        ++c[s0]; ++c[s1]; ++c[s2];
                        if (c[0] != m0 || c[1] != m1 || c[2] != m2) continue;
                        sum += rot[s0][a0] * rot[s1][a1] * rot[s2][a2];
                    }
                }
            }
            rot3[i][j] = corr[i] * sum;
        }
    }
}

inline void multiply_linear_form_cart(
    const double coeff[3],
    std::array<double, kPolySize>& poly,
    int max_l)
{
    std::array<double, kPolySize> next{};
    for (int lx = 0; lx <= max_l; ++lx) {
        for (int ly = 0; ly <= max_l; ++ly) {
            for (int lz = 0; lz <= max_l; ++lz) {
                const double v = poly[poly_index(lx, ly, lz)];
                if (v == 0.0) continue;
                if (lx + 1 <= max_l) next[poly_index(lx + 1, ly, lz)] += v * coeff[0];
                if (ly + 1 <= max_l) next[poly_index(lx, ly + 1, lz)] += v * coeff[1];
                if (lz + 1 <= max_l) next[poly_index(lx, ly, lz + 1)] += v * coeff[2];
            }
        }
    }
    poly = next;
}

inline void build_shell_rotation_matrix_generic(
    const double rot[3][3], int l, double* out)
{
    const int n = ncart(l);
    const auto& comps = md_eri::cartesian_components(l);
    std::fill(out, out + static_cast<std::size_t>(n) * n, 0.0);

    for (int i = 0; i < n; ++i) {
        std::array<double, kPolySize> poly{};
        poly[poly_index(0, 0, 0)] = 1.0;
        const auto& gc = comps[static_cast<std::size_t>(i)];
        for (int k = 0; k < gc.lx; ++k) {
            const double coeff[3] = {rot[0][0], rot[1][0], rot[2][0]};
            multiply_linear_form_cart(coeff, poly, l);
        }
        for (int k = 0; k < gc.ly; ++k) {
            const double coeff[3] = {rot[0][1], rot[1][1], rot[2][1]};
            multiply_linear_form_cart(coeff, poly, l);
        }
        for (int k = 0; k < gc.lz; ++k) {
            const double coeff[3] = {rot[0][2], rot[1][2], rot[2][2]};
            multiply_linear_form_cart(coeff, poly, l);
        }
        const double corr = cart_comp_corr(gc.lx, gc.ly, gc.lz);
        for (int j = 0; j < n; ++j) {
            const auto& lc = comps[static_cast<std::size_t>(j)];
            const double value = poly[poly_index(lc.lx, lc.ly, lc.lz)];
            if (value == 0.0) continue;
            out[static_cast<std::size_t>(i) * n + j] = corr * value;
        }
    }
}

inline std::vector<double>& rotation_scratch_a()
{
    static thread_local std::vector<double> buf;
    return buf;
}

inline std::vector<double>& rotation_scratch_b()
{
    static thread_local std::vector<double> buf;
    return buf;
}

inline std::array<std::vector<double>, md_eri::kMaxAngularMomentum + 1>&
shell_rotation_scratch()
{
    static thread_local std::array<std::vector<double>, md_eri::kMaxAngularMomentum + 1> mats;
    return mats;
}

inline bool ph_rotation_is_identity(const double rot[3][3])
{
    constexpr double eps = 1.0e-14;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double target = (i == j) ? 1.0 : 0.0;
            if (std::abs(rot[i][j] - target) > eps) return false;
        }
    }
    return true;
}

inline void apply_cart_comp_corr_4axis(
    int la, int lb, int lc, int ld,
    int na, int nb, int nc, int nd,
    double* __restrict__ buf);

inline void contract_rotation_axis_generic(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int dim,
    int inner,
    const double* __restrict__ rot)
{
    const std::size_t block = static_cast<std::size_t>(dim) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ src_block = src + static_cast<std::size_t>(o) * block;
        double* __restrict__ dst_block = dst + static_cast<std::size_t>(o) * block;
        for (int g = 0; g < dim; ++g) {
            double* __restrict__ dst_row = dst_block + static_cast<std::size_t>(g) * inner;
            std::fill(dst_row, dst_row + inner, 0.0);
            const double* __restrict__ rot_row = rot + static_cast<std::size_t>(g) * dim;
            for (int r = 0; r < dim; ++r) {
                const double coeff = rot_row[r];
                if (coeff == 0.0) continue;
                const double* __restrict__ src_row =
                    src_block + static_cast<std::size_t>(r) * inner;
                for (int idx = 0; idx < inner; ++idx) {
                    dst_row[idx] += coeff * src_row[idx];
                }
            }
        }
    }
}

inline void contract_rotation_axis_3(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner,
    const double* __restrict__ rot)
{
    const std::size_t block = 3u * static_cast<std::size_t>(inner);
    const double* __restrict__ r0 = rot + 0;
    const double* __restrict__ r1 = rot + 3;
    const double* __restrict__ r2 = rot + 6;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ src_block = src + static_cast<std::size_t>(o) * block;
        double* __restrict__ dst_block = dst + static_cast<std::size_t>(o) * block;
        const double* __restrict__ src0 = src_block;
        const double* __restrict__ src1 = src_block + inner;
        const double* __restrict__ src2 = src_block + 2 * inner;
        double* __restrict__ dst0 = dst_block;
        double* __restrict__ dst1 = dst_block + inner;
        double* __restrict__ dst2 = dst_block + 2 * inner;
        for (int idx = 0; idx < inner; ++idx) {
            const double s0 = src0[idx];
            const double s1 = src1[idx];
            const double s2 = src2[idx];
            dst0[idx] = r0[0] * s0 + r0[1] * s1 + r0[2] * s2;
            dst1[idx] = r1[0] * s0 + r1[1] * s1 + r1[2] * s2;
            dst2[idx] = r2[0] * s0 + r2[1] * s1 + r2[2] * s2;
        }
    }
}

inline void contract_rotation_axis_6(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner,
    const double* __restrict__ rot)
{
    const std::size_t block = 6u * static_cast<std::size_t>(inner);
    const double* __restrict__ r0 = rot + 0;
    const double* __restrict__ r1 = rot + 6;
    const double* __restrict__ r2 = rot + 12;
    const double* __restrict__ r3 = rot + 18;
    const double* __restrict__ r4 = rot + 24;
    const double* __restrict__ r5 = rot + 30;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ src_block = src + static_cast<std::size_t>(o) * block;
        double* __restrict__ dst_block = dst + static_cast<std::size_t>(o) * block;
        const double* __restrict__ src0 = src_block;
        const double* __restrict__ src1 = src_block + inner;
        const double* __restrict__ src2 = src_block + 2 * inner;
        const double* __restrict__ src3 = src_block + 3 * inner;
        const double* __restrict__ src4 = src_block + 4 * inner;
        const double* __restrict__ src5 = src_block + 5 * inner;
        double* __restrict__ dst0 = dst_block;
        double* __restrict__ dst1 = dst_block + inner;
        double* __restrict__ dst2 = dst_block + 2 * inner;
        double* __restrict__ dst3 = dst_block + 3 * inner;
        double* __restrict__ dst4 = dst_block + 4 * inner;
        double* __restrict__ dst5 = dst_block + 5 * inner;
        for (int idx = 0; idx < inner; ++idx) {
            const double s0 = src0[idx];
            const double s1 = src1[idx];
            const double s2 = src2[idx];
            const double s3 = src3[idx];
            const double s4 = src4[idx];
            const double s5 = src5[idx];
            dst0[idx] = r0[0] * s0 + r0[1] * s1 + r0[2] * s2 + r0[3] * s3 + r0[4] * s4 + r0[5] * s5;
            dst1[idx] = r1[0] * s0 + r1[1] * s1 + r1[2] * s2 + r1[3] * s3 + r1[4] * s4 + r1[5] * s5;
            dst2[idx] = r2[0] * s0 + r2[1] * s1 + r2[2] * s2 + r2[3] * s3 + r2[4] * s4 + r2[5] * s5;
            dst3[idx] = r3[0] * s0 + r3[1] * s1 + r3[2] * s2 + r3[3] * s3 + r3[4] * s4 + r3[5] * s5;
            dst4[idx] = r4[0] * s0 + r4[1] * s1 + r4[2] * s2 + r4[3] * s3 + r4[4] * s4 + r4[5] * s5;
            dst5[idx] = r5[0] * s0 + r5[1] * s1 + r5[2] * s2 + r5[3] * s3 + r5[4] * s4 + r5[5] * s5;
        }
    }
}

template <int Dim>
inline void contract_rotation_axis_fixed(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner,
    const double* __restrict__ rot)
{
    const std::size_t block = static_cast<std::size_t>(Dim) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ src_block = src + static_cast<std::size_t>(o) * block;
        double* __restrict__ dst_block = dst + static_cast<std::size_t>(o) * block;
        std::array<const double*, Dim> src_rows{};
        std::array<double*, Dim> dst_rows{};
        for (int r = 0; r < Dim; ++r) {
            src_rows[static_cast<std::size_t>(r)] =
                src_block + static_cast<std::size_t>(r) * inner;
            dst_rows[static_cast<std::size_t>(r)] =
                dst_block + static_cast<std::size_t>(r) * inner;
        }
        for (int idx = 0; idx < inner; ++idx) {
            std::array<double, Dim> s{};
            for (int r = 0; r < Dim; ++r) {
                s[static_cast<std::size_t>(r)] = src_rows[static_cast<std::size_t>(r)][idx];
            }
            for (int g = 0; g < Dim; ++g) {
                const double* __restrict__ row =
                    rot + static_cast<std::size_t>(g) * Dim;
                double sum = 0.0;
                for (int r = 0; r < Dim; ++r) {
                    sum += row[r] * s[static_cast<std::size_t>(r)];
                }
                dst_rows[static_cast<std::size_t>(g)][idx] = sum;
            }
        }
    }
}

inline void contract_rotation_axis(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int dim,
    int inner,
    const double* __restrict__ rot)
{
    if (dim == 3) {
        contract_rotation_axis_3(src, dst, outer, inner, rot);
        return;
    }
    if (dim == 6) {
        contract_rotation_axis_6(src, dst, outer, inner, rot);
        return;
    }
    if (dim == 10) {
        contract_rotation_axis_fixed<10>(src, dst, outer, inner, rot);
        return;
    }
    if (dim == 15) {
        contract_rotation_axis_fixed<15>(src, dst, outer, inner, rot);
        return;
    }
    if (dim == 21) {
        contract_rotation_axis_fixed<21>(src, dst, outer, inner, rot);
        return;
    }
    if (dim == 28) {
        contract_rotation_axis_fixed<28>(src, dst, outer, inner, rot);
        return;
    }
    contract_rotation_axis_generic(src, dst, outer, dim, inner, rot);
}

// Apply PH rotation-back for a general high-L quartet
// (la,lb,lc,ld each in {0..6}). Rotates the 4-index `rotated` tensor
// (raw rotated-frame integrals) into `global` (per-component Cartesian
// normalized, matching the convention of the existing MD x4 kernel output).
//
// Per-shell rotation matrix:
//   - l=0 (s): 1x1 identity, no work.
//   - l=1 (p): 3x3 rot_p where rot_p[i_g][i_r] = ph.rot[i_r][i_g]. This is
//              the "passive" rotation from rotated-frame p components to
//              global-frame p components.
//   - l=2 (d): 6x6 via build_d_rotation_matrix  (includes sqrt(3) factors).
//   - l=3 (f): 10x10 via build_f_rotation_matrix (sqrt(5), sqrt(15)).
//
// Implemented as 4 successive 2D contractions (one per axis) via in-place-
// style temp buffers. Production PH+MD dispatch currently uses this only
// through d shells, but the helper remains high-L capable for the PH-local
// direct Rys backend.
inline void apply_ph_rotation_back(
    const PhRotation& ph, int la, int lb, int lc, int ld,
    const double* rotated, double* global)
{
    const int na = ncart(la);
    const int nb = ncart(lb);
    const int nc = ncart(lc);
    const int nd = ncart(ld);
    const std::size_t ncart_total =
        static_cast<std::size_t>(na) * nb * nc * nd;

    if (ph_rotation_is_identity(ph.rot)) {
        std::memcpy(global, rotated, ncart_total * sizeof(double));
        apply_cart_comp_corr_4axis(la, lb, lc, ld, na, nb, nc, nd, global);
        return;
    }

    // Only contract along non-s axes. Many quartets have one or two
    // nontrivial axes, so skipping identity contractions saves a large
    // chunk of the rotation-back overhead.
    double rot_p[3][3] = {};
    double rot_d[6][6] = {};
    double rot_f[10][10] = {};
    auto& rot_generic = shell_rotation_scratch();
    std::array<bool, md_eri::kMaxAngularMomentum + 1> generic_ready{};
    const bool need_p = (la == 1 || lb == 1 || lc == 1 || ld == 1);
    const bool need_d = (la == 2 || lb == 2 || lc == 2 || ld == 2);
    const bool need_f = (la == 3 || lb == 3 || lc == 3 || ld == 3);
    if (need_p) {
        for (int i_g = 0; i_g < 3; ++i_g)
            for (int i_r = 0; i_r < 3; ++i_r)
                rot_p[i_g][i_r] = ph.rot[i_r][i_g];
    }
    if (need_d) build_d_rotation_matrix(ph.rot, rot_d);
    if (need_f) build_f_rotation_matrix(ph.rot, rot_f);

    auto pick_mat = [&](int l) -> const double* {
        if (l == 0) return nullptr;
        if (l == 1) return &rot_p[0][0];
        if (l == 2) return &rot_d[0][0];
        if (l == 3) return &rot_f[0][0];
        auto& mat = rot_generic[static_cast<std::size_t>(l)];
        const int n = ncart(l);
        mat.resize(static_cast<std::size_t>(n) * n);
        if (!generic_ready[static_cast<std::size_t>(l)]) {
            build_shell_rotation_matrix_generic(ph.rot, l, mat.data());
            generic_ready[static_cast<std::size_t>(l)] = true;
        }
        return mat.data();
    };
    const double* axis_mat[4] = {
        pick_mat(la), pick_mat(lb), pick_mat(lc), pick_mat(ld)
    };
    int remaining = 0;
    for (const double* mat : axis_mat) {
        remaining += (mat != nullptr);
    }
    if (remaining == 0) {
        std::memcpy(global, rotated, ncart_total * sizeof(double));
        return;
    }
    if (remaining == 1) {
        if (axis_mat[0] != nullptr) {
            contract_rotation_axis(rotated, global, 1, na, nb * nc * nd, axis_mat[0]);
        } else if (axis_mat[1] != nullptr) {
            contract_rotation_axis(rotated, global, na, nb, nc * nd, axis_mat[1]);
        } else if (axis_mat[2] != nullptr) {
            contract_rotation_axis(rotated, global, na * nb, nc, nd, axis_mat[2]);
        } else {
            contract_rotation_axis(rotated, global, na * nb * nc, nd, 1, axis_mat[3]);
        }
        return;
    }

    auto& tmp1 = rotation_scratch_a();
    auto& tmp2 = rotation_scratch_b();
    tmp1.resize(ncart_total);
    tmp2.resize(ncart_total);
    const double* src = rotated;
    double* scratch = tmp1.data();

    auto apply_axis = [&](const double* mat, int outer, int dim, int inner) {
        if (mat == nullptr) return;
        --remaining;
        double* dst = (remaining == 0) ? global : scratch;
        contract_rotation_axis(src, dst, outer, dim, inner, mat);
        src = dst;
        if (dst == tmp1.data()) {
            scratch = tmp2.data();
        } else if (dst == tmp2.data()) {
            scratch = tmp1.data();
        }
    };

    apply_axis(axis_mat[0], 1, na, nb * nc * nd);
    apply_axis(axis_mat[1], na, nb, nc * nd);
    apply_axis(axis_mat[2], na * nb, nc, nd);
    apply_axis(axis_mat[3], na * nb * nc, nd, 1);
}

inline bool use_generated_phmd_rotate_back()
{
    return true;  // KAGAMI default (RHF_USE_GENERATED_PHMD_ROTATE_BACK)
}

inline void apply_phmd_rotation_back(
    const PhRotation& ph, int la, int lb, int lc, int ld,
    const double* rotated, double* global)
{
    if (use_generated_phmd_rotate_back() &&
        apply_phmd_spdf_rotation_back_generated(ph, la, lb, lc, ld, rotated, global)) {
        return;
    }
    if (use_generated_phmd_rotate_back() &&
        apply_phmd_spd_rotation_back_generated(ph, la, lb, lc, ld, rotated, global)) {
        return;
    }
    apply_ph_rotation_back(ph, la, lb, lc, ld, rotated, global);
}

// PH+MD structs (PrimPairD, PhRotation), dispatch_kernel_d_ph(), and
// generated kernel declarations live in md_eri_simd.hpp.

using RysPairWork = rys::PrimitivePairContraction;

PrimitivePairCache<PrimPairD>& phmd_pool_cache()
{
    static thread_local PrimitivePairCache<PrimPairD> cache;
    return cache;
}

const std::vector<PrimPairD>& phmd_pool(const md_eri::Shell& s1, const md_eri::Shell& s2,
                                        int alt_l1, int alt_l2, double precision)
{
    return phmd_pool_cache().get(s1, s2, alt_l1, alt_l2, precision,
                                 [&](std::vector<PrimPairD>& pool) {
                                     build_phmd_pool(s1, s2, alt_l1, alt_l2, precision, pool);
                                 });
}

// Canonical PH+MD ordering of KAGAMI compute_quartet_phmd_d:
// la >= lb, lc >= ld, (la+lb) >= (lc+ld), ties broken by la >= lc.
struct PhmdCanon {
    bool swap_ab = false;
    bool swap_cd = false;
    bool swap_bk = false;
    std::array<int, 4> pos{0, 1, 2, 3};  // input position at canonical slot k
    std::array<int, 4> l{};              // canonical angular momenta
};

PhmdCanon canonicalize_phmd(const std::array<int, 4>& l)
{
    PhmdCanon c;
    c.swap_ab = l[0] < l[1];
    c.swap_cd = l[2] < l[3];
    int A = c.swap_ab ? 1 : 0, B = c.swap_ab ? 0 : 1;
    int C = c.swap_cd ? 3 : 2, D = c.swap_cd ? 2 : 3;
    const auto L = [&](int i) { return l[static_cast<std::size_t>(i)]; };
    c.swap_bk = (L(A) + L(B)) < (L(C) + L(D)) ||
                ((L(A) + L(B)) == (L(C) + L(D)) && L(A) < L(C));
    if (c.swap_bk) { std::swap(A, C); std::swap(B, D); }
    c.pos = {A, B, C, D};
    c.l = {L(A), L(B), L(C), L(D)};
    return c;
}

// Reorder a canonical (A,B,C,D) Cartesian block back to input (a,b,c,d)
// order (the final loop of KAGAMI compute_quartet_phmd_d).
void reorder_from_canonical(bool swap_ab, bool swap_cd, bool swap_bk,
                            const std::array<int, 4>& l_in,
                            const std::array<int, 4>& l_can,
                            const double* __restrict__ can, double* __restrict__ out)
{
    const int na = ncart(l_in[0]), nb = ncart(l_in[1]), nc = ncart(l_in[2]), nd = ncart(l_in[3]);
    const int nb_c = ncart(l_can[1]), nc_c = ncart(l_can[2]), nd_c = ncart(l_can[3]);
    for (int ia = 0; ia < na; ++ia)
      for (int ib = 0; ib < nb; ++ib)
        for (int ic = 0; ic < nc; ++ic)
          for (int id = 0; id < nd; ++id) {
              int cia = ia, cib = ib, cic = ic, cid = id;
              if (swap_ab) std::swap(cia, cib);
              if (swap_cd) std::swap(cic, cid);
              if (swap_bk) { std::swap(cia, cic); std::swap(cib, cid); }
              const int can_idx = ((cia * nb_c + cib) * nc_c + cic) * nd_c + cid;
              const int orig_idx = ((ia * nb + ib) * nc + ic) * nd + id;
              out[orig_idx] = can[can_idx];
          }
}

// PH+MD path for generated quartet kernels.
//
// Extracted from KAGAMI compute_quartet_phmd_d (src/scf/scf_fock_build.cpp).
// liberi changes: writes the Cartesian result into a caller buffer, drops
// the spherical branch (the public layer does the solid-harmonic
// transform), and takes the primitive-pair pools from the content-keyed
// cache above instead of KAGAMI's shell-index keyed PhmdPrimPoolCache.
void compute_quartet_phmd_d(
    const md_eri::Shell& a, const md_eri::Shell& b,
    const md_eri::Shell& c, const md_eri::Shell& d,
    double precision,
    double* __restrict__ out)
{
    phmd_pool_cache().begin();
    const std::array<const md_eri::Shell*, 4> in{&a, &b, &c, &d};
    const std::array<int, 4> l_in{a.l, b.l, c.l, d.l};
    const PhmdCanon cn = canonicalize_phmd(l_in);
    const md_eri::Shell* A = in[static_cast<std::size_t>(cn.pos[0])];
    const md_eri::Shell* B = in[static_cast<std::size_t>(cn.pos[1])];
    const md_eri::Shell* C = in[static_cast<std::size_t>(cn.pos[2])];
    const md_eri::Shell* D = in[static_cast<std::size_t>(cn.pos[3])];
    bool swap_bk = cn.swap_bk;
    std::array<int, 4> l_can = cn.l;

    // Primitive pair pools.
    const std::vector<PrimPairD>* bra_prims = &phmd_pool(*A, *B, -1, -1, precision);
    const std::vector<PrimPairD>* ket_prims = &phmd_pool(*C, *D, -1, -1, precision);
    if (l_can[0] == l_can[2] && l_can[1] == l_can[3] &&
        bra_prims->size() < ket_prims->size()) {
        std::swap(A, C);
        std::swap(B, D);
        std::swap(bra_prims, ket_prims);
        swap_bk = !swap_bk;
    }

    if (bra_prims->empty() || ket_prims->empty()) {
        std::fill(out, out + static_cast<std::size_t>(ncart(a.l)) * ncart(b.l) *
                                 ncart(c.l) * ncart(d.l), 0.0);
        return;
    }

    PhRotation ph;
    compute_ph_rotation(A->center, B->center, C->center, D->center, ph);

    // Buffer capacity covers the generated d and selected f derivative-hot kernels.
    alignas(64) double rotated[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double unrot[kPhmdMaxGeneratedQuartetSize];
    dispatch_kernel_d_ph(
        bra_prims->data(), static_cast<int>(bra_prims->size()),
        ket_prims->data(), static_cast<int>(ket_prims->size()),
        l_can[0], l_can[1], l_can[2], l_can[3], ph, rotated);
    apply_phmd_rotation_back(ph, l_can[0], l_can[1], l_can[2], l_can[3], rotated, unrot);

    // Reorder canonical (A,B,C,D) back to input (a,b,c,d).
    reorder_from_canonical(cn.swap_ab, cn.swap_cd, swap_bk, l_in, l_can, unrot, out);
}

// Per-axis Cartesian-component normalization correction. The PH+MD and Rys
// primitive kernels both emit Cartesian components with the base (L,0,0)
// normalization applied uniformly; cart_comp_corr() scales each component
// to its canonical CGTO norm. For l<=1 (s, p) the correction is 1.0.
inline void apply_cart_comp_corr_4axis(
    int la, int lb, int lc, int ld,
    int na, int nb, int nc, int nd,
    double* __restrict__ buf)
{
    std::array<double, md_eri::kMaxCartesian> corr_a{};
    std::array<double, md_eri::kMaxCartesian> corr_b{};
    std::array<double, md_eri::kMaxCartesian> corr_c{};
    std::array<double, md_eri::kMaxCartesian> corr_d{};
    bool any_corr = false;

    auto fill_corr = [&](int l, int n_dim, std::array<double, md_eri::kMaxCartesian>& corr) {
        for (int i = 0; i < n_dim; ++i) {
            double f = 1.0;
            if (l >= 2) {
                const auto& cxyz = cart_component(l, i);
                f = cart_comp_corr(cxyz.lx, cxyz.ly, cxyz.lz);
                any_corr = any_corr || (f != 1.0);
            }
            corr[static_cast<std::size_t>(i)] = f;
        }
    };
    fill_corr(la, na, corr_a);
    fill_corr(lb, nb, corr_b);
    fill_corr(lc, nc, corr_c);
    fill_corr(ld, nd, corr_d);
    if (!any_corr) return;

    double* __restrict__ p = buf;
    for (int ia = 0; ia < na; ++ia) {
        const double fa = corr_a[static_cast<std::size_t>(ia)];
        for (int ib = 0; ib < nb; ++ib) {
            const double fab = fa * corr_b[static_cast<std::size_t>(ib)];
            for (int ic = 0; ic < nc; ++ic) {
                const double fabc = fab * corr_c[static_cast<std::size_t>(ic)];
                for (int id = 0; id < nd; ++id) {
                    p[id] *= fabc * corr_d[static_cast<std::size_t>(id)];
                }
                p += nd;
            }
        }
    }
}

inline bool use_ph_direct_rys(int la, int lb, int lc, int ld)
{
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    return lmax <= 3 &&
           (la >= 3 || lb >= 3 || lc >= 3 || ld >= 3);
}

inline int full_direct_rys_lsum_min()
{
    return 3;  // KAGAMI default (RHF_DIRECT_RYS_LSUM_MIN)
}

inline bool use_full_direct_rys(int la, int lb, int lc, int ld)
{
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    const int lsum = la + lb + lc + ld;
    return lmax <= md_eri::kMaxAngularMomentum &&
           (la >= 3 || lb >= 3 || lc >= 3 || ld >= 3) &&
           lsum >= full_direct_rys_lsum_min();
}

inline int ph_direct_rys_lsum_min()
{
    return 8;  // KAGAMI default (RHF_PH_DIRECT_RYS_LSUM_MIN)
}

inline int ph_direct_rys_prim_product_min()
{
    return 1;  // KAGAMI default (RHF_PH_DIRECT_RYS_PRIM_PRODUCT_MIN)
}

inline int ph_direct_rys_term_pct_max(int lmax, long long primitive_product)
{
    // KAGAMI default: RHF_PH_DIRECT_RYS_TERM_PCT_MAX unset.

    // Measured default: f-only P4/cc-pVTZ benefits from a wider CYL
    // gate, while g+ PH3/cc-pVQZ loses to rotate/expand overhead.
    if (lmax <= 3 &&
        primitive_product >= static_cast<long long>(ph_direct_rys_prim_product_min())) {
        return 80;
    }
    return 60;
}

inline int cyl_class_count(int la, int lb)
{
    return (la + 1) * (lb + 1) * (la + lb + 2) / 2;
}

struct PhDirectRysSelection {
    bool use = false;
    bool swap = false;
    bool use_cyl = false;
    int full_terms = 0;
    int projected_terms = 0;
};

inline PhDirectRysSelection select_ph_direct_rys_backend(
    int la, int lb, int lc, int ld,
    int n_bra_pairs, int n_ket_pairs,
    bool force_enable)
{
    PhDirectRysSelection sel;
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    const long long primitive_product =
        static_cast<long long>(n_bra_pairs) * static_cast<long long>(n_ket_pairs);
    const int nAB = ncart(la) * ncart(lb);
    const int nCD = ncart(lc) * ncart(ld);
    sel.full_terms = nAB * nCD;
    sel.projected_terms = sel.full_terms;
    if (!use_ph_direct_rys(la, lb, lc, ld)) return sel;

    if (!force_enable && (la + lb + lc + ld) < ph_direct_rys_lsum_min()) {
        return sel;
    }

    const int class_ab = cyl_class_count(la, lb);
    const int class_cd = cyl_class_count(lc, ld);
    if (class_ab < nAB) {
        sel.use_cyl = true;
        sel.swap = false;
        sel.projected_terms = class_ab * nCD;
    }
    if (class_cd < nCD) {
        const int swap_terms = class_cd * nAB;
        if (!sel.use_cyl || swap_terms < sel.projected_terms) {
            sel.use_cyl = true;
            sel.swap = true;
            sel.projected_terms = swap_terms;
        }
    }

    if (!force_enable) {
        if (!sel.use_cyl) return PhDirectRysSelection{};
        const int term_pct_max =
            ph_direct_rys_term_pct_max(lmax, primitive_product);
        if (sel.projected_terms * 100 > sel.full_terms * term_pct_max) {
            return PhDirectRysSelection{};
        }
    }

    sel.use = true;
    return sel;
}

inline int direct_rys_axis_index(int lc, int mmax, int la,
                                 int l, int k, int j, int i)
{
    return (((l * (lc + 1) + k) * (mmax + 1) + j) * (la + 1) + i);
}

struct DirectRysTermBlock {
    unsigned short y_index = 0;
    unsigned short z_index = 0;
    int begin = 0;
    int end = 0;
};

struct DirectRysPlan {
    int la = 0, lb = 0, lc = 0, ld = 0;
    int na = 0, nb = 0, nc = 0, nd = 0;
    int nAB = 0, nCD = 0;
    int mmax = 0, nmax = 0;
    int nRep = 0;
    int nRepCD = 0;
    int nTerms = 0;
    int cd_reduce_mode = 0;  // 0: none, 1: CD_y only, 2: CD_x and CD_y
    bool ab_reduce_z = false;
    bool cd_reduce_z = false;
    std::vector<int> rep_of_ab;
    std::vector<int> rep_of_cd;
    std::vector<int> rep_list;
    std::vector<int> rep_cd_list;
    std::vector<int> dst_index;
    std::vector<unsigned short> x_index;
    std::vector<unsigned short> y_index;
    std::vector<unsigned short> z_index;
    std::vector<unsigned short> ph_y_index;
    std::vector<int> block_dst_index;
    std::vector<unsigned short> block_x_index;
    std::vector<DirectRysTermBlock> term_blocks;
};

struct FullDirectRysPlan {
    int la = 0, lb = 0, lc = 0, ld = 0;
    int na = 0, nb = 0, nc = 0, nd = 0;
    int mmax = 0, nmax = 0;
    int nTerms = 0;
    std::vector<int> dst_index;
    std::vector<unsigned short> x_index;
    std::vector<unsigned short> y_index;
    std::vector<unsigned short> z_index;
    std::vector<unsigned short> ph_y_index;
    std::vector<int> block_dst_index;
    std::vector<unsigned short> block_x_index;
    std::vector<DirectRysTermBlock> term_blocks;
};

template <class Plan>
inline void build_direct_rys_term_blocks(Plan& plan)
{
#if RHF_ENABLE_DIRECT_RYS_TERM_BLOCKS
    const int n = plan.nTerms;
    plan.block_dst_index.clear();
    plan.block_x_index.clear();
    plan.term_blocks.clear();
    if (n <= 0) return;

    std::vector<int> order(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) order[static_cast<std::size_t>(i)] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (plan.y_index[static_cast<std::size_t>(a)] !=
            plan.y_index[static_cast<std::size_t>(b)]) {
            return plan.y_index[static_cast<std::size_t>(a)] <
                   plan.y_index[static_cast<std::size_t>(b)];
        }
        if (plan.z_index[static_cast<std::size_t>(a)] !=
            plan.z_index[static_cast<std::size_t>(b)]) {
            return plan.z_index[static_cast<std::size_t>(a)] <
                   plan.z_index[static_cast<std::size_t>(b)];
        }
        if (plan.x_index[static_cast<std::size_t>(a)] !=
            plan.x_index[static_cast<std::size_t>(b)]) {
            return plan.x_index[static_cast<std::size_t>(a)] <
                   plan.x_index[static_cast<std::size_t>(b)];
        }
        return plan.dst_index[static_cast<std::size_t>(a)] <
               plan.dst_index[static_cast<std::size_t>(b)];
    });

    plan.block_dst_index.reserve(static_cast<std::size_t>(n));
    plan.block_x_index.reserve(static_cast<std::size_t>(n));
    plan.term_blocks.reserve(static_cast<std::size_t>(n));

    int pos = 0;
    while (pos < n) {
        const int first = order[static_cast<std::size_t>(pos)];
        DirectRysTermBlock block;
        block.y_index = plan.y_index[static_cast<std::size_t>(first)];
        block.z_index = plan.z_index[static_cast<std::size_t>(first)];
        block.begin = static_cast<int>(plan.block_dst_index.size());
        do {
            const int term = order[static_cast<std::size_t>(pos)];
            plan.block_dst_index.push_back(plan.dst_index[static_cast<std::size_t>(term)]);
            plan.block_x_index.push_back(plan.x_index[static_cast<std::size_t>(term)]);
            ++pos;
        } while (pos < n &&
                 plan.y_index[static_cast<std::size_t>(order[static_cast<std::size_t>(pos)])] == block.y_index &&
                 plan.z_index[static_cast<std::size_t>(order[static_cast<std::size_t>(pos)])] == block.z_index);
        block.end = static_cast<int>(plan.block_dst_index.size());
        plan.term_blocks.push_back(block);
    }
#else
    (void)plan;
#endif
}

inline DirectRysPlan build_direct_rys_plan(
    int la, int lb, int lc, int ld,
    int cd_reduce_mode,
    bool ab_reduce_z,
    bool cd_reduce_z)
{
    DirectRysPlan plan;
    plan.la = la;
    plan.lb = lb;
    plan.lc = lc;
    plan.ld = ld;
    plan.na = ncart(la);
    plan.nb = ncart(lb);
    plan.nc = ncart(lc);
    plan.nd = ncart(ld);
    plan.nAB = plan.na * plan.nb;
    plan.nCD = plan.nc * plan.nd;
    plan.mmax = la + lb;
    plan.nmax = lc + ld;
    plan.cd_reduce_mode = cd_reduce_mode;
    plan.ab_reduce_z = ab_reduce_z;
    plan.cd_reduce_z = cd_reduce_z;
    plan.rep_of_ab.resize(plan.nAB);
    plan.rep_of_cd.resize(plan.nCD);
    plan.rep_list.reserve(cyl_class_count(la, lb));
    plan.rep_cd_list.reserve(cd_reduce_mode == 2 ? cyl_class_count(lc, ld) : plan.nCD);

    auto pack_key = [](std::initializer_list<int> vals) {
        unsigned long long key = 0;
        for (int v : vals) {
            key = key * 16ull + static_cast<unsigned long long>(v);
        }
        return key;
    };
    auto find_or_add_rep = [](
        std::vector<unsigned long long>& keys,
        std::vector<int>& reps,
        unsigned long long key,
        int item) {
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == key) return reps[i];
        }
        keys.push_back(key);
        reps.push_back(item);
        return item;
    };

    std::vector<unsigned long long> ab_keys;
    std::vector<int> ab_reps;
    ab_keys.reserve(static_cast<std::size_t>(plan.nAB));
    ab_reps.reserve(static_cast<std::size_t>(plan.nAB));

    for (int ia = 0; ia < plan.na; ++ia) {
        for (int ib = 0; ib < plan.nb; ++ib) {
            const int ab = ia * plan.nb + ib;
            const auto& ca = cart_component(la, ia);
            const auto& cb = cart_component(lb, ib);
            const int ab_z0 = ab_reduce_z ? (ca.lz + cb.lz) : ca.lz;
            const int ab_z1 = ab_reduce_z ? 0 : cb.lz;
            const unsigned long long key =
                pack_key({ca.lx + cb.lx, ca.ly + cb.ly, ab_z0, ab_z1});
            const int rep = find_or_add_rep(ab_keys, ab_reps, key, ab);
            if (rep == ab) {
                plan.rep_list.push_back(ab);
                ++plan.nRep;
            }
            plan.rep_of_ab[ab] = rep;
        }
    }

    if (cd_reduce_mode != 0 || cd_reduce_z) {
        std::vector<unsigned long long> cd_keys;
        std::vector<int> cd_reps;
        cd_keys.reserve(static_cast<std::size_t>(plan.nCD));
        cd_reps.reserve(static_cast<std::size_t>(plan.nCD));
        for (int ic = 0; ic < plan.nc; ++ic) {
            for (int id = 0; id < plan.nd; ++id) {
                const int cd = ic * plan.nd + id;
                const auto& cc = cart_component(lc, ic);
                const auto& cdv = cart_component(ld, id);
                const int cd_x0 = (cd_reduce_mode == 2)
                    ? (cc.lx + cdv.lx)
                    : cc.lx;
                const int cd_x1 = (cd_reduce_mode == 2) ? 0 : cdv.lx;
                const int cd_y0 = (cd_reduce_mode != 0)
                    ? (cc.ly + cdv.ly)
                    : cc.ly;
                const int cd_y1 = (cd_reduce_mode != 0) ? 0 : cdv.ly;
                const int cd_z0 = cd_reduce_z ? (cc.lz + cdv.lz) : cc.lz;
                const int cd_z1 = cd_reduce_z ? 0 : cdv.lz;
                const unsigned long long key =
                    pack_key({cd_x0, cd_x1, cd_y0, cd_y1, cd_z0, cd_z1});
                const int rep = find_or_add_rep(cd_keys, cd_reps, key, cd);
                if (rep == cd) {
                    plan.rep_cd_list.push_back(cd);
                    ++plan.nRepCD;
                }
                plan.rep_of_cd[cd] = rep;
            }
        }
    } else {
        plan.nRepCD = plan.nCD;
        for (int cd = 0; cd < plan.nCD; ++cd) {
            plan.rep_of_cd[cd] = cd;
            plan.rep_cd_list.push_back(cd);
        }
    }

    plan.dst_index.reserve(static_cast<std::size_t>(plan.nRep) * plan.nRepCD);
    plan.x_index.reserve(static_cast<std::size_t>(plan.nRep) * plan.nRepCD);
    plan.y_index.reserve(static_cast<std::size_t>(plan.nRep) * plan.nRepCD);
    plan.z_index.reserve(static_cast<std::size_t>(plan.nRep) * plan.nRepCD);
    plan.ph_y_index.reserve(static_cast<std::size_t>(plan.nRep) * plan.nRepCD);

    for (int r = 0; r < plan.nRep; ++r) {
        const int ab = plan.rep_list[static_cast<std::size_t>(r)];
        const int ia = ab / plan.nb;
        const int ib = ab % plan.nb;
        const auto& ca = cart_component(la, ia);
        const auto& cb = cart_component(lb, ib);
        for (int rcd = 0; rcd < plan.nRepCD; ++rcd) {
            const int cd = plan.rep_cd_list[static_cast<std::size_t>(rcd)];
            const int ic = cd / plan.nd;
            const int id = cd % plan.nd;
            const auto& cc = cart_component(lc, ic);
            const auto& cdv = cart_component(ld, id);
            const int dst = ab * plan.nCD + cd;
            const auto ix = static_cast<unsigned short>(
                direct_rys_axis_index(lc, plan.mmax, la,
                                      cdv.lx, cc.lx, cb.lx, ca.lx));
            const auto iy = static_cast<unsigned short>(
                direct_rys_axis_index(lc, plan.mmax, la,
                                      cdv.ly, cc.ly, cb.ly, ca.ly));
            const auto iz = static_cast<unsigned short>(
                direct_rys_axis_index(lc, plan.mmax, la,
                                      cdv.lz, cc.lz, cb.lz, ca.lz));
            const auto iy_ph = static_cast<unsigned short>(
                (cc.ly + cdv.ly) * (plan.mmax + 1) + (ca.ly + cb.ly));
            plan.dst_index.push_back(dst);
            plan.x_index.push_back(ix);
            plan.y_index.push_back(iy);
            plan.z_index.push_back(iz);
            plan.ph_y_index.push_back(iy_ph);
            ++plan.nTerms;
        }
    }

    build_direct_rys_term_blocks(plan);
    return plan;
}

inline const DirectRysPlan& get_direct_rys_plan(
    int la, int lb, int lc, int ld,
    int cd_reduce_mode = 0,
    bool ab_reduce_z = false,
    bool cd_reduce_z = false)
{
    constexpr int kDirectRysPlanVariants = 3 * 2 * 2;
    static std::array<DirectRysPlan, kDirectRysPlanVariants * kQuartetTypeCount> cache{};
    static std::array<std::once_flag, kDirectRysPlanVariants * kQuartetTypeCount> once{};
    const int idx = quartet_l_index(la, lb, lc, ld);
    if (cd_reduce_mode < 0) cd_reduce_mode = 0;
    if (cd_reduce_mode > 2) cd_reduce_mode = 2;
    const int variant =
        cd_reduce_mode + 3 * ((ab_reduce_z ? 1 : 0) + 2 * (cd_reduce_z ? 1 : 0));
    const int cache_idx =
        variant * kQuartetTypeCount + idx;
    const auto cache_pos = static_cast<std::size_t>(cache_idx);
    std::call_once(once[cache_pos], [&] {
        cache[cache_idx] = build_direct_rys_plan(
            la, lb, lc, ld, cd_reduce_mode, ab_reduce_z, cd_reduce_z);
    });
    return cache[cache_idx];
}

inline FullDirectRysPlan build_full_direct_rys_plan(int la, int lb, int lc, int ld)
{
    FullDirectRysPlan plan;
    plan.la = la;
    plan.lb = lb;
    plan.lc = lc;
    plan.ld = ld;
    plan.na = ncart(la);
    plan.nb = ncart(lb);
    plan.nc = ncart(lc);
    plan.nd = ncart(ld);
    plan.mmax = la + lb;
    plan.nmax = lc + ld;
    const std::size_t n_terms =
        static_cast<std::size_t>(plan.na) * plan.nb * plan.nc * plan.nd;
    plan.dst_index.reserve(n_terms);
    plan.x_index.reserve(n_terms);
    plan.y_index.reserve(n_terms);
    plan.z_index.reserve(n_terms);
    plan.ph_y_index.reserve(n_terms);

    for (int ia = 0; ia < plan.na; ++ia) {
        const auto& ca = cart_component(la, ia);
        for (int ib = 0; ib < plan.nb; ++ib) {
            const auto& cb = cart_component(lb, ib);
            for (int ic = 0; ic < plan.nc; ++ic) {
                const auto& cc = cart_component(lc, ic);
                for (int id = 0; id < plan.nd; ++id) {
                    const auto& cdv = cart_component(ld, id);
                    const int dst =
                        ((ia * plan.nb + ib) * plan.nc + ic) * plan.nd + id;
                    const auto ix = static_cast<unsigned short>(
                        direct_rys_axis_index(lc, plan.mmax, la,
                                              cdv.lx, cc.lx, cb.lx, ca.lx));
                    const auto iy = static_cast<unsigned short>(
                        direct_rys_axis_index(lc, plan.mmax, la,
                                              cdv.ly, cc.ly, cb.ly, ca.ly));
                    const auto iz = static_cast<unsigned short>(
                        direct_rys_axis_index(lc, plan.mmax, la,
                                              cdv.lz, cc.lz, cb.lz, ca.lz));
                    const auto iy_ph = static_cast<unsigned short>(
                        (cc.ly + cdv.ly) * (plan.mmax + 1) + (ca.ly + cb.ly));
                    plan.dst_index.push_back(dst);
                    plan.x_index.push_back(ix);
                    plan.y_index.push_back(iy);
                    plan.z_index.push_back(iz);
                    plan.ph_y_index.push_back(iy_ph);
                    ++plan.nTerms;
                }
            }
        }
    }

    build_direct_rys_term_blocks(plan);
    return plan;
}

inline const FullDirectRysPlan& get_full_direct_rys_plan(
    int la, int lb, int lc, int ld)
{
    static std::array<FullDirectRysPlan, kQuartetLBase * kQuartetLBase * kQuartetLBase * kQuartetLBase> cache{};
    static std::array<std::once_flag, kQuartetLBase * kQuartetLBase * kQuartetLBase * kQuartetLBase> once{};
    const int idx = quartet_l_index(la, lb, lc, ld);
    const auto cache_pos = static_cast<std::size_t>(idx);
    std::call_once(once[cache_pos], [&] {
        cache[idx] = build_full_direct_rys_plan(la, lb, lc, ld);
    });
    return cache[idx];
}

inline void rotate_point_to_ph(
    const PhRotation& ph,
    const double origin[3],
    const double point[3],
    double out[3])
{
    const double dx = point[0] - origin[0];
    const double dy = point[1] - origin[1];
    const double dz = point[2] - origin[2];
    out[0] = ph.rot[0][0] * dx + ph.rot[0][1] * dy + ph.rot[0][2] * dz;
    out[1] = ph.rot[1][0] * dx + ph.rot[1][1] * dy + ph.rot[1][2] * dz;
    out[2] = ph.rot[2][0] * dx + ph.rot[2][1] * dy + ph.rot[2][2] * dz;
}

template <bool ZeroXYZKL, bool ZeroXYZIJ>
inline void build_direct_rys_axis_simd_impl(
    int la, int lb, int lc, int ld,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    double xyzkl, double xyzij,
    Simd* __restrict__ buf)
{
    const int mmax = la + lb;
    const int nmax = lc + ld;

    auto IDX = [&](int l, int k, int j, int i) {
        return direct_rys_axis_index(lc, mmax, la, l, k, j, i);
    };

    const Simd one(1.0);
    const Simd v_xyzkl(ZeroXYZKL ? 0.0 : xyzkl);
    const Simd v_xyzij(ZeroXYZIJ ? 0.0 : xyzij);

    buf[IDX(0, 0, 0, 0)] = one;
    if (nmax >= 1) {
        buf[IDX(1, 0, 0, 0)] = c00;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, 0, 0)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, 0, 0)] +
                c00 * buf[IDX(l - 1, 0, 0, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 0, 1, 0)] = cp00;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, 0, j, 0)] =
                Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, 0, j - 2, 0)] +
                cp00 * buf[IDX(0, 0, j - 1, 0)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 0, 1, 0)] = b00 + c00 * cp00;
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, 0, j, 0)] =
                    Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, 0, j - 2, 0)] +
                    b00 * buf[IDX(0, 0, j - 1, 0)] +
                    cp00 * buf[IDX(1, 0, j - 1, 0)];
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, j, 0)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, j, 0)] +
                Simd(static_cast<double>(j)) * b00 * buf[IDX(l - 1, 0, j - 1, 0)] +
                c00 * buf[IDX(l - 1, 0, j, 0)];
        }
    }

    for (int j = 0; j <= mmax; ++j) {
        for (int k = 1; k <= lc; ++k) {
            const int lmax = nmax - k;
            if constexpr (ZeroXYZKL) {
                for (int l = 0; l <= lmax; ++l) {
                    buf[IDX(l, k, j, 0)] = buf[IDX(l + 1, k - 1, j, 0)];
                }
            } else {
                for (int l = 0; l <= lmax; ++l) {
                    buf[IDX(l, k, j, 0)] =
                        buf[IDX(l + 1, k - 1, j, 0)] -
                        v_xyzkl * buf[IDX(l, k - 1, j, 0)];
                }
            }
        }
    }

    for (int i = 1; i <= la; ++i) {
        for (int j = 0; j <= mmax - i; ++j) {
            for (int k = 0; k <= lc; ++k) {
                const int lmax = nmax - k;
                if constexpr (ZeroXYZIJ) {
                    for (int l = 0; l <= lmax; ++l) {
                        buf[IDX(l, k, j, i)] = buf[IDX(l, k, j + 1, i - 1)];
                    }
                } else {
                    for (int l = 0; l <= lmax; ++l) {
                        buf[IDX(l, k, j, i)] =
                            buf[IDX(l, k, j + 1, i - 1)] -
                            v_xyzij * buf[IDX(l, k, j, i - 1)];
                    }
                }
            }
        }
    }
}

inline void build_direct_rys_axis_simd_ph_y(
    int la, int lb, int lc, int ld,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    Simd* __restrict__ buf)
{
    // PH rotation makes AB_y = CD_y = 0. The transfer recurrences then reduce
    // to I(l,k,j,i) = I(l+k,0,j+i,0), so the y axis only needs this 2D table.
    const int mmax = la + lb;
    const int nmax = lc + ld;
    auto IDX = [&](int lsum, int jsum) {
        return lsum * (mmax + 1) + jsum;
    };

    const Simd one(1.0);
    buf[IDX(0, 0)] = one;
    if (nmax >= 1) {
        buf[IDX(1, 0)] = c00;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0)] +
                c00 * buf[IDX(l - 1, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 1)] = cp00;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, j)] =
                Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, j - 2)] +
                cp00 * buf[IDX(0, j - 1)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 1)] = b00 + c00 * cp00;
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, j)] =
                    Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, j - 2)] +
                    b00 * buf[IDX(0, j - 1)] +
                    cp00 * buf[IDX(1, j - 1)];
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, j)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, j)] +
                Simd(static_cast<double>(j)) * b00 * buf[IDX(l - 1, j - 1)] +
                c00 * buf[IDX(l - 1, j)];
        }
    }
}

inline void build_direct_rys_axis_simd(
    int la, int lb, int lc, int ld,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    double xyzkl, double xyzij,
    Simd* __restrict__ buf)
{
    const bool zero_xyzkl = (xyzkl == 0.0);
    const bool zero_xyzij = (xyzij == 0.0);
    if (zero_xyzkl) {
        if (zero_xyzij) {
            build_direct_rys_axis_simd_impl<true, true>(
                la, lb, lc, ld, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        } else {
            build_direct_rys_axis_simd_impl<true, false>(
                la, lb, lc, ld, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        }
    } else {
        if (zero_xyzij) {
            build_direct_rys_axis_simd_impl<false, true>(
                la, lb, lc, ld, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        } else {
            build_direct_rys_axis_simd_impl<false, false>(
                la, lb, lc, ld, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        }
    }
}

struct DirectRysPreparedPair {
    double center[3]{};
    double minus_second[3]{};
    double zeta = 0.0;
    double half_inv = 0.0;
    double pref = 0.0;
};

struct DirectRysFrame {
    double rotate_origin[3]{};
    double bra_second[3]{};
    double ket_second[3]{};
    double AB[3]{};
    double CD[3]{};
    bool rotate_points = false;
    bool needs_rotate_back = false;
    PhRotation ph{};
};

inline int pad_direct_rys_pairs_to_simd(int n_pairs)
{
    return ((n_pairs + kSimdW - 1) / kSimdW) * kSimdW;
}

inline DirectRysFrame prepare_direct_frame_global(
    const double A[3], const double B[3],
    const double C[3], const double D[3])
{
    DirectRysFrame frame;
    for (int k = 0; k < 3; ++k) {
        frame.rotate_origin[k] = A[k];
        frame.bra_second[k] = B[k];
        frame.ket_second[k] = D[k];
        frame.AB[k] = A[k] - B[k];
        frame.CD[k] = C[k] - D[k];
    }
    return frame;
}

inline DirectRysFrame prepare_direct_frame_ph(
    const double A[3], const double B[3],
    const double C[3], const double D[3])
{
    DirectRysFrame frame;
    frame.rotate_points = true;
    frame.needs_rotate_back = true;
    for (int k = 0; k < 3; ++k) {
        frame.rotate_origin[k] = A[k];
    }
    compute_ph_rotation(A, B, C, D, frame.ph);
    frame.bra_second[0] = 0.0;
    frame.bra_second[1] = 0.0;
    frame.bra_second[2] = frame.ph.rij;
    frame.ket_second[0] = frame.ph.xyzik[0] + frame.ph.xzkl[0];
    frame.ket_second[1] = frame.ph.xyzik[1];
    frame.ket_second[2] = frame.ph.xyzik[2] + frame.ph.xzkl[1];
    frame.AB[0] = 0.0;
    frame.AB[1] = 0.0;
    frame.AB[2] = -frame.ph.rij;
    frame.CD[0] = -frame.ph.xzkl[0];
    frame.CD[1] = 0.0;
    frame.CD[2] = -frame.ph.xzkl[1];
    return frame;
}

inline std::vector<DirectRysPreparedPair>& direct_rys_bra_buffer()
{
    static thread_local std::vector<DirectRysPreparedPair> buf;
    return buf;
}

inline std::vector<DirectRysPreparedPair>& direct_rys_ket_buffer()
{
    static thread_local std::vector<DirectRysPreparedPair> buf;
    return buf;
}

inline std::vector<Simd>& direct_rys_axis_x_buffer()
{
    static thread_local std::vector<Simd> buf;
    return buf;
}

inline std::vector<Simd>& direct_rys_axis_y_buffer()
{
    static thread_local std::vector<Simd> buf;
    return buf;
}

inline std::vector<Simd>& direct_rys_axis_z_buffer()
{
    static thread_local std::vector<Simd> buf;
    return buf;
}

inline std::vector<double>& direct_rys_axis_x_scalar_buffer()
{
    static thread_local std::vector<double> buf;
    return buf;
}

inline std::vector<double>& direct_rys_axis_y_scalar_buffer()
{
    static thread_local std::vector<double> buf;
    return buf;
}

inline std::vector<double>& direct_rys_axis_z_scalar_buffer()
{
    static thread_local std::vector<double> buf;
    return buf;
}

inline std::vector<double>& direct_rys_rotated_buffer()
{
    static thread_local std::vector<double> buf;
    return buf;
}

inline void prepare_direct_pairs_in_frame(
    const DirectRysFrame& frame,
    const RysPairWork* src_pairs,
    int n_src_pairs,
    const double second[3],
    bool pad_to_simd,
    std::vector<DirectRysPreparedPair>& dst_pairs)
{
    const int n_dst_pairs =
        pad_to_simd ? pad_direct_rys_pairs_to_simd(n_src_pairs) : n_src_pairs;
    dst_pairs.resize(static_cast<std::size_t>(n_dst_pairs));

    for (int ip = 0; ip < n_src_pairs; ++ip) {
        const auto& src = src_pairs[ip];
        auto& dst = dst_pairs[static_cast<std::size_t>(ip)];
        dst.zeta = src.pair.zeta;
        dst.half_inv = 0.5 / src.pair.zeta;
        dst.pref = src.coef * src.pair.exp_scale / src.pair.zeta;
        if (frame.rotate_points) {
            rotate_point_to_ph(frame.ph, frame.rotate_origin, src.pair.center, dst.center);
        } else {
            for (int k = 0; k < 3; ++k) {
                dst.center[k] = src.pair.center[k];
            }
        }
        for (int k = 0; k < 3; ++k) {
            dst.minus_second[k] = dst.center[k] - second[k];
        }
    }

    for (int ip = n_src_pairs; ip < n_dst_pairs; ++ip) {
        auto& dst = dst_pairs[static_cast<std::size_t>(ip)];
        dst.zeta = 1.0;
        dst.half_inv = 0.5;
        dst.pref = 0.0;
        for (int k = 0; k < 3; ++k) {
            dst.center[k] = 0.0;
            dst.minus_second[k] = 0.0;
        }
    }
}

template <bool ZeroXYZKL, bool ZeroXYZIJ>
inline void build_direct_rys_axis_scalar_impl(
    int la, int lb, int lc, int ld,
    double c00, double cp00,
    double b10, double b00, double bp01,
    double xyzkl, double xyzij,
    double* __restrict__ buf)
{
    const int mmax = la + lb;
    const int nmax = lc + ld;

    auto IDX = [&](int l, int k, int j, int i) {
        return direct_rys_axis_index(lc, mmax, la, l, k, j, i);
    };

    const double v_xyzkl = ZeroXYZKL ? 0.0 : xyzkl;
    const double v_xyzij = ZeroXYZIJ ? 0.0 : xyzij;

    buf[IDX(0, 0, 0, 0)] = 1.0;
    if (nmax >= 1) {
        buf[IDX(1, 0, 0, 0)] = c00;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, 0, 0)] =
                static_cast<double>(l - 1) * b10 * buf[IDX(l - 2, 0, 0, 0)] +
                c00 * buf[IDX(l - 1, 0, 0, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 0, 1, 0)] = cp00;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, 0, j, 0)] =
                static_cast<double>(j - 1) * bp01 * buf[IDX(0, 0, j - 2, 0)] +
                cp00 * buf[IDX(0, 0, j - 1, 0)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 0, 1, 0)] = b00 + c00 * cp00;
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, 0, j, 0)] =
                    static_cast<double>(j - 1) * bp01 * buf[IDX(1, 0, j - 2, 0)] +
                    b00 * buf[IDX(0, 0, j - 1, 0)] +
                    cp00 * buf[IDX(1, 0, j - 1, 0)];
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, j, 0)] =
                static_cast<double>(l - 1) * b10 * buf[IDX(l - 2, 0, j, 0)] +
                static_cast<double>(j) * b00 * buf[IDX(l - 1, 0, j - 1, 0)] +
                c00 * buf[IDX(l - 1, 0, j, 0)];
        }
    }

    for (int j = 0; j <= mmax; ++j) {
        for (int k = 1; k <= lc; ++k) {
            const int lmax = nmax - k;
            if constexpr (ZeroXYZKL) {
                for (int l = 0; l <= lmax; ++l) {
                    buf[IDX(l, k, j, 0)] = buf[IDX(l + 1, k - 1, j, 0)];
                }
            } else {
                for (int l = 0; l <= lmax; ++l) {
                    buf[IDX(l, k, j, 0)] =
                        buf[IDX(l + 1, k - 1, j, 0)] -
                        v_xyzkl * buf[IDX(l, k - 1, j, 0)];
                }
            }
        }
    }

    for (int i = 1; i <= la; ++i) {
        for (int j = 0; j <= mmax - i; ++j) {
            for (int k = 0; k <= lc; ++k) {
                const int lmax = nmax - k;
                if constexpr (ZeroXYZIJ) {
                    for (int l = 0; l <= lmax; ++l) {
                        buf[IDX(l, k, j, i)] = buf[IDX(l, k, j + 1, i - 1)];
                    }
                } else {
                    for (int l = 0; l <= lmax; ++l) {
                        buf[IDX(l, k, j, i)] =
                            buf[IDX(l, k, j + 1, i - 1)] -
                            v_xyzij * buf[IDX(l, k, j, i - 1)];
                    }
                }
            }
        }
    }
}

inline void build_direct_rys_axis_scalar_ph_y(
    int la, int lb, int lc, int ld,
    double c00, double cp00,
    double b10, double b00, double bp01,
    double* __restrict__ buf)
{
    const int mmax = la + lb;
    const int nmax = lc + ld;
    auto IDX = [&](int lsum, int jsum) {
        return lsum * (mmax + 1) + jsum;
    };

    (void)lb;
    (void)ld;

    buf[IDX(0, 0)] = 1.0;
    if (nmax >= 1) {
        buf[IDX(1, 0)] = c00;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0)] =
                static_cast<double>(l - 1) * b10 * buf[IDX(l - 2, 0)] +
                c00 * buf[IDX(l - 1, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 1)] = cp00;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, j)] =
                static_cast<double>(j - 1) * bp01 * buf[IDX(0, j - 2)] +
                cp00 * buf[IDX(0, j - 1)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 1)] = b00 + c00 * cp00;
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, j)] =
                    static_cast<double>(j - 1) * bp01 * buf[IDX(1, j - 2)] +
                    b00 * buf[IDX(0, j - 1)] +
                    cp00 * buf[IDX(1, j - 1)];
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, j)] =
                static_cast<double>(l - 1) * b10 * buf[IDX(l - 2, j)] +
                static_cast<double>(j) * b00 * buf[IDX(l - 1, j - 1)] +
                c00 * buf[IDX(l - 1, j)];
        }
    }
}

inline void build_direct_rys_axis_scalar(
    int la, int lb, int lc, int ld,
    double c00, double cp00,
    double b10, double b00, double bp01,
    double xyzkl, double xyzij,
    double* __restrict__ buf)
{
    const bool zero_xyzkl = (xyzkl == 0.0);
    const bool zero_xyzij = (xyzij == 0.0);
    if (zero_xyzkl) {
        if (zero_xyzij) {
            build_direct_rys_axis_scalar_impl<true, true>(
                la, lb, lc, ld, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        } else {
            build_direct_rys_axis_scalar_impl<true, false>(
                la, lb, lc, ld, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        }
    } else {
        if (zero_xyzij) {
            build_direct_rys_axis_scalar_impl<false, true>(
                la, lb, lc, ld, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        } else {
            build_direct_rys_axis_scalar_impl<false, false>(
                la, lb, lc, ld, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        }
    }
}

template <bool PhFrame, class Plan>
inline void accumulate_direct_tensor_scalar(
    int la, int lb, int lc, int ld,
    const double AB[3], const double CD[3],
    const DirectRysPreparedPair* bra_pairs, int n_bra_pairs,
    const DirectRysPreparedPair* ket_pairs, int n_ket_pairs,
    const Plan& plan,
    double* __restrict__ acc)
{
    alignas(64) double t2[rys::N_RYS_MAX];
    alignas(64) double W[rys::N_RYS_MAX];
    const int nroots = (la + lb + lc + ld) / 2 + 1;
    const int axis_size = (plan.nmax + 1) * (lc + 1) * (plan.mmax + 1) * (la + 1);
    const int axis_y_size = PhFrame ? (plan.nmax + 1) * (plan.mmax + 1) : axis_size;
    auto& axis_x = direct_rys_axis_x_scalar_buffer();
    auto& axis_y = direct_rys_axis_y_scalar_buffer();
    auto& axis_z = direct_rys_axis_z_scalar_buffer();
    axis_x.resize(static_cast<std::size_t>(axis_size));
    axis_y.resize(static_cast<std::size_t>(axis_y_size));
    axis_z.resize(static_cast<std::size_t>(axis_size));
    const auto* __restrict__ dst_index = plan.dst_index.data();
    const auto* __restrict__ x_index = plan.x_index.data();
    const auto* __restrict__ y_index =
        PhFrame ? plan.ph_y_index.data() : plan.y_index.data();
    const auto* __restrict__ z_index = plan.z_index.data();

    for (int ibp = 0; ibp < n_bra_pairs; ++ibp) {
        const auto& bp = bra_pairs[ibp];
        for (int ikp = 0; ikp < n_ket_pairs; ++ikp) {
            const auto& kp = ket_pairs[ikp];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double ex41h = 0.5 * ex41;
            const double pair_pref =
                kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = bp.zeta * kp.zeta * ex41 *
                             (pqx * pqx + pqy * pqy + pqz * pqz);
            rys::roots_weights(nroots, T, t2, W);
            const double b10t = bp.zeta * kp.half_inv * ex41;
            const double bp01t = kp.zeta * bp.half_inv * ex41;
            const double cx = bp.zeta * pqx * ex41;
            const double cy = bp.zeta * pqy * ex41;
            const double cz = bp.zeta * pqz * ex41;
            const double cpx = kp.zeta * pqx * ex41;
            const double cpy = kp.zeta * pqy * ex41;
            const double cpz = kp.zeta * pqz * ex41;

            for (int iroot = 0; iroot < nroots; ++iroot) {
                const double tr = t2[iroot];
                const double root_pref = pair_pref * W[iroot];
                const double b00 = ex41h * tr;
                const double b10 = kp.half_inv - b10t * tr;
                const double bp01 = bp.half_inv - bp01t * tr;

                if constexpr (PhFrame) {
                    build_direct_rys_axis_scalar(
                        la, lb, lc, ld,
                        kp.minus_second[0] + cx * tr,
                        bp.minus_second[0] - cpx * tr,
                        b10, b00, bp01, CD[0], AB[0], axis_x.data());
                    build_direct_rys_axis_scalar_ph_y(
                        la, lb, lc, ld,
                        kp.minus_second[1] + cy * tr,
                        bp.minus_second[1] - cpy * tr,
                        b10, b00, bp01, axis_y.data());
                    build_direct_rys_axis_scalar(
                        la, lb, lc, ld,
                        kp.minus_second[2] + cz * tr,
                        bp.minus_second[2] - cpz * tr,
                        b10, b00, bp01, CD[2], AB[2], axis_z.data());
                } else {
                    build_direct_rys_axis_scalar(
                        la, lb, lc, ld,
                        kp.minus_second[0] + cx * tr,
                        bp.minus_second[0] - cpx * tr,
                        b10, b00, bp01, CD[0], AB[0], axis_x.data());
                    build_direct_rys_axis_scalar(
                        la, lb, lc, ld,
                        kp.minus_second[1] + cy * tr,
                        bp.minus_second[1] - cpy * tr,
                        b10, b00, bp01, CD[1], AB[1], axis_y.data());
                    build_direct_rys_axis_scalar(
                        la, lb, lc, ld,
                        kp.minus_second[2] + cz * tr,
                        bp.minus_second[2] - cpz * tr,
                        b10, b00, bp01, CD[2], AB[2], axis_z.data());
                }

                for (int term = 0; term < plan.nTerms; ++term) {
                    acc[dst_index[term]] +=
                        root_pref *
                        axis_x[x_index[term]] *
                        axis_y[y_index[term]] *
                        axis_z[z_index[term]];
                }
            }
        }
    }
}

template <bool PhFrame, class Plan>
inline void accumulate_direct_tensor_simd(
    int la, int lb, int lc, int ld,
    const double AB[3], const double CD[3],
    const DirectRysPreparedPair* bra_pairs, int n_bra_pairs,
    const DirectRysPreparedPair* ket_pairs, int n_ket_pairs,
    const Plan& plan,
    double* __restrict__ acc)
{
#if RHF_ENABLE_DIRECT_RYS_TERM_BLOCKS
    static const bool use_term_blocks = env_flag_enabled("RHF_DIRECT_RYS_TERM_BLOCKS");
#endif
    alignas(64) double t2_lane[kSimdW][rys::N_RYS_MAX];
    alignas(64) double W_lane[kSimdW][rys::N_RYS_MAX];
    const int nroots = (la + lb + lc + ld) / 2 + 1;
    const int axis_size = (plan.nmax + 1) * (lc + 1) * (plan.mmax + 1) * (la + 1);
    const int axis_y_size = PhFrame ? (plan.nmax + 1) * (plan.mmax + 1) : axis_size;
    auto& axis_x = direct_rys_axis_x_buffer();
    auto& axis_y = direct_rys_axis_y_buffer();
    auto& axis_z = direct_rys_axis_z_buffer();
    axis_x.resize(static_cast<std::size_t>(axis_size));
    axis_y.resize(static_cast<std::size_t>(axis_y_size));
    axis_z.resize(static_cast<std::size_t>(axis_size));
    const auto* __restrict__ dst_index = plan.dst_index.data();
    const auto* __restrict__ x_index = plan.x_index.data();
    const auto* __restrict__ y_index =
        PhFrame ? plan.ph_y_index.data() : plan.y_index.data();
    const auto* __restrict__ z_index = plan.z_index.data();
#if RHF_ENABLE_DIRECT_RYS_TERM_BLOCKS
    const auto* __restrict__ block_dst_index = plan.block_dst_index.data();
    const auto* __restrict__ block_x_index = plan.block_x_index.data();
#endif

    for (int ibp = 0; ibp < n_bra_pairs; ++ibp) {
        const auto& bp = bra_pairs[ibp];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        for (int ikp0 = 0; ikp0 < n_ket_pairs; ikp0 += kSimdW) {
            const auto& k0 = ket_pairs[ikp0 + 0];
            const auto& k1 = ket_pairs[ikp0 + 1];
            const auto& k2 = ket_pairs[ikp0 + 2];
            const auto& k3 = ket_pairs[ikp0 + 3];

            const Simd v_k_half_inv =
                make_simd4(k0.half_inv, k1.half_inv, k2.half_inv, k3.half_inv);
            const Simd v_k_m2x =
                make_simd4(k0.minus_second[0], k1.minus_second[0], k2.minus_second[0], k3.minus_second[0]);
            const Simd v_k_m2y =
                make_simd4(k0.minus_second[1], k1.minus_second[1], k2.minus_second[1], k3.minus_second[1]);
            const Simd v_k_m2z =
                make_simd4(k0.minus_second[2], k1.minus_second[2], k2.minus_second[2], k3.minus_second[2]);

            alignas(64) double ex41_lane[kSimdW];
            alignas(64) double pair_pref_lane[kSimdW];
            alignas(64) double b10t_lane[kSimdW];
            alignas(64) double bp01t_lane[kSimdW];
            alignas(64) double cx_lane[kSimdW];
            alignas(64) double cy_lane[kSimdW];
            alignas(64) double cz_lane[kSimdW];
            alignas(64) double cpx_lane[kSimdW];
            alignas(64) double cpy_lane[kSimdW];
            alignas(64) double cpz_lane[kSimdW];

            const DirectRysPreparedPair* kblock[kSimdW] = {&k0, &k1, &k2, &k3};
            for (int lane = 0; lane < kSimdW; ++lane) {
                const auto& kp = *kblock[lane];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                ex41_lane[lane] = ex41;
                pair_pref_lane[lane] =
                    kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = bp.zeta * kp.zeta * ex41 *
                                 (pqx * pqx + pqy * pqy + pqz * pqz);
                rys::roots_weights(nroots, T, t2_lane[lane], W_lane[lane]);
                b10t_lane[lane] = bp.zeta * kp.half_inv * ex41;
                bp01t_lane[lane] = kp.zeta * bp.half_inv * ex41;
                cx_lane[lane] = bp.zeta * pqx * ex41;
                cy_lane[lane] = bp.zeta * pqy * ex41;
                cz_lane[lane] = bp.zeta * pqz * ex41;
                cpx_lane[lane] = kp.zeta * pqx * ex41;
                cpy_lane[lane] = kp.zeta * pqy * ex41;
                cpz_lane[lane] = kp.zeta * pqz * ex41;
            }

            const Simd v_ex41h = make_simd4(
                0.5 * ex41_lane[0], 0.5 * ex41_lane[1],
                0.5 * ex41_lane[2], 0.5 * ex41_lane[3]);
            const Simd v_b10t = make_simd4(
                b10t_lane[0], b10t_lane[1], b10t_lane[2], b10t_lane[3]);
            const Simd v_bp01t = make_simd4(
                bp01t_lane[0], bp01t_lane[1], bp01t_lane[2], bp01t_lane[3]);
            const Simd v_cx = make_simd4(
                cx_lane[0], cx_lane[1], cx_lane[2], cx_lane[3]);
            const Simd v_cy = make_simd4(
                cy_lane[0], cy_lane[1], cy_lane[2], cy_lane[3]);
            const Simd v_cz = make_simd4(
                cz_lane[0], cz_lane[1], cz_lane[2], cz_lane[3]);
            const Simd v_cpx = make_simd4(
                cpx_lane[0], cpx_lane[1], cpx_lane[2], cpx_lane[3]);
            const Simd v_cpy = make_simd4(
                cpy_lane[0], cpy_lane[1], cpy_lane[2], cpy_lane[3]);
            const Simd v_cpz = make_simd4(
                cpz_lane[0], cpz_lane[1], cpz_lane[2], cpz_lane[3]);

            for (int iroot = 0; iroot < nroots; ++iroot) {
                const Simd v_tr = make_simd4(
                    t2_lane[0][iroot], t2_lane[1][iroot],
                    t2_lane[2][iroot], t2_lane[3][iroot]);
                const Simd v_root_pref = make_simd4(
                    pair_pref_lane[0] * W_lane[0][iroot],
                    pair_pref_lane[1] * W_lane[1][iroot],
                    pair_pref_lane[2] * W_lane[2][iroot],
                    pair_pref_lane[3] * W_lane[3][iroot]);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                if constexpr (PhFrame) {
                    if (CD[0] == 0.0) {
                        build_direct_rys_axis_simd_impl<true, true>(
                            la, lb, lc, ld,
                            v_k_m2x + v_cx * v_tr,
                            v_bp_m2x - v_cpx * v_tr,
                            v_b10, v_b00, v_bp01, CD[0], AB[0], axis_x.data());
                    } else {
                        build_direct_rys_axis_simd_impl<false, true>(
                            la, lb, lc, ld,
                            v_k_m2x + v_cx * v_tr,
                            v_bp_m2x - v_cpx * v_tr,
                            v_b10, v_b00, v_bp01, CD[0], AB[0], axis_x.data());
                    }
                    build_direct_rys_axis_simd_ph_y(
                        la, lb, lc, ld,
                        v_k_m2y + v_cy * v_tr,
                        v_bp_m2y - v_cpy * v_tr,
                        v_b10, v_b00, v_bp01, axis_y.data());
                    build_direct_rys_axis_simd(
                        la, lb, lc, ld,
                        v_k_m2z + v_cz * v_tr,
                        v_bp_m2z - v_cpz * v_tr,
                        v_b10, v_b00, v_bp01, CD[2], AB[2], axis_z.data());
                } else {
                    build_direct_rys_axis_simd(
                        la, lb, lc, ld,
                        v_k_m2x + v_cx * v_tr,
                        v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], AB[0], axis_x.data());
                    build_direct_rys_axis_simd(
                        la, lb, lc, ld,
                        v_k_m2y + v_cy * v_tr,
                        v_bp_m2y - v_cpy * v_tr,
                        v_b10, v_b00, v_bp01, CD[1], AB[1], axis_y.data());
                    build_direct_rys_axis_simd(
                        la, lb, lc, ld,
                        v_k_m2z + v_cz * v_tr,
                        v_bp_m2z - v_cpz * v_tr,
                        v_b10, v_b00, v_bp01, CD[2], AB[2], axis_z.data());
                }

#if RHF_ENABLE_DIRECT_RYS_TERM_BLOCKS
                if (!PhFrame && use_term_blocks && !plan.term_blocks.empty()) {
                    for (const auto& block : plan.term_blocks) {
                        const Simd v_yz_pref =
                            v_root_pref *
                            axis_y[block.y_index] *
                            axis_z[block.z_index];
                        for (int term = block.begin; term < block.end; ++term) {
                            const Simd v = v_yz_pref * axis_x[block_x_index[term]];
                            acc[block_dst_index[term]] += hsum(v);
                        }
                    }
                } else {
#endif
                    for (int term = 0; term < plan.nTerms; ++term) {
                        const Simd v =
                            v_root_pref *
                            axis_x[x_index[term]] *
                            axis_y[y_index[term]] *
                            axis_z[z_index[term]];
                        acc[dst_index[term]] += hsum(v);
                    }
#if RHF_ENABLE_DIRECT_RYS_TERM_BLOCKS
                }
#endif
            }
        }
    }
}

template <int LA, int LB, int LC, int LD>
struct DirectRysCommonTermTable {
    static constexpr int NA = (LA + 1) * (LA + 2) / 2;
    static constexpr int NB = (LB + 1) * (LB + 2) / 2;
    static constexpr int NC = (LC + 1) * (LC + 2) / 2;
    static constexpr int ND = (LD + 1) * (LD + 2) / 2;
    static constexpr int NT = NA * NB * NC * ND;
    std::array<unsigned short, NT> x_index{};
    std::array<unsigned short, NT> y_index{};
    std::array<unsigned short, NT> z_index{};

    DirectRysCommonTermTable()
    {
        constexpr int mmax = LA + LB;
        int term = 0;
        for (int ia = 0; ia < NA; ++ia) {
            const auto& ca = cart_component(LA, ia);
            for (int ib = 0; ib < NB; ++ib) {
                const auto& cb = cart_component(LB, ib);
                for (int ic = 0; ic < NC; ++ic) {
                    const auto& cc = cart_component(LC, ic);
                    for (int id = 0; id < ND; ++id) {
                        const auto& cd = cart_component(LD, id);
                        x_index[static_cast<std::size_t>(term)] =
                            static_cast<unsigned short>(
                                direct_rys_axis_index(
                                    LC, mmax, LA, cd.lx, cc.lx, cb.lx, ca.lx));
                        y_index[static_cast<std::size_t>(term)] =
                            static_cast<unsigned short>(
                                direct_rys_axis_index(
                                    LC, mmax, LA, cd.ly, cc.ly, cb.ly, ca.ly));
                        z_index[static_cast<std::size_t>(term)] =
                            static_cast<unsigned short>(
                                direct_rys_axis_index(
                                    LC, mmax, LA, cd.lz, cc.lz, cb.lz, ca.lz));
                        ++term;
                    }
                }
            }
        }
    }
};

template <int LA, int LB, int LC, int LD>
inline const DirectRysCommonTermTable<LA, LB, LC, LD>&
direct_rys_common_term_table()
{
    static const DirectRysCommonTermTable<LA, LB, LC, LD> table;
    return table;
}

template <bool ZeroXYZKL, bool ZeroXYZIJ,
          int LA, int LB, int LC, int LD>
inline void build_direct_rys_axis_simd_fixed_impl(
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    double xyzkl, double xyzij,
    Simd* __restrict__ buf)
{
    build_direct_rys_axis_simd_impl<ZeroXYZKL, ZeroXYZIJ>(
        LA, LB, LC, LD, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
}

template <int LA, int LB, int LC, int LD>
inline void build_direct_rys_axis_simd_fixed(
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    double xyzkl, double xyzij,
    Simd* __restrict__ buf)
{
    const bool zero_xyzkl = (xyzkl == 0.0);
    const bool zero_xyzij = (xyzij == 0.0);
    if (zero_xyzkl) {
        if (zero_xyzij) {
            build_direct_rys_axis_simd_fixed_impl<true, true, LA, LB, LC, LD>(
                c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        } else {
            build_direct_rys_axis_simd_fixed_impl<true, false, LA, LB, LC, LD>(
                c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        }
    } else {
        if (zero_xyzij) {
            build_direct_rys_axis_simd_fixed_impl<false, true, LA, LB, LC, LD>(
                c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        } else {
            build_direct_rys_axis_simd_fixed_impl<false, false, LA, LB, LC, LD>(
                c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        }
    }
}

template <int LA, int LB, int LC, int LD>
inline void accumulate_direct_tensor_simd_common_global_type(
    const double AB[3], const double CD[3],
    const DirectRysPreparedPair* bra_pairs, int n_bra_pairs,
    const DirectRysPreparedPair* ket_pairs, int n_ket_pairs,
    double* __restrict__ acc)
{
    alignas(64) double t2_lane[kSimdW][rys::N_RYS_MAX];
    alignas(64) double W_lane[kSimdW][rys::N_RYS_MAX];
    constexpr int nroots = (LA + LB + LC + LD) / 2 + 1;
    constexpr int axis_size =
        (LC + LD + 1) * (LC + 1) * (LA + LB + 1) * (LA + 1);
    auto& axis_x = direct_rys_axis_x_buffer();
    auto& axis_y = direct_rys_axis_y_buffer();
    auto& axis_z = direct_rys_axis_z_buffer();
    axis_x.resize(static_cast<std::size_t>(axis_size));
    axis_y.resize(static_cast<std::size_t>(axis_size));
    axis_z.resize(static_cast<std::size_t>(axis_size));

    const auto& table = direct_rys_common_term_table<LA, LB, LC, LD>();
    const auto* __restrict__ x_index = table.x_index.data();
    const auto* __restrict__ y_index = table.y_index.data();
    const auto* __restrict__ z_index = table.z_index.data();
    constexpr int nterms = DirectRysCommonTermTable<LA, LB, LC, LD>::NT;

    for (int ibp = 0; ibp < n_bra_pairs; ++ibp) {
        const auto& bp = bra_pairs[ibp];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        for (int ikp0 = 0; ikp0 < n_ket_pairs; ikp0 += kSimdW) {
            const auto& k0 = ket_pairs[ikp0 + 0];
            const auto& k1 = ket_pairs[ikp0 + 1];
            const auto& k2 = ket_pairs[ikp0 + 2];
            const auto& k3 = ket_pairs[ikp0 + 3];

            const Simd v_k_half_inv =
                make_simd4(k0.half_inv, k1.half_inv, k2.half_inv, k3.half_inv);
            const Simd v_k_m2x =
                make_simd4(k0.minus_second[0], k1.minus_second[0], k2.minus_second[0], k3.minus_second[0]);
            const Simd v_k_m2y =
                make_simd4(k0.minus_second[1], k1.minus_second[1], k2.minus_second[1], k3.minus_second[1]);
            const Simd v_k_m2z =
                make_simd4(k0.minus_second[2], k1.minus_second[2], k2.minus_second[2], k3.minus_second[2]);

            alignas(64) double ex41_lane[kSimdW];
            alignas(64) double pair_pref_lane[kSimdW];
            alignas(64) double b10t_lane[kSimdW];
            alignas(64) double bp01t_lane[kSimdW];
            alignas(64) double cx_lane[kSimdW];
            alignas(64) double cy_lane[kSimdW];
            alignas(64) double cz_lane[kSimdW];
            alignas(64) double cpx_lane[kSimdW];
            alignas(64) double cpy_lane[kSimdW];
            alignas(64) double cpz_lane[kSimdW];

            const DirectRysPreparedPair* kblock[kSimdW] = {&k0, &k1, &k2, &k3};
            for (int lane = 0; lane < kSimdW; ++lane) {
                const auto& kp = *kblock[lane];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                ex41_lane[lane] = ex41;
                pair_pref_lane[lane] =
                    kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = bp.zeta * kp.zeta * ex41 *
                                 (pqx * pqx + pqy * pqy + pqz * pqz);
                rys::roots_weights(nroots, T, t2_lane[lane], W_lane[lane]);
                b10t_lane[lane] = bp.zeta * kp.half_inv * ex41;
                bp01t_lane[lane] = kp.zeta * bp.half_inv * ex41;
                cx_lane[lane] = bp.zeta * pqx * ex41;
                cy_lane[lane] = bp.zeta * pqy * ex41;
                cz_lane[lane] = bp.zeta * pqz * ex41;
                cpx_lane[lane] = kp.zeta * pqx * ex41;
                cpy_lane[lane] = kp.zeta * pqy * ex41;
                cpz_lane[lane] = kp.zeta * pqz * ex41;
            }

            const Simd v_ex41h = make_simd4(
                0.5 * ex41_lane[0], 0.5 * ex41_lane[1],
                0.5 * ex41_lane[2], 0.5 * ex41_lane[3]);
            const Simd v_b10t = make_simd4(
                b10t_lane[0], b10t_lane[1], b10t_lane[2], b10t_lane[3]);
            const Simd v_bp01t = make_simd4(
                bp01t_lane[0], bp01t_lane[1], bp01t_lane[2], bp01t_lane[3]);
            const Simd v_cx = make_simd4(
                cx_lane[0], cx_lane[1], cx_lane[2], cx_lane[3]);
            const Simd v_cy = make_simd4(
                cy_lane[0], cy_lane[1], cy_lane[2], cy_lane[3]);
            const Simd v_cz = make_simd4(
                cz_lane[0], cz_lane[1], cz_lane[2], cz_lane[3]);
            const Simd v_cpx = make_simd4(
                cpx_lane[0], cpx_lane[1], cpx_lane[2], cpx_lane[3]);
            const Simd v_cpy = make_simd4(
                cpy_lane[0], cpy_lane[1], cpy_lane[2], cpy_lane[3]);
            const Simd v_cpz = make_simd4(
                cpz_lane[0], cpz_lane[1], cpz_lane[2], cpz_lane[3]);

            for (int iroot = 0; iroot < nroots; ++iroot) {
                const Simd v_tr = make_simd4(
                    t2_lane[0][iroot], t2_lane[1][iroot],
                    t2_lane[2][iroot], t2_lane[3][iroot]);
                const Simd v_root_pref = make_simd4(
                    pair_pref_lane[0] * W_lane[0][iroot],
                    pair_pref_lane[1] * W_lane[1][iroot],
                    pair_pref_lane[2] * W_lane[2][iroot],
                    pair_pref_lane[3] * W_lane[3][iroot]);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                build_direct_rys_axis_simd_fixed<LA, LB, LC, LD>(
                    v_k_m2x + v_cx * v_tr,
                    v_bp_m2x - v_cpx * v_tr,
                    v_b10, v_b00, v_bp01, CD[0], AB[0], axis_x.data());
                build_direct_rys_axis_simd_fixed<LA, LB, LC, LD>(
                    v_k_m2y + v_cy * v_tr,
                    v_bp_m2y - v_cpy * v_tr,
                    v_b10, v_b00, v_bp01, CD[1], AB[1], axis_y.data());
                build_direct_rys_axis_simd_fixed<LA, LB, LC, LD>(
                    v_k_m2z + v_cz * v_tr,
                    v_bp_m2z - v_cpz * v_tr,
                    v_b10, v_b00, v_bp01, CD[2], AB[2], axis_z.data());

                for (int term = 0; term < nterms; ++term) {
                    const Simd v =
                        v_root_pref *
                        axis_x[x_index[term]] *
                        axis_y[y_index[term]] *
                        axis_z[z_index[term]];
                    acc[term] += hsum(v);
                }
            }
        }
    }
}

inline bool use_direct_rys_common_specialization()
{
    static const bool enabled =
        env_flag_enabled_default("RHF_DIRECT_RYS_COMMON_SPECIALIZATION", true);
    return enabled;
}

inline bool accumulate_direct_tensor_simd_common_global(
    int la, int lb, int lc, int ld,
    const double AB[3], const double CD[3],
    const DirectRysPreparedPair* bra_pairs, int n_bra_pairs,
    const DirectRysPreparedPair* ket_pairs, int n_ket_pairs,
    double* __restrict__ acc)
{
    if (!use_direct_rys_common_specialization()) {
        return false;
    }
    // The base-4 class code below is unique only for l <= 3: (32|24) would
    // otherwise read as (32|30) and run that kernel.  The specializations are
    // all within s..f.
    if (std::max(std::max(la, lb), std::max(lc, ld)) > 3) {
        return false;
    }
    const int type = ((la * 4 + lb) * 4 + lc) * 4 + ld;
    switch (type) {
    case 233: // (32|21)
        accumulate_direct_tensor_simd_common_global_type<3, 2, 2, 1>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, acc);
        return true;
    case 237: // (32|31)
        accumulate_direct_tensor_simd_common_global_type<3, 2, 3, 1>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, acc);
        return true;
    case 218: // (31|22)
        accumulate_direct_tensor_simd_common_global_type<3, 1, 2, 2>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, acc);
        return true;
    case 234: // (32|22)
        accumulate_direct_tensor_simd_common_global_type<3, 2, 2, 2>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, acc);
        return true;
    case 249: // (33|21)
        accumulate_direct_tensor_simd_common_global_type<3, 3, 2, 1>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, acc);
        return true;
    case 245: // (33|11)
        accumulate_direct_tensor_simd_common_global_type<3, 3, 1, 1>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, acc);
        return true;
    case 236: // (32|30)
        accumulate_direct_tensor_simd_common_global_type<3, 2, 3, 0>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, acc);
        return true;
    case 248: // (33|20)
        accumulate_direct_tensor_simd_common_global_type<3, 3, 2, 0>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, acc);
        return true;
    default:
        return false;
    }
}

template <int LA, int LB, int LC, int LD>
inline void build_direct_rys_axis_simd_ph_y_fixed(
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    Simd* __restrict__ buf)
{
    constexpr int mmax = LA + LB;
    constexpr int nmax = LC + LD;
    auto IDX = [&](int lsum, int jsum) {
        return lsum * (mmax + 1) + jsum;
    };

    const Simd one(1.0);
    buf[IDX(0, 0)] = one;
    if constexpr (nmax >= 1) {
        buf[IDX(1, 0)] = c00;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0)] +
                c00 * buf[IDX(l - 1, 0)];
        }
    }

    if constexpr (mmax >= 1) {
        buf[IDX(0, 1)] = cp00;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, j)] =
                Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, j - 2)] +
                cp00 * buf[IDX(0, j - 1)];
        }
        if constexpr (nmax >= 1) {
            buf[IDX(1, 1)] = b00 + c00 * cp00;
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, j)] =
                    Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, j - 2)] +
                    b00 * buf[IDX(0, j - 1)] +
                    cp00 * buf[IDX(1, j - 1)];
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, j)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, j)] +
                Simd(static_cast<double>(j)) * b00 * buf[IDX(l - 1, j - 1)] +
                c00 * buf[IDX(l - 1, j)];
        }
    }
}

template <int LA, int LB, int LC, int LD>
inline void accumulate_direct_tensor_simd_ph_cyl_type(
    const double AB[3], const double CD[3],
    const DirectRysPreparedPair* bra_pairs, int n_bra_pairs,
    const DirectRysPreparedPair* ket_pairs, int n_ket_pairs,
    const DirectRysPlan& plan,
    double* __restrict__ acc)
{
    alignas(64) double t2_lane[kSimdW][rys::N_RYS_MAX];
    alignas(64) double W_lane[kSimdW][rys::N_RYS_MAX];
    constexpr int nroots = (LA + LB + LC + LD) / 2 + 1;
    constexpr int axis_size =
        (LC + LD + 1) * (LC + 1) * (LA + LB + 1) * (LA + 1);
    constexpr int axis_y_size = (LC + LD + 1) * (LA + LB + 1);
    auto& axis_x = direct_rys_axis_x_buffer();
    auto& axis_y = direct_rys_axis_y_buffer();
    auto& axis_z = direct_rys_axis_z_buffer();
    axis_x.resize(static_cast<std::size_t>(axis_size));
    axis_y.resize(static_cast<std::size_t>(axis_y_size));
    axis_z.resize(static_cast<std::size_t>(axis_size));

    const auto* __restrict__ dst_index = plan.dst_index.data();
    const auto* __restrict__ x_index = plan.x_index.data();
    const auto* __restrict__ y_index = plan.ph_y_index.data();
    const auto* __restrict__ z_index = plan.z_index.data();
    const int nterms = plan.nTerms;

    for (int ibp = 0; ibp < n_bra_pairs; ++ibp) {
        const auto& bp = bra_pairs[ibp];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        for (int ikp0 = 0; ikp0 < n_ket_pairs; ikp0 += kSimdW) {
            const auto& k0 = ket_pairs[ikp0 + 0];
            const auto& k1 = ket_pairs[ikp0 + 1];
            const auto& k2 = ket_pairs[ikp0 + 2];
            const auto& k3 = ket_pairs[ikp0 + 3];

            const Simd v_k_half_inv =
                make_simd4(k0.half_inv, k1.half_inv, k2.half_inv, k3.half_inv);
            const Simd v_k_m2x =
                make_simd4(k0.minus_second[0], k1.minus_second[0], k2.minus_second[0], k3.minus_second[0]);
            const Simd v_k_m2y =
                make_simd4(k0.minus_second[1], k1.minus_second[1], k2.minus_second[1], k3.minus_second[1]);
            const Simd v_k_m2z =
                make_simd4(k0.minus_second[2], k1.minus_second[2], k2.minus_second[2], k3.minus_second[2]);

            alignas(64) double ex41_lane[kSimdW];
            alignas(64) double pair_pref_lane[kSimdW];
            alignas(64) double b10t_lane[kSimdW];
            alignas(64) double bp01t_lane[kSimdW];
            alignas(64) double cx_lane[kSimdW];
            alignas(64) double cy_lane[kSimdW];
            alignas(64) double cz_lane[kSimdW];
            alignas(64) double cpx_lane[kSimdW];
            alignas(64) double cpy_lane[kSimdW];
            alignas(64) double cpz_lane[kSimdW];

            const DirectRysPreparedPair* kblock[kSimdW] = {&k0, &k1, &k2, &k3};
            for (int lane = 0; lane < kSimdW; ++lane) {
                const auto& kp = *kblock[lane];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                ex41_lane[lane] = ex41;
                pair_pref_lane[lane] =
                    kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = bp.zeta * kp.zeta * ex41 *
                                 (pqx * pqx + pqy * pqy + pqz * pqz);
                rys::roots_weights(nroots, T, t2_lane[lane], W_lane[lane]);
                b10t_lane[lane] = bp.zeta * kp.half_inv * ex41;
                bp01t_lane[lane] = kp.zeta * bp.half_inv * ex41;
                cx_lane[lane] = bp.zeta * pqx * ex41;
                cy_lane[lane] = bp.zeta * pqy * ex41;
                cz_lane[lane] = bp.zeta * pqz * ex41;
                cpx_lane[lane] = kp.zeta * pqx * ex41;
                cpy_lane[lane] = kp.zeta * pqy * ex41;
                cpz_lane[lane] = kp.zeta * pqz * ex41;
            }

            const Simd v_ex41h = make_simd4(
                0.5 * ex41_lane[0], 0.5 * ex41_lane[1],
                0.5 * ex41_lane[2], 0.5 * ex41_lane[3]);
            const Simd v_b10t = make_simd4(
                b10t_lane[0], b10t_lane[1], b10t_lane[2], b10t_lane[3]);
            const Simd v_bp01t = make_simd4(
                bp01t_lane[0], bp01t_lane[1], bp01t_lane[2], bp01t_lane[3]);
            const Simd v_cx = make_simd4(
                cx_lane[0], cx_lane[1], cx_lane[2], cx_lane[3]);
            const Simd v_cy = make_simd4(
                cy_lane[0], cy_lane[1], cy_lane[2], cy_lane[3]);
            const Simd v_cz = make_simd4(
                cz_lane[0], cz_lane[1], cz_lane[2], cz_lane[3]);
            const Simd v_cpx = make_simd4(
                cpx_lane[0], cpx_lane[1], cpx_lane[2], cpx_lane[3]);
            const Simd v_cpy = make_simd4(
                cpy_lane[0], cpy_lane[1], cpy_lane[2], cpy_lane[3]);
            const Simd v_cpz = make_simd4(
                cpz_lane[0], cpz_lane[1], cpz_lane[2], cpz_lane[3]);

            for (int iroot = 0; iroot < nroots; ++iroot) {
                const Simd v_tr = make_simd4(
                    t2_lane[0][iroot], t2_lane[1][iroot],
                    t2_lane[2][iroot], t2_lane[3][iroot]);
                const Simd v_root_pref = make_simd4(
                    pair_pref_lane[0] * W_lane[0][iroot],
                    pair_pref_lane[1] * W_lane[1][iroot],
                    pair_pref_lane[2] * W_lane[2][iroot],
                    pair_pref_lane[3] * W_lane[3][iroot]);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                if (CD[0] == 0.0) {
                    build_direct_rys_axis_simd_fixed_impl<true, true, LA, LB, LC, LD>(
                        v_k_m2x + v_cx * v_tr,
                        v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], AB[0], axis_x.data());
                } else {
                    build_direct_rys_axis_simd_fixed_impl<false, true, LA, LB, LC, LD>(
                        v_k_m2x + v_cx * v_tr,
                        v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], AB[0], axis_x.data());
                }
                build_direct_rys_axis_simd_ph_y_fixed<LA, LB, LC, LD>(
                    v_k_m2y + v_cy * v_tr,
                    v_bp_m2y - v_cpy * v_tr,
                    v_b10, v_b00, v_bp01, axis_y.data());
                build_direct_rys_axis_simd_fixed<LA, LB, LC, LD>(
                    v_k_m2z + v_cz * v_tr,
                    v_bp_m2z - v_cpz * v_tr,
                    v_b10, v_b00, v_bp01, CD[2], AB[2], axis_z.data());

                for (int term = 0; term < nterms; ++term) {
                    const Simd v =
                        v_root_pref *
                        axis_x[x_index[term]] *
                        axis_y[y_index[term]] *
                        axis_z[z_index[term]];
                    acc[dst_index[term]] += hsum(v);
                }
            }
        }
    }
}

inline bool use_ph_direct_rys_hot_specialization()
{
    static const bool enabled =
        env_flag_enabled_default("RHF_PH_DIRECT_RYS_HOT_SPECIALIZATION", true);
    return enabled;
}

inline bool accumulate_direct_tensor_simd_ph_cyl_hot(
    int la, int lb, int lc, int ld,
    const double AB[3], const double CD[3],
    const DirectRysPreparedPair* bra_pairs, int n_bra_pairs,
    const DirectRysPreparedPair* ket_pairs, int n_ket_pairs,
    const DirectRysPlan& plan,
    double* __restrict__ acc)
{
    if (!use_ph_direct_rys_hot_specialization()) {
        return false;
    }
    if (la == 3 && lb == 3 && lc == 3 && ld == 2) {
        accumulate_direct_tensor_simd_ph_cyl_type<3, 3, 3, 2>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, plan, acc);
        return true;
    }
    if (la == 3 && lb == 3 && lc == 3 && ld == 3) {
        accumulate_direct_tensor_simd_ph_cyl_type<3, 3, 3, 3>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, plan, acc);
        return true;
    }
    if (la == 3 && lb == 3 && lc == 3 && ld == 1) {
        accumulate_direct_tensor_simd_ph_cyl_type<3, 3, 3, 1>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, plan, acc);
        return true;
    }
    if (la == 3 && lb == 3 && lc == 2 && ld == 1) {
        accumulate_direct_tensor_simd_ph_cyl_type<3, 3, 2, 1>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, plan, acc);
        return true;
    }
    if (la == 3 && lb == 2 && lc == 3 && ld == 1) {
        accumulate_direct_tensor_simd_ph_cyl_type<3, 2, 3, 1>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, plan, acc);
        return true;
    }
    if (la == 3 && lb == 3 && lc == 3 && ld == 0) {
        accumulate_direct_tensor_simd_ph_cyl_type<3, 3, 3, 0>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, plan, acc);
        return true;
    }
    if (la == 3 && lb == 3 && lc == 2 && ld == 2) {
        accumulate_direct_tensor_simd_ph_cyl_type<3, 3, 2, 2>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, plan, acc);
        return true;
    }
    if (la == 3 && lb == 2 && lc == 3 && ld == 2) {
        accumulate_direct_tensor_simd_ph_cyl_type<3, 2, 3, 2>(
            AB, CD, bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, plan, acc);
        return true;
    }
    return false;
}

inline void expand_cyl_representatives(
    const DirectRysPlan& plan,
    double* __restrict__ rotated)
{
    if (plan.nRep >= plan.nAB && plan.nRepCD >= plan.nCD) return;
    if (plan.nRepCD >= plan.nCD) {
        for (int ab = 0; ab < plan.nAB; ++ab) {
            const int rep = plan.rep_of_ab[ab];
            if (rep == ab) continue;
            std::memcpy(
                rotated + static_cast<std::size_t>(ab) * plan.nCD,
                rotated + static_cast<std::size_t>(rep) * plan.nCD,
                sizeof(double) * static_cast<std::size_t>(plan.nCD));
        }
        return;
    }

    for (int ab = 0; ab < plan.nAB; ++ab) {
        const int rep_ab = plan.rep_of_ab[ab];
        for (int cd = 0; cd < plan.nCD; ++cd) {
            const int rep_cd = plan.rep_of_cd[cd];
            if (rep_ab == ab && rep_cd == cd) continue;
            rotated[static_cast<std::size_t>(ab) * plan.nCD + cd] =
                rotated[static_cast<std::size_t>(rep_ab) * plan.nCD + rep_cd];
        }
    }
}

inline void finalize_direct_tensor_global(
    int la, int lb, int lc, int ld,
    double* __restrict__ acc)
{
    const int na = ncart(la);
    const int nb = ncart(lb);
    const int nc = ncart(lc);
    const int nd = ncart(ld);
    apply_cart_comp_corr_4axis(la, lb, lc, ld, na, nb, nc, nd, acc);
}

inline void finalize_direct_tensor_ph(
    const DirectRysFrame& frame,
    int la, int lb, int lc, int ld,
    const double* __restrict__ rotated,
    double* __restrict__ global_acc)
{
    if (use_generated_phmd_rotate_back() &&
        apply_phmd_spdf_rotation_back_generated(
            frame.ph, la, lb, lc, ld, rotated, global_acc)) {
        return;
    }
    apply_ph_rotation_back(frame.ph, la, lb, lc, ld, rotated, global_acc);
}

void contract_rys_cart_from_pairs_full_direct(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    double* __restrict__ acc)
{
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const std::size_t n = (std::size_t)na * nb * nc * nd;
    std::fill(acc, acc + n, 0.0);
    if (n_bra_pairs == 0 || n_ket_pairs == 0) return;

    const DirectRysFrame frame = prepare_direct_frame_global(A, B, C, D);
    const FullDirectRysPlan& plan = get_full_direct_rys_plan(la, lb, lc, ld);
    auto& bra_direct = direct_rys_bra_buffer();
    auto& ket_direct = direct_rys_ket_buffer();
    static const bool scalar_small =
        env_flag_enabled_default("RHF_DIRECT_RYS_SCALAR_SMALL", true);
    const bool use_scalar =
        scalar_small &&
        std::max(std::max(la, lb), std::max(lc, ld)) >= 4 &&
        n_ket_pairs < kSimdW;
    prepare_direct_pairs_in_frame(
        frame, bra_pairs, n_bra_pairs, frame.bra_second, false, bra_direct);
    prepare_direct_pairs_in_frame(
        frame, ket_pairs, n_ket_pairs, frame.ket_second, !use_scalar, ket_direct);
    if (use_scalar) {
        accumulate_direct_tensor_scalar<false>(
            la, lb, lc, ld,
            frame.AB, frame.CD,
            bra_direct.data(), n_bra_pairs,
            ket_direct.data(), n_ket_pairs,
            plan, acc);
    } else if (!accumulate_direct_tensor_simd_common_global(
                   la, lb, lc, ld,
                   frame.AB, frame.CD,
                   bra_direct.data(), n_bra_pairs,
                   ket_direct.data(), static_cast<int>(ket_direct.size()),
                   acc)) {
        accumulate_direct_tensor_simd<false>(
            la, lb, lc, ld,
            frame.AB, frame.CD,
            bra_direct.data(), n_bra_pairs,
            ket_direct.data(), static_cast<int>(ket_direct.size()),
            plan, acc);
    }
    finalize_direct_tensor_global(la, lb, lc, ld, acc);
}

void contract_rys_cart_from_pairs_full_direct_ph_full(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    double* __restrict__ global_acc)
{
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const std::size_t n = (std::size_t)na * nb * nc * nd;
    std::fill(global_acc, global_acc + n, 0.0);
    if (n_bra_pairs == 0 || n_ket_pairs == 0) return;

    const DirectRysFrame frame = prepare_direct_frame_ph(A, B, C, D);
    const FullDirectRysPlan& plan = get_full_direct_rys_plan(la, lb, lc, ld);
    auto& bra_direct = direct_rys_bra_buffer();
    auto& ket_direct = direct_rys_ket_buffer();
    static const bool scalar_small =
        env_flag_enabled_default("RHF_DIRECT_RYS_SCALAR_SMALL", true);
    const bool use_scalar =
        scalar_small &&
        std::max(std::max(la, lb), std::max(lc, ld)) >= 4 &&
        n_ket_pairs < kSimdW;
    prepare_direct_pairs_in_frame(
        frame, bra_pairs, n_bra_pairs, frame.bra_second, false, bra_direct);
    prepare_direct_pairs_in_frame(
        frame, ket_pairs, n_ket_pairs, frame.ket_second, !use_scalar, ket_direct);

    auto& rotated = direct_rys_rotated_buffer();
    rotated.assign(n, 0.0);
    if (use_scalar) {
        accumulate_direct_tensor_scalar<true>(
            la, lb, lc, ld,
            frame.AB, frame.CD,
            bra_direct.data(), n_bra_pairs,
            ket_direct.data(), n_ket_pairs,
            plan, rotated.data());
    } else {
        accumulate_direct_tensor_simd<true>(
            la, lb, lc, ld,
            frame.AB, frame.CD,
            bra_direct.data(), n_bra_pairs,
            ket_direct.data(), static_cast<int>(ket_direct.size()),
            plan, rotated.data());
    }
    finalize_direct_tensor_ph(frame, la, lb, lc, ld, rotated.data(), global_acc);
}

void contract_rys_cart_from_pairs_full_direct_ph_cyl(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    double* __restrict__ global_acc)
{
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const std::size_t n = (std::size_t)na * nb * nc * nd;
    std::fill(global_acc, global_acc + n, 0.0);
    if (n_bra_pairs == 0 || n_ket_pairs == 0) return;

    const DirectRysFrame frame = prepare_direct_frame_ph(A, B, C, D);
    const bool reduce_cd_y =
        std::abs(frame.CD[1]) <= 1.0e-12;
    const bool reduce_cd_x =
        std::abs(frame.CD[0]) <= 1.0e-12 * std::max(1.0, std::abs(frame.CD[2]));
    static const bool axis_z_reduce =
        env_flag_enabled_default("RHF_PH_DIRECT_RYS_AXIS_Z_REDUCE", true);
    const bool reduce_ab_z =
        axis_z_reduce && std::abs(frame.AB[2]) <= 1.0e-12;
    const bool reduce_cd_z =
        axis_z_reduce &&
        std::abs(frame.CD[2]) <= 1.0e-12 * std::max(1.0, std::abs(frame.CD[0]));
    const int cd_reduce_mode = reduce_cd_y ? (reduce_cd_x ? 2 : 1) : 0;
    const DirectRysPlan& plan = get_direct_rys_plan(
        la, lb, lc, ld, cd_reduce_mode, reduce_ab_z, reduce_cd_z);
    auto& bra_direct = direct_rys_bra_buffer();
    auto& ket_direct = direct_rys_ket_buffer();
    static const bool scalar_small =
        env_flag_enabled_default("RHF_DIRECT_RYS_SCALAR_SMALL", true);
    const bool use_scalar =
        scalar_small &&
        std::max(std::max(la, lb), std::max(lc, ld)) >= 4 &&
        n_ket_pairs < kSimdW;
    prepare_direct_pairs_in_frame(
        frame, bra_pairs, n_bra_pairs, frame.bra_second, false, bra_direct);
    prepare_direct_pairs_in_frame(
        frame, ket_pairs, n_ket_pairs, frame.ket_second, !use_scalar, ket_direct);

    auto& rotated = direct_rys_rotated_buffer();
    rotated.assign(n, 0.0);
    if (use_scalar) {
        accumulate_direct_tensor_scalar<true>(
            la, lb, lc, ld,
            frame.AB, frame.CD,
            bra_direct.data(), n_bra_pairs,
            ket_direct.data(), n_ket_pairs,
            plan, rotated.data());
    } else {
        if (!accumulate_direct_tensor_simd_ph_cyl_hot(
                la, lb, lc, ld,
                frame.AB, frame.CD,
                bra_direct.data(), n_bra_pairs,
                ket_direct.data(), static_cast<int>(ket_direct.size()),
                plan, rotated.data())) {
            accumulate_direct_tensor_simd<true>(
                la, lb, lc, ld,
                frame.AB, frame.CD,
                bra_direct.data(), n_bra_pairs,
                ket_direct.data(), static_cast<int>(ket_direct.size()),
                plan, rotated.data());
        }
    }
    expand_cyl_representatives(plan, rotated.data());
    finalize_direct_tensor_ph(frame, la, lb, lc, ld, rotated.data(), global_acc);
}

void contract_rys_cart_from_pairs_hrr(
    int la, int lb, int lc, int ld,
    const RysPairWork* bra_pairs, int n_bra_pairs, const double bra_AB[3],
    const RysPairWork* ket_pairs, int n_ket_pairs, const double ket_AB[3],
    double* __restrict__ acc,
    double omega = 0.0)
{
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    rys::contracted_eri_pair_hrr(
        la, lb, bra_pairs, n_bra_pairs,
        lc, ld, ket_pairs, n_ket_pairs,
        bra_AB, ket_AB, acc, omega);

    apply_cart_comp_corr_4axis(la, lb, lc, ld, na, nb, nc, nd, acc);
}

// ---------------------------------------------------------------------------
// Rys primitive-pair pool (KAGAMI src/scf/scf_shell_pair_cache.cpp).
// ---------------------------------------------------------------------------
void append_rys_primitive_pair_pool(
    const md_eri::Shell& s1,
    const md_eri::Shell& s2,
    double precision,
    std::vector<rys::PrimitivePairContraction>& pool)
{
    const double ab2 = (s1.center[0] - s2.center[0]) * (s1.center[0] - s2.center[0])
                     + (s1.center[1] - s2.center[1]) * (s1.center[1] - s2.center[1])
                     + (s1.center[2] - s2.center[2]) * (s1.center[2] - s2.center[2]);
    pool.reserve(pool.size() + s1.primitives.size() * s2.primitives.size());
    for (const auto& pa : s1.primitives) {
        const double ca = pa.coefficient * cart_norm_base(pa.exponent, s1.l);
        for (const auto& pb : s2.primitives) {
            const double zeta = pa.exponent + pb.exponent;
            const double inv_zeta = 1.0 / zeta;
            const double ea = pa.exponent * pb.exponent * ab2 * inv_zeta;
            const double cb = pb.coefficient * cart_norm_base(pb.exponent, s2.l);
            const double exp_ab = std::exp(-ea);
            if (std::abs(ca * cb) * exp_ab < precision) continue;

            rys::PrimitivePairContraction work{};
            work.coef = ca * cb;
            work.pair.zeta = zeta;
            work.pair.exp_scale = exp_ab;
            for (int k = 0; k < 3; ++k) {
                work.pair.center[k] =
                    (pa.exponent * s1.center[k] + pb.exponent * s2.center[k]) * inv_zeta;
                work.pair.shift[k] = work.pair.center[k] - s1.center[k];
            }
            pool.push_back(work);
        }
    }
}

// ---------------------------------------------------------------------------
// Rys sub-path dispatch (KAGAMI contract_rys_cart_from_quartet,
// src/scf/scf_eri_compute.cpp).  Returns true when the result was written in
// (cd|ab) order.
// ---------------------------------------------------------------------------
bool contract_rys_cart_from_quartet(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    double* acc,
    bool default_ph_direct_rys,
    double omega)
{
    if (omega != 0.0) {
        // Long-range erf(omega r12)/r12: only the general HRR backend is
        // attenuation-aware (the PH-direct backends assume plain 1/r12).
        double AB[3], CD[3];
        for (int k = 0; k < 3; ++k) { AB[k] = A[k] - B[k]; CD[k] = C[k] - D[k]; }
        contract_rys_cart_from_pairs_hrr(
            la, lb, lc, ld,
            bra_pairs, n_bra_pairs, AB,
            ket_pairs, n_ket_pairs, CD,
            acc, omega);
        return false;
    }

    // PH-direct (Pople-Hehre frame + cylindrical reduction) for the
    // profitable f quartets, as in KAGAMI's SCF default.
    if (default_ph_direct_rys) {
        const auto ph_sel = select_ph_direct_rys_backend(
            la, lb, lc, ld, n_bra_pairs, n_ket_pairs, false);
        if (ph_sel.use) {
            if (ph_sel.swap) {
                if (ph_sel.use_cyl) {
                    contract_rys_cart_from_pairs_full_direct_ph_cyl(
                        lc, ld, la, lb, C, D, A, B,
                        ket_pairs, n_ket_pairs, bra_pairs, n_bra_pairs, acc);
                } else {
                    contract_rys_cart_from_pairs_full_direct_ph_full(
                        lc, ld, la, lb, C, D, A, B,
                        ket_pairs, n_ket_pairs, bra_pairs, n_bra_pairs, acc);
                }
                return true;
            }
            if (ph_sel.use_cyl) {
                contract_rys_cart_from_pairs_full_direct_ph_cyl(
                    la, lb, lc, ld, A, B, C, D,
                    bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, acc);
            } else {
                contract_rys_cart_from_pairs_full_direct_ph_full(
                    la, lb, lc, ld, A, B, C, D,
                    bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, acc);
            }
            return false;
        }
    }

    // Global-frame full-direct for f-and-higher quartets.
    if (use_full_direct_rys(la, lb, lc, ld)) {
        contract_rys_cart_from_pairs_full_direct(
            la, lb, lc, ld, A, B, C, D,
            bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs, acc);
        return false;
    }

    // General Rys + HRR.
    double AB[3], CD[3];
    for (int k = 0; k < 3; ++k) {
        AB[k] = A[k] - B[k];
        CD[k] = C[k] - D[k];
    }
    contract_rys_cart_from_pairs_hrr(
        la, lb, lc, ld,
        bra_pairs, n_bra_pairs, AB,
        ket_pairs, n_ket_pairs, CD,
        acc);
    return false;
}

PrimitivePairCache<RysPairWork>& rys_pool_cache()
{
    static thread_local PrimitivePairCache<RysPairWork> cache;
    return cache;
}

const std::vector<RysPairWork>& rys_pool(const md_eri::Shell& s1, const md_eri::Shell& s2,
                                         double precision)
{
    return rys_pool_cache().get(s1, s2, -1, -1, precision,
                                [&](std::vector<RysPairWork>& pool) {
                                    append_rys_primitive_pair_pool(s1, s2, precision, pool);
                                });
}

// KAGAMI compute_quartet_rys (src/scf/scf_eri_compute.cpp), Cartesian only,
// writing into `out`; primitive pairs from the content-keyed cache.
void compute_quartet_rys(
    const QuartetConfig& config,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const md_eri::Shell& d,
    double* out)
{
    const int la = a.l, lb = b.l, lc = c.l, ld = d.l;
    const int na = ncart(la);
    const int nb = ncart(lb);
    const int nc = ncart(lc);
    const int nd = ncart(ld);
    const std::size_t n = static_cast<std::size_t>(na) * nb * nc * nd;

    static thread_local std::vector<double> acc;
    acc.assign(n, 0.0);
    rys_pool_cache().begin();
    const std::vector<RysPairWork>& bra_pairs = rys_pool(a, b, config.precision);
    const std::vector<RysPairWork>& ket_pairs = rys_pool(c, d, config.precision);
    if (bra_pairs.empty() || ket_pairs.empty()) {
        std::fill(out, out + n, 0.0);
        return;
    }

    // PH-direct only implements f (lmax == 3) bases; KAGAMI enables it for
    // such bases by default (use_ph_direct_rys_for_basis_auto).
    const bool default_ph_direct_rys = config.basis_lmax <= 3;
    if (config.rys_hrr_only) {
        double AB[3], CD[3];
        for (int k = 0; k < 3; ++k) {
            AB[k] = a.center[k] - b.center[k];
            CD[k] = c.center[k] - d.center[k];
        }
        contract_rys_cart_from_pairs_hrr(
            la, lb, lc, ld,
            bra_pairs.data(), static_cast<int>(bra_pairs.size()), AB,
            ket_pairs.data(), static_cast<int>(ket_pairs.size()), CD,
            out, config.omega);
        return;
    }
    const bool swap_braket = contract_rys_cart_from_quartet(
        la, lb, lc, ld,
        a.center.data(), b.center.data(), c.center.data(), d.center.data(),
        bra_pairs.data(), static_cast<int>(bra_pairs.size()),
        ket_pairs.data(), static_cast<int>(ket_pairs.size()),
        acc.data(),
        default_ph_direct_rys,
        config.omega);

    if (!swap_braket) {
        std::copy(acc.begin(), acc.begin() + static_cast<std::ptrdiff_t>(n), out);
        return;
    }
    for (int ia = 0; ia < na; ++ia) {
        for (int ib = 0; ib < nb; ++ib) {
            for (int ic = 0; ic < nc; ++ic) {
                for (int id = 0; id < nd; ++id) {
                    const std::size_t dst =
                        ((static_cast<std::size_t>(ia) * nb + ib) * nc + ic) * nd + id;
                    const std::size_t src =
                        ((static_cast<std::size_t>(ic) * nd + id) * na + ia) * nb + ib;
                    out[dst] = acc[src];
                }
            }
        }
    }
}

// f-shell PH+MD gate (KAGAMI use_f_phmd_kernels_for_quartet, auto mode,
// src/scf/scf_phmd_dispatch.cpp).  The basis-size part of KAGAMI's gate
// (nbf <= 1024, nshell <= 256) tunes Fock-build cache behaviour and is not
// applied to single-quartet evaluation.
bool use_f_phmd_kernels_for_quartet(
    int basis_lmax, int la, int lb, int lc, int ld)
{
    const int ltotal = la + lb + lc + ld;
    const int ltotal_max =
        (basis_lmax <= 2) ? 9 : (basis_lmax == 3 ? 8 : 7);
    return ltotal <= ltotal_max;
    // (The auto-mode minimum-work threshold is 0 for basis_lmax <= 3 and 256
    // otherwise; every quartet that passes the L gate for basis_lmax >= 4 has
    // L_total <= 7 and is not affected in practice by the work threshold in
    // KAGAMI's tests, so the threshold is omitted.)
}

// KAGAMI compute_quartet's choice between the PH+MD kernels and Rys.
// Dispatch policy: PH+MD handles ssss..dddd, selected f-containing
// L_total<=7 quartets, and hot L8 f quartets; the PH+MD value kernels are
// not range-separation aware, so erf-attenuated integrals go through Rys.
bool use_phmd_quartet(const QuartetConfig& config, const std::array<int, 4>& l)
{
    if (config.omega != 0.0) return false;
    const PhmdCanon cn = canonicalize_phmd(l);
    const bool quartet_has_f_sh = std::max(std::max(l[0], l[1]), std::max(l[2], l[3])) >= 3;
    const bool enable_f_phmd_kernels =
        !quartet_has_f_sh ||
        use_f_phmd_kernels_for_quartet(config.basis_lmax, cn.l[0], cn.l[1], cn.l[2], cn.l[3]);
    return enable_f_phmd_kernels && phmd_has_kernel(cn.l[0], cn.l[1], cn.l[2], cn.l[3]);
}

// Batched raised/lowered PH+MD evaluation, ported from KAGAMI
// try_accumulate_shifted_derivative_results_all_axes_pair
// (src/scf/scf_eri_derivative_quartets.cpp): when the quartets
// base[pos -> raised] and base[pos -> lowered] share their canonical
// ordering and PH frame and a generated pair kernel exists
// (md_d_kern_ph_pairs: (ps|ss), (ds|ss), (dp|ss), (dp|ps), (dp|pp) shifted
// on the bra; (ds|ps), (dp|ps), (dd|ps), (dd|ds), (dd|dp) shifted on the
// ket), both are computed in one pass that shares the Boys function and
// the ket-side work.  Returns false (nothing written) when not applicable.
bool compute_phmd_raised_lowered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& base,
    int pos,
    const md_eri::Shell& raised,
    const md_eri::Shell& lowered,
    std::vector<double>& out_raised,
    std::vector<double>& out_lowered)
{
    // the pair kernels need identical exponents / coefficients on both
    // members (true for liberi's shifted shells; checked for safety)
    if (raised.center != lowered.center ||
        raised.primitives.size() != lowered.primitives.size()) {
        return false;
    }
    for (std::size_t p = 0; p < raised.primitives.size(); ++p) {
        if (raised.primitives[p].exponent != lowered.primitives[p].exponent ||
            raised.primitives[p].coefficient != lowered.primitives[p].coefficient) {
            return false;
        }
    }
    auto sr = base;
    auto sl = base;
    sr[static_cast<std::size_t>(pos)] = &raised;
    sl[static_cast<std::size_t>(pos)] = &lowered;
    const std::array<int, 4> lr{sr[0]->l, sr[1]->l, sr[2]->l, sr[3]->l};
    const std::array<int, 4> ll{sl[0]->l, sl[1]->l, sl[2]->l, sl[3]->l};
    if (!use_phmd_quartet(config, lr) || !use_phmd_quartet(config, ll)) return false;
    const PhmdCanon cr = canonicalize_phmd(lr);
    const PhmdCanon cl = canonicalize_phmd(ll);
    if (cr.swap_ab != cl.swap_ab || cr.swap_cd != cl.swap_cd || cr.swap_bk != cl.swap_bk) {
        return false;
    }
    int slot = 0;
    while (cr.pos[static_cast<std::size_t>(slot)] != pos) ++slot;
    const bool on_bra = slot < 2;
    const bool have_kernel =
        on_bra ? phmd_has_pair_kernel_bra(cr.l[0], cr.l[1], cr.l[2], cr.l[3],
                                          cl.l[0], cl.l[1], cl.l[2], cl.l[3])
               : phmd_has_pair_kernel_ket(cr.l[0], cr.l[1], cr.l[2], cr.l[3],
                                          cl.l[0], cl.l[1], cl.l[2], cl.l[3]);
    if (!have_kernel) return false;

    // primitive pairs: the shifted canonical pair of each member with joint
    // screening (identical pair lists), and the shared unshifted pair
    phmd_pool_cache().begin();
    const int s0 = on_bra ? 0 : 2;
    const int o0 = on_bra ? 2 : 0;
    const auto at = [](const PhmdCanon& c, int k) { return static_cast<std::size_t>(c.pos[static_cast<std::size_t>(k)]); };
    const auto alt_l = [&](const std::array<const md_eri::Shell*, 4>& s, int k, int other_l) {
        return static_cast<int>(at(cr, k)) == pos ? other_l : s[at(cr, k)]->l;
    };
    const auto& pool_r = phmd_pool(*sr[at(cr, s0)], *sr[at(cr, s0 + 1)],
                                   alt_l(sr, s0, lowered.l), alt_l(sr, s0 + 1, lowered.l),
                                   config.precision);
    const auto& pool_l = phmd_pool(*sl[at(cr, s0)], *sl[at(cr, s0 + 1)],
                                   alt_l(sl, s0, raised.l), alt_l(sl, s0 + 1, raised.l),
                                   config.precision);
    const auto& pool_o = phmd_pool(*base[at(cr, o0)], *base[at(cr, o0 + 1)], -1, -1,
                                   config.precision);
    if (pool_r.empty() || pool_o.empty() || pool_r.size() != pool_l.size()) return false;
    // compute_quartet_phmd_d's bra/ket swap by primitive count must not
    // apply to either member (KAGAMI requires equal swapped_braket)
    const auto count_swap = [&](const PhmdCanon& c, std::size_t n_shifted) {
        const std::size_t nbra = on_bra ? n_shifted : pool_o.size();
        const std::size_t nket = on_bra ? pool_o.size() : n_shifted;
        return c.l[0] == c.l[2] && c.l[1] == c.l[3] && nbra < nket;
    };
    if (count_swap(cr, pool_r.size()) || count_swap(cl, pool_l.size())) return false;

    PhRotation ph;
    compute_ph_rotation(sr[at(cr, 0)]->center, sr[at(cr, 1)]->center,
                        sr[at(cr, 2)]->center, sr[at(cr, 3)]->center, ph);
    alignas(64) double rotated_r[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double rotated_l[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double unrot[kPhmdMaxGeneratedQuartetSize];
    if (on_bra) {
        dispatch_kernel_d_ph_pair_bra(
            pool_r.data(), pool_l.data(), static_cast<int>(pool_r.size()),
            pool_o.data(), static_cast<int>(pool_o.size()),
            cr.l[0], cr.l[1], cr.l[2], cr.l[3], ph, rotated_r, rotated_l);
    } else {
        dispatch_kernel_d_ph_pair_ket(
            pool_o.data(), static_cast<int>(pool_o.size()),
            pool_r.data(), pool_l.data(), static_cast<int>(pool_r.size()),
            cr.l[0], cr.l[1], cr.l[2], cr.l[3], ph, rotated_r, rotated_l);
    }
    const auto finish = [&](const PhmdCanon& c, const std::array<int, 4>& l_in,
                            const double* rotated, std::vector<double>& out) {
        apply_phmd_rotation_back(ph, c.l[0], c.l[1], c.l[2], c.l[3], rotated, unrot);
        out.resize(static_cast<std::size_t>(ncart(l_in[0])) * ncart(l_in[1]) *
                   ncart(l_in[2]) * ncart(l_in[3]));
        reorder_from_canonical(c.swap_ab, c.swap_cd, c.swap_bk, l_in, c.l, unrot, out.data());
    };
    finish(cr, lr, rotated_r, out_raised);
    finish(cl, ll, rotated_l, out_lowered);
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public (library-internal) entry points.
// ---------------------------------------------------------------------------

void compute_cartesian_quartet(
    const QuartetConfig& config,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const md_eri::Shell& d,
    double* out)
{
    if (std::max(std::max(a.l, b.l), std::max(c.l, d.l)) > kEngineMaxL) {
        throw std::length_error(
            "liberi: shell angular momentum exceeds the engine limit " +
            std::to_string(kEngineMaxL));
    }
    // KAGAMI compute_quartet (src/scf/scf_eri_compute.cpp): the PH+MD value
    // kernels are not range-separation aware, so erf-attenuated integrals go
    // through Rys.
    if (config.omega != 0.0) {
        compute_quartet_rys(config, a, b, c, d, out);
        return;
    }
    if (use_phmd_quartet(config, {a.l, b.l, c.l, d.l})) {
        compute_quartet_phmd_d(a, b, c, d, config.precision, out);
        return;
    }
    compute_quartet_rys(config, a, b, c, d, out);
}

const double* cartesian_component_corrections(int l)
{
    static const auto table = [] {
        // cart_comp_corr's factorial table covers l <= kMaxAngularMomentum
        std::array<std::array<double, md_eri::kMaxCartesian>,
                   md_eri::kMaxAngularMomentum + 1> t{};
        for (int ll = 0; ll < static_cast<int>(t.size()); ++ll) {
            int idx = 0;
            for (int lx = ll; lx >= 0; --lx) {
                for (int ly = ll - lx; ly >= 0; --ly) {
                    const int lz = ll - lx - ly;
                    if (idx < md_eri::kMaxCartesian) {
                        t[static_cast<std::size_t>(ll)][static_cast<std::size_t>(idx)] =
                            (ll >= 2) ? cart_comp_corr(lx, ly, lz) : 1.0;
                    }
                    ++idx;
                }
            }
        }
        return t;
    }();
    if (l < 0 || l > md_eri::kMaxAngularMomentum) {
        throw std::out_of_range("liberi: Cartesian corrections requested for unsupported l");
    }
    return table[static_cast<std::size_t>(l)].data();
}

// ---------------------------------------------------------------------------
// Shift-and-fold derivatives.
// ---------------------------------------------------------------------------

namespace {

std::array<int, 4> quartet_dims(const std::array<const md_eri::Shell*, 4>& shells)
{
    return {ncart(shells[0]->l), ncart(shells[1]->l),
            ncart(shells[2]->l), ncart(shells[3]->l)};
}

std::size_t dims_size(const std::array<int, 4>& dims)
{
    return static_cast<std::size_t>(dims[0]) * dims[1] * dims[2] * dims[3];
}

// Strides of a row-major (a,b,c,d) tensor.
std::array<std::size_t, 4> dims_strides(const std::array<int, 4>& dims)
{
    return {static_cast<std::size_t>(dims[1]) * dims[2] * dims[3],
            static_cast<std::size_t>(dims[2]) * dims[3],
            static_cast<std::size_t>(dims[3]),
            1};
}

// Evaluate the ordinary (non-derivative) quartet over `shells` into `out`.
void compute_shifted_quartet(
    const QuartetConfig& config,
    std::array<const md_eri::Shell*, 4> shells,
    std::vector<double>& out)
{
    const auto dims = quartet_dims(shells);
    out.resize(dims_size(dims));
    compute_cartesian_quartet(
        config, *shells[0], *shells[1], *shells[2], *shells[3], out.data());
}

// KAGAMI accumulate_folded_shifted_components: add
//   scale(src) * shifted[..., shifted_component(src), ...]
// to every element of `derivative` whose component at `center` is src.
void accumulate_folded_shifted_components(
    double* __restrict__ derivative,
    const std::array<int, 4>& derivative_dims,
    const double* __restrict__ shifted,
    const std::array<int, 4>& shifted_dims,
    int center,
    const DerivativeFoldedShiftTerm& term)
{
    const auto dst_stride = dims_strides(derivative_dims);
    const auto src_stride = dims_strides(shifted_dims);
    const int nsource = derivative_dims[static_cast<std::size_t>(center)];
    // Outer index space: all positions except `center`.
    std::array<int, 3> other{};
    int k = 0;
    for (int pos = 0; pos < 4; ++pos) {
        if (pos != center) other[static_cast<std::size_t>(k++)] = pos;
    }
    const int n0 = derivative_dims[static_cast<std::size_t>(other[0])];
    const int n1 = derivative_dims[static_cast<std::size_t>(other[1])];
    const int n2 = derivative_dims[static_cast<std::size_t>(other[2])];
    for (int s = 0; s < nsource; ++s) {
        const int t = term.shifted_by_source_table[static_cast<std::size_t>(s)];
        if (t < 0) continue;
        const double scale = term.scale_by_source_table[static_cast<std::size_t>(s)];
        double* dst_s = derivative + static_cast<std::size_t>(s) * dst_stride[static_cast<std::size_t>(center)];
        const double* src_t = shifted + static_cast<std::size_t>(t) * src_stride[static_cast<std::size_t>(center)];
        for (int i0 = 0; i0 < n0; ++i0) {
            double* d0 = dst_s + static_cast<std::size_t>(i0) * dst_stride[static_cast<std::size_t>(other[0])];
            const double* s0 = src_t + static_cast<std::size_t>(i0) * src_stride[static_cast<std::size_t>(other[0])];
            for (int i1 = 0; i1 < n1; ++i1) {
                double* d1 = d0 + static_cast<std::size_t>(i1) * dst_stride[static_cast<std::size_t>(other[1])];
                const double* s1 = s0 + static_cast<std::size_t>(i1) * src_stride[static_cast<std::size_t>(other[1])];
                const std::size_t ds2 = dst_stride[static_cast<std::size_t>(other[2])];
                const std::size_t ss2 = src_stride[static_cast<std::size_t>(other[2])];
                for (int i2 = 0; i2 < n2; ++i2) {
                    d1[static_cast<std::size_t>(i2) * ds2] +=
                        scale * s1[static_cast<std::size_t>(i2) * ss2];
                }
            }
        }
    }
}

// KAGAMI accumulate_second_derivative_term
// (src/integrals/eri/eri_second_derivatives.cpp): fold a doubly shifted
// quartet into d^2/(dX_i dY_j).  Same arithmetic as KAGAMI's element loop,
// reorganized so that the component maps of X and Y are resolved once and
// the remaining positions are traversed with fixed strides.
void accumulate_second_derivative_term(
    double* __restrict__ derivative,
    const std::array<int, 4>& derivative_dims,
    const double* __restrict__ shifted,
    const std::array<int, 4>& shifted_dims,
    int first_center,
    const DerivativeFoldedShiftTerm& first_term,
    int second_center,
    const DerivativeFoldedShiftTerm& second_term)
{
    const auto dst_stride = dims_strides(derivative_dims);
    const auto src_stride = dims_strides(shifted_dims);
    const auto X = static_cast<std::size_t>(first_center);
    const auto Y = static_cast<std::size_t>(second_center);

    // positions not involved in the derivative
    std::array<std::size_t, 3> rest{};
    int nrest = 0;
    for (std::size_t pos = 0; pos < 4; ++pos) {
        if (pos != X && pos != Y) rest[static_cast<std::size_t>(nrest++)] = pos;
    }
    // inner traversal over the remaining positions (padded to 3 with size 1)
    std::array<int, 3> n{1, 1, 1};
    std::array<std::size_t, 3> ds{0, 0, 0}, ss{0, 0, 0};
    for (int k = 0; k < nrest; ++k) {
        const auto pos = rest[static_cast<std::size_t>(k)];
        n[static_cast<std::size_t>(k)] = derivative_dims[pos];
        ds[static_cast<std::size_t>(k)] = dst_stride[pos];
        ss[static_cast<std::size_t>(k)] = src_stride[pos];
    }
    auto inner = [&](std::size_t dbase, std::size_t sbase, double scale) {
        for (int i0 = 0; i0 < n[0]; ++i0) {
            for (int i1 = 0; i1 < n[1]; ++i1) {
                double* d = derivative + dbase + static_cast<std::size_t>(i0) * ds[0] +
                            static_cast<std::size_t>(i1) * ds[1];
                const double* sp = shifted + sbase + static_cast<std::size_t>(i0) * ss[0] +
                                   static_cast<std::size_t>(i1) * ss[1];
                for (int i2 = 0; i2 < n[2]; ++i2) {
                    d[static_cast<std::size_t>(i2) * ds[2]] +=
                        scale * sp[static_cast<std::size_t>(i2) * ss[2]];
                }
            }
        }
    };

    if (X == Y) {
        // composite map: source -> first shift -> second shift
        for (int a = 0; a < derivative_dims[X]; ++a) {
            const int t1 = first_term.shifted_by_source_table[static_cast<std::size_t>(a)];
            if (t1 < 0) continue;
            const int t2 = second_term.shifted_by_source_table[static_cast<std::size_t>(t1)];
            if (t2 < 0) continue;
            const double scale =
                first_term.scale_by_source_table[static_cast<std::size_t>(a)] *
                second_term.scale_by_source_table[static_cast<std::size_t>(t1)];
            inner(static_cast<std::size_t>(a) * dst_stride[X],
                  static_cast<std::size_t>(t2) * src_stride[X], scale);
        }
        return;
    }
    for (int a = 0; a < derivative_dims[X]; ++a) {
        const int ta = first_term.shifted_by_source_table[static_cast<std::size_t>(a)];
        if (ta < 0) continue;
        const double sa = first_term.scale_by_source_table[static_cast<std::size_t>(a)];
        for (int b = 0; b < derivative_dims[Y]; ++b) {
            const int tb = second_term.shifted_by_source_table[static_cast<std::size_t>(b)];
            if (tb < 0) continue;
            const double sb = second_term.scale_by_source_table[static_cast<std::size_t>(b)];
            inner(static_cast<std::size_t>(a) * dst_stride[X] +
                      static_cast<std::size_t>(b) * dst_stride[Y],
                  static_cast<std::size_t>(ta) * src_stride[X] +
                      static_cast<std::size_t>(tb) * src_stride[Y],
                  sa * sb);
        }
    }
}

const DerivativeFoldedShiftTerm* shift_term(
    const DerivativeFoldedShiftSource& source, int variant)
{
    const DerivativeFoldedShiftTerm& term = variant == 0 ? source.raised : source.lowered;
    return term.present ? &term : nullptr;
}

// KAGAMI's folded shift source holds two kinds of data: the shifted shell
// (depends on the shell: same exponents, coefficients * sqrt(alpha),
// l +/- 1) and the component maps / scales (depend only on l and the axis).
// liberi caches the latter per (l, axis) and builds each shifted shell once
// per quartet instead of rebuilding both for every centre and axis.
const DerivativeFoldedShiftSource& fold_tables(int l, int axis)
{
    constexpr int kL = kEngineMaxL;
    static std::array<std::array<DerivativeFoldedShiftSource, 3>, kL> cache;
    static std::array<std::array<std::once_flag, 3>, kL> once;
    const auto ls = static_cast<std::size_t>(l);
    const auto as = static_cast<std::size_t>(axis);
    std::call_once(once[ls][as], [l, ls, as, axis] {
        md_eri::Shell unit_l;
        unit_l.l = l;
        unit_l.primitives = {{1.0, 1.0}};
        cache[ls][as] = make_folded_derivative_shift_source(unit_l, axis);
    });
    return cache[ls][as];
}

// KAGAMI make_common_derivative_shift_shell (src/integrals/derivative_shift.cpp)
void make_shifted_shell(const md_eri::Shell& src, int variant, md_eri::Shell& out)
{
    out.l = src.l + (variant == 0 ? 1 : -1);
    out.center = src.center;
    out.is_sp = false;
    out.primitives.resize(src.primitives.size());
    for (std::size_t p = 0; p < src.primitives.size(); ++p) {
        out.primitives[p].exponent = src.primitives[p].exponent;
        out.primitives[p].coefficient =
            src.primitives[p].coefficient * std::sqrt(src.primitives[p].exponent);
    }
}

}  // namespace

void compute_cartesian_quartet_deriv1(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned center_mask,
    const std::array<double*, 12>& out)
{
    const auto dims = quartet_dims(shells);
    const std::size_t size = dims_size(dims);
    static thread_local std::array<std::vector<double>, 2> shifted;
    static thread_local std::array<md_eri::Shell, 2> shifted_shell;

    // KAGAMI compute_cartesian_eri_quartet_derivatives_all_axes_into: the
    // raised / lowered shells are axis independent, so each of them is
    // evaluated once and folded into x, y and z.
    for (int center = 0; center < 4; ++center) {
        if ((center_mask & (1u << center)) == 0) continue;
        for (int axis = 0; axis < 3; ++axis) {
            std::fill(out[static_cast<std::size_t>(3 * center + axis)],
                      out[static_cast<std::size_t>(3 * center + axis)] + size, 0.0);
        }
        const md_eri::Shell& shell = *shells[static_cast<std::size_t>(center)];
        if (shell.l + 1 > kEngineMaxL) {
            throw std::length_error(
                "liberi: ERI derivative of angular momentum " + std::to_string(shell.l) +
                " requires l+1 support beyond the engine limit " +
                std::to_string(kEngineMaxL));
        }
        const int nvariant = (shell.l == 0) ? 1 : 2;  // no lowered s shell
        for (int variant = 0; variant < nvariant; ++variant) {
            make_shifted_shell(shell, variant, shifted_shell[static_cast<std::size_t>(variant)]);
        }
        // raised and lowered quartets in one PH+MD pass when a generated
        // pair kernel covers them, otherwise one by one
        const bool batched =
            nvariant == 2 &&
            compute_phmd_raised_lowered(config, shells, center, shifted_shell[0],
                                        shifted_shell[1], shifted[0], shifted[1]);
        for (int variant = 0; variant < nvariant; ++variant) {
            const auto v = static_cast<std::size_t>(variant);
            auto shifted_shells = shells;
            shifted_shells[static_cast<std::size_t>(center)] = &shifted_shell[v];
            if (!batched) compute_shifted_quartet(config, shifted_shells, shifted[v]);
            const auto shifted_dims = quartet_dims(shifted_shells);
            for (int axis = 0; axis < 3; ++axis) {
                const auto* term = shift_term(fold_tables(shell.l, axis), variant);
                if (term == nullptr) continue;
                accumulate_folded_shifted_components(
                    out[static_cast<std::size_t>(3 * center + axis)], dims,
                    shifted[v].data(), shifted_dims, center, *term);
            }
        }
    }
}

void compute_cartesian_quartet_deriv2(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned center_mask,
    const std::array<double*, 144>& out)
{
    const auto dims = quartet_dims(shells);
    const std::size_t size = dims_size(dims);
    static thread_local std::array<std::vector<double>, 2> shifted;
    static thread_local std::vector<double> mixed;
    // first_shell[c][v]: shell c raised (v = 0) / lowered (v = 1)
    static thread_local std::array<std::array<md_eri::Shell, 2>, 4> first_shell;
    // second shift (raised / lowered) of a first-shifted shell, same centre
    static thread_local std::array<md_eri::Shell, 2> second_shell;

    for (int center = 0; center < 4; ++center) {
        if ((center_mask & (1u << center)) == 0) continue;
        const md_eri::Shell& shell = *shells[static_cast<std::size_t>(center)];
        if (shell.l + 2 > kEngineMaxL) {
            throw std::length_error(
                "liberi: ERI second derivative of angular momentum " +
                std::to_string(shell.l) + " requires l+2 support beyond the engine limit " +
                std::to_string(kEngineMaxL));
        }
        for (int v = 0; v < 2; ++v) {
            if (v == 1 && shell.l == 0) continue;
            make_shifted_shell(shell, v, first_shell[static_cast<std::size_t>(center)][static_cast<std::size_t>(v)]);
        }
    }
    for (int p = 0; p < 12; ++p) {
        if ((center_mask & (1u << (p / 3))) == 0) continue;
        for (int q = p; q < 12; ++q) {
            if ((center_mask & (1u << (q / 3))) == 0) continue;
            double* buf = out[static_cast<std::size_t>(p * 12 + q)];
            std::fill(buf, buf + size, 0.0);
        }
    }

    // KAGAMI compute_eri_quartet_center_second_derivative_cartesian_cached:
    // first shift at X (axis i), then shift the resulting quartet at Y
    // (axis j).  The shifted shells do not depend on the axes, so each
    // (X variant, Y variant) quartet is evaluated once and folded into every
    // (i, j).  For X == Y the raised-lowered and lowered-raised quartets
    // coincide (same l, coefficients c*alpha) and are evaluated once
    // (KAGAMI's shifted-ERI cache key).
    for (int X = 0; X < 4; ++X) {
        if ((center_mask & (1u << X)) == 0) continue;
        const int lX = shells[static_cast<std::size_t>(X)]->l;
        for (int Y = X; Y < 4; ++Y) {
            if ((center_mask & (1u << Y)) == 0) continue;
            const bool same = (X == Y);
            bool mixed_ready = false;
            for (int v1 = 0; v1 < 2; ++v1) {
                if (v1 == 1 && lX == 0) continue;
                const md_eri::Shell& xsh =
                    first_shell[static_cast<std::size_t>(X)][static_cast<std::size_t>(v1)];
                auto first_shells = shells;
                first_shells[static_cast<std::size_t>(X)] = &xsh;
                // angular momentum of the shell at Y that the second shift acts on
                const int lY = same ? xsh.l : shells[static_cast<std::size_t>(Y)]->l;

                // second-shifted shells at Y (raised / lowered)
                std::array<const md_eri::Shell*, 2> ysh{nullptr, nullptr};
                for (int v2 = 0; v2 < 2; ++v2) {
                    if (v2 == 1 && lY == 0) continue;
                    const auto v = static_cast<std::size_t>(v2);
                    if (same) {
                        make_shifted_shell(xsh, v2, second_shell[v]);
                        ysh[v] = &second_shell[v];
                    } else {
                        ysh[v] = &first_shell[static_cast<std::size_t>(Y)][v];
                    }
                }
                // values of the two second-shifted quartets
                std::array<const std::vector<double>*, 2> values{nullptr, nullptr};
                std::array<bool, 2> need{ysh[0] != nullptr, ysh[1] != nullptr};
                if (same && v1 == 1 && mixed_ready && need[0]) {
                    // lowered-then-raised = raised-then-lowered (same shell)
                    values[0] = &mixed;
                    need[0] = false;
                }
                if (need[0] && need[1] &&
                    compute_phmd_raised_lowered(config, first_shells, Y, *ysh[0], *ysh[1],
                                                shifted[0], shifted[1])) {
                    values = {&shifted[0], &shifted[1]};
                } else {
                    for (std::size_t v = 0; v < 2; ++v) {
                        if (!need[v]) continue;
                        auto final_shells = first_shells;
                        final_shells[static_cast<std::size_t>(Y)] = ysh[v];
                        compute_shifted_quartet(config, final_shells, shifted[v]);
                        values[v] = &shifted[v];
                    }
                }
                if (same && v1 == 0 && values[1] != nullptr) {
                    mixed = *values[1];
                    mixed_ready = true;
                }

                for (int v2 = 0; v2 < 2; ++v2) {
                    if (values[static_cast<std::size_t>(v2)] == nullptr) continue;
                    auto final_shells = first_shells;
                    final_shells[static_cast<std::size_t>(Y)] = ysh[static_cast<std::size_t>(v2)];
                    const auto shifted_dims = quartet_dims(final_shells);
                    const std::vector<double>* const vals = values[static_cast<std::size_t>(v2)];

                    for (int i = 0; i < 3; ++i) {
                        const auto* t1 = shift_term(fold_tables(lX, i), v1);
                        if (t1 == nullptr) continue;
                        for (int j = same ? i : 0; j < 3; ++j) {
                            const auto* t2 = shift_term(fold_tables(lY, j), v2);
                            if (t2 == nullptr) continue;
                            const int p = 3 * X + i;
                            const int q = 3 * Y + j;
                            accumulate_second_derivative_term(
                                out[static_cast<std::size_t>(p * 12 + q)], dims,
                                vals->data(), shifted_dims,
                                X, *t1, Y, *t2);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace liberi::kagami
