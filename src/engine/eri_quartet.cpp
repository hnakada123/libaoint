// SPDX-License-Identifier: Apache-2.0
//
// Shell-quartet ERI engine.
//
// Contents:
//   - Cartesian helper tables (cart_comps, quartet_l_index, ...)
//   - Pople-Hehre frame (compute_ph_rotation), shell rotation matrices
//     and the rotated->global back-transform (apply_ph_rotation_back)
//   - compute_quartet_phmd_d: PH+MD quartet driver over the generated kernels
//   - Rys backend selection (use_full_direct_rys,
//     select_ph_direct_rys_backend, ...) and the "direct" Rys backends
//     (contract_rys_cart_from_pairs_full_direct / _ph_full / _ph_cyl /
//     _hrr) with their plans and SIMD accumulation kernels
//   - append_rys_primitive_pair_pool, compute_quartet_rys,
//     contract_rys_cart_from_quartet: Rys quartet evaluation
//   - use_f_phmd_kernels_for_quartet / use_phmd_quartet: PH+MD vs Rys
//   - shift-and-fold assembly of first and second derivatives
//
// Every heuristic is fixed at compile time (no environment variables), and
// results are written into caller-owned buffers.  The derivative drivers
// evaluate all centres and axes of a quartet in one call.

#include "eri_quartet.hpp"

#include "derivative_shift.hpp"
#include "gtoint/solidharmonics.h"
#include "md_eri.hpp"
#include "md_eri_simd.hpp"
#include "rys_eri.hpp"
#include "rys_quad.hpp"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gtoint::engine {

namespace {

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

template <class PairT>
class PrimitivePairCache {
public:
    PrimitivePairCache()
    {
        slots_.assign(kNumSlots, Slot{});
        entries_.reserve(kMaxEntries);
        prim_arena_.reserve(kMaxArenaPrims);
        pair_arena_.reserve(kMaxArenaPairs);
    }

    // Returns the pool of the ordered shell pair (s1, s2).  The span stays
    // valid until the next begin() call (arena spans stay valid forever).
    template <class Build>
    std::span<const PairT> get(const md_eri::Shell& s1, const md_eri::Shell& s2,
                               const md_eri::Shell* alt_s1, const md_eri::Shell* alt_s2,
                               double precision, Build&& build)
    {
        const bool has_alt = (alt_s1 != nullptr && alt_s2 != nullptr);
        const std::size_t n1 = s1.primitives.size();
        const std::size_t n2 = s2.primitives.size();
        const bool has_unit =
            (n1 == 1 && s1.primitives[0].exponent == 0.0) ||
            (n2 == 1 && s2.primitives[0].exponent == 0.0);
        // Unit-shell pairs (DF 2c/3c), uncontracted 1x1 pairs, and tiny 1x2
        // pairs cost <= 2 exp() calls -- faster than hashing/probing a cache
        // table, and keeping them out lets contracted pairs fit in L2 cache.
        if (has_unit || (n1 == 1 && n2 == 1) || (!has_alt && n1 * n2 <= 2)) {
            auto& buf = scratch();
            build(buf);
            return {buf.data(), buf.size()};
        }

        std::uint64_t key = hash_shell(hash_shell(0x51ed270b2f3c4a1dULL, s1), s2);
        key = hash_mix(key, static_cast<std::uint64_t>(has_alt ? 1u : 0u));
        if (has_alt) {
            key = hash_shell(hash_shell(key, *alt_s1), *alt_s2);
        }
        key = hash_mix(key, double_bits(precision));
        const std::uint32_t tag = static_cast<std::uint32_t>(key >> 32) | 1u;

        const std::size_t mask = kNumSlots - 1;
        std::size_t pos = static_cast<std::size_t>(key) & mask;
        for (std::size_t probe = 0; probe < 8; ++probe) {
            const std::size_t slot_pos = (pos + probe) & mask;
            const Slot& sl = slots_[slot_pos];
            if (sl.idx == kEmpty) {
                pos = slot_pos;
                break;
            }
            if (sl.tag == tag) {
                const Entry& e = entries_[sl.idx];
                const bool alt_ok =
                    !has_alt
                        ? (e.alt_idx == kEmpty)
                        : (e.alt_idx != kEmpty &&
                           same_shell(alt_entries_[e.alt_idx].first, *alt_s1) &&
                           same_shell(alt_entries_[e.alt_idx].second, *alt_s2));
                if (alt_ok && e.precision == precision &&
                    same_shell(e.s1, s1) && same_shell(e.s2, s2)) {
                    return {pair_arena_.data() + e.pool_off, e.pool_len};
                }
            }
            if (probe == 7) pos = slot_pos;
        }

        auto& buf = scratch();
        build(buf);

        const std::size_t needed_prims =
            n1 + n2 + (has_alt ? (alt_s1->primitives.size() + alt_s2->primitives.size()) : 0);
        if (entries_.size() >= kMaxEntries ||
            prim_arena_.size() + needed_prims > kMaxArenaPrims ||
            pair_arena_.size() + buf.size() > kMaxArenaPairs) {
            return {buf.data(), buf.size()};
        }

        Entry e{};
        e.s1 = store_shell(s1);
        e.s2 = store_shell(s2);
        if (has_alt) {
            e.alt_idx = static_cast<std::uint32_t>(alt_entries_.size());
            alt_entries_.push_back({store_shell(*alt_s1), store_shell(*alt_s2)});
        } else {
            e.alt_idx = kEmpty;
        }
        e.precision = precision;
        e.pool_off = static_cast<std::uint32_t>(pair_arena_.size());
        e.pool_len = static_cast<std::uint32_t>(buf.size());
        pair_arena_.insert(pair_arena_.end(), buf.begin(), buf.end());

        const auto idx = static_cast<std::uint32_t>(entries_.size());
        entries_.push_back(e);
        slots_[pos] = {tag, idx};
        return {pair_arena_.data() + e.pool_off, e.pool_len};
    }

    // Call once per quartet before the lookups (recycles the scratch pools).
    void begin() noexcept { next_scratch_ = 0; }

private:
    static constexpr std::size_t kNumSlots = 16384;  // 128 KB compact L2 table
    static constexpr std::size_t kMaxEntries = 12288;
    static constexpr std::size_t kMaxArenaPrims = 131072;
    static constexpr std::size_t kMaxArenaPairs = 262144;
    static constexpr std::uint32_t kEmpty = 0xFFFFFFFFu;

    struct ShellRef {
        int l = 0;
        std::uint32_t off = 0;
        std::uint32_t nprim = 0;
        std::array<double, 3> center{};
    };

    struct Entry {
        ShellRef s1;
        ShellRef s2;
        double precision = 0.0;
        std::uint32_t pool_off = 0;
        std::uint32_t pool_len = 0;
        std::uint32_t alt_idx = kEmpty;
    };

    struct Slot {
        std::uint32_t tag = 0;
        std::uint32_t idx = kEmpty;
    };

    ShellRef store_shell(const md_eri::Shell& s)
    {
        const auto off = static_cast<std::uint32_t>(prim_arena_.size());
        prim_arena_.insert(prim_arena_.end(), s.primitives.begin(), s.primitives.end());
        return {s.l, off, static_cast<std::uint32_t>(s.primitives.size()), s.center};
    }

    bool same_shell(const ShellRef& a, const md_eri::Shell& b) const noexcept
    {
        if (a.l != b.l || a.nprim != b.primitives.size() || a.center != b.center) {
            return false;
        }
        const md_eri::Primitive* ap = prim_arena_.data() + a.off;
        for (std::size_t p = 0; p < a.nprim; ++p) {
            if (ap[p].exponent != b.primitives[p].exponent ||
                ap[p].coefficient != b.primitives[p].coefficient) {
                return false;
            }
        }
        return true;
    }

    std::vector<PairT>& scratch()
    {
        auto& buf = scratch_[next_scratch_ % scratch_.size()];
        ++next_scratch_;
        buf.clear();
        return buf;
    }

    std::vector<Slot> slots_;
    std::vector<Entry> entries_;
    std::vector<std::pair<ShellRef, ShellRef>> alt_entries_;
    std::vector<md_eri::Primitive> prim_arena_;
    std::vector<PairT> pair_arena_;
    std::array<std::vector<PairT>, 4> scratch_;
    std::size_t next_scratch_ = 0;
};

// PH+MD primitive-pair pool of compute_quartet_phmd_d.
// Non-null alt_s1 / alt_s2 request joint screening with the companion shells
// of a raised/lowered pair so that both members keep identical primitive pairs.
// Shell primitive coefficients already include the base x^l normalization
// N(alpha; l, 0, 0), so norm_ab_base is 1.0.
void build_phmd_pool(const md_eri::Shell& s1, const md_eri::Shell& s2,
                     const md_eri::Shell* alt_s1, const md_eri::Shell* alt_s2,
                     double precision,
                     std::vector<PrimPairD>& pool)
{
    const bool joint = (alt_s1 != nullptr && alt_s2 != nullptr);
    const double ab2 = (s1.center[0]-s2.center[0])*(s1.center[0]-s2.center[0])
                     + (s1.center[1]-s2.center[1])*(s1.center[1]-s2.center[1])
                     + (s1.center[2]-s2.center[2])*(s1.center[2]-s2.center[2]);
    pool.reserve(s1.primitives.size() * s2.primitives.size());
    if (ab2 == 0.0) {
        for (std::size_t p = 0; p < s1.primitives.size(); ++p) {
            const auto& pa = s1.primitives[p];
            const double ca = std::abs(pa.coefficient);
            const double ca_alt = joint ? std::abs(alt_s1->primitives[p].coefficient) : 0.0;
            for (std::size_t q = 0; q < s2.primitives.size(); ++q) {
                const auto& pb = s2.primitives[q];
                const double cb = std::abs(pb.coefficient);
                const double size =
                    joint ? std::max(ca * cb, ca_alt * std::abs(alt_s2->primitives[q].coefficient))
                          : (ca * cb);
                if (size < precision) continue;
                const double zeta = pa.exponent + pb.exponent;
                const double inv_zeta = 1.0 / zeta;
                const double scale = pa.coefficient * pb.coefficient;
                PrimPairD pp{};
                pp.zeta = zeta;
                pp.exi = pa.exponent;
                pp.exj = pb.exponent;
                pp.scale = scale;
                pp.norm_ab_base = 1.0;
                pp.inv_zeta = inv_zeta;
                pp.exj_over_zeta = pp.exj * inv_zeta;
                pp.scale_norm_over_zeta = scale * inv_zeta;
                pool.push_back(pp);
            }
        }
        return;
    }
    for (std::size_t p = 0; p < s1.primitives.size(); ++p) {
        const auto& pa = s1.primitives[p];
        const double ca = std::abs(pa.coefficient);
        const double ca_alt = joint ? std::abs(alt_s1->primitives[p].coefficient) : 0.0;
        for (std::size_t q = 0; q < s2.primitives.size(); ++q) {
            const auto& pb = s2.primitives[q];
            const double zeta = pa.exponent + pb.exponent;
            const double inv_zeta = 1.0 / zeta;
            const double ea = pa.exponent * pb.exponent * inv_zeta * ab2;
            const double exp_ab = (ea == 0.0) ? 1.0 : std::exp(-ea);
            const double cb = std::abs(pb.coefficient);
            const double size =
                (joint ? std::max(ca * cb, ca_alt * std::abs(alt_s2->primitives[q].coefficient))
                       : (ca * cb)) * exp_ab;
            if (size < precision) continue;
            PrimPairD pp{};
            pp.zeta = zeta;
            pp.exi = pa.exponent;
            pp.exj = pb.exponent;
            pp.scale = pa.coefficient * pb.coefficient * exp_ab;
            pp.norm_ab_base = 1.0;
            pp.inv_zeta = inv_zeta;
            pp.exj_over_zeta = pp.exj * inv_zeta;
            pp.scale_norm_over_zeta = pp.scale * inv_zeta;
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
// (see the clean-room PH+MD notes in docs/clean_room/phmd_paper_notes.md
// and docs/PROVENANCE.md; Ishimura & Nagase, Theor Chem Acc 120:185, 2008).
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

    // New z axis = unit IJ; when IJ == 0 and KL != 0 (e.g. concentric bra or
    // 3-centre DF), align z with unit KL and place IK in the xz plane so both
    // IJ and KL lie on z (CD_x = CD_y = 0) and PQ_y = 0.
    const double len_ij2 = ij[0]*ij[0] + ij[1]*ij[1] + ij[2]*ij[2];
    const double len_kl2 = kl[0]*kl[0] + kl[1]*kl[1] + kl[2]*kl[2];
    if (len_ij2 == 0.0 && len_kl2 > 0.0) {
        const double rkl = std::sqrt(len_kl2);
        const double inv_kl = 1.0 / rkl;
        const double zx = kl[0] * inv_kl;
        const double zy = kl[1] * inv_kl;
        const double zz = kl[2] * inv_kl;

        double yx = zy * ik[2] - zz * ik[1];
        double yy = zz * ik[0] - zx * ik[2];
        double yz = zx * ik[1] - zy * ik[0];
        const double len_ik2 = ik[0]*ik[0] + ik[1]*ik[1] + ik[2]*ik[2];
        const double cross_len2 = yx*yx + yy*yy + yz*yz;
        if (cross_len2 > 1.0e-28 * len_ik2) {
            const double inv_y = 1.0 / std::sqrt(cross_len2);
            yx *= inv_y;
            yy *= inv_y;
            yz *= inv_y;
        } else if (std::fabs(zx) <= 0.7) {
            const double inv = 1.0 / std::sqrt(1.0 - zx * zx);
            yx = 0.0;      yy = zz * inv;   yz = -zy * inv;
        } else {
            const double inv = 1.0 / std::sqrt(1.0 - zz * zz);
            yx = zy * inv; yy = -zx * inv;  yz = 0.0;
        }
        const double xx  = yy * zz - yz * zy;
        const double xhy = yz * zx - yx * zz;
        const double xhz = yx * zy - yy * zx;

        out.xyzik[0] = ik[0] * xx  + ik[1] * xhy + ik[2] * xhz;
        out.xyzik[1] = ik[0] * yx  + ik[1] * yy  + ik[2] * yz;
        out.xyzik[2] = ik[0] * zx  + ik[1] * zy  + ik[2] * zz;
        out.xzkl[0] = 0.0;
        out.xzkl[1] = rkl;
        out.rot[0][0] = xx;  out.rot[0][1] = xhy; out.rot[0][2] = xhz;
        out.rot[1][0] = yx;  out.rot[1][1] = yy;  out.rot[1][2] = yz;
        out.rot[2][0] = zx;  out.rot[2][1] = zy;  out.rot[2][2] = zz;
        out.rij = 0.0;
        out.rkl = rkl;
        return;
    }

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

// ===========================================================================
// Fused PH rotate-back + solid-harmonic / x^l-Cartesian transformation.
// ===========================================================================

struct PureSparseEntry {
    int row;
    int col;
    double coef;
};

struct FusedTransformTables {
    static constexpr int kMaxL = kGeneralMaxL;
    static constexpr int kMaxCart = (kMaxL + 1) * (kMaxL + 2) / 2;  // 36 for l=7

    // Stepwise recurrence D_raw(l) from D_raw(l-1) for l = 2..kMaxL.
    std::array<std::array<int, kMaxCart>, kMaxL + 1> parent_idx{};
    std::array<std::array<int, kMaxCart>, kMaxL + 1> parent_axis{};
    std::array<std::array<std::array<int, 3>, kMaxCart>, kMaxL + 1> shift_col{};

    // Solid harmonic matrices (row-major (2l+1) x ncart(l)) and sparse nonzeros.
    std::array<std::vector<PureSparseEntry>, kMaxL + 1> sparse_std;
    std::array<std::vector<PureSparseEntry>, kMaxL + 1> sparse_gauss;
    std::array<std::vector<double>, kMaxL + 1> dense_std;
    std::array<std::vector<double>, kMaxL + 1> dense_gauss;
    std::array<std::vector<double>, kMaxL + 1> dense_std_over_corr;
    std::array<std::vector<double>, kMaxL + 1> dense_gauss_over_corr;
    std::array<std::vector<double>, kMaxL + 1> corr;
    std::array<std::vector<double>, kMaxL + 1> inv_corr;
};

const FusedTransformTables& fused_transform_tables()
{
    static const FusedTransformTables tables = [] {
        FusedTransformTables t;
        auto cca_index = [](int l, int lx, int ly) {
            const int rem = l - lx;
            return rem * (rem + 1) / 2 + (rem - ly);
        };
        for (int l = 0; l <= FusedTransformTables::kMaxL; ++l) {
            const int nc = ncart(l);
            const double* c_ptr = cartesian_component_corrections(l);
            t.corr[static_cast<std::size_t>(l)].assign(c_ptr, c_ptr + nc);
            t.inv_corr[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(nc));
            for (int c = 0; c < nc; ++c) {
                t.inv_corr[static_cast<std::size_t>(l)][static_cast<std::size_t>(c)] =
                    1.0 / c_ptr[c];
            }
            if (l < FusedTransformTables::kMaxL) {
                int j = 0;
                for (int lx = l; lx >= 0; --lx) {
                    for (int ly = l - lx; ly >= 0; --ly, ++j) {
                        t.shift_col[static_cast<std::size_t>(l)][static_cast<std::size_t>(j)] = {
                            cca_index(l + 1, lx + 1, ly),
                            cca_index(l + 1, lx, ly + 1),
                            cca_index(l + 1, lx, ly),
                        };
                    }
                }
            }
            if (l >= 2) {
                int i = 0;
                for (int lx = l; lx >= 0; --lx) {
                    for (int ly = l - lx; ly >= 0; --ly, ++i) {
                        const int lz = l - lx - ly;
                        if (lx > 0) {
                            t.parent_axis[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] = 0;
                            t.parent_idx[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] =
                                cca_index(l - 1, lx - 1, ly);
                        } else if (ly > 0) {
                            t.parent_axis[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] = 1;
                            t.parent_idx[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] =
                                cca_index(l - 1, 0, ly - 1);
                        } else {
                            (void)lz;
                            t.parent_axis[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] = 2;
                            t.parent_idx[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] =
                                cca_index(l - 1, 0, 0);
                        }
                    }
                }
            }
            if (l >= 1) {
                const int np = 2 * l + 1;
                const auto& C = ::gtoint::detail::cart2pure(l);
                auto& d_std = t.dense_std[static_cast<std::size_t>(l)];
                auto& d_gau = t.dense_gauss[static_cast<std::size_t>(l)];
                auto& d_std_c = t.dense_std_over_corr[static_cast<std::size_t>(l)];
                auto& d_gau_c = t.dense_gauss_over_corr[static_cast<std::size_t>(l)];
                d_std.assign(static_cast<std::size_t>(np * nc), 0.0);
                d_gau.assign(static_cast<std::size_t>(np * nc), 0.0);
                d_std_c.assign(static_cast<std::size_t>(np * nc), 0.0);
                d_gau_c.assign(static_cast<std::size_t>(np * nc), 0.0);
                for (int row = 0; row < np; ++row) {
                    const int m = row - l;
                    const int grow = (m == 0) ? 0 : (m > 0 ? 2 * m - 1 : -2 * m);
                    for (int c = 0; c < nc; ++c) {
                        const double v = C[static_cast<std::size_t>(row * nc + c)];
                        if (v == 0.0) continue;
                        const double vc = v / c_ptr[c];
                        d_std[static_cast<std::size_t>(row * nc + c)] = v;
                        d_gau[static_cast<std::size_t>(grow * nc + c)] = v;
                        d_std_c[static_cast<std::size_t>(row * nc + c)] = vc;
                        d_gau_c[static_cast<std::size_t>(grow * nc + c)] = vc;
                        t.sparse_std[static_cast<std::size_t>(l)].push_back({row, c, v});
                        t.sparse_gauss[static_cast<std::size_t>(l)].push_back({grow, c, v});
                    }
                }
            }
        }
        return t;
    }();
    return tables;
}

// Warm thread-local L1D work buffers for PH+MD and 4-axis transformations
// (eliminates 216 KB per-call stack frames and stack-clash page probing).
struct PhmdHotWork {
    alignas(64) double rotated[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double rotated2[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double unrot[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double step_a[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double step_b[kPhmdMaxGeneratedQuartetSize];
    alignas(32) double mat_T_hi[40 * 40];
    double d_raw_hi[FusedTransformTables::kMaxL + 1]
                   [FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart];
    double mat_buf_hi[4][FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart];
    double scaled_op_hi[FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart];
};

inline PhmdHotWork& phmd_hot_work() noexcept
{
    static thread_local PhmdHotWork w;
    return w;
}

// Fast D_raw builder for l <= 3 (max ncart = 10 -> 100 doubles per l, < 2.4 KB on stack).
inline void build_d_raw_matrices_le3(
    const double rot[3][3],
    int max_l,
    bool need_1,
    bool need_2,
    double d_raw[4][100])
{
    if (need_1) {
        for (int g = 0; g < 3; ++g) {
            for (int r = 0; r < 3; ++r) {
                d_raw[1][g * 3 + r] = rot[r][g];
            }
        }
    }
    if (need_2 || max_l >= 3) {
        static constexpr int axis1[6] = {0, 0, 0, 1, 1, 2};
        static constexpr int axis2[6] = {0, 1, 2, 1, 2, 2};
        for (int i = 0; i < 6; ++i) {
            const int a = axis1[i];
            const int b = axis2[i];
            double* row = d_raw[2] + i * 6;
            row[0] = rot[0][a] * rot[0][b];
            row[1] = rot[0][a] * rot[1][b] + rot[1][a] * rot[0][b];
            row[2] = rot[0][a] * rot[2][b] + rot[2][a] * rot[0][b];
            row[3] = rot[1][a] * rot[1][b];
            row[4] = rot[1][a] * rot[2][b] + rot[2][a] * rot[1][b];
            row[5] = rot[2][a] * rot[2][b];
        }
    }
    if (max_l >= 3) {
        const auto& tab = fused_transform_tables();
        const double* prev = d_raw[2];
        double* cur = d_raw[3];
        std::memset(cur, 0, 100 * sizeof(double));
        const auto& p_idx = tab.parent_idx[3];
        const auto& p_ax = tab.parent_axis[3];
        const auto& scol = tab.shift_col[2];
        for (int i = 0; i < 10; ++i) {
            const int ax = p_ax[static_cast<std::size_t>(i)];
            const double rx = rot[0][ax], ry = rot[1][ax], rz = rot[2][ax];
            const double* srow = prev + p_idx[static_cast<std::size_t>(i)] * 6;
            double* drow = cur + i * 10;
            for (int j = 0; j < 6; ++j) {
                const double v = srow[j];
                const auto& sc = scol[static_cast<std::size_t>(j)];
                drow[sc[0]] += v * rx;
                drow[sc[1]] += v * ry;
                drow[sc[2]] += v * rz;
            }
        }
    }
}

// Build raw geometric Cartesian rotation matrices D_raw[l] (ncart(l) x ncart(l),
// WITHOUT per-component `corr` factors) for 1 <= l <= max_l.
inline void build_d_raw_matrices(
    const double rot[3][3],
    int max_l,
    double d_raw[FusedTransformTables::kMaxL + 1]
                [FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart])
{
    if (max_l < 1) return;
    for (int g = 0; g < 3; ++g) {
        for (int r = 0; r < 3; ++r) {
            d_raw[1][g * 3 + r] = rot[r][g];
        }
    }
    if (max_l < 2) return;
    static constexpr int axis1[6] = {0, 0, 0, 1, 1, 2};
    static constexpr int axis2[6] = {0, 1, 2, 1, 2, 2};
    for (int i = 0; i < 6; ++i) {
        const int a = axis1[i];
        const int b = axis2[i];
        double* row = d_raw[2] + i * 6;
        row[0] = rot[0][a] * rot[0][b];
        row[1] = rot[0][a] * rot[1][b] + rot[1][a] * rot[0][b];
        row[2] = rot[0][a] * rot[2][b] + rot[2][a] * rot[0][b];
        row[3] = rot[1][a] * rot[1][b];
        row[4] = rot[1][a] * rot[2][b] + rot[2][a] * rot[1][b];
        row[5] = rot[2][a] * rot[2][b];
    }
    if (max_l < 3) return;
    const auto& tab = fused_transform_tables();
    for (int l = 3; l <= max_l; ++l) {
        const int n_prev = ncart(l - 1);
        const int n_cur = ncart(l);
        const double* prev = d_raw[l - 1];
        double* cur = d_raw[l];
        std::memset(cur, 0, static_cast<std::size_t>(n_cur * n_cur) * sizeof(double));
        const auto& p_idx = tab.parent_idx[static_cast<std::size_t>(l)];
        const auto& p_ax = tab.parent_axis[static_cast<std::size_t>(l)];
        const auto& scol = tab.shift_col[static_cast<std::size_t>(l - 1)];
        for (int i = 0; i < n_cur; ++i) {
            const int ax = p_ax[static_cast<std::size_t>(i)];
            const double rx = rot[0][ax], ry = rot[1][ax], rz = rot[2][ax];
            const double* srow = prev + p_idx[static_cast<std::size_t>(i)] * n_prev;
            double* drow = cur + i * n_cur;
            for (int j = 0; j < n_prev; ++j) {
                const double v = srow[j];
                const auto& sc = scol[static_cast<std::size_t>(j)];
                drow[sc[0]] += v * rx;
                drow[sc[1]] += v * ry;
                drow[sc[2]] += v * rz;
            }
        }
    }
}

// Fast register-resident 3x3 axis contraction (p shells, spherical & Cartesian).
inline void contract_axis_3x3(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner,
    const double* __restrict__ mat)
{
    const double m00 = mat[0], m01 = mat[1], m02 = mat[2];
    const double m10 = mat[3], m11 = mat[4], m12 = mat[5];
    const double m20 = mat[6], m21 = mat[7], m22 = mat[8];
    if (inner == 1) {
        for (int o = 0; o < outer; ++o) {
            const double s0 = src[0], s1 = src[1], s2 = src[2];
            dst[0] = m00 * s0 + m01 * s1 + m02 * s2;
            dst[1] = m10 * s0 + m11 * s1 + m12 * s2;
            dst[2] = m20 * s0 + m21 * s1 + m22 * s2;
            src += 3;
            dst += 3;
        }
        return;
    }
    const std::size_t block = static_cast<std::size_t>(3) * inner;
#if defined(__AVX2__)
    const __m256d v00 = _mm256_set1_pd(m00), v01 = _mm256_set1_pd(m01), v02 = _mm256_set1_pd(m02);
    const __m256d v10 = _mm256_set1_pd(m10), v11 = _mm256_set1_pd(m11), v12 = _mm256_set1_pd(m12);
    const __m256d v20 = _mm256_set1_pd(m20), v21 = _mm256_set1_pd(m21), v22 = _mm256_set1_pd(m22);
#endif
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ s0 = src + static_cast<std::size_t>(o) * block;
        const double* __restrict__ s1 = s0 + inner;
        const double* __restrict__ s2 = s1 + inner;
        double* __restrict__ d0 = dst + static_cast<std::size_t>(o) * block;
        double* __restrict__ d1 = d0 + inner;
        double* __restrict__ d2 = d1 + inner;
        int idx = 0;
#if defined(__AVX2__)
        for (; idx + 4 <= inner; idx += 4) {
            const __m256d x0 = _mm256_loadu_pd(s0 + idx);
            const __m256d x1 = _mm256_loadu_pd(s1 + idx);
            const __m256d x2 = _mm256_loadu_pd(s2 + idx);
            _mm256_storeu_pd(d0 + idx, _mm256_fmadd_pd(v02, x2, _mm256_fmadd_pd(v01, x1, _mm256_mul_pd(v00, x0))));
            _mm256_storeu_pd(d1 + idx, _mm256_fmadd_pd(v12, x2, _mm256_fmadd_pd(v11, x1, _mm256_mul_pd(v10, x0))));
            _mm256_storeu_pd(d2 + idx, _mm256_fmadd_pd(v22, x2, _mm256_fmadd_pd(v21, x1, _mm256_mul_pd(v20, x0))));
        }
#endif
        for (; idx < inner; ++idx) {
            const double x0 = s0[idx], x1 = s1[idx], x2 = s2[idx];
            d0[idx] = m00 * x0 + m01 * x1 + m02 * x2;
            d1[idx] = m10 * x0 + m11 * x1 + m12 * x2;
            d2[idx] = m20 * x0 + m21 * x1 + m22 * x2;
        }
    }
}

// Compile-time unrolled axis contraction for d/f shells (<6,5>, <6,6>, <10,7>, <10,10>).
template <int DimIn, int DimOut>
inline void contract_axis_fixed(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner,
    const double* __restrict__ mat)
{
#if defined(__AVX2__)
    constexpr int GStride = (DimOut + 3) & ~3;
    static_assert(GStride == 8 || GStride == 12);
    if (inner == 1) {
        alignas(32) double mat_T[DimIn * GStride];
        for (int r = 0; r < DimIn; ++r) {
            for (int g = 0; g < DimOut; ++g) mat_T[r * GStride + g] = mat[g * DimIn + r];
            for (int g = DimOut; g < GStride; ++g) mat_T[r * GStride + g] = 0.0;
        }
        const int safe_outer = outer - 1;
        if constexpr (GStride == 8) {
            for (int o = 0; o < safe_outer; ++o) {
                const double* s = src + static_cast<std::size_t>(o) * DimIn;
                __m256d acc0 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T));
                __m256d acc1 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 4));
                for (int r = 1; r < DimIn; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    acc0 = _mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 8), acc0);
                    acc1 = _mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 8 + 4), acc1);
                }
                double* d = dst + static_cast<std::size_t>(o) * DimOut;
                _mm256_storeu_pd(d, acc0);
                _mm256_storeu_pd(d + 4, acc1);
            }
            if (outer > 0) {
                const double* s = src + static_cast<std::size_t>(outer - 1) * DimIn;
                __m256d acc0 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T));
                __m256d acc1 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 4));
                for (int r = 1; r < DimIn; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    acc0 = _mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 8), acc0);
                    acc1 = _mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 8 + 4), acc1);
                }
                alignas(32) double tail[8];
                _mm256_store_pd(tail, acc0);
                _mm256_store_pd(tail + 4, acc1);
                double* d = dst + static_cast<std::size_t>(outer - 1) * DimOut;
                for (int g = 0; g < DimOut; ++g) d[g] = tail[g];
            }
        } else {
            for (int o = 0; o < safe_outer; ++o) {
                const double* s = src + static_cast<std::size_t>(o) * DimIn;
                __m256d acc0 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T));
                __m256d acc1 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 4));
                __m256d acc2 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 8));
                for (int r = 1; r < DimIn; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    acc0 = _mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12), acc0);
                    acc1 = _mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12 + 4), acc1);
                    acc2 = _mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12 + 8), acc2);
                }
                double* d = dst + static_cast<std::size_t>(o) * DimOut;
                _mm256_storeu_pd(d, acc0);
                _mm256_storeu_pd(d + 4, acc1);
                _mm256_storeu_pd(d + 8, acc2);
            }
            if (outer > 0) {
                const double* s = src + static_cast<std::size_t>(outer - 1) * DimIn;
                __m256d acc0 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T));
                __m256d acc1 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 4));
                __m256d acc2 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 8));
                for (int r = 1; r < DimIn; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    acc0 = _mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12), acc0);
                    acc1 = _mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12 + 4), acc1);
                    acc2 = _mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12 + 8), acc2);
                }
                alignas(32) double tail[12];
                _mm256_store_pd(tail, acc0);
                _mm256_store_pd(tail + 4, acc1);
                _mm256_store_pd(tail + 8, acc2);
                double* d = dst + static_cast<std::size_t>(outer - 1) * DimOut;
                for (int g = 0; g < DimOut; ++g) d[g] = tail[g];
            }
        }
        return;
    }

    const std::size_t in_block = static_cast<std::size_t>(DimIn) * inner;
    const std::size_t out_block = static_cast<std::size_t>(DimOut) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        int g = 0;
        for (; g + 4 <= DimOut; g += 4) {
            const double* r0 = mat + (g + 0) * DimIn;
            const double* r1 = mat + (g + 1) * DimIn;
            const double* r2 = mat + (g + 2) * DimIn;
            const double* r3 = mat + (g + 3) * DimIn;
            double* d0 = db + static_cast<std::size_t>(g + 0) * inner;
            double* d1 = db + static_cast<std::size_t>(g + 1) * inner;
            double* d2 = db + static_cast<std::size_t>(g + 2) * inner;
            double* d3 = db + static_cast<std::size_t>(g + 3) * inner;
            int idx = 0;
            for (; idx + 4 <= inner; idx += 4) {
                const __m256d sv0 = _mm256_loadu_pd(sb + idx);
                __m256d a0 = _mm256_mul_pd(_mm256_set1_pd(r0[0]), sv0);
                __m256d a1 = _mm256_mul_pd(_mm256_set1_pd(r1[0]), sv0);
                __m256d a2 = _mm256_mul_pd(_mm256_set1_pd(r2[0]), sv0);
                __m256d a3 = _mm256_mul_pd(_mm256_set1_pd(r3[0]), sv0);
                for (int r = 1; r < DimIn; ++r) {
                    const __m256d sv = _mm256_loadu_pd(sb + static_cast<std::size_t>(r) * inner + idx);
                    a0 = _mm256_fmadd_pd(_mm256_set1_pd(r0[r]), sv, a0);
                    a1 = _mm256_fmadd_pd(_mm256_set1_pd(r1[r]), sv, a1);
                    a2 = _mm256_fmadd_pd(_mm256_set1_pd(r2[r]), sv, a2);
                    a3 = _mm256_fmadd_pd(_mm256_set1_pd(r3[r]), sv, a3);
                }
                _mm256_storeu_pd(d0 + idx, a0);
                _mm256_storeu_pd(d1 + idx, a1);
                _mm256_storeu_pd(d2 + idx, a2);
                _mm256_storeu_pd(d3 + idx, a3);
            }
            for (; idx < inner; ++idx) {
                double s0 = r0[0] * sb[idx], s1 = r1[0] * sb[idx];
                double s2 = r2[0] * sb[idx], s3 = r3[0] * sb[idx];
                for (int r = 1; r < DimIn; ++r) {
                    const double sv = sb[static_cast<std::size_t>(r) * inner + idx];
                    s0 += r0[r] * sv; s1 += r1[r] * sv;
                    s2 += r2[r] * sv; s3 += r3[r] * sv;
                }
                d0[idx] = s0; d1[idx] = s1; d2[idx] = s2; d3[idx] = s3;
            }
        }
        for (; g < DimOut; ++g) {
            const double* rg = mat + g * DimIn;
            double* dg = db + static_cast<std::size_t>(g) * inner;
            int idx = 0;
            for (; idx + 4 <= inner; idx += 4) {
                __m256d a0 = _mm256_mul_pd(_mm256_set1_pd(rg[0]), _mm256_loadu_pd(sb + idx));
                for (int r = 1; r < DimIn; ++r) {
                    a0 = _mm256_fmadd_pd(
                        _mm256_set1_pd(rg[r]),
                        _mm256_loadu_pd(sb + static_cast<std::size_t>(r) * inner + idx), a0);
                }
                _mm256_storeu_pd(dg + idx, a0);
            }
            for (; idx < inner; ++idx) {
                double s0 = rg[0] * sb[idx];
                for (int r = 1; r < DimIn; ++r) {
                    s0 += rg[r] * sb[static_cast<std::size_t>(r) * inner + idx];
                }
                dg[idx] = s0;
            }
        }
    }
#else
    const std::size_t in_block = static_cast<std::size_t>(DimIn) * inner;
    const std::size_t out_block = static_cast<std::size_t>(DimOut) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        for (int g = 0; g < DimOut; ++g) {
            const double* rg = mat + g * DimIn;
            double* dg = db + static_cast<std::size_t>(g) * inner;
            for (int idx = 0; idx < inner; ++idx) {
                double sum = 0.0;
                for (int r = 0; r < DimIn; ++r) {
                    sum += rg[r] * sb[static_cast<std::size_t>(r) * inner + idx];
                }
                dg[idx] = sum;
            }
        }
    }
#endif
}

// Rectangular 1-axis contraction:
//   dst[o, g, idx] = sum_{r=0}^{dim_in-1} mat[g * dim_in + r] * src[o, r, idx]
// `src` and `dst` must not alias.
inline void contract_axis_rect(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int dim_in,
    int dim_out,
    int inner,
    const double* __restrict__ mat)
{
    if (dim_in == 3 && dim_out == 3) {
        contract_axis_3x3(src, dst, outer, inner, mat);
        return;
    }
    if (dim_in == 6) {
        if (dim_out == 5) { contract_axis_fixed<6, 5>(src, dst, outer, inner, mat); return; }
        if (dim_out == 6) { contract_axis_fixed<6, 6>(src, dst, outer, inner, mat); return; }
    } else if (dim_in == 10) {
        if (dim_out == 7)  { contract_axis_fixed<10, 7>(src, dst, outer, inner, mat); return; }
        if (dim_out == 10) { contract_axis_fixed<10, 10>(src, dst, outer, inner, mat); return; }
    }
#if defined(__AVX2__)
    if (inner == 1 && dim_out >= 3) {
        const int g_stride = (dim_out + 3) & ~3;
        alignas(32) double mat_T_small[12 * 12];
        double* const mat_T =
            (dim_in <= 12 && g_stride <= 12) ? mat_T_small : phmd_hot_work().mat_T_hi;
        for (int r = 0; r < dim_in; ++r) {
            double* trow = mat_T + r * g_stride;
            for (int g = 0; g < dim_out; ++g) trow[g] = mat[g * dim_in + r];
            for (int g = dim_out; g < g_stride; ++g) trow[g] = 0.0;
        }
        const int safe_outer = outer - 1;
        if (g_stride == 4) {
            for (int o = 0; o < safe_outer; ++o) {
                const double* s = src + static_cast<std::size_t>(o) * dim_in;
                __m256d acc0 = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    acc0 = _mm256_fmadd_pd(_mm256_set1_pd(s[r]),
                                           _mm256_load_pd(mat_T + r * 4), acc0);
                }
                _mm256_storeu_pd(dst + static_cast<std::size_t>(o) * dim_out, acc0);
            }
        } else if (g_stride == 8) {
            for (int o = 0; o < safe_outer; ++o) {
                const double* s = src + static_cast<std::size_t>(o) * dim_in;
                __m256d acc0 = _mm256_setzero_pd();
                __m256d acc1 = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    const double* tr = mat_T + r * 8;
                    acc0 = _mm256_fmadd_pd(sv, _mm256_load_pd(tr), acc0);
                    acc1 = _mm256_fmadd_pd(sv, _mm256_load_pd(tr + 4), acc1);
                }
                double* d = dst + static_cast<std::size_t>(o) * dim_out;
                _mm256_storeu_pd(d, acc0);
                _mm256_storeu_pd(d + 4, acc1);
            }
        } else if (g_stride == 12) {
            for (int o = 0; o < safe_outer; ++o) {
                const double* s = src + static_cast<std::size_t>(o) * dim_in;
                __m256d acc0 = _mm256_setzero_pd();
                __m256d acc1 = _mm256_setzero_pd();
                __m256d acc2 = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    const double* tr = mat_T + r * 12;
                    acc0 = _mm256_fmadd_pd(sv, _mm256_load_pd(tr), acc0);
                    acc1 = _mm256_fmadd_pd(sv, _mm256_load_pd(tr + 4), acc1);
                    acc2 = _mm256_fmadd_pd(sv, _mm256_load_pd(tr + 8), acc2);
                }
                double* d = dst + static_cast<std::size_t>(o) * dim_out;
                _mm256_storeu_pd(d, acc0);
                _mm256_storeu_pd(d + 4, acc1);
                _mm256_storeu_pd(d + 8, acc2);
            }
        } else {
            for (int o = 0; o < safe_outer; ++o) {
                const double* s = src + static_cast<std::size_t>(o) * dim_in;
                double* d = dst + static_cast<std::size_t>(o) * dim_out;
                for (int gb = 0; gb < g_stride; gb += 4) {
                    __m256d acc = _mm256_setzero_pd();
                    for (int r = 0; r < dim_in; ++r) {
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(s[r]),
                                              _mm256_load_pd(mat_T + r * g_stride + gb), acc);
                    }
                    _mm256_storeu_pd(d + gb, acc);
                }
            }
        }
        if (outer > 0) {
            const int o = outer - 1;
            const double* s = src + static_cast<std::size_t>(o) * dim_in;
            alignas(32) double tail[40];
            for (int gb = 0; gb < g_stride; gb += 4) {
                __m256d acc = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    acc = _mm256_fmadd_pd(_mm256_set1_pd(s[r]),
                                          _mm256_load_pd(mat_T + r * g_stride + gb), acc);
                }
                _mm256_store_pd(tail + gb, acc);
            }
            double* d = dst + static_cast<std::size_t>(o) * dim_out;
            for (int g = 0; g < dim_out; ++g) d[g] = tail[g];
        }
        return;
    }

    const std::size_t in_block = static_cast<std::size_t>(dim_in) * inner;
    const std::size_t out_block = static_cast<std::size_t>(dim_out) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        int g = 0;
        for (; g + 4 <= dim_out; g += 4) {
            const double* r0 = mat + (g + 0) * dim_in;
            const double* r1 = mat + (g + 1) * dim_in;
            const double* r2 = mat + (g + 2) * dim_in;
            const double* r3 = mat + (g + 3) * dim_in;
            double* d0 = db + static_cast<std::size_t>(g + 0) * inner;
            double* d1 = db + static_cast<std::size_t>(g + 1) * inner;
            double* d2 = db + static_cast<std::size_t>(g + 2) * inner;
            double* d3 = db + static_cast<std::size_t>(g + 3) * inner;
            int idx = 0;
            for (; idx + 4 <= inner; idx += 4) {
                __m256d a0 = _mm256_setzero_pd();
                __m256d a1 = _mm256_setzero_pd();
                __m256d a2 = _mm256_setzero_pd();
                __m256d a3 = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    const __m256d sv = _mm256_loadu_pd(sb + static_cast<std::size_t>(r) * inner + idx);
                    a0 = _mm256_fmadd_pd(_mm256_set1_pd(r0[r]), sv, a0);
                    a1 = _mm256_fmadd_pd(_mm256_set1_pd(r1[r]), sv, a1);
                    a2 = _mm256_fmadd_pd(_mm256_set1_pd(r2[r]), sv, a2);
                    a3 = _mm256_fmadd_pd(_mm256_set1_pd(r3[r]), sv, a3);
                }
                _mm256_storeu_pd(d0 + idx, a0);
                _mm256_storeu_pd(d1 + idx, a1);
                _mm256_storeu_pd(d2 + idx, a2);
                _mm256_storeu_pd(d3 + idx, a3);
            }
            for (; idx < inner; ++idx) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int r = 0; r < dim_in; ++r) {
                    const double sv = sb[static_cast<std::size_t>(r) * inner + idx];
                    s0 += r0[r] * sv;
                    s1 += r1[r] * sv;
                    s2 += r2[r] * sv;
                    s3 += r3[r] * sv;
                }
                d0[idx] = s0;
                d1[idx] = s1;
                d2[idx] = s2;
                d3[idx] = s3;
            }
        }
        for (; g < dim_out; ++g) {
            const double* rg = mat + g * dim_in;
            double* dg = db + static_cast<std::size_t>(g) * inner;
            int idx = 0;
            for (; idx + 4 <= inner; idx += 4) {
                __m256d a0 = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    const __m256d sv = _mm256_loadu_pd(sb + static_cast<std::size_t>(r) * inner + idx);
                    a0 = _mm256_fmadd_pd(_mm256_set1_pd(rg[r]), sv, a0);
                }
                _mm256_storeu_pd(dg + idx, a0);
            }
            for (; idx < inner; ++idx) {
                double s0 = 0.0;
                for (int r = 0; r < dim_in; ++r) {
                    s0 += rg[r] * sb[static_cast<std::size_t>(r) * inner + idx];
                }
                dg[idx] = s0;
            }
        }
    }
#else
    const std::size_t in_block = static_cast<std::size_t>(dim_in) * inner;
    const std::size_t out_block = static_cast<std::size_t>(dim_out) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        for (int g = 0; g < dim_out; ++g) {
            const double* rg = mat + g * dim_in;
            double* dg = db + static_cast<std::size_t>(g) * inner;
            for (int idx = 0; idx < inner; ++idx) {
                double sum = 0.0;
                for (int r = 0; r < dim_in; ++r) {
                    sum += rg[r] * sb[static_cast<std::size_t>(r) * inner + idx];
                }
                dg[idx] = sum;
            }
        }
    }
#endif
}

inline void scale_axis_diag(
    const double* src,
    double* dst,
    int outer,
    int dim,
    int inner,
    const double* __restrict__ diag)
{
    const std::size_t block = static_cast<std::size_t>(dim) * inner;
    if (src == dst) {
        for (int o = 0; o < outer; ++o) {
            double* b = dst + static_cast<std::size_t>(o) * block;
            for (int g = 0; g < dim; ++g) {
                const double c = diag[g];
                double* row = b + static_cast<std::size_t>(g) * inner;
                for (int idx = 0; idx < inner; ++idx) row[idx] *= c;
            }
        }
        return;
    }
    for (int o = 0; o < outer; ++o) {
        const double* sb = src + static_cast<std::size_t>(o) * block;
        double* db = dst + static_cast<std::size_t>(o) * block;
        for (int g = 0; g < dim; ++g) {
            const double c = diag[g];
            const double* srow = sb + static_cast<std::size_t>(g) * inner;
            double* drow = db + static_cast<std::size_t>(g) * inner;
            for (int idx = 0; idx < inner; ++idx) drow[idx] = c * srow[idx];
        }
    }
}

struct FusedAxisStep {
    enum class Kind : std::uint8_t { identity, diag, matrix };
    Kind kind = Kind::identity;
    int dim_in = 1;
    int dim_out = 1;
    const double* ptr = nullptr;
};

inline void execute_4axis_steps(
    const std::array<FusedAxisStep, 4>& steps_in,
    double prescale,
    const double* src,
    double* dst)
{
    std::array<FusedAxisStep, 4> steps = steps_in;
    int remaining = 0;
    int first_active = -1;
    for (int k = 0; k < 4; ++k) {
        if (steps[static_cast<std::size_t>(k)].kind != FusedAxisStep::Kind::identity) {
            if (first_active < 0) first_active = k;
            ++remaining;
        }
    }

    const std::size_t total_in =
        static_cast<std::size_t>(steps[0].dim_in) * steps[1].dim_in *
        steps[2].dim_in * steps[3].dim_in;
    if (remaining == 0) {
        if (src != dst) {
            if (prescale == 1.0) {
                std::memcpy(dst, src, total_in * sizeof(double));
            } else {
                for (std::size_t i = 0; i < total_in; ++i) dst[i] = prescale * src[i];
            }
        } else if (prescale != 1.0) {
            for (std::size_t i = 0; i < total_in; ++i) dst[i] *= prescale;
        }
        return;
    }

    PhmdHotWork& hw = phmd_hot_work();
    double scaled_op_small[100];
    if (prescale != 1.0) {
        auto& st = steps[static_cast<std::size_t>(first_active)];
        const int count = (st.kind == FusedAxisStep::Kind::diag)
                              ? st.dim_in
                              : (st.dim_out * st.dim_in);
        double* const sop = (count <= 100) ? scaled_op_small : hw.scaled_op_hi;
        for (int i = 0; i < count; ++i) sop[i] = prescale * st.ptr[i];
        st.ptr = sop;
    }

    std::array<int, 4> dims{steps[0].dim_in, steps[1].dim_in, steps[2].dim_in, steps[3].dim_in};
    const bool use_hot = total_in <= static_cast<std::size_t>(kPhmdMaxGeneratedQuartetSize);
    double* buf_a = hw.step_a;
    double* buf_b = hw.step_b;
    if (!use_hot) {
        auto& va = rotation_scratch_a();
        auto& vb = rotation_scratch_b();
        va.resize(total_in);
        vb.resize(total_in);
        buf_a = va.data();
        buf_b = vb.data();
    }

    const double* cur = src;
    for (int axis = 0; axis < 4; ++axis) {
        const auto& st = steps[static_cast<std::size_t>(axis)];
        if (st.kind == FusedAxisStep::Kind::identity) continue;
        --remaining;
        int outer = 1, inner = 1;
        for (int a = 0; a < axis; ++a) outer *= dims[static_cast<std::size_t>(a)];
        for (int a = axis + 1; a < 4; ++a) inner *= dims[static_cast<std::size_t>(a)];

        if (remaining == 0 && st.kind == FusedAxisStep::Kind::diag && cur == dst) {
            scale_axis_diag(dst, dst, outer, st.dim_in, inner, st.ptr);
            return;
        }
        double* target = (remaining == 0) ? dst : ((cur == buf_a) ? buf_b : buf_a);
        bool copy_back = false;
        if (target == cur) {
            target = buf_a;
            copy_back = true;
        }
        if (st.kind == FusedAxisStep::Kind::diag) {
            scale_axis_diag(cur, target, outer, st.dim_in, inner, st.ptr);
        } else {
            contract_axis_rect(cur, target, outer, st.dim_in, st.dim_out, inner, st.ptr);
        }
        dims[static_cast<std::size_t>(axis)] = st.dim_out;
        cur = target;
        if (copy_back) {
            const std::size_t total_out =
                static_cast<std::size_t>(dims[0]) * dims[1] * dims[2] * dims[3];
            std::memcpy(dst, target, total_out * sizeof(double));
            return;
        }
    }
}

inline void apply_global_xl_transform_to_modes(
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* src,
    double* dst)
{
    const auto& tab = fused_transform_tables();
    std::array<FusedAxisStep, 4> steps{};
    for (int k = 0; k < 4; ++k) {
        const int l = l_arr[static_cast<std::size_t>(k)];
        const ShellAxisMode m = modes[static_cast<std::size_t>(k)];
        auto& st = steps[static_cast<std::size_t>(k)];
        st.dim_in = ncart(l);
        st.dim_out = axis_output_dim(l, m);
        if (l <= 0 || m == ShellAxisMode::xl_cartesian ||
            (l == 1 && m == ShellAxisMode::uniform_cartesian)) {
            st.kind = FusedAxisStep::Kind::identity;
        } else if (m == ShellAxisMode::uniform_cartesian) {
            st.kind = FusedAxisStep::Kind::diag;
            st.ptr = tab.corr[static_cast<std::size_t>(l)].data();
        } else if (m == ShellAxisMode::pure_standard) {
            st.kind = FusedAxisStep::Kind::matrix;
            st.ptr = tab.dense_std[static_cast<std::size_t>(l)].data();
        } else {
            st.kind = FusedAxisStep::Kind::matrix;
            st.ptr = tab.dense_gauss[static_cast<std::size_t>(l)].data();
        }
    }
    execute_4axis_steps(steps, prescale, src, dst);
}

inline void apply_ph_transform_to_modes(
    const PhRotation& ph,
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* rotated,
    double* dst)
{
    if (ph_rotation_is_identity(ph.rot)) {
        apply_global_xl_transform_to_modes(l_arr, modes, prescale, rotated, dst);
        return;
    }

    const int max_l = std::max(std::max(l_arr[0], l_arr[1]), std::max(l_arr[2], l_arr[3]));
    if (max_l <= 0) {
        dst[0] = prescale * rotated[0];
        return;
    }

    const auto& tab = fused_transform_tables();
    std::array<FusedAxisStep, 4> steps{};

    if (max_l <= 3) {
        const bool need_1 = (l_arr[0] == 1 || l_arr[1] == 1 || l_arr[2] == 1 || l_arr[3] == 1);
        const bool need_2 = (l_arr[0] == 2 || l_arr[1] == 2 || l_arr[2] == 2 || l_arr[3] == 2);
        double d_raw3[4][100];
        double mat_buf3[4][100];
        build_d_raw_matrices_le3(ph.rot, max_l, need_1, need_2, d_raw3);

        for (int k = 0; k < 4; ++k) {
            const int l = l_arr[static_cast<std::size_t>(k)];
            const ShellAxisMode m = modes[static_cast<std::size_t>(k)];
            auto& st = steps[static_cast<std::size_t>(k)];
            st.dim_in = ncart(l);
            st.dim_out = axis_output_dim(l, m);
            if (l <= 0) {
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

            if (m == ShellAxisMode::xl_cartesian ||
                (l == 1 && m == ShellAxisMode::uniform_cartesian)) {
                st.ptr = d_raw3[l];
                continue;
            }
            double* out_m = mat_buf3[k];
            const double* dr = d_raw3[l];
            if (m == ShellAxisMode::uniform_cartesian) {
                const double* c = tab.corr[static_cast<std::size_t>(l)].data();
                for (int i = 0; i < st.dim_out; ++i) {
                    const double ci = c[i];
                    for (int r = 0; r < st.dim_in; ++r) {
                        out_m[i * st.dim_in + r] = ci * dr[i * st.dim_in + r];
                    }
                }
            } else {
                std::memset(out_m, 0,
                            static_cast<std::size_t>(st.dim_out * st.dim_in) * sizeof(double));
                const auto& sp = (m == ShellAxisMode::pure_standard)
                                     ? tab.sparse_std[static_cast<std::size_t>(l)]
                                     : tab.sparse_gauss[static_cast<std::size_t>(l)];
                for (const auto& e : sp) {
                    double* drow = out_m + e.row * st.dim_in;
                    const double* srow = dr + e.col * st.dim_in;
                    const double v = e.coef;
                    for (int r = 0; r < st.dim_in; ++r) drow[r] += v * srow[r];
                }
            }
            st.ptr = out_m;
        }
        execute_4axis_steps(steps, prescale, rotated, dst);
        return;
    }

    PhmdHotWork& hw = phmd_hot_work();
    auto& d_raw = hw.d_raw_hi;
    auto& mat_buf = hw.mat_buf_hi;
    build_d_raw_matrices(ph.rot, max_l, d_raw);

    for (int k = 0; k < 4; ++k) {
        const int l = l_arr[static_cast<std::size_t>(k)];
        const ShellAxisMode m = modes[static_cast<std::size_t>(k)];
        auto& st = steps[static_cast<std::size_t>(k)];
        st.dim_in = ncart(l);
        st.dim_out = axis_output_dim(l, m);
        if (l <= 0) {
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

        if (m == ShellAxisMode::xl_cartesian ||
            (l == 1 && m == ShellAxisMode::uniform_cartesian)) {
            st.ptr = d_raw[l];
            continue;
        }
        double* out_m = mat_buf[k];
        if (m == ShellAxisMode::uniform_cartesian) {
            const double* c = tab.corr[static_cast<std::size_t>(l)].data();
            const double* dr = d_raw[l];
            for (int i = 0; i < st.dim_out; ++i) {
                const double ci = c[i];
                for (int r = 0; r < st.dim_in; ++r) {
                    out_m[i * st.dim_in + r] = ci * dr[i * st.dim_in + r];
                }
            }
        } else {
            std::memset(out_m, 0,
                        static_cast<std::size_t>(st.dim_out * st.dim_in) * sizeof(double));
            const auto& sp = (m == ShellAxisMode::pure_standard)
                                 ? tab.sparse_std[static_cast<std::size_t>(l)]
                                 : tab.sparse_gauss[static_cast<std::size_t>(l)];
            const double* dr = d_raw[l];
            for (const auto& e : sp) {
                double* drow = out_m + e.row * st.dim_in;
                const double* srow = dr + e.col * st.dim_in;
                const double v = e.coef;
                for (int r = 0; r < st.dim_in; ++r) drow[r] += v * srow[r];
            }
        }
        st.ptr = out_m;
    }

    execute_4axis_steps(steps, prescale, rotated, dst);
}

inline void convert_uniform_cart_quartet_to_modes(
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* src,
    double* dst)
{
    const auto& tab = fused_transform_tables();
    std::array<FusedAxisStep, 4> steps{};
    for (int k = 0; k < 4; ++k) {
        const int l = l_arr[static_cast<std::size_t>(k)];
        const ShellAxisMode m = modes[static_cast<std::size_t>(k)];
        auto& st = steps[static_cast<std::size_t>(k)];
        st.dim_in = ncart(l);
        st.dim_out = axis_output_dim(l, m);
        if (l <= 0 || m == ShellAxisMode::uniform_cartesian ||
            (l == 1 && m == ShellAxisMode::xl_cartesian)) {
            st.kind = FusedAxisStep::Kind::identity;
        } else if (m == ShellAxisMode::xl_cartesian) {
            st.kind = FusedAxisStep::Kind::diag;
            st.ptr = tab.inv_corr[static_cast<std::size_t>(l)].data();
        } else if (m == ShellAxisMode::pure_standard) {
            st.kind = FusedAxisStep::Kind::matrix;
            st.ptr = tab.dense_std_over_corr[static_cast<std::size_t>(l)].data();
        } else {
            st.kind = FusedAxisStep::Kind::matrix;
            st.ptr = tab.dense_gauss_over_corr[static_cast<std::size_t>(l)].data();
        }
    }
    execute_4axis_steps(steps, prescale, src, dst);
}

inline void transform_uniform_cart_single_axis(
    const double* src,
    double* dst,
    int outer,
    int l,
    int inner,
    ShellAxisMode mode,
    double prescale)
{
    std::array<FusedAxisStep, 4> steps{};
    steps[0] = {FusedAxisStep::Kind::identity, outer, outer, nullptr};
    steps[2] = {FusedAxisStep::Kind::identity, inner, inner, nullptr};
    steps[3] = {FusedAxisStep::Kind::identity, 1, 1, nullptr};

    const auto& tab = fused_transform_tables();
    auto& st = steps[1];
    st.dim_in = ncart(l);
    st.dim_out = axis_output_dim(l, mode);
    if (l <= 0 || mode == ShellAxisMode::uniform_cartesian ||
        (l == 1 && mode == ShellAxisMode::xl_cartesian)) {
        st.kind = FusedAxisStep::Kind::identity;
    } else if (mode == ShellAxisMode::xl_cartesian) {
        st.kind = FusedAxisStep::Kind::diag;
        st.ptr = tab.inv_corr[static_cast<std::size_t>(l)].data();
    } else if (mode == ShellAxisMode::pure_standard) {
        st.kind = FusedAxisStep::Kind::matrix;
        st.ptr = tab.dense_std_over_corr[static_cast<std::size_t>(l)].data();
    } else {
        st.kind = FusedAxisStep::Kind::matrix;
        st.ptr = tab.dense_gauss_over_corr[static_cast<std::size_t>(l)].data();
    }
    execute_4axis_steps(steps, prescale, src, dst);
}

// PH+MD structs (PrimPairD, PhRotation), dispatch_kernel_d_ph(), and
// generated kernel declarations live in md_eri_simd.hpp.

using RysPairWork = rys::PrimitivePairContraction;

PrimitivePairCache<PrimPairD>& phmd_pool_cache()
{
    static thread_local PrimitivePairCache<PrimPairD> cache;
    return cache;
}

std::span<const PrimPairD> phmd_pool(const md_eri::Shell& s1, const md_eri::Shell& s2,
                                     const md_eri::Shell* alt_s1, const md_eri::Shell* alt_s2,
                                     double precision)
{
    return phmd_pool_cache().get(s1, s2, alt_s1, alt_s2, precision,
                                 [&](std::vector<PrimPairD>& pool) {
                                     build_phmd_pool(s1, s2, alt_s1, alt_s2, precision, pool);
                                 });
}

struct PhmdCoreScope {
    PhmdCoreParams prev;
    explicit PhmdCoreScope(const QuartetConfig& config) noexcept : prev(g_phmd_core_params)
    {
        PhmdCoreParams next{};
        if (config.kernel != nullptr) {
            next.has_custom = true;
            next.kernel = config.kernel;
        } else if (config.erf_scale != 0.0 || config.full_scale != 1.0) {
            next.has_custom = true;
            next.full_scale = config.full_scale;
            next.erf_scale = config.erf_scale;
            next.omega2 = config.omega * config.omega;
        }
        g_phmd_core_params = next;
    }
    ~PhmdCoreScope() { g_phmd_core_params = prev; }
};

// Canonical PH+MD ordering used by compute_quartet_phmd_d:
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

void reorder_from_canonical_dims(bool swap_ab, bool swap_cd, bool swap_bk,
                                 const std::array<int, 4>& dims_in,
                                 const std::array<int, 4>& dims_can,
                                 const double* __restrict__ can, double* __restrict__ out)
{
    const int na = dims_in[0], nb = dims_in[1], nc = dims_in[2], nd = dims_in[3];
    const std::size_t c_strides[4] = {
        static_cast<std::size_t>(dims_can[1]) * dims_can[2] * dims_can[3],
        static_cast<std::size_t>(dims_can[2]) * dims_can[3],
        static_cast<std::size_t>(dims_can[3]),
        1u,
    };
    int slot_of_in[4] = {
        swap_ab ? 1 : 0,
        swap_ab ? 0 : 1,
        swap_cd ? 3 : 2,
        swap_cd ? 2 : 3,
    };
    if (swap_bk) {
        for (int k = 0; k < 4; ++k) slot_of_in[k] ^= 2;
    }
    const std::size_t sa = c_strides[slot_of_in[0]];
    const std::size_t sb = c_strides[slot_of_in[1]];
    const std::size_t sc = c_strides[slot_of_in[2]];
    const std::size_t sd = c_strides[slot_of_in[3]];

    const std::size_t ncd = static_cast<std::size_t>(nc) * nd;
    const std::size_t nbcd = static_cast<std::size_t>(nb) * ncd;
    if ((na <= 1 || sa == nbcd) && (nb <= 1 || sb == ncd) &&
        (nc <= 1 || sc == static_cast<std::size_t>(nd)) && (nd <= 1 || sd == 1u)) {
        std::memcpy(out, can, static_cast<std::size_t>(na) * nbcd * sizeof(double));
        return;
    }
    if ((nc <= 1 || sc == static_cast<std::size_t>(nd)) && (nd <= 1 || sd == 1u)) {
        double* __restrict__ dst = out;
        for (int ia = 0; ia < na; ++ia) {
            const std::size_t oa = static_cast<std::size_t>(ia) * sa;
            for (int ib = 0; ib < nb; ++ib) {
                std::memcpy(dst, can + oa + static_cast<std::size_t>(ib) * sb, ncd * sizeof(double));
                dst += ncd;
            }
        }
        return;
    }

    double* __restrict__ dst = out;
    for (int ia = 0; ia < na; ++ia) {
        const std::size_t oa = static_cast<std::size_t>(ia) * sa;
        for (int ib = 0; ib < nb; ++ib) {
            const std::size_t oab = oa + static_cast<std::size_t>(ib) * sb;
            for (int ic = 0; ic < nc; ++ic) {
                const double* __restrict__ src = can + oab + static_cast<std::size_t>(ic) * sc;
                if (sd == 1u) {
                    std::memcpy(dst, src, static_cast<std::size_t>(nd) * sizeof(double));
                } else {
                    for (int id = 0; id < nd; ++id) {
                        dst[id] = src[static_cast<std::size_t>(id) * sd];
                    }
                }
                dst += nd;
            }
        }
    }
}

void reorder_from_pos_dims(const std::array<int, 4>& pos,
                           const std::array<int, 4>& dims_in,
                           const std::array<int, 4>& dims_can,
                           const double* __restrict__ can, double* __restrict__ out)
{
    const int na = dims_in[0], nb = dims_in[1], nc = dims_in[2], nd = dims_in[3];
    const std::size_t c_strides[4] = {
        static_cast<std::size_t>(dims_can[1]) * dims_can[2] * dims_can[3],
        static_cast<std::size_t>(dims_can[2]) * dims_can[3],
        static_cast<std::size_t>(dims_can[3]),
        1u,
    };
    std::size_t in_stride[4]{};
    for (int k = 0; k < 4; ++k) {
        in_stride[static_cast<std::size_t>(pos[static_cast<std::size_t>(k)])] = c_strides[k];
    }
    const std::size_t sa = in_stride[0], sb = in_stride[1], sc = in_stride[2], sd = in_stride[3];

    const std::size_t ncd = static_cast<std::size_t>(nc) * nd;
    const std::size_t nbcd = static_cast<std::size_t>(nb) * ncd;
    if ((na <= 1 || sa == nbcd) && (nb <= 1 || sb == ncd) &&
        (nc <= 1 || sc == static_cast<std::size_t>(nd)) && (nd <= 1 || sd == 1u)) {
        std::memcpy(out, can, static_cast<std::size_t>(na) * nbcd * sizeof(double));
        return;
    }
    if ((nc <= 1 || sc == static_cast<std::size_t>(nd)) && (nd <= 1 || sd == 1u)) {
        double* __restrict__ dst = out;
        for (int ia = 0; ia < na; ++ia) {
            const std::size_t oa = static_cast<std::size_t>(ia) * sa;
            for (int ib = 0; ib < nb; ++ib) {
                std::memcpy(dst, can + oa + static_cast<std::size_t>(ib) * sb, ncd * sizeof(double));
                dst += ncd;
            }
        }
        return;
    }

    double* __restrict__ dst = out;
    for (int ia = 0; ia < na; ++ia) {
        const std::size_t oa = static_cast<std::size_t>(ia) * sa;
        for (int ib = 0; ib < nb; ++ib) {
            const std::size_t oab = oa + static_cast<std::size_t>(ib) * sb;
            for (int ic = 0; ic < nc; ++ic) {
                const double* __restrict__ src = can + oab + static_cast<std::size_t>(ic) * sc;
                if (sd == 1u) {
                    std::memcpy(dst, src, static_cast<std::size_t>(nd) * sizeof(double));
                } else {
                    for (int id = 0; id < nd; ++id) {
                        dst[id] = src[static_cast<std::size_t>(id) * sd];
                    }
                }
                dst += nd;
            }
        }
    }
}

void compute_quartet_phmd_d(
    const QuartetConfig& config,
    const md_eri::Shell& a, const md_eri::Shell& b,
    const md_eri::Shell& c, const md_eri::Shell& d,
    double* __restrict__ out)
{
    phmd_pool_cache().begin();
    const std::array<const md_eri::Shell*, 4> in{&a, &b, &c, &d};
    const std::array<int, 4> l_in{a.l, b.l, c.l, d.l};
    const std::array<int, 4> out_dims_in{
        axis_output_dim(a.l, config.axis_modes[0]),
        axis_output_dim(b.l, config.axis_modes[1]),
        axis_output_dim(c.l, config.axis_modes[2]),
        axis_output_dim(d.l, config.axis_modes[3]),
    };
    const std::size_t n_out = static_cast<std::size_t>(out_dims_in[0]) * out_dims_in[1] *
                              out_dims_in[2] * out_dims_in[3];

    const PhmdCanon cn = canonicalize_phmd(l_in);
    const md_eri::Shell* A = in[static_cast<std::size_t>(cn.pos[0])];
    const md_eri::Shell* B = in[static_cast<std::size_t>(cn.pos[1])];
    const md_eri::Shell* C = in[static_cast<std::size_t>(cn.pos[2])];
    const md_eri::Shell* D = in[static_cast<std::size_t>(cn.pos[3])];
    std::array<ShellAxisMode, 4> m_can{
        config.axis_modes[static_cast<std::size_t>(cn.pos[0])],
        config.axis_modes[static_cast<std::size_t>(cn.pos[1])],
        config.axis_modes[static_cast<std::size_t>(cn.pos[2])],
        config.axis_modes[static_cast<std::size_t>(cn.pos[3])],
    };
    bool swap_bk = cn.swap_bk;
    std::array<int, 4> l_can = cn.l;

    // Primitive pair pools: compact symmetric types (ket-SIMD active) put the
    // larger pool on ket; larger symmetric types (bra-SIMD active) put it on bra.
    std::span<const PrimPairD> bra_prims = phmd_pool(*A, *B, nullptr, nullptr, config.precision);
    std::span<const PrimPairD> ket_prims = phmd_pool(*C, *D, nullptr, nullptr, config.precision);
    if (l_can[0] == l_can[2] && l_can[1] == l_can[3]) {
        const bool ket_simd_sym = (l_can[1] == 0) || (l_can[0] <= 1);
        const bool do_swap = ket_simd_sym ? (bra_prims.size() > ket_prims.size())
                                          : (bra_prims.size() < ket_prims.size());
        if (do_swap) {
            std::swap(A, C);
            std::swap(B, D);
            std::swap(m_can[0], m_can[2]);
            std::swap(m_can[1], m_can[3]);
            std::swap(bra_prims, ket_prims);
            swap_bk = !swap_bk;
        }
    }

    if (bra_prims.empty() || ket_prims.empty()) {
        std::fill(out, out + n_out, 0.0);
        return;
    }

    PhRotation ph;
    compute_ph_rotation(A->center, B->center, C->center, D->center, ph);

    PhmdHotWork& hw = phmd_hot_work();
    double* const rotated = hw.rotated;
    {
        PhmdCoreScope core_scope(config);
        dispatch_kernel_d_ph(
            bra_prims.data(), static_cast<int>(bra_prims.size()),
            ket_prims.data(), static_cast<int>(ket_prims.size()),
            l_can[0], l_can[1], l_can[2], l_can[3], ph, rotated);
    }

    if (!cn.swap_ab && !cn.swap_cd && !swap_bk) {
        apply_ph_transform_to_modes(ph, l_can, m_can, config.prescale, rotated, out);
        return;
    }

    double* const unrot = hw.unrot;
    apply_ph_transform_to_modes(ph, l_can, m_can, config.prescale, rotated, unrot);
    const std::array<int, 4> out_dims_can{
        axis_output_dim(l_can[0], m_can[0]),
        axis_output_dim(l_can[1], m_can[1]),
        axis_output_dim(l_can[2], m_can[2]),
        axis_output_dim(l_can[3], m_can[3]),
    };
    reorder_from_canonical_dims(cn.swap_ab, cn.swap_cd, swap_bk, out_dims_in, out_dims_can,
                                unrot, out);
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
    return lmax <= md_eri::kMaxAngularMomentum && lmax >= 3;
}

inline int full_direct_rys_lsum_min()
{
    return 3;
}

inline bool use_full_direct_rys(int la, int lb, int lc, int ld)
{
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    const int lsum = la + lb + lc + ld;
    return lmax <= md_eri::kMaxAngularMomentum &&
           lmax >= 3 &&
           lsum >= full_direct_rys_lsum_min();
}

inline int cyl_class_count(int la, int lb)
{
    return (la + 1) * (lb + 1) * (la + lb + 2) / 2;
}

struct PhDirectRysSelection {
    bool use = false;
    bool swap = false;
};

inline bool same_center3(const double P[3], const double Q[3]) noexcept
{
    return P[0] == Q[0] && P[1] == Q[1] && P[2] == Q[2];
}

// Per-quartet PH-direct cylindrical selection using actual shell centres
// (concentric pairs collapse from ncart(l1)*ncart(l2) to ncart(l1+l2)) and
// quartet angular momentum `lmax` (never disabled by higher-l shells elsewhere
// in the basis set).
inline PhDirectRysSelection select_ph_direct_rys_backend(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3])
{
    PhDirectRysSelection sel;
    if (!use_ph_direct_rys(la, lb, lc, ld)) return sel;

    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    const int lsum = la + lb + lc + ld;
    const bool same_ab = same_center3(A, B);
    const bool same_cd = same_center3(C, D);

    // Concentric pair(s) give 3x-25x term reductions; general 4-centre pairs
    // benefit once lsum >= 7 (f..i shells).
    if (!same_ab && !same_cd && lsum < 7) return sel;

    const int nAB = ncart(la) * ncart(lb);
    const int nCD = ncart(lc) * ncart(ld);
    const int full_terms = nAB * nCD;

    const int rep_ab_noswap = same_ab ? ncart(la + lb) : cyl_class_count(la, lb);
    const int rep_cd_noswap = same_cd ? ncart(lc + ld)
                                      : (same_ab ? cyl_class_count(lc, ld) : nCD);
    const int terms_noswap = rep_ab_noswap * rep_cd_noswap;

    const int rep_ab_swap = same_cd ? ncart(lc + ld) : cyl_class_count(lc, ld);
    const int rep_cd_swap = same_ab ? ncart(la + lb)
                                    : (same_cd ? cyl_class_count(la, lb) : nAB);
    const int terms_swap = rep_ab_swap * rep_cd_swap;

    const bool prefer_swap = terms_swap < terms_noswap;
    const int best_terms = prefer_swap ? terms_swap : terms_noswap;
    if (best_terms >= full_terms) return sel;

    const int term_pct_max = (lmax <= 3) ? 85 : 68;
    if (best_terms * 100 > full_terms * term_pct_max) return sel;

    sel.use = true;
    sel.swap = prefer_swap;
    return sel;
}

inline int direct_rys_axis_index(int lc, int mmax, int la,
                                 int l, int k, int j, int i)
{
    return (((l * (lc + 1) + k) * (mmax + 1) + j) * (la + 1) + i);
}

// Compact 2D (r_ab, r_cd) plan (~2-4 KB total, 100% L1D-cache resident),
// replacing the legacy 500-700 KB flat `nTerms` indirect index tables.
struct CompactDirectRysPlan {
    int la = 0, lb = 0, lc = 0, ld = 0;
    int na = 0, nb = 0, nc = 0, nd = 0;
    int nAB = 0, nCD = 0;
    int mmax = 0, nmax = 0;
    int nRepAB = 0;
    int nRepCD = 0;
    std::vector<int> rep_of_ab;            // size nAB -> r_ab in [0, nRepAB)
    std::vector<int> rep_of_cd;            // size nCD -> r_cd in [0, nRepCD)
    std::vector<unsigned short> bra_x;     // global X: cb.lx * (la + 1) + ca.lx
    std::vector<unsigned short> bra_xsum;  // PH X:     ca.lx + cb.lx
    std::vector<unsigned short> bra_y;     // global Y: cb.ly * (la + 1) + ca.ly
    std::vector<unsigned short> bra_ysum;  // PH Y:     ca.ly + cb.ly
    std::vector<unsigned short> bra_z;     // Z:        cb.lz * (la + 1) + ca.lz
    std::vector<unsigned short> ket_x;     // global X: (cd.lx * (lc + 1) + cc.lx) * ab_stride
    std::vector<unsigned short> ket_ph_x;  // PH X:     (cd.lx * (lc + 1) + cc.lx) * (mmax + 1)
    std::vector<unsigned short> ket_y;     // global Y: (cd.ly * (lc + 1) + cc.ly) * ab_stride
    std::vector<unsigned short> ket_ph_y;  // PH Y:     (cc.ly + cd.ly) * (mmax + 1)
    std::vector<unsigned short> ket_z;     // Z:        (cd.lz * (lc + 1) + cc.lz) * ab_stride
};

inline CompactDirectRysPlan build_compact_direct_rys_plan(
    int la, int lb, int lc, int ld,
    bool ab_reduce_xy,
    int cd_reduce_mode,
    bool ab_reduce_z,
    bool cd_reduce_z)
{
    CompactDirectRysPlan plan;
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
    plan.rep_of_ab.resize(static_cast<std::size_t>(plan.nAB));
    plan.rep_of_cd.resize(static_cast<std::size_t>(plan.nCD));

    auto pack_key = [](std::initializer_list<int> vals) {
        unsigned long long key = 0;
        for (int v : vals) key = key * 16ull + static_cast<unsigned long long>(v);
        return key;
    };
    auto find_or_add_rep_idx = [](std::vector<unsigned long long>& keys, unsigned long long key) {
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == key) return static_cast<int>(i);
        }
        const int idx = static_cast<int>(keys.size());
        keys.push_back(key);
        return idx;
    };

    std::vector<int> rep_ab_list;
    if (ab_reduce_xy || ab_reduce_z) {
        std::vector<unsigned long long> ab_keys;
        ab_keys.reserve(static_cast<std::size_t>(plan.nAB));
        for (int ia = 0; ia < plan.na; ++ia) {
            for (int ib = 0; ib < plan.nb; ++ib) {
                const int ab = ia * plan.nb + ib;
                const auto& ca = cart_component(la, ia);
                const auto& cb = cart_component(lb, ib);
                const int x0 = ab_reduce_xy ? (ca.lx + cb.lx) : ca.lx;
                const int x1 = ab_reduce_xy ? 0 : cb.lx;
                const int y0 = ab_reduce_xy ? (ca.ly + cb.ly) : ca.ly;
                const int y1 = ab_reduce_xy ? 0 : cb.ly;
                const int z0 = ab_reduce_z ? (ca.lz + cb.lz) : ca.lz;
                const int z1 = ab_reduce_z ? 0 : cb.lz;
                const int r_idx = find_or_add_rep_idx(ab_keys, pack_key({x0, x1, y0, y1, z0, z1}));
                if (r_idx == plan.nRepAB) {
                    rep_ab_list.push_back(ab);
                    ++plan.nRepAB;
                }
                plan.rep_of_ab[static_cast<std::size_t>(ab)] = r_idx;
            }
        }
    } else {
        plan.nRepAB = plan.nAB;
        rep_ab_list.resize(static_cast<std::size_t>(plan.nAB));
        for (int ab = 0; ab < plan.nAB; ++ab) {
            plan.rep_of_ab[static_cast<std::size_t>(ab)] = ab;
            rep_ab_list[static_cast<std::size_t>(ab)] = ab;
        }
    }

    std::vector<int> rep_cd_list;
    if (cd_reduce_mode != 0 || cd_reduce_z) {
        std::vector<unsigned long long> cd_keys;
        cd_keys.reserve(static_cast<std::size_t>(plan.nCD));
        for (int ic = 0; ic < plan.nc; ++ic) {
            for (int id = 0; id < plan.nd; ++id) {
                const int cd = ic * plan.nd + id;
                const auto& cc = cart_component(lc, ic);
                const auto& cdv = cart_component(ld, id);
                const int x0 = (cd_reduce_mode == 2) ? (cc.lx + cdv.lx) : cc.lx;
                const int x1 = (cd_reduce_mode == 2) ? 0 : cdv.lx;
                const int y0 = (cd_reduce_mode != 0) ? (cc.ly + cdv.ly) : cc.ly;
                const int y1 = (cd_reduce_mode != 0) ? 0 : cdv.ly;
                const int z0 = cd_reduce_z ? (cc.lz + cdv.lz) : cc.lz;
                const int z1 = cd_reduce_z ? 0 : cdv.lz;
                const int r_idx = find_or_add_rep_idx(cd_keys, pack_key({x0, x1, y0, y1, z0, z1}));
                if (r_idx == plan.nRepCD) {
                    rep_cd_list.push_back(cd);
                    ++plan.nRepCD;
                }
                plan.rep_of_cd[static_cast<std::size_t>(cd)] = r_idx;
            }
        }
    } else {
        plan.nRepCD = plan.nCD;
        rep_cd_list.resize(static_cast<std::size_t>(plan.nCD));
        for (int cd = 0; cd < plan.nCD; ++cd) {
            plan.rep_of_cd[static_cast<std::size_t>(cd)] = cd;
            rep_cd_list[static_cast<std::size_t>(cd)] = cd;
        }
    }

    const int ab_stride = (plan.mmax + 1) * (la + 1);
    const int ph_stride = (plan.mmax + 1);

    plan.bra_x.resize(static_cast<std::size_t>(plan.nRepAB));
    plan.bra_xsum.resize(static_cast<std::size_t>(plan.nRepAB));
    plan.bra_y.resize(static_cast<std::size_t>(plan.nRepAB));
    plan.bra_ysum.resize(static_cast<std::size_t>(plan.nRepAB));
    plan.bra_z.resize(static_cast<std::size_t>(plan.nRepAB));
    for (int r = 0; r < plan.nRepAB; ++r) {
        const int ab = rep_ab_list[static_cast<std::size_t>(r)];
        const auto& ca = cart_component(la, ab / plan.nb);
        const auto& cb = cart_component(lb, ab % plan.nb);
        const auto rs = static_cast<std::size_t>(r);
        plan.bra_x[rs] = static_cast<unsigned short>(cb.lx * (la + 1) + ca.lx);
        plan.bra_xsum[rs] = static_cast<unsigned short>(ca.lx + cb.lx);
        plan.bra_y[rs] = static_cast<unsigned short>(cb.ly * (la + 1) + ca.ly);
        plan.bra_ysum[rs] = static_cast<unsigned short>(ca.ly + cb.ly);
        plan.bra_z[rs] = static_cast<unsigned short>(cb.lz * (la + 1) + ca.lz);
    }

    plan.ket_x.resize(static_cast<std::size_t>(plan.nRepCD));
    plan.ket_ph_x.resize(static_cast<std::size_t>(plan.nRepCD));
    plan.ket_y.resize(static_cast<std::size_t>(plan.nRepCD));
    plan.ket_ph_y.resize(static_cast<std::size_t>(plan.nRepCD));
    plan.ket_z.resize(static_cast<std::size_t>(plan.nRepCD));
    for (int rcd = 0; rcd < plan.nRepCD; ++rcd) {
        const int cd = rep_cd_list[static_cast<std::size_t>(rcd)];
        const auto& cc = cart_component(lc, cd / plan.nd);
        const auto& cdv = cart_component(ld, cd % plan.nd);
        const auto rcds = static_cast<std::size_t>(rcd);
        const int kx = cdv.lx * (lc + 1) + cc.lx;
        const int ky = cdv.ly * (lc + 1) + cc.ly;
        const int kz = cdv.lz * (lc + 1) + cc.lz;
        plan.ket_x[rcds] = static_cast<unsigned short>(kx * ab_stride);
        plan.ket_ph_x[rcds] = static_cast<unsigned short>(kx * ph_stride);
        plan.ket_y[rcds] = static_cast<unsigned short>(ky * ab_stride);
        plan.ket_ph_y[rcds] = static_cast<unsigned short>((cc.ly + cdv.ly) * ph_stride);
        plan.ket_z[rcds] = static_cast<unsigned short>(kz * ab_stride);
    }
    return plan;
}

inline const CompactDirectRysPlan& get_compact_direct_rys_plan(
    int la, int lb, int lc, int ld,
    bool ab_reduce_xy,
    int cd_reduce_mode,
    bool ab_reduce_z,
    bool cd_reduce_z)
{
    constexpr int kVariants = 2 * 3 * 2 * 2;
    static std::array<CompactDirectRysPlan, kVariants * kQuartetTypeCount> cache{};
    static std::array<std::once_flag, kVariants * kQuartetTypeCount> once{};
    if (cd_reduce_mode < 0) cd_reduce_mode = 0;
    if (cd_reduce_mode > 2) cd_reduce_mode = 2;
    const int variant =
        (ab_reduce_xy ? 1 : 0) +
        2 * (cd_reduce_mode + 3 * ((ab_reduce_z ? 1 : 0) + 2 * (cd_reduce_z ? 1 : 0)));
    const std::size_t cache_pos =
        static_cast<std::size_t>(variant * kQuartetTypeCount + quartet_l_index(la, lb, lc, ld));
    std::call_once(once[cache_pos], [&] {
        cache[cache_pos] = build_compact_direct_rys_plan(
            la, lb, lc, ld, ab_reduce_xy, cd_reduce_mode, ab_reduce_z, cd_reduce_z);
    });
    return cache[cache_pos];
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
inline void build_direct_rys_axis_simd_seeded_impl(
    int la, int lb, int lc, int ld,
    const Simd& seed,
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

    const Simd v_xyzkl(ZeroXYZKL ? 0.0 : xyzkl);
    const Simd v_xyzij(ZeroXYZIJ ? 0.0 : xyzij);

    buf[IDX(0, 0, 0, 0)] = seed;
    if (nmax >= 1) {
        buf[IDX(1, 0, 0, 0)] = c00 * seed;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, 0, 0)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, 0, 0)] +
                c00 * buf[IDX(l - 1, 0, 0, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 0, 1, 0)] = cp00 * seed;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, 0, j, 0)] =
                Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, 0, j - 2, 0)] +
                cp00 * buf[IDX(0, 0, j - 1, 0)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 0, 1, 0)] = b00 * seed + c00 * buf[IDX(0, 0, 1, 0)];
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

inline void build_direct_rys_axis_simd_seeded(
    int la, int lb, int lc, int ld,
    const Simd& seed,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    double xyzkl, double xyzij,
    Simd* __restrict__ buf)
{
    const bool zero_xyzkl = (xyzkl == 0.0);
    const bool zero_xyzij = (xyzij == 0.0);
    if (zero_xyzkl) {
        if (zero_xyzij) {
            build_direct_rys_axis_simd_seeded_impl<true, true>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        } else {
            build_direct_rys_axis_simd_seeded_impl<true, false>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        }
    } else {
        if (zero_xyzij) {
            build_direct_rys_axis_simd_seeded_impl<false, true>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        } else {
            build_direct_rys_axis_simd_seeded_impl<false, false>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        }
    }
}

// PH-frame X axis builder: AB_x == 0 always, so I(l,k,j,i) = I(l,k,j+i,0),
// shrinking the table (la + 1)x and skipping the `i = 1..la` transfer loop.
inline void build_direct_rys_axis_simd_ph_x(
    int la, int lb, int lc, int ld,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    double cd_x,
    Simd* __restrict__ buf)
{
    const int mmax = la + lb;
    const int nmax = lc + ld;
    const int stride = mmax + 1;
    auto IDX = [&](int l, int k, int j) {
        return (l * (lc + 1) + k) * stride + j;
    };

    buf[IDX(0, 0, 0)] = Simd(1.0);
    if (nmax >= 1) {
        buf[IDX(1, 0, 0)] = c00;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, 0)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, 0)] +
                c00 * buf[IDX(l - 1, 0, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 0, 1)] = cp00;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, 0, j)] =
                Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, 0, j - 2)] +
                cp00 * buf[IDX(0, 0, j - 1)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 0, 1)] = b00 + c00 * cp00;
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, 0, j)] =
                    Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, 0, j - 2)] +
                    b00 * buf[IDX(0, 0, j - 1)] +
                    cp00 * buf[IDX(1, 0, j - 1)];
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, j)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, j)] +
                Simd(static_cast<double>(j)) * b00 * buf[IDX(l - 1, 0, j - 1)] +
                c00 * buf[IDX(l - 1, 0, j)];
        }
    }

    if (cd_x == 0.0) {
        for (int k = 1; k <= lc; ++k) {
            const int lmax = nmax - k;
            for (int l = 0; l <= lmax; ++l) {
                for (int j = 0; j <= mmax; ++j) {
                    buf[IDX(l, k, j)] = buf[IDX(l + 1, k - 1, j)];
                }
            }
        }
    } else {
        const Simd v_cdx(cd_x);
        for (int k = 1; k <= lc; ++k) {
            const int lmax = nmax - k;
            for (int l = 0; l <= lmax; ++l) {
                for (int j = 0; j <= mmax; ++j) {
                    buf[IDX(l, k, j)] =
                        buf[IDX(l + 1, k - 1, j)] - v_cdx * buf[IDX(l, k - 1, j)];
                }
            }
        }
    }
}

// PH-frame Y axis builder: AB_y == CD_y == 0, absorbing `seed` = v_root_pref.
inline void build_direct_rys_axis_simd_ph_y_seeded(
    int la, int lb, int lc, int ld,
    const Simd& seed,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    Simd* __restrict__ buf)
{
    const int mmax = la + lb;
    const int nmax = lc + ld;
    auto IDX = [&](int lsum, int jsum) {
        return lsum * (mmax + 1) + jsum;
    };

    buf[IDX(0, 0)] = seed;
    if (nmax >= 1) {
        buf[IDX(1, 0)] = c00 * seed;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0)] +
                c00 * buf[IDX(l - 1, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 1)] = cp00 * seed;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, j)] =
                Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, j - 2)] +
                cp00 * buf[IDX(0, j - 1)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 1)] = b00 * seed + c00 * buf[IDX(0, 1)];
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

struct DirectRysPreparedPair {
    double center[3]{};
    double minus_second[3]{};
    double zeta = 0.0;
    double half_inv = 0.0;
    double pref = 0.0;
    double ex1 = 0.0;
    double ex2 = 0.0;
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

inline std::vector<double>& direct_rys_rep_buffer()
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
    std::vector<DirectRysPreparedPair>& dst_pairs)
{
    dst_pairs.resize(static_cast<std::size_t>(n_src_pairs));
    for (int ip = 0; ip < n_src_pairs; ++ip) {
        const auto& src = src_pairs[ip];
        auto& dst = dst_pairs[static_cast<std::size_t>(ip)];
        dst.zeta = src.pair.zeta;
        dst.half_inv = 0.5 / src.pair.zeta;
        dst.pref = src.coef * src.pair.exp_scale / src.pair.zeta;
        dst.ex1 = src.ex1;
        dst.ex2 = src.ex2;
        if (frame.rotate_points) {
            rotate_point_to_ph(frame.ph, frame.rotate_origin, src.pair.center, dst.center);
        } else {
            for (int k = 0; k < 3; ++k) dst.center[k] = src.pair.center[k];
        }
        for (int k = 0; k < 3; ++k) dst.minus_second[k] = dst.center[k] - second[k];
    }
}

template <bool PhFrame>
inline void accumulate_2d_rys_batches(
    const CompactDirectRysPlan& plan,
    int nbatches,
    const Simd* __restrict__ ax_base, std::size_t ax_stride,
    const Simd* __restrict__ ay_base, std::size_t ay_stride,
    const Simd* __restrict__ az_base, std::size_t az_stride,
    double* __restrict__ rep_acc)
{
    if (nbatches <= 0) return;

    const int nRepAB = plan.nRepAB;
    const int nRepCD = plan.nRepCD;
    const unsigned short* __restrict__ bx_arr =
        PhFrame ? plan.bra_xsum.data() : plan.bra_x.data();
    const unsigned short* __restrict__ by_arr =
        PhFrame ? plan.bra_ysum.data() : plan.bra_y.data();
    const unsigned short* __restrict__ bz_arr = plan.bra_z.data();
    const unsigned short* __restrict__ kx_arr =
        PhFrame ? plan.ket_ph_x.data() : plan.ket_x.data();
    const unsigned short* __restrict__ ky_arr =
        PhFrame ? plan.ket_ph_y.data() : plan.ket_y.data();
    const unsigned short* __restrict__ kz_arr = plan.ket_z.data();

    constexpr int kMaxBatches = 2 * rys::N_RYS_MAX + 2;
    const Simd* ax_b[kMaxBatches];
    const Simd* ay_b[kMaxBatches];
    const Simd* az_b[kMaxBatches];

    for (int rab = 0; rab < nRepAB; ++rab) {
        const std::size_t bx = bx_arr[rab];
        const std::size_t by = by_arr[rab];
        const std::size_t bz = bz_arr[rab];
        for (int b = 0; b < nbatches; ++b) {
            ax_b[b] = ax_base + static_cast<std::size_t>(b) * ax_stride + bx;
            ay_b[b] = ay_base + static_cast<std::size_t>(b) * ay_stride + by;
            az_b[b] = az_base + static_cast<std::size_t>(b) * az_stride + bz;
        }
        double* __restrict__ dst_row =
            rep_acc + static_cast<std::size_t>(rab) * nRepCD;

        int rcd = 0;
#if defined(GTOINT_HAVE_AVX)
        const Simd* ax0 = ax_b[0];
        const Simd* ay0 = ay_b[0];
        const Simd* az0 = az_b[0];
        if (nbatches == 1) {
            for (; rcd + 4 <= nRepCD; rcd += 4) {
                const Simd s0 = ax0[kx_arr[rcd + 0]] * ay0[ky_arr[rcd + 0]] * az0[kz_arr[rcd + 0]];
                const Simd s1 = ax0[kx_arr[rcd + 1]] * ay0[ky_arr[rcd + 1]] * az0[kz_arr[rcd + 1]];
                const Simd s2 = ax0[kx_arr[rcd + 2]] * ay0[ky_arr[rcd + 2]] * az0[kz_arr[rcd + 2]];
                const Simd s3 = ax0[kx_arr[rcd + 3]] * ay0[ky_arr[rcd + 3]] * az0[kz_arr[rcd + 3]];
                const __m256d ab01 = _mm256_hadd_pd(m256d_from_simd(s0), m256d_from_simd(s1));
                const __m256d cd23 = _mm256_hadd_pd(m256d_from_simd(s2), m256d_from_simd(s3));
                const __m256d sums = _mm256_add_pd(
                    _mm256_permute2f128_pd(ab01, cd23, 0x20),
                    _mm256_permute2f128_pd(ab01, cd23, 0x31));
                _mm256_storeu_pd(dst_row + rcd,
                                 _mm256_add_pd(_mm256_loadu_pd(dst_row + rcd), sums));
            }
        } else if (nbatches == 2) {
            const Simd* ax1 = ax_b[1];
            const Simd* ay1 = ay_b[1];
            const Simd* az1 = az_b[1];
            for (; rcd + 4 <= nRepCD; rcd += 4) {
                const auto k0x = kx_arr[rcd + 0], k0y = ky_arr[rcd + 0], k0z = kz_arr[rcd + 0];
                const auto k1x = kx_arr[rcd + 1], k1y = ky_arr[rcd + 1], k1z = kz_arr[rcd + 1];
                const auto k2x = kx_arr[rcd + 2], k2y = ky_arr[rcd + 2], k2z = kz_arr[rcd + 2];
                const auto k3x = kx_arr[rcd + 3], k3y = ky_arr[rcd + 3], k3z = kz_arr[rcd + 3];
                const Simd s0 = ax0[k0x] * ay0[k0y] * az0[k0z] + ax1[k0x] * ay1[k0y] * az1[k0z];
                const Simd s1 = ax0[k1x] * ay0[k1y] * az0[k1z] + ax1[k1x] * ay1[k1y] * az1[k1z];
                const Simd s2 = ax0[k2x] * ay0[k2y] * az0[k2z] + ax1[k2x] * ay1[k2y] * az1[k2z];
                const Simd s3 = ax0[k3x] * ay0[k3y] * az0[k3z] + ax1[k3x] * ay1[k3y] * az1[k3z];
                const __m256d ab01 = _mm256_hadd_pd(m256d_from_simd(s0), m256d_from_simd(s1));
                const __m256d cd23 = _mm256_hadd_pd(m256d_from_simd(s2), m256d_from_simd(s3));
                const __m256d sums = _mm256_add_pd(
                    _mm256_permute2f128_pd(ab01, cd23, 0x20),
                    _mm256_permute2f128_pd(ab01, cd23, 0x31));
                _mm256_storeu_pd(dst_row + rcd,
                                 _mm256_add_pd(_mm256_loadu_pd(dst_row + rcd), sums));
            }
        } else if (nbatches == 3) {
            const Simd* ax1 = ax_b[1]; const Simd* ay1 = ay_b[1]; const Simd* az1 = az_b[1];
            const Simd* ax2 = ax_b[2]; const Simd* ay2 = ay_b[2]; const Simd* az2 = az_b[2];
            for (; rcd + 4 <= nRepCD; rcd += 4) {
                const auto k0x = kx_arr[rcd + 0], k0y = ky_arr[rcd + 0], k0z = kz_arr[rcd + 0];
                const auto k1x = kx_arr[rcd + 1], k1y = ky_arr[rcd + 1], k1z = kz_arr[rcd + 1];
                const auto k2x = kx_arr[rcd + 2], k2y = ky_arr[rcd + 2], k2z = kz_arr[rcd + 2];
                const auto k3x = kx_arr[rcd + 3], k3y = ky_arr[rcd + 3], k3z = kz_arr[rcd + 3];
                const Simd s0 = ax0[k0x] * ay0[k0y] * az0[k0z] +
                                ax1[k0x] * ay1[k0y] * az1[k0z] +
                                ax2[k0x] * ay2[k0y] * az2[k0z];
                const Simd s1 = ax0[k1x] * ay0[k1y] * az0[k1z] +
                                ax1[k1x] * ay1[k1y] * az1[k1z] +
                                ax2[k1x] * ay2[k1y] * az2[k1z];
                const Simd s2 = ax0[k2x] * ay0[k2y] * az0[k2z] +
                                ax1[k2x] * ay1[k2y] * az1[k2z] +
                                ax2[k2x] * ay2[k2y] * az2[k2z];
                const Simd s3 = ax0[k3x] * ay0[k3y] * az0[k3z] +
                                ax1[k3x] * ay1[k3y] * az1[k3z] +
                                ax2[k3x] * ay2[k3y] * az2[k3z];
                const __m256d ab01 = _mm256_hadd_pd(m256d_from_simd(s0), m256d_from_simd(s1));
                const __m256d cd23 = _mm256_hadd_pd(m256d_from_simd(s2), m256d_from_simd(s3));
                const __m256d sums = _mm256_add_pd(
                    _mm256_permute2f128_pd(ab01, cd23, 0x20),
                    _mm256_permute2f128_pd(ab01, cd23, 0x31));
                _mm256_storeu_pd(dst_row + rcd,
                                 _mm256_add_pd(_mm256_loadu_pd(dst_row + rcd), sums));
            }
        } else {
            for (; rcd + 4 <= nRepCD; rcd += 4) {
                const auto k0x = kx_arr[rcd + 0], k0y = ky_arr[rcd + 0], k0z = kz_arr[rcd + 0];
                const auto k1x = kx_arr[rcd + 1], k1y = ky_arr[rcd + 1], k1z = kz_arr[rcd + 1];
                const auto k2x = kx_arr[rcd + 2], k2y = ky_arr[rcd + 2], k2z = kz_arr[rcd + 2];
                const auto k3x = kx_arr[rcd + 3], k3y = ky_arr[rcd + 3], k3z = kz_arr[rcd + 3];
                Simd s0 = ax0[k0x] * ay0[k0y] * az0[k0z];
                Simd s1 = ax0[k1x] * ay0[k1y] * az0[k1z];
                Simd s2 = ax0[k2x] * ay0[k2y] * az0[k2z];
                Simd s3 = ax0[k3x] * ay0[k3y] * az0[k3z];
                for (int b = 1; b < nbatches; ++b) {
                    const Simd* axb = ax_b[b];
                    const Simd* ayb = ay_b[b];
                    const Simd* azb = az_b[b];
                    s0 += axb[k0x] * ayb[k0y] * azb[k0z];
                    s1 += axb[k1x] * ayb[k1y] * azb[k1z];
                    s2 += axb[k2x] * ayb[k2y] * azb[k2z];
                    s3 += axb[k3x] * ayb[k3y] * azb[k3z];
                }
                const __m256d ab01 = _mm256_hadd_pd(m256d_from_simd(s0), m256d_from_simd(s1));
                const __m256d cd23 = _mm256_hadd_pd(m256d_from_simd(s2), m256d_from_simd(s3));
                const __m256d sums = _mm256_add_pd(
                    _mm256_permute2f128_pd(ab01, cd23, 0x20),
                    _mm256_permute2f128_pd(ab01, cd23, 0x31));
                _mm256_storeu_pd(dst_row + rcd,
                                 _mm256_add_pd(_mm256_loadu_pd(dst_row + rcd), sums));
            }
        }
#endif
        for (; rcd < nRepCD; ++rcd) {
            const auto kx = kx_arr[rcd], ky = ky_arr[rcd], kz = kz_arr[rcd];
            Simd s = ax_b[0][kx] * ay_b[0][ky] * az_b[0][kz];
            for (int b = 1; b < nbatches; ++b) {
                s += ax_b[b][kx] * ay_b[b][ky] * az_b[b][kz];
            }
            dst_row[rcd] += hsum(s);
        }
    }
}

template <bool PhFrame>
inline void accumulate_direct_compact_hybrid(
    int la, int lb, int lc, int ld,
    const double AB[3], const double CD[3],
    const DirectRysPreparedPair* bra_pairs, int n_bra_pairs,
    const DirectRysPreparedPair* ket_pairs, int n_ket_pairs,
    const CompactDirectRysPlan& plan,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ rep_acc)
{
    const bool has_full = (full_scale != 0.0);
    const bool has_lr = (erf_scale != 0.0 && omega > 0.0);
    if (!has_full && !has_lr) return;

    const double omega2 = omega * omega;
    const int nroots = (la + lb + lc + ld) / 2 + 1;
    const std::size_t full_axis_size =
        static_cast<std::size_t>(plan.nmax + 1) * (lc + 1) * (plan.mmax + 1) * (la + 1);
    const std::size_t ax_stride =
        PhFrame ? static_cast<std::size_t>(plan.nmax + 1) * (lc + 1) * (plan.mmax + 1)
                : full_axis_size;
    const std::size_t ay_stride =
        PhFrame ? static_cast<std::size_t>(plan.nmax + 1) * (plan.mmax + 1)
                : full_axis_size;
    const std::size_t az_stride = full_axis_size;

    const int max_ket_batches = (has_full ? nroots : 0) + (has_lr ? nroots : 0);
    const int max_root_batches = (max_ket_batches + 3) / 4;
    const int max_batches = (n_ket_pairs >= kSimdW)
                                ? std::max(max_ket_batches, max_root_batches)
                                : max_root_batches;

    auto& axis_x = direct_rys_axis_x_buffer();
    auto& axis_y = direct_rys_axis_y_buffer();
    auto& axis_z = direct_rys_axis_z_buffer();
    axis_x.resize(static_cast<std::size_t>(max_batches) * ax_stride);
    axis_y.resize(static_cast<std::size_t>(max_batches) * ay_stride);
    axis_z.resize(static_cast<std::size_t>(max_batches) * az_stride);

    const Simd one(1.0);
    const int n_ket_vec = (n_ket_pairs / kSimdW) * kSimdW;

    for (int ibp = 0; ibp < n_bra_pairs; ++ibp) {
        const auto& bp = bra_pairs[ibp];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        for (int ikp0 = 0; ikp0 < n_ket_vec; ikp0 += kSimdW) {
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

            alignas(64) double t2_lane[kSimdW][2 * rys::N_RYS_MAX];
            alignas(64) double prefW_lane[kSimdW][2 * rys::N_RYS_MAX];
            alignas(64) double ex41_lane[kSimdW];
            alignas(64) double b10t_lane[kSimdW];
            alignas(64) double bp01t_lane[kSimdW];
            alignas(64) double cx_lane[kSimdW], cy_lane[kSimdW], cz_lane[kSimdW];
            alignas(64) double cpx_lane[kSimdW], cpy_lane[kSimdW], cpz_lane[kSimdW];

            const DirectRysPreparedPair* kblock[kSimdW] = {&k0, &k1, &k2, &k3};
            for (int lane = 0; lane < kSimdW; ++lane) {
                const auto& kp = *kblock[lane];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                int off = 0;
                if (has_full) {
                    rys::roots_weights(nroots, T, t2_lane[lane] + off, prefW_lane[lane] + off);
                    const double fp = full_scale * base_pref;
                    for (int r = 0; r < nroots; ++r) prefW_lane[lane][off + r] *= fp;
                    off += nroots;
                }
                if (has_lr) {
                    const double theta2 = omega2 / (omega2 + rho);
                    rys::roots_weights(nroots, theta2 * T, t2_lane[lane] + off, prefW_lane[lane] + off);
                    const double lp = erf_scale * std::sqrt(theta2) * base_pref;
                    for (int r = 0; r < nroots; ++r) {
                        t2_lane[lane][off + r] *= theta2;
                        prefW_lane[lane][off + r] *= lp;
                    }
                }

                ex41_lane[lane] = ex41;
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
            const Simd v_b10t = load_simd(b10t_lane);
            const Simd v_bp01t = load_simd(bp01t_lane);
            const Simd v_cx = load_simd(cx_lane);
            const Simd v_cy = load_simd(cy_lane);
            const Simd v_cz = load_simd(cz_lane);
            const Simd v_cpx = load_simd(cpx_lane);
            const Simd v_cpy = load_simd(cpy_lane);
            const Simd v_cpz = load_simd(cpz_lane);

            for (int b = 0; b < max_ket_batches; ++b) {
                const Simd v_tr = make_simd4(
                    t2_lane[0][b], t2_lane[1][b], t2_lane[2][b], t2_lane[3][b]);
                const Simd v_seed = make_simd4(
                    prefW_lane[0][b], prefW_lane[1][b], prefW_lane[2][b], prefW_lane[3][b]);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                Simd* ax_dst = axis_x.data() + static_cast<std::size_t>(b) * ax_stride;
                Simd* ay_dst = axis_y.data() + static_cast<std::size_t>(b) * ay_stride;
                Simd* az_dst = axis_z.data() + static_cast<std::size_t>(b) * az_stride;
                if constexpr (PhFrame) {
                    build_direct_rys_axis_simd_ph_x(
                        la, lb, lc, ld,
                        v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], ax_dst);
                    build_direct_rys_axis_simd_ph_y_seeded(
                        la, lb, lc, ld, v_seed,
                        v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                        v_b10, v_b00, v_bp01, ay_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                        v_b10, v_b00, v_bp01, CD[2], AB[2], az_dst);
                } else {
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], AB[0], ax_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, v_seed,
                        v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                        v_b10, v_b00, v_bp01, CD[1], AB[1], ay_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                        v_b10, v_b00, v_bp01, CD[2], AB[2], az_dst);
                }
            }

            accumulate_2d_rys_batches<PhFrame>(
                plan, max_ket_batches,
                axis_x.data(), ax_stride,
                axis_y.data(), ay_stride,
                axis_z.data(), az_stride,
                rep_acc);
        }

        for (int ikp = n_ket_vec; ikp < n_ket_pairs; ++ikp) {
            const auto& kp = ket_pairs[ikp];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            alignas(64) double all_t2[2 * rys::N_RYS_MAX + 4];
            alignas(64) double all_prefW[2 * rys::N_RYS_MAX + 4];
            int total_roots = 0;
            if (has_full) {
                rys::roots_weights(nroots, T, all_t2 + total_roots, all_prefW + total_roots);
                const double fp = full_scale * base_pref;
                for (int r = 0; r < nroots; ++r) all_prefW[total_roots + r] *= fp;
                total_roots += nroots;
            }
            if (has_lr) {
                const double theta2 = omega2 / (omega2 + rho);
                rys::roots_weights(nroots, theta2 * T, all_t2 + total_roots, all_prefW + total_roots);
                const double lp = erf_scale * std::sqrt(theta2) * base_pref;
                for (int r = 0; r < nroots; ++r) {
                    all_t2[total_roots + r] *= theta2;
                    all_prefW[total_roots + r] *= lp;
                }
                total_roots += nroots;
            }
            const int nbatches = (total_roots + 3) / 4;
            for (int r = total_roots; r < nbatches * 4; ++r) {
                all_t2[r] = 0.0;
                all_prefW[r] = 0.0;
            }

            const Simd v_ex41h(0.5 * ex41);
            const Simd v_k_half_inv(kp.half_inv);
            const Simd v_b10t(bp.zeta * kp.half_inv * ex41);
            const Simd v_bp01t(kp.zeta * bp.half_inv * ex41);
            const Simd v_k_m2x(kp.minus_second[0]);
            const Simd v_k_m2y(kp.minus_second[1]);
            const Simd v_k_m2z(kp.minus_second[2]);
            const Simd v_cx(bp.zeta * pqx * ex41);
            const Simd v_cy(bp.zeta * pqy * ex41);
            const Simd v_cz(bp.zeta * pqz * ex41);
            const Simd v_cpx(kp.zeta * pqx * ex41);
            const Simd v_cpy(kp.zeta * pqy * ex41);
            const Simd v_cpz(kp.zeta * pqz * ex41);

            for (int b = 0; b < nbatches; ++b) {
                const Simd v_tr = load_simd(all_t2 + 4 * b);
                const Simd v_seed = load_simd(all_prefW + 4 * b);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                Simd* ax_dst = axis_x.data() + static_cast<std::size_t>(b) * ax_stride;
                Simd* ay_dst = axis_y.data() + static_cast<std::size_t>(b) * ay_stride;
                Simd* az_dst = axis_z.data() + static_cast<std::size_t>(b) * az_stride;
                if constexpr (PhFrame) {
                    build_direct_rys_axis_simd_ph_x(
                        la, lb, lc, ld,
                        v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], ax_dst);
                    build_direct_rys_axis_simd_ph_y_seeded(
                        la, lb, lc, ld, v_seed,
                        v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                        v_b10, v_b00, v_bp01, ay_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                        v_b10, v_b00, v_bp01, CD[2], AB[2], az_dst);
                } else {
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], AB[0], ax_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, v_seed,
                        v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                        v_b10, v_b00, v_bp01, CD[1], AB[1], ay_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                        v_b10, v_b00, v_bp01, CD[2], AB[2], az_dst);
                }
            }

            accumulate_2d_rys_batches<PhFrame>(
                plan, nbatches,
                axis_x.data(), ax_stride,
                axis_y.data(), ay_stride,
                axis_z.data(), az_stride,
                rep_acc);
        }
    }
}

inline void expand_compact_rys_representatives(
    const CompactDirectRysPlan& plan,
    const double* __restrict__ rep_buf,
    double* __restrict__ full_buf)
{
    if (plan.nRepAB >= plan.nAB && plan.nRepCD >= plan.nCD) {
        if (rep_buf != full_buf) {
            std::memcpy(full_buf, rep_buf,
                        static_cast<std::size_t>(plan.nAB) * plan.nCD * sizeof(double));
        }
        return;
    }
    if (plan.nRepCD >= plan.nCD) {
        for (int ab = 0; ab < plan.nAB; ++ab) {
            const int rab = plan.rep_of_ab[static_cast<std::size_t>(ab)];
            std::memcpy(
                full_buf + static_cast<std::size_t>(ab) * plan.nCD,
                rep_buf + static_cast<std::size_t>(rab) * plan.nCD,
                static_cast<std::size_t>(plan.nCD) * sizeof(double));
        }
        return;
    }
    for (int ab = 0; ab < plan.nAB; ++ab) {
        const double* __restrict__ srow =
            rep_buf + static_cast<std::size_t>(plan.rep_of_ab[static_cast<std::size_t>(ab)]) * plan.nRepCD;
        double* __restrict__ drow = full_buf + static_cast<std::size_t>(ab) * plan.nCD;
        for (int cd = 0; cd < plan.nCD; ++cd) {
            drow[cd] = srow[plan.rep_of_cd[static_cast<std::size_t>(cd)]];
        }
    }
}

inline void finalize_direct_tensor_global(
    int la, int lb, int lc, int ld,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double* __restrict__ acc)
{
    apply_global_xl_transform_to_modes({la, lb, lc, ld}, modes, prescale, acc, acc);
}

inline void finalize_direct_tensor_ph(
    const DirectRysFrame& frame,
    int la, int lb, int lc, int ld,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* __restrict__ rotated,
    double* __restrict__ global_acc)
{
    apply_ph_transform_to_modes(frame.ph, {la, lb, lc, ld}, modes, prescale, rotated, global_acc);
}

void contract_rys_cart_from_pairs_full_direct(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ acc)
{
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const std::size_t n = static_cast<std::size_t>(na) * nb * nc * nd;
    const std::size_t n_out =
        static_cast<std::size_t>(axis_output_dim(la, modes[0])) *
        axis_output_dim(lb, modes[1]) * axis_output_dim(lc, modes[2]) *
        axis_output_dim(ld, modes[3]);
    if (n_bra_pairs == 0 || n_ket_pairs == 0) {
        std::fill(acc, acc + n_out, 0.0);
        return;
    }

    const DirectRysFrame frame = prepare_direct_frame_global(A, B, C, D);
    const bool ab_zero = (frame.AB[0] == 0.0 && frame.AB[1] == 0.0 && frame.AB[2] == 0.0);
    const bool cd_zero = (frame.CD[0] == 0.0 && frame.CD[1] == 0.0 && frame.CD[2] == 0.0);
    const CompactDirectRysPlan& plan = get_compact_direct_rys_plan(
        la, lb, lc, ld, ab_zero, cd_zero ? 2 : 0, ab_zero, cd_zero);

    auto& bra_direct = direct_rys_bra_buffer();
    auto& ket_direct = direct_rys_ket_buffer();
    prepare_direct_pairs_in_frame(frame, bra_pairs, n_bra_pairs, frame.bra_second, bra_direct);
    prepare_direct_pairs_in_frame(frame, ket_pairs, n_ket_pairs, frame.ket_second, ket_direct);

    const bool reduced = (plan.nRepAB < plan.nAB || plan.nRepCD < plan.nCD);
    double* rep_target = acc;
    if (reduced) {
        auto& rep_buf = direct_rys_rep_buffer();
        rep_buf.assign(static_cast<std::size_t>(plan.nRepAB) * plan.nRepCD, 0.0);
        rep_target = rep_buf.data();
    } else {
        std::fill(acc, acc + n, 0.0);
    }

    accumulate_direct_compact_hybrid<false>(
        la, lb, lc, ld, frame.AB, frame.CD,
        bra_direct.data(), n_bra_pairs,
        ket_direct.data(), n_ket_pairs,
        plan, full_scale, erf_scale, omega, rep_target);

    if (reduced) {
        expand_compact_rys_representatives(plan, rep_target, acc);
    }
    finalize_direct_tensor_global(la, lb, lc, ld, modes, prescale, acc);
}

void contract_rys_cart_from_pairs_full_direct_ph_cyl(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ global_acc)
{
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const std::size_t n = static_cast<std::size_t>(na) * nb * nc * nd;
    const std::size_t n_out =
        static_cast<std::size_t>(axis_output_dim(la, modes[0])) *
        axis_output_dim(lb, modes[1]) * axis_output_dim(lc, modes[2]) *
        axis_output_dim(ld, modes[3]);
    if (n_bra_pairs == 0 || n_ket_pairs == 0) {
        std::fill(global_acc, global_acc + n_out, 0.0);
        return;
    }

    const DirectRysFrame frame = prepare_direct_frame_ph(A, B, C, D);
    const bool reduce_cd_y = std::abs(frame.CD[1]) <= 1.0e-12;
    const bool reduce_cd_x =
        std::abs(frame.CD[0]) <= 1.0e-12 * std::max(1.0, std::abs(frame.CD[2]));
    const bool reduce_ab_z = std::abs(frame.AB[2]) <= 1.0e-12;
    const bool reduce_cd_z =
        std::abs(frame.CD[2]) <= 1.0e-12 * std::max(1.0, std::abs(frame.CD[0]));
    const int cd_reduce_mode = reduce_cd_y ? (reduce_cd_x ? 2 : 1) : 0;
    const CompactDirectRysPlan& plan = get_compact_direct_rys_plan(
        la, lb, lc, ld, /*ab_reduce_xy=*/true, cd_reduce_mode, reduce_ab_z, reduce_cd_z);

    auto& bra_direct = direct_rys_bra_buffer();
    auto& ket_direct = direct_rys_ket_buffer();
    prepare_direct_pairs_in_frame(frame, bra_pairs, n_bra_pairs, frame.bra_second, bra_direct);
    prepare_direct_pairs_in_frame(frame, ket_pairs, n_ket_pairs, frame.ket_second, ket_direct);

    auto& rep_buf = direct_rys_rep_buffer();
    rep_buf.assign(static_cast<std::size_t>(plan.nRepAB) * plan.nRepCD, 0.0);
    accumulate_direct_compact_hybrid<true>(
        la, lb, lc, ld, frame.AB, frame.CD,
        bra_direct.data(), n_bra_pairs,
        ket_direct.data(), n_ket_pairs,
        plan, full_scale, erf_scale, omega, rep_buf.data());

    auto& rotated = direct_rys_rotated_buffer();
    rotated.resize(n);
    expand_compact_rys_representatives(plan, rep_buf.data(), rotated.data());
    finalize_direct_tensor_ph(frame, la, lb, lc, ld, modes, prescale, rotated.data(), global_acc);
}

void contract_rys_cart_from_pairs_hrr(
    int la, int lb, int lc, int ld,
    const RysPairWork* bra_pairs, int n_bra_pairs, const double bra_AB[3],
    const RysPairWork* ket_pairs, int n_ket_pairs, const double ket_AB[3],
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double* __restrict__ acc,
    double omega = 0.0)
{
    rys::contracted_eri_pair_hrr(
        la, lb, bra_pairs, n_bra_pairs,
        lc, ld, ket_pairs, n_ket_pairs,
        bra_AB, ket_AB, acc, omega);

    apply_global_xl_transform_to_modes({la, lb, lc, ld}, modes, prescale, acc, acc);
}

// ---------------------------------------------------------------------------
// Rys primitive-pair pool.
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
    if (ab2 == 0.0) {
        for (const auto& pa : s1.primitives) {
            const double ca = pa.coefficient;
            for (const auto& pb : s2.primitives) {
                const double cb = pb.coefficient;
                if (std::abs(ca * cb) < precision) continue;
                rys::PrimitivePairContraction work{};
                work.coef = ca * cb;
                work.ex1 = pa.exponent;
                work.ex2 = pb.exponent;
                work.pair.zeta = pa.exponent + pb.exponent;
                work.pair.exp_scale = 1.0;
                for (int k = 0; k < 3; ++k) {
                    work.pair.center[k] = s1.center[k];
                    work.pair.shift[k] = 0.0;
                }
                pool.push_back(work);
            }
        }
        return;
    }
    for (const auto& pa : s1.primitives) {
        const double ca = pa.coefficient;
        for (const auto& pb : s2.primitives) {
            const double zeta = pa.exponent + pb.exponent;
            const double inv_zeta = 1.0 / zeta;
            const double ea = pa.exponent * pb.exponent * ab2 * inv_zeta;
            const double cb = pb.coefficient;
            const double exp_ab = (ea == 0.0) ? 1.0 : std::exp(-ea);
            if (std::abs(ca * cb) * exp_ab < precision) continue;

            rys::PrimitivePairContraction work{};
            work.coef = ca * cb;
            work.ex1 = pa.exponent;
            work.ex2 = pb.exponent;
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
// Rys sub-path dispatch.  Returns true when the result was written in
// (cd|ab) order.
// ---------------------------------------------------------------------------
bool contract_rys_cart_from_quartet(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double full_scale, double erf_scale, double omega,
    double* acc)
{
    const auto ph_sel = select_ph_direct_rys_backend(la, lb, lc, ld, A, B, C, D);
    if (ph_sel.use) {
        if (ph_sel.swap) {
            const std::array<ShellAxisMode, 4> swapped_modes{
                modes[2], modes[3], modes[0], modes[1]};
            contract_rys_cart_from_pairs_full_direct_ph_cyl(
                lc, ld, la, lb, C, D, A, B,
                ket_pairs, n_ket_pairs, bra_pairs, n_bra_pairs,
                swapped_modes, prescale, full_scale, erf_scale, omega, acc);
            return true;
        }
        contract_rys_cart_from_pairs_full_direct_ph_cyl(
            la, lb, lc, ld, A, B, C, D,
            bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs,
            modes, prescale, full_scale, erf_scale, omega, acc);
        return false;
    }

    if (use_full_direct_rys(la, lb, lc, ld)) {
        contract_rys_cart_from_pairs_full_direct(
            la, lb, lc, ld, A, B, C, D,
            bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs,
            modes, prescale, full_scale, erf_scale, omega, acc);
        return false;
    }

    // General Rys + HRR fallback.
    double AB[3], CD[3];
    for (int k = 0; k < 3; ++k) {
        AB[k] = A[k] - B[k];
        CD[k] = C[k] - D[k];
    }
    const std::size_t n_out =
        static_cast<std::size_t>(axis_output_dim(la, modes[0])) *
        axis_output_dim(lb, modes[1]) * axis_output_dim(lc, modes[2]) *
        axis_output_dim(ld, modes[3]);
    if (erf_scale == 0.0 || omega == 0.0) {
        contract_rys_cart_from_pairs_hrr(
            la, lb, lc, ld, bra_pairs, n_bra_pairs, AB, ket_pairs, n_ket_pairs, CD,
            modes, full_scale * prescale, acc, 0.0);
    } else if (full_scale == 0.0) {
        contract_rys_cart_from_pairs_hrr(
            la, lb, lc, ld, bra_pairs, n_bra_pairs, AB, ket_pairs, n_ket_pairs, CD,
            modes, erf_scale * prescale, acc, omega);
    } else {
        contract_rys_cart_from_pairs_hrr(
            la, lb, lc, ld, bra_pairs, n_bra_pairs, AB, ket_pairs, n_ket_pairs, CD,
            modes, full_scale * prescale, acc, 0.0);
        static thread_local std::vector<double> lr_buf;
        const std::size_t n_cart =
            static_cast<std::size_t>(ncart(la)) * ncart(lb) * ncart(lc) * ncart(ld);
        lr_buf.assign(n_cart, 0.0);
        contract_rys_cart_from_pairs_hrr(
            la, lb, lc, ld, bra_pairs, n_bra_pairs, AB, ket_pairs, n_ket_pairs, CD,
            modes, erf_scale * prescale, lr_buf.data(), omega);
        for (std::size_t i = 0; i < n_out; ++i) acc[i] += lr_buf[i];
    }
    return false;
}

PrimitivePairCache<RysPairWork>& rys_pool_cache()
{
    static thread_local PrimitivePairCache<RysPairWork> cache;
    return cache;
}

std::span<const RysPairWork> rys_pool(const md_eri::Shell& s1, const md_eri::Shell& s2,
                                      double precision)
{
    return rys_pool_cache().get(s1, s2, nullptr, nullptr, precision,
                                [&](std::vector<RysPairWork>& pool) {
                                    append_rys_primitive_pair_pool(s1, s2, precision, pool);
                                });
}

inline bool rys_uses_direct_backend(int la, int lb, int lc, int ld, bool rys_hrr_only)
{
    return !rys_hrr_only && use_full_direct_rys(la, lb, lc, ld);
}

void compute_quartet_rys(
    const QuartetConfig& config,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const md_eri::Shell& d,
    double* out)
{
    const bool direct =
        rys_uses_direct_backend(a.l, b.l, c.l, d.l, config.rys_hrr_only);
    const bool swap_ab = direct ? a.l > b.l : a.l < b.l;
    const bool swap_cd = direct ? c.l > d.l : c.l < d.l;
    const md_eri::Shell& s1 = swap_ab ? b : a;
    const md_eri::Shell& s2 = swap_ab ? a : b;
    const md_eri::Shell& s3 = swap_cd ? d : c;
    const md_eri::Shell& s4 = swap_cd ? c : d;

    const int l1 = s1.l, l2 = s2.l, l3 = s3.l, l4 = s4.l;
    const std::array<ShellAxisMode, 4> m_ord{
        swap_ab ? config.axis_modes[1] : config.axis_modes[0],
        swap_ab ? config.axis_modes[0] : config.axis_modes[1],
        swap_cd ? config.axis_modes[3] : config.axis_modes[2],
        swap_cd ? config.axis_modes[2] : config.axis_modes[3],
    };
    const int n1_cart = ncart(l1), n2_cart = ncart(l2), n3_cart = ncart(l3), n4_cart = ncart(l4);
    const std::size_t n_cart = static_cast<std::size_t>(n1_cart) * n2_cart * n3_cart * n4_cart;
    const int na_out = axis_output_dim(a.l, config.axis_modes[0]);
    const int nb_out = axis_output_dim(b.l, config.axis_modes[1]);
    const int nc_out = axis_output_dim(c.l, config.axis_modes[2]);
    const int nd_out = axis_output_dim(d.l, config.axis_modes[3]);
    const std::size_t n_out = static_cast<std::size_t>(na_out) * nb_out * nc_out * nd_out;

    rys_pool_cache().begin();
    const std::span<const RysPairWork> bra_pairs = rys_pool(s1, s2, config.precision);
    const std::span<const RysPairWork> ket_pairs = rys_pool(s3, s4, config.precision);
    if (bra_pairs.empty() || ket_pairs.empty()) {
        std::fill(out, out + n_out, 0.0);
        return;
    }

    static thread_local std::vector<double> acc;
    acc.resize(n_cart);

    bool swap_braket = false;
    if (config.rys_hrr_only) {
        double AB[3], CD[3];
        for (int k = 0; k < 3; ++k) {
            AB[k] = s1.center[k] - s2.center[k];
            CD[k] = s3.center[k] - s4.center[k];
        }
        if (config.erf_scale == 0.0 || config.omega == 0.0) {
            acc.assign(n_cart, 0.0);
            contract_rys_cart_from_pairs_hrr(
                l1, l2, l3, l4,
                bra_pairs.data(), static_cast<int>(bra_pairs.size()), AB,
                ket_pairs.data(), static_cast<int>(ket_pairs.size()), CD,
                m_ord, config.full_scale * config.prescale, acc.data(), 0.0);
        } else if (config.full_scale == 0.0) {
            acc.assign(n_cart, 0.0);
            contract_rys_cart_from_pairs_hrr(
                l1, l2, l3, l4,
                bra_pairs.data(), static_cast<int>(bra_pairs.size()), AB,
                ket_pairs.data(), static_cast<int>(ket_pairs.size()), CD,
                m_ord, config.erf_scale * config.prescale, acc.data(), config.omega);
        } else {
            acc.assign(n_cart, 0.0);
            contract_rys_cart_from_pairs_hrr(
                l1, l2, l3, l4,
                bra_pairs.data(), static_cast<int>(bra_pairs.size()), AB,
                ket_pairs.data(), static_cast<int>(ket_pairs.size()), CD,
                m_ord, config.full_scale * config.prescale, acc.data(), 0.0);
            static thread_local std::vector<double> lr_acc;
            lr_acc.assign(n_cart, 0.0);
            contract_rys_cart_from_pairs_hrr(
                l1, l2, l3, l4,
                bra_pairs.data(), static_cast<int>(bra_pairs.size()), AB,
                ket_pairs.data(), static_cast<int>(ket_pairs.size()), CD,
                m_ord, config.erf_scale * config.prescale, lr_acc.data(), config.omega);
            for (std::size_t i = 0; i < n_out; ++i) acc[i] += lr_acc[i];
        }
    } else {
        swap_braket = contract_rys_cart_from_quartet(
            l1, l2, l3, l4,
            s1.center.data(), s2.center.data(), s3.center.data(), s4.center.data(),
            bra_pairs.data(), static_cast<int>(bra_pairs.size()),
            ket_pairs.data(), static_cast<int>(ket_pairs.size()),
            m_ord, config.prescale,
            config.full_scale, config.erf_scale, config.omega,
            acc.data());
    }

    const int n1_out = axis_output_dim(l1, m_ord[0]);
    const int n2_out = axis_output_dim(l2, m_ord[1]);
    const int n3_out = axis_output_dim(l3, m_ord[2]);
    const int n4_out = axis_output_dim(l4, m_ord[3]);
    const std::array<int, 4> dims_in{na_out, nb_out, nc_out, nd_out};
    const std::array<int, 4> dims_can =
        swap_braket ? std::array<int, 4>{n3_out, n4_out, n1_out, n2_out}
                    : std::array<int, 4>{n1_out, n2_out, n3_out, n4_out};
    reorder_from_canonical_dims(swap_ab, swap_cd, swap_braket, dims_in, dims_can, acc.data(), out);
}

// Per-quartet f-shell PH+MD gate: depends on the quartet's own angular
// momentum rather than basis_lmax, so pure-f L=8 quartets in cc-pVQZ/5Z still
// get their generated PH+MD kernels.
bool use_f_phmd_kernels_for_quartet(
    int basis_lmax, int la, int lb, int lc, int ld)
{
    const int ltotal = la + lb + lc + ld;
    const int q_lmax = std::max(std::max(la, lb), std::max(lc, ld));
    if (q_lmax > 3) return false;
    const int ltotal_max = (basis_lmax <= 2) ? 9 : 8;
    return ltotal <= ltotal_max;
}

// Choice between the PH+MD kernels and Rys/general.
// PH+MD handles ssss..dddd, selected f-containing quartets, and supports
// plain Coulomb, 1-pass range-separated Coulomb (erf/erfc/erfx), and general
// isotropic two-body kernels via boys_func_maybe_lr.
bool use_phmd_quartet(const QuartetConfig& config, const std::array<int, 4>& l)
{
    if (std::max(std::max(l[0], l[1]), std::max(l[2], l[3])) > kEngineMaxL) return false;
    const PhmdCanon cn = canonicalize_phmd(l);
    const bool quartet_has_f_sh = std::max(std::max(l[0], l[1]), std::max(l[2], l[3])) >= 3;
    const bool enable_f_phmd_kernels =
        !quartet_has_f_sh ||
        use_f_phmd_kernels_for_quartet(config.basis_lmax, cn.l[0], cn.l[1], cn.l[2], cn.l[3]);
    return enable_f_phmd_kernels && phmd_has_kernel(cn.l[0], cn.l[1], cn.l[2], cn.l[3]);
}

// Batched raised/lowered PH+MD evaluation using symmetry-deduplicated pair
// kernels (all 60 deduplicated canonical pairs with L_raised <= 8).
// Canonicalizes ONLY `raised` (`c = canonicalize_phmd(lr)`), maps equal-l
// symmetry slots onto the unique deduplicated slot, and evaluates `lowered`
// in `c.pos`'s exact frame so every (pp|*), (dd|*), (*|pp), (*|dd), etc.
// derivative shares one Boys + PH pass.
bool compute_phmd_raised_lowered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& base,
    int pos,
    const md_eri::Shell& raised,
    const md_eri::Shell& lowered,
    std::vector<double>& out_raised,
    std::vector<double>& out_lowered)
{
    if (raised.center != lowered.center ||
        raised.primitives.size() != lowered.primitives.size()) {
        return false;
    }
    for (std::size_t p = 0; p < raised.primitives.size(); ++p) {
        if (raised.primitives[p].exponent != lowered.primitives[p].exponent) {
            return false;
        }
    }
    auto sr = base;
    auto sl = base;
    sr[static_cast<std::size_t>(pos)] = &raised;
    sl[static_cast<std::size_t>(pos)] = &lowered;
    const std::array<int, 4> lr{sr[0]->l, sr[1]->l, sr[2]->l, sr[3]->l};
    const std::array<int, 4> ll{sl[0]->l, sl[1]->l, sl[2]->l, sl[3]->l};
    if (!use_phmd_quartet(config, lr)) return false;

    PhmdCanon c = canonicalize_phmd(lr);
    int slot = 0;
    while (c.pos[static_cast<std::size_t>(slot)] != pos) ++slot;

    if (slot >= 2 && c.l[0] == c.l[2] && c.l[1] == c.l[3]) {
        std::swap(c.pos[0], c.pos[2]);
        std::swap(c.pos[1], c.pos[3]);
        slot -= 2;
    }
    if (slot == 1 && c.l[0] == c.l[1]) {
        std::swap(c.pos[0], c.pos[1]);
        slot = 0;
    } else if (slot == 3 && c.l[2] == c.l[3]) {
        std::swap(c.pos[2], c.pos[3]);
        slot = 2;
    }
    if (!phmd_has_pair_kernel(c.l[0], c.l[1], c.l[2], c.l[3], slot)) {
        return false;
    }
    std::array<int, 4> l_low_can = c.l;
    l_low_can[static_cast<std::size_t>(slot)] -= 2;

    phmd_pool_cache().begin();
    const bool on_bra = (slot < 2);
    const int s0 = on_bra ? 0 : 2;
    const int o0 = on_bra ? 2 : 0;
    const auto at = [&](int k) { return static_cast<std::size_t>(c.pos[static_cast<std::size_t>(k)]); };
    const auto pool_r = phmd_pool(*sr[at(s0)], *sr[at(s0 + 1)],
                                  sl[at(s0)], sl[at(s0 + 1)],
                                  config.precision);
    const auto pool_l = phmd_pool(*sl[at(s0)], *sl[at(s0 + 1)],
                                  sr[at(s0)], sr[at(s0 + 1)],
                                  config.precision);
    const auto pool_o = phmd_pool(*base[at(o0)], *base[at(o0 + 1)], nullptr, nullptr,
                                  config.precision);
    if (pool_r.size() != pool_l.size()) return false;
    if (pool_r.empty() || pool_o.empty()) {
        std::size_t sz_r = 1, sz_l = 1;
        for (std::size_t k = 0; k < 4; ++k) {
            sz_r *= static_cast<std::size_t>(axis_output_dim(lr[k], config.axis_modes[k]));
            sz_l *= static_cast<std::size_t>(axis_output_dim(ll[k], config.axis_modes[k]));
        }
        out_raised.assign(sz_r, 0.0);
        out_lowered.assign(sz_l, 0.0);
        return true;
    }

    PhRotation ph;
    compute_ph_rotation(sr[at(0)]->center, sr[at(1)]->center,
                        sr[at(2)]->center, sr[at(3)]->center, ph);
    PhmdHotWork& hw = phmd_hot_work();
    double* const rotated_r = hw.rotated;
    double* const rotated_l = hw.rotated2;
    double* const unrot = hw.unrot;
    {
        PhmdCoreScope core_scope(config);
        dispatch_kernel_d_ph_pair(
            pool_r.data(), pool_l.data(), static_cast<int>(pool_r.size()),
            pool_o.data(), static_cast<int>(pool_o.size()),
            c.l[0], c.l[1], c.l[2], c.l[3], slot, ph, rotated_r, rotated_l);
    }
    const std::array<ShellAxisMode, 4> m_can{
        config.axis_modes[at(0)],
        config.axis_modes[at(1)],
        config.axis_modes[at(2)],
        config.axis_modes[at(3)],
    };
    const bool id_order =
        (c.pos[0] == 0 && c.pos[1] == 1 && c.pos[2] == 2 && c.pos[3] == 3);
    const auto finish = [&](const std::array<int, 4>& l_can_cur,
                            const std::array<int, 4>& l_in_cur,
                            const double* rotated, std::vector<double>& out) {
        const std::array<int, 4> dims_in{
            axis_output_dim(l_in_cur[0], config.axis_modes[0]),
            axis_output_dim(l_in_cur[1], config.axis_modes[1]),
            axis_output_dim(l_in_cur[2], config.axis_modes[2]),
            axis_output_dim(l_in_cur[3], config.axis_modes[3]),
        };
        out.resize(static_cast<std::size_t>(dims_in[0]) * dims_in[1] * dims_in[2] * dims_in[3]);
        if (id_order) {
            apply_ph_transform_to_modes(ph, l_can_cur, m_can, config.prescale, rotated, out.data());
            return;
        }
        apply_ph_transform_to_modes(ph, l_can_cur, m_can, config.prescale, rotated, unrot);
        const std::array<int, 4> dims_can{
            axis_output_dim(l_can_cur[0], m_can[0]),
            axis_output_dim(l_can_cur[1], m_can[1]),
            axis_output_dim(l_can_cur[2], m_can[2]),
            axis_output_dim(l_can_cur[3], m_can[3]),
        };
        reorder_from_pos_dims(c.pos, dims_in, dims_can, unrot, out.data());
    };
    finish(c.l, lr, rotated_r, out_raised);
    finish(l_low_can, ll, rotated_l, out_lowered);
    return true;
}

// ===========================================================================
// Dedicated 1-pass McMurchie-Davidson Hermite evaluator for 2-centre DF
// integrals (P, unit | Q, unit) (BraKet::xs_xs) at deriv_order = 0, 1, 2.
//
// Because each side is a single Gaussian shell (`PA == 0`, `QC == 0`),
// solid-harmonic functions S_lm have pure degree-l Hermite expansions
// (all t+u+v < l terms cancel identically by harmonicity nabla^2 S_lm = 0),
// and nuclear derivatives wrt P or Q act ONLY on R_{t,u,v}(rho, P - Q) as
// +R_{(t,u,v)+delta} (no l+-1 or l+-2 shell shifting!).
// ===========================================================================

inline bool is_unit_shell(const md_eri::Shell& s) noexcept
{
    return s.l == 0 && s.primitives.size() == 1 &&
           s.primitives[0].exponent == 0.0 && s.primitives[0].coefficient == 1.0;
}

struct SingleCenterHermiteEntry {
    unsigned char row;
    unsigned char t, u, v;
    unsigned char sigma_pow;
    double coef;
};

struct SingleCenterHermiteShell {
    int dim_out = 1;
    std::vector<SingleCenterHermiteEntry> entries;  // bra sign (+1)
    std::vector<SingleCenterHermiteEntry> ket_entries;  // includes (-1)^(t+u+v)
    // Unique (t, u, v) slots for two-stage contraction
    struct TuvSlot {
        unsigned char t, u, v;
        unsigned char sigma_pow;
    };
    std::vector<TuvSlot> tuv_slots;
    // Per-(slot, row) sparse list
    struct RowWeight {
        unsigned short slot;
        unsigned char row;
        double coef;
    };
    std::vector<RowWeight> bra_weights;
    std::vector<RowWeight> ket_weights;
};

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
            std::vector<std::array<int, 3>> comps;
            for (int lx = am; lx >= 0; --lx) {
                for (int ly = am - lx; ly >= 0; --ly) {
                    comps.push_back({lx, ly, am - lx - ly});
                }
            }
            for (int mi = 0; mi < 4; ++mi) {
                const ShellAxisMode m = modes[mi];
                auto& sh = tbl[static_cast<std::size_t>(am)][static_cast<std::size_t>(mi)];
                sh.dim_out = axis_output_dim(am, m);

                int slot_of_tuv[kGeneralMaxL + 1][kGeneralMaxL + 1][kGeneralMaxL + 1];
                for (int a = 0; a <= am; ++a)
                    for (int b = 0; b <= am; ++b)
                        for (int c = 0; c <= am; ++c) slot_of_tuv[a][b][c] = -1;

                for (int row = 0; row < sh.dim_out; ++row) {
                    double acc[kGeneralMaxL + 1][kGeneralMaxL + 1][kGeneralMaxL + 1]{};
                    for (int c = 0; c < nc; ++c) {
                        double w = 0.0;
                        if (m == ShellAxisMode::xl_cartesian) {
                            w = (row == c) ? 1.0 : 0.0;
                        } else if (m == ShellAxisMode::uniform_cartesian) {
                            w = (row == c) ? ftab.corr[static_cast<std::size_t>(am)][static_cast<std::size_t>(c)] : 0.0;
                        } else if (m == ShellAxisMode::pure_standard) {
                            w = (am == 0) ? 1.0 : ftab.dense_std[static_cast<std::size_t>(am)][static_cast<std::size_t>(row * nc + c)];
                        } else {
                            w = (am == 0) ? 1.0 : ftab.dense_gauss[static_cast<std::size_t>(am)][static_cast<std::size_t>(row * nc + c)];
                        }
                        if (w == 0.0) continue;
                        const int lx = comps[static_cast<std::size_t>(c)][0];
                        const int ly = comps[static_cast<std::size_t>(c)][1];
                        const int lz = comps[static_cast<std::size_t>(c)][2];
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
                                    sh.tuv_slots.push_back({
                                        static_cast<unsigned char>(t),
                                        static_cast<unsigned char>(u),
                                        static_cast<unsigned char>(v),
                                        sp});
                                }
                                const double ksign = (((t + u + v) & 1) != 0) ? -1.0 : 1.0;
                                sh.bra_weights.push_back({
                                    static_cast<unsigned short>(sl),
                                    static_cast<unsigned char>(row),
                                    val});
                                sh.ket_weights.push_back({
                                    static_cast<unsigned short>(sl),
                                    static_cast<unsigned char>(row),
                                    ksign * val});
                            }
                        }
                    }
                }
            }
        }
        return tbl;
    }();
    return all_tables[static_cast<std::size_t>(l)][static_cast<std::size_t>(mode)];
}

struct Df2cShiftBlock {
    int dt, du, dv;
    double scale;
    double* dst;
};

void compute_df_2center_blocks(
    const QuartetConfig& config,
    const md_eri::Shell& P,
    const md_eri::Shell& Q,
    int deriv_order,
    const Df2cShiftBlock* blocks,
    int nblocks)
{
    if (nblocks <= 0) return;
    const auto& shP = single_center_hermite_shell(P.l, config.axis_modes[0]);
    const auto& shQ = single_center_hermite_shell(Q.l, config.axis_modes[2]);
    const int dimP = shP.dim_out;
    const int dimQ = shQ.dim_out;
    const std::size_t out_size = static_cast<std::size_t>(dimP) * dimQ;

    for (int b = 0; b < nblocks; ++b) {
        std::fill(blocks[b].dst, blocks[b].dst + out_size, 0.0);
    }

    // Screen primitives individually (matching build_phmd_pool(P, unit)).
    struct Prim1c {
        double exp;
        double inv_exp;
        double half_inv;
        double coef_over_exp;
    };
    Prim1c primP[64], primQ[64];
    std::vector<Prim1c> primP_vec, primQ_vec;
    Prim1c* p_list = primP;
    Prim1c* q_list = primQ;
    int nP = 0, nQ = 0;
    if (P.primitives.size() > 64) { primP_vec.resize(P.primitives.size()); p_list = primP_vec.data(); }
    if (Q.primitives.size() > 64) { primQ_vec.resize(Q.primitives.size()); q_list = primQ_vec.data(); }
    for (const auto& pr : P.primitives) {
        if (std::abs(pr.coefficient) < config.precision) continue;
        const double inv = 1.0 / pr.exponent;
        p_list[nP++] = {pr.exponent, inv, 0.5 * inv, pr.coefficient * inv};
    }
    for (const auto& pr : Q.primitives) {
        if (std::abs(pr.coefficient) < config.precision) continue;
        const double inv = 1.0 / pr.exponent;
        q_list[nQ++] = {pr.exponent, inv, 0.5 * inv, pr.coefficient * inv};
    }
    if (nP == 0 || nQ == 0) return;

    const bool has_kernel = (config.kernel != nullptr);
    const bool has_full = (!has_kernel && config.full_scale != 0.0);
    const bool has_lr = (!has_kernel && config.erf_scale != 0.0 && config.omega > 0.0);
    if (!has_kernel && !has_full && !has_lr) return;

    const double PQ[3] = {
        P.center[0] - Q.center[0],
        P.center[1] - Q.center[1],
        P.center[2] - Q.center[2],
    };
    const double PQ2 = PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2];
    const double omega2 = config.omega * config.omega;

    const int L = P.l + Q.l + deriv_order;
    const int S = L + 1;
    // Max L for 2c fitting is 7 + 7 = 14 -> S <= 15 -> S^3 <= 3375 doubles (27 KB on stack)
    double R_buf[18 * 18 * 18];
    double R_nxt[18 * 18 * 18];
    auto r_at = [S](int t, int u, int v) {
        return (t * S + u) * S + v;
    };

    const int nSlotP = static_cast<int>(shP.tuv_slots.size());
    const int nSlotQ = static_cast<int>(shQ.tuv_slots.size());
    double ket_slot_val[128];  // nSlotQ <= (7+1)(7+2)(7+3)/6 = 120
    double mid_q[128 * 16];    // nSlotP <= 120, dimQ <= 15 (or 36 Cartesian)
    std::vector<double> mid_q_vec;
    double* mid_ptr = mid_q;
    if (static_cast<std::size_t>(nSlotP * dimQ) > 128 * 16) {
        mid_q_vec.resize(static_cast<std::size_t>(nSlotP * dimQ));
        mid_ptr = mid_q_vec.data();
    }

    for (int ip = 0; ip < nP; ++ip) {
        const auto& pp = p_list[ip];
        double sigP_pow[kGeneralMaxL + 1];
        sigP_pow[0] = 1.0;
        for (int k = 1; k <= P.l; ++k) sigP_pow[k] = sigP_pow[k - 1] * pp.half_inv;

        for (int iq = 0; iq < nQ; ++iq) {
            const auto& pq = q_list[iq];
            double sigQ_pow[kGeneralMaxL + 1];
            sigQ_pow[0] = 1.0;
            for (int k = 1; k <= Q.l; ++k) sigQ_pow[k] = sigQ_pow[k - 1] * pq.half_inv;

            const double inv_ze = 1.0 / (pp.exp + pq.exp);
            const double rho = pp.exp * pq.exp * inv_ze;
            const double T = rho * PQ2;
            const double base_pref =
                kTwoPi52 * pp.coef_over_exp * pq.coef_over_exp * std::sqrt(inv_ze);

            double G[20]{};
            if (has_kernel) {
                kernel_core_integrals(*config.kernel, rho, T, L, G);
            } else {
                double F_tmp[20];
                if (has_full) {
                    boys_core_integrals(T, L, F_tmp);
                    for (int m = 0; m <= L; ++m) G[m] += config.full_scale * F_tmp[m];
                }
                if (has_lr) {
                    const double theta2 = omega2 / (omega2 + rho);
                    boys_core_integrals(theta2 * T, L, F_tmp);
                    double s = config.erf_scale * std::sqrt(theta2);
                    for (int m = 0; m <= L; ++m) {
                        G[m] += s * F_tmp[m];
                        s *= theta2;
                    }
                }
            }
            double fac = base_pref;
            const double neg2r = -2.0 * rho;
            for (int m = 0; m <= L; ++m) {
                G[m] *= fac;
                fac *= neg2r;
            }

            // Build 3D Hermite R(t, u, v) for t + u + v <= L.
            double* cur = R_buf;
            double* nxt = R_nxt;
            cur[0] = G[L];
            for (int n = L - 1; n >= 0; --n) {
                const int ord = L - n;
                nxt[0] = G[n];
                for (int v = 0; v < ord; ++v) {
                    nxt[r_at(0, 0, v + 1)] =
                        PQ[2] * cur[r_at(0, 0, v)] + (v > 0 ? v * cur[r_at(0, 0, v - 1)] : 0.0);
                }
                for (int u = 0; u < ord; ++u) {
                    for (int v = 0; u + v < ord; ++v) {
                        nxt[r_at(0, u + 1, v)] =
                            PQ[1] * cur[r_at(0, u, v)] + (u > 0 ? u * cur[r_at(0, u - 1, v)] : 0.0);
                    }
                }
                for (int t = 0; t < ord; ++t) {
                    for (int u = 0; t + u < ord; ++u) {
                        for (int v = 0; t + u + v < ord; ++v) {
                            nxt[r_at(t + 1, u, v)] =
                                PQ[0] * cur[r_at(t, u, v)] + (t > 0 ? t * cur[r_at(t - 1, u, v)] : 0.0);
                        }
                    }
                }
                std::swap(cur, nxt);
            }

            // Two-stage contraction per shift block:
            //   1) ket_slot -> row_Q for each bra slot sp
            //   2) bra_slot -> (row_P, row_Q)
            for (int b = 0; b < nblocks; ++b) {
                const auto& blk = blocks[b];
                std::memset(mid_ptr, 0, static_cast<std::size_t>(nSlotP * dimQ) * sizeof(double));
                for (int sp = 0; sp < nSlotP; ++sp) {
                    const auto& tp = shP.tuv_slots[static_cast<std::size_t>(sp)];
                    const double wp = sigP_pow[tp.sigma_pow] * blk.scale;
                    const int bt = tp.t + blk.dt;
                    const int bu = tp.u + blk.du;
                    const int bv = tp.v + blk.dv;
                    for (int sq = 0; sq < nSlotQ; ++sq) {
                        const auto& tq = shQ.tuv_slots[static_cast<std::size_t>(sq)];
                        ket_slot_val[sq] =
                            wp * sigQ_pow[tq.sigma_pow] * cur[r_at(bt + tq.t, bu + tq.u, bv + tq.v)];
                    }
                    double* mrow = mid_ptr + sp * dimQ;
                    for (const auto& kw : shQ.ket_weights) {
                        mrow[kw.row] += kw.coef * ket_slot_val[kw.slot];
                    }
                }
                double* dst = blk.dst;
                for (const auto& bw : shP.bra_weights) {
                    const double c = bw.coef;
                    const double* mrow = mid_ptr + bw.slot * dimQ;
                    double* drow = dst + static_cast<std::size_t>(bw.row) * dimQ;
                    for (int rq = 0; rq < dimQ; ++rq) {
                        drow[rq] += c * mrow[rq];
                    }
                }
            }
        }
    }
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
    if (is_unit_shell(b) && is_unit_shell(d) && !is_unit_shell(a) && !is_unit_shell(c)) {
        const Df2cShiftBlock blk{0, 0, 0, config.prescale, out};
        compute_df_2center_blocks(config, a, c, 0, &blk, 1);
        return;
    }
    const std::array<int, 4> l_arr{a.l, b.l, c.l, d.l};
    if (use_phmd_quartet(config, l_arr)) {
        compute_quartet_phmd_d(config, a, b, c, d, out);
        return;
    }
    const std::size_t n_cart =
        static_cast<std::size_t>(ncart(a.l)) * ncart(b.l) * ncart(c.l) * ncart(d.l);
    const std::size_t n_out =
        static_cast<std::size_t>(axis_output_dim(a.l, config.axis_modes[0])) *
        axis_output_dim(b.l, config.axis_modes[1]) *
        axis_output_dim(c.l, config.axis_modes[2]) *
        axis_output_dim(d.l, config.axis_modes[3]);
    const bool all_uniform =
        config.axis_modes[0] == ShellAxisMode::uniform_cartesian &&
        config.axis_modes[1] == ShellAxisMode::uniform_cartesian &&
        config.axis_modes[2] == ShellAxisMode::uniform_cartesian &&
        config.axis_modes[3] == ShellAxisMode::uniform_cartesian;

    if (config.kernel != nullptr) {
        if (all_uniform && config.prescale == 1.0) {
            compute_quartet_general(*config.kernel, config.precision, a, b, c, d, out);
            return;
        }
        static thread_local std::vector<double> gen_buf;
        gen_buf.resize(n_cart);
        compute_quartet_general(*config.kernel, config.precision, a, b, c, d, gen_buf.data());
        convert_uniform_cart_quartet_to_modes(
            l_arr, config.axis_modes, config.prescale, gen_buf.data(), out);
        return;
    }
    if (std::max(std::max(a.l, b.l), std::max(c.l, d.l)) > kEngineMaxL) {
        // beyond the optimized kernels: the same operator on the general path
        static thread_local TwoBodyKernel coulomb_kernel;
        coulomb_kernel.terms.clear();
        if (config.full_scale != 0.0) {
            coulomb_kernel.terms.push_back({KernelKind::coulomb, config.full_scale, 0.0});
        }
        if (config.erf_scale != 0.0 && config.omega != 0.0) {
            coulomb_kernel.terms.push_back({KernelKind::erf_coulomb, config.erf_scale, config.omega});
        }
        if (all_uniform && config.prescale == 1.0) {
            compute_quartet_general(coulomb_kernel, config.precision, a, b, c, d, out);
            return;
        }
        static thread_local std::vector<double> gen_buf;
        gen_buf.resize(n_cart);
        compute_quartet_general(coulomb_kernel, config.precision, a, b, c, d, gen_buf.data());
        convert_uniform_cart_quartet_to_modes(
            l_arr, config.axis_modes, config.prescale, gen_buf.data(), out);
        return;
    }
    (void)n_out;
    compute_quartet_rys(config, a, b, c, d, out);
}

const double* cartesian_component_corrections(int l)
{
    static const auto table = [] {
        std::array<std::array<double, md_eri::kMaxShellCartesian>, kGeneralMaxL + 1> t{};
        // (2n - 1)!!
        const auto odd_factorial = [](int n) {
            double f = 1.0;
            for (int k = 2 * n - 1; k > 1; k -= 2) f *= k;
            return f;
        };
        for (int ll = 0; ll < static_cast<int>(t.size()); ++ll) {
            std::size_t idx = 0;
            for (int lx = ll; lx >= 0; --lx) {
                for (int ly = ll - lx; ly >= 0; --ly) {
                    const int lz = ll - lx - ly;
                    double corr = 1.0;
                    if (ll > md_eri::kMaxAngularMomentum) {
                        // beyond cart_comp_corr's factorial table: the same
                        // ratio from double factorials
                        corr = std::sqrt(odd_factorial(ll) / (odd_factorial(lx) * odd_factorial(ly) *
                                                              odd_factorial(lz)));
                    } else if (ll >= 2) {
                        corr = cart_comp_corr(lx, ly, lz);
                    }
                    t[static_cast<std::size_t>(ll)][idx++] = corr;
                }
            }
        }
        return t;
    }();
    if (l < 0 || l > kGeneralMaxL) {
        throw std::out_of_range("gtoint: Cartesian corrections requested for unsupported l");
    }
    return table[static_cast<std::size_t>(l)].data();
}

// ---------------------------------------------------------------------------
// Shift-and-fold derivatives.
// ---------------------------------------------------------------------------

namespace {

std::array<int, 4> quartet_output_dims(
    const std::array<const md_eri::Shell*, 4>& shells,
    const std::array<ShellAxisMode, 4>& modes)
{
    return {
        axis_output_dim(shells[0]->l, modes[0]),
        axis_output_dim(shells[1]->l, modes[1]),
        axis_output_dim(shells[2]->l, modes[2]),
        axis_output_dim(shells[3]->l, modes[3]),
    };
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
    const auto dims = quartet_output_dims(shells, config.axis_modes);
    out.resize(dims_size(dims));
    compute_cartesian_quartet(
        config, *shells[0], *shells[1], *shells[2], *shells[3], out.data());
}

// accumulate_folded_shifted_components: add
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
                if (ds2 == 1u && ss2 == 1u) {
                    for (int i2 = 0; i2 < n2; ++i2) {
                        d1[i2] += scale * s1[i2];
                    }
                } else {
                    for (int i2 = 0; i2 < n2; ++i2) {
                        d1[static_cast<std::size_t>(i2) * ds2] +=
                            scale * s1[static_cast<std::size_t>(i2) * ss2];
                    }
                }
            }
        }
    }
}

// accumulate_second_derivative_term: fold a doubly shifted quartet into
// d^2/(dX_i dY_j).  The component maps of X and Y are resolved once and the
// remaining positions are traversed with fixed strides.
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
        if (ds[2] == 1u && ss[2] == 1u) {
            for (int i0 = 0; i0 < n[0]; ++i0) {
                for (int i1 = 0; i1 < n[1]; ++i1) {
                    double* __restrict__ d =
                        derivative + dbase + static_cast<std::size_t>(i0) * ds[0] +
                        static_cast<std::size_t>(i1) * ds[1];
                    const double* __restrict__ sp =
                        shifted + sbase + static_cast<std::size_t>(i0) * ss[0] +
                        static_cast<std::size_t>(i1) * ss[1];
                    for (int i2 = 0; i2 < n[2]; ++i2) {
                        d[i2] += scale * sp[i2];
                    }
                }
            }
            return;
        }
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

// A folded shift source holds two kinds of data: the shifted shell
// (depends on the shell: same exponents, coefficients * sqrt(alpha),
// l +/- 1) and the component maps / scales (depend only on l and the axis).
// The latter are cached per (l, axis) and each shifted shell is built once
// per quartet instead of rebuilding both for every centre and axis.
const DerivativeFoldedShiftSource& fold_tables(int l, int axis)
{
    constexpr int kL = kGeneralMaxL;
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

// Raised (variant 0, l+1) or lowered (variant 1, l-1) copy of `src` in the
// x^l-normalized coefficient convention (N(alpha; l, 0, 0) included).
void make_shifted_shell(const md_eri::Shell& src, int variant, md_eri::Shell& out)
{
    out.l = src.l + (variant == 0 ? 1 : -1);
    out.center = src.center;
    out.is_sp = false;
    out.primitives.resize(src.primitives.size());
    if (variant == 0) {
        const double inv_sqrt = 2.0 / std::sqrt(static_cast<double>(2 * src.l + 1));
        for (std::size_t p = 0; p < src.primitives.size(); ++p) {
            const double a = src.primitives[p].exponent;
            out.primitives[p].exponent = a;
            out.primitives[p].coefficient = src.primitives[p].coefficient * (inv_sqrt * a);
        }
    } else {
        const double half_sqrt = 0.5 * std::sqrt(static_cast<double>(2 * src.l - 1));
        for (std::size_t p = 0; p < src.primitives.size(); ++p) {
            out.primitives[p].exponent = src.primitives[p].exponent;
            out.primitives[p].coefficient = src.primitives[p].coefficient * half_sqrt;
        }
    }
}

inline void hadd4_simd_add_to_dst(
    const Simd& s0, const Simd& s1, const Simd& s2, const Simd& s3,
    double* __restrict__ dst) noexcept
{
#if defined(GTOINT_HAVE_AVX)
    const __m256d ab01 = _mm256_hadd_pd(m256d_from_simd(s0), m256d_from_simd(s1));
    const __m256d cd23 = _mm256_hadd_pd(m256d_from_simd(s2), m256d_from_simd(s3));
    const __m256d sums = _mm256_add_pd(
        _mm256_permute2f128_pd(ab01, cd23, 0x20),
        _mm256_permute2f128_pd(ab01, cd23, 0x31));
    _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), sums));
#else
    dst[0] += hsum(s0);
    dst[1] += hsum(s1);
    dst[2] += hsum(s2);
    dst[3] += hsum(s3);
#endif
}

// 1-pass 4-root SIMD Direct Rys first-derivative evaluator: shares Rys
// roots/weights and 1D recurrences across all active centres and (x, y, z)
// axes, directly contracting at the unshifted (la, lb, lc, ld) xl_cartesian
// dimension before fused spherical/Cartesian transformation.
bool compute_rys_quartet_deriv1_direct_ordered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::span<const RysPairWork> bra_pairs,
    std::span<const RysPairWork> ket_pairs,
    const std::array<double*, 12>& out)
{
    if (eval_mask == 0) return true;
    const int la = shells[0]->l, lb = shells[1]->l, lc = shells[2]->l, ld = shells[3]->l;
    const std::array<int, 4> l_arr{la, lb, lc, ld};
    std::array<int, 4> l_ext = l_arr;
    int act_centers[4]{};
    int nact = 0;
    for (int c = 0; c < 4; ++c) {
        if ((eval_mask & (1u << c)) != 0) {
            act_centers[nact++] = c;
            l_ext[static_cast<std::size_t>(c)] += 1;
        }
    }
    const int max_ext = std::max(std::max(l_ext[0], l_ext[1]), std::max(l_ext[2], l_ext[3]));
    const int lsum = la + lb + lc + ld;
    if (max_ext > rys::L_MAX || lsum + 1 > rys::LSUM_MAX) return false;

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const std::size_t out_size = dims_size(out_dims);
    const bool has_full = (config.full_scale != 0.0);
    const bool has_lr = (config.erf_scale != 0.0 && config.omega > 0.0);
    if (bra_pairs.empty() || ket_pairs.empty() || (!has_full && !has_lr)) {
        for (int ai = 0; ai < nact; ++ai) {
            const int c = act_centers[ai];
            for (int ax = 0; ax < 3; ++ax) {
                double* p = out[static_cast<std::size_t>(3 * c + ax)];
                if (p != nullptr) std::fill(p, p + out_size, 0.0);
            }
        }
        return true;
    }

    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const int nAB = na * nb, nCD = nc * nd;
    const std::size_t n_cart = static_cast<std::size_t>(nAB) * nCD;

    const int la_e = l_ext[0], lb_e = l_ext[1], lc_e = l_ext[2], ld_e = l_ext[3];
    const int mmax_e = la_e + lb_e, nmax_e = lc_e + ld_e;
    const std::size_t ext_axis_size =
        static_cast<std::size_t>(nmax_e + 1) * (lc_e + 1) * (mmax_e + 1) * (la_e + 1);
    const int ext_step[4] = {
        1,
        la_e + 1,
        (mmax_e + 1) * (la_e + 1),
        (lc_e + 1) * (mmax_e + 1) * (la_e + 1),
    };

    const int ab_stride = (lb + 1) * (la + 1);
    const int n1d = (ld + 1) * (lc + 1) * ab_stride;
    constexpr int kMax1D = 7 * 7 * 7 * 7;  // 2401 for l <= 6
    int ext_of_base[kMax1D];
    unsigned char pow_of_base[4][kMax1D];
    for (int p3 = 0; p3 <= ld; ++p3) {
        for (int p2 = 0; p2 <= lc; ++p2) {
            for (int p1 = 0; p1 <= lb; ++p1) {
                for (int p0 = 0; p0 <= la; ++p0) {
                    const int idx = ((p3 * (lc + 1) + p2) * (lb + 1) + p1) * (la + 1) + p0;
                    ext_of_base[idx] =
                        p3 * ext_step[3] + p2 * ext_step[2] + p1 * ext_step[1] + p0;
                    pow_of_base[0][idx] = static_cast<unsigned char>(p0);
                    pow_of_base[1][idx] = static_cast<unsigned char>(p1);
                    pow_of_base[2][idx] = static_cast<unsigned char>(p2);
                    pow_of_base[3][idx] = static_cast<unsigned char>(p3);
                }
            }
        }
    }

    constexpr int kMaxPairCart = 28 * 28;  // 784 for l <= 6
    unsigned short ab_x[kMaxPairCart], ab_y[kMaxPairCart], ab_z[kMaxPairCart];
    for (int ia = 0; ia < na; ++ia) {
        const auto& ca = cart_component(la, ia);
        for (int ib = 0; ib < nb; ++ib) {
            const auto& cb = cart_component(lb, ib);
            const int ab = ia * nb + ib;
            ab_x[ab] = static_cast<unsigned short>(cb.lx * (la + 1) + ca.lx);
            ab_y[ab] = static_cast<unsigned short>(cb.ly * (la + 1) + ca.ly);
            ab_z[ab] = static_cast<unsigned short>(cb.lz * (la + 1) + ca.lz);
        }
    }
    unsigned short cd_x[kMaxPairCart], cd_y[kMaxPairCart], cd_z[kMaxPairCart];
    for (int ic = 0; ic < nc; ++ic) {
        const auto& cc = cart_component(lc, ic);
        for (int id = 0; id < nd; ++id) {
            const auto& cdv = cart_component(ld, id);
            const int cd = ic * nd + id;
            cd_x[cd] = static_cast<unsigned short>((cdv.lx * (lc + 1) + cc.lx) * ab_stride);
            cd_y[cd] = static_cast<unsigned short>((cdv.ly * (lc + 1) + cc.ly) * ab_stride);
            cd_z[cd] = static_cast<unsigned short>((cdv.lz * (lc + 1) + cc.lz) * ab_stride);
        }
    }

    const DirectRysFrame frame = prepare_direct_frame_global(
        shells[0]->center.data(), shells[1]->center.data(),
        shells[2]->center.data(), shells[3]->center.data());
    auto& bra_prep = direct_rys_bra_buffer();
    auto& ket_prep = direct_rys_ket_buffer();
    prepare_direct_pairs_in_frame(
        frame, bra_pairs.data(), static_cast<int>(bra_pairs.size()), frame.bra_second, bra_prep);
    prepare_direct_pairs_in_frame(
        frame, ket_pairs.data(), static_cast<int>(ket_pairs.size()), frame.ket_second, ket_prep);

    auto& ext_x = direct_rys_axis_x_buffer();
    auto& ext_y = direct_rys_axis_y_buffer();
    auto& ext_z = direct_rys_axis_z_buffer();
    ext_x.resize(ext_axis_size);
    ext_y.resize(ext_axis_size);
    ext_z.resize(ext_axis_size);

    static thread_local std::vector<Simd> slice_buf;
    slice_buf.resize(static_cast<std::size_t>(3 + 3 * nact) * n1d);
    Simd* B_slice[3] = {
        slice_buf.data() + 0 * n1d,
        slice_buf.data() + 1 * n1d,
        slice_buf.data() + 2 * n1d,
    };
    Simd* D1_slice[4][3]{};
    for (int ai = 0; ai < nact; ++ai) {
        for (int ax = 0; ax < 3; ++ax) {
            D1_slice[ai][ax] =
                slice_buf.data() + static_cast<std::size_t>(3 + 3 * ai + ax) * n1d;
        }
    }

    static thread_local std::vector<double> cart_acc;
    cart_acc.assign(static_cast<std::size_t>(3 * nact) * n_cart, 0.0);

    const int nroots = (lsum + 1) / 2 + 1;
    const double omega2 = config.omega * config.omega;
    const Simd one(1.0);
    const Simd zero(0.0);
    const int n_bra = static_cast<int>(bra_prep.size());
    const int n_ket = static_cast<int>(ket_prep.size());

    for (int ibp = 0; ibp < n_bra; ++ibp) {
        const auto& bp = bra_prep[static_cast<std::size_t>(ibp)];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        for (int ikp = 0; ikp < n_ket; ++ikp) {
            const auto& kp = ket_prep[static_cast<std::size_t>(ikp)];
            const double alpha[4] = {bp.ex1, bp.ex2, kp.ex1, kp.ex2};
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            alignas(64) double all_t2[2 * rys::N_RYS_MAX + 4];
            alignas(64) double all_prefW[2 * rys::N_RYS_MAX + 4];
            int total_roots = 0;
            if (has_full) {
                rys::roots_weights(nroots, T, all_t2 + total_roots, all_prefW + total_roots);
                const double fp = config.full_scale * base_pref;
                for (int r = 0; r < nroots; ++r) all_prefW[total_roots + r] *= fp;
                total_roots += nroots;
            }
            if (has_lr) {
                const double theta2 = omega2 / (omega2 + rho);
                rys::roots_weights(nroots, theta2 * T, all_t2 + total_roots, all_prefW + total_roots);
                const double lp = config.erf_scale * std::sqrt(theta2) * base_pref;
                for (int r = 0; r < nroots; ++r) {
                    all_t2[total_roots + r] *= theta2;
                    all_prefW[total_roots + r] *= lp;
                }
                total_roots += nroots;
            }
            const int nbatches = (total_roots + 3) / 4;
            for (int r = total_roots; r < nbatches * 4; ++r) {
                all_t2[r] = 0.0;
                all_prefW[r] = 0.0;
            }

            const Simd v_ex41h(0.5 * ex41);
            const Simd v_k_half_inv(kp.half_inv);
            const Simd v_b10t(bp.zeta * kp.half_inv * ex41);
            const Simd v_bp01t(kp.zeta * bp.half_inv * ex41);
            const Simd v_k_m2x(kp.minus_second[0]);
            const Simd v_k_m2y(kp.minus_second[1]);
            const Simd v_k_m2z(kp.minus_second[2]);
            const Simd v_cx(bp.zeta * pqx * ex41);
            const Simd v_cy(bp.zeta * pqy * ex41);
            const Simd v_cz(bp.zeta * pqz * ex41);
            const Simd v_cpx(kp.zeta * pqx * ex41);
            const Simd v_cpy(kp.zeta * pqy * ex41);
            const Simd v_cpz(kp.zeta * pqz * ex41);

            for (int b = 0; b < nbatches; ++b) {
                const Simd v_tr = load_simd(all_t2 + 4 * b);
                const Simd v_seed = load_simd(all_prefW + 4 * b);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, one,
                    v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[0], frame.AB[0], ext_x.data());
                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, one,
                    v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[1], frame.AB[1], ext_y.data());
                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, v_seed,
                    v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[2], frame.AB[2], ext_z.data());

                const Simd* ext_ptrs[3] = {ext_x.data(), ext_y.data(), ext_z.data()};
                for (int ax = 0; ax < 3; ++ax) {
                    const Simd* __restrict__ ie = ext_ptrs[ax];
                    Simd* __restrict__ bs = B_slice[ax];
                    for (int idx = 0; idx < n1d; ++idx) {
                        bs[idx] = ie[ext_of_base[idx]];
                    }
                    for (int ai = 0; ai < nact; ++ai) {
                        const int c = act_centers[ai];
                        const int step = ext_step[c];
                        const double two_a = 2.0 * alpha[c];
                        const unsigned char* __restrict__ pw = pow_of_base[c];
                        Simd* __restrict__ d1 = D1_slice[ai][ax];
                        for (int idx = 0; idx < n1d; ++idx) {
                            const int e = ext_of_base[idx];
                            const int p = pw[idx];
                            const Simd up = two_a * ie[e + step];
                            d1[idx] = (p > 0) ? (up - static_cast<double>(p) * ie[e - step]) : up;
                        }
                    }
                    (void)zero;
                }

                for (int ab = 0; ab < nAB; ++ab) {
                    const int bx_off = ab_x[ab];
                    const int by_off = ab_y[ab];
                    const int bz_off = ab_z[ab];
                    const Simd* __restrict__ bx_p = B_slice[0] + bx_off;
                    const Simd* __restrict__ by_p = B_slice[1] + by_off;
                    const Simd* __restrict__ bz_p = B_slice[2] + bz_off;
                    const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;

                    int cd = 0;
                    for (; cd + 4 <= nCD; cd += 4) {
                        const auto kx0 = cd_x[cd + 0], ky0 = cd_y[cd + 0], kz0 = cd_z[cd + 0];
                        const auto kx1 = cd_x[cd + 1], ky1 = cd_y[cd + 1], kz1 = cd_z[cd + 1];
                        const auto kx2 = cd_x[cd + 2], ky2 = cd_y[cd + 2], kz2 = cd_z[cd + 2];
                        const auto kx3 = cd_x[cd + 3], ky3 = cd_y[cd + 3], kz3 = cd_z[cd + 3];

                        const Simd yz0 = by_p[ky0] * bz_p[kz0];
                        const Simd yz1 = by_p[ky1] * bz_p[kz1];
                        const Simd yz2 = by_p[ky2] * bz_p[kz2];
                        const Simd yz3 = by_p[ky3] * bz_p[kz3];

                        const Simd xz0 = bx_p[kx0] * bz_p[kz0];
                        const Simd xz1 = bx_p[kx1] * bz_p[kz1];
                        const Simd xz2 = bx_p[kx2] * bz_p[kz2];
                        const Simd xz3 = bx_p[kx3] * bz_p[kz3];

                        const Simd xy0 = bx_p[kx0] * by_p[ky0];
                        const Simd xy1 = bx_p[kx1] * by_p[ky1];
                        const Simd xy2 = bx_p[kx2] * by_p[ky2];
                        const Simd xy3 = bx_p[kx3] * by_p[ky3];

                        for (int ai = 0; ai < nact; ++ai) {
                            const Simd* __restrict__ d1x = D1_slice[ai][0] + bx_off;
                            const Simd* __restrict__ d1y = D1_slice[ai][1] + by_off;
                            const Simd* __restrict__ d1z = D1_slice[ai][2] + bz_off;
                            double* __restrict__ dst_base =
                                cart_acc.data() + static_cast<std::size_t>(3 * ai) * n_cart + row_off + cd;
                            hadd4_simd_add_to_dst(
                                d1x[kx0] * yz0, d1x[kx1] * yz1, d1x[kx2] * yz2, d1x[kx3] * yz3,
                                dst_base);
                            hadd4_simd_add_to_dst(
                                d1y[ky0] * xz0, d1y[ky1] * xz1, d1y[ky2] * xz2, d1y[ky3] * xz3,
                                dst_base + n_cart);
                            hadd4_simd_add_to_dst(
                                d1z[kz0] * xy0, d1z[kz1] * xy1, d1z[kz2] * xy2, d1z[kz3] * xy3,
                                dst_base + 2 * n_cart);
                        }
                    }
                    for (; cd < nCD; ++cd) {
                        const auto kx = cd_x[cd], ky = cd_y[cd], kz = cd_z[cd];
                        const Simd yz = by_p[ky] * bz_p[kz];
                        const Simd xz = bx_p[kx] * bz_p[kz];
                        const Simd xy = bx_p[kx] * by_p[ky];
                        for (int ai = 0; ai < nact; ++ai) {
                            double* __restrict__ dst_base =
                                cart_acc.data() + static_cast<std::size_t>(3 * ai) * n_cart + row_off + cd;
                            dst_base[0] += hsum(D1_slice[ai][0][bx_off + kx] * yz);
                            dst_base[n_cart] += hsum(D1_slice[ai][1][by_off + ky] * xz);
                            dst_base[2 * n_cart] += hsum(D1_slice[ai][2][bz_off + kz] * xy);
                        }
                    }
                }
            }
        }
    }

    for (int ai = 0; ai < nact; ++ai) {
        const int c = act_centers[ai];
        for (int ax = 0; ax < 3; ++ax) {
            double* dst = out[static_cast<std::size_t>(3 * c + ax)];
            if (dst == nullptr) continue;
            apply_global_xl_transform_to_modes(
                l_arr, config.axis_modes, config.prescale,
                cart_acc.data() + static_cast<std::size_t>(3 * ai + ax) * n_cart, dst);
        }
    }
    return true;
}

// 1-pass 4-root SIMD Direct Rys second-derivative (Hessian) evaluator.
bool compute_rys_quartet_deriv2_direct_ordered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::span<const RysPairWork> bra_pairs,
    std::span<const RysPairWork> ket_pairs,
    const std::array<double*, 144>& out)
{
    if (eval_mask == 0) return true;
    const int la = shells[0]->l, lb = shells[1]->l, lc = shells[2]->l, ld = shells[3]->l;
    const std::array<int, 4> l_arr{la, lb, lc, ld};
    std::array<int, 4> l_ext = l_arr;
    int act_centers[4]{};
    int ai_of_center[4] = {-1, -1, -1, -1};
    int nact = 0;
    for (int c = 0; c < 4; ++c) {
        if ((eval_mask & (1u << c)) != 0) {
            ai_of_center[c] = nact;
            act_centers[nact++] = c;
            l_ext[static_cast<std::size_t>(c)] += 2;
        }
    }
    const int max_ext = std::max(std::max(l_ext[0], l_ext[1]), std::max(l_ext[2], l_ext[3]));
    const int lsum = la + lb + lc + ld;
    if (max_ext > rys::L_MAX || lsum + 2 > rys::LSUM_MAX) return false;

    struct BlockSpec {
        int ai;
        int ax_i;
        int aj;
        int ax_j;
        int pair_slot;
        double* out_ptr;
    };
    int pair_slot_table[4][4]{};
    int npair = 0;
    for (int a = 0; a < nact; ++a) {
        for (int b = a + 1; b < nact; ++b) {
            pair_slot_table[a][b] = npair++;
        }
    }
    BlockSpec blocks[78]{};
    int nblocks = 0;
    for (int X = 0; X < 4; ++X) {
        if ((eval_mask & (1u << X)) == 0) continue;
        for (int Y = X; Y < 4; ++Y) {
            if ((eval_mask & (1u << Y)) == 0) continue;
            const bool same = (X == Y);
            const int ai = ai_of_center[X];
            const int aj = ai_of_center[Y];
            const int ps = same ? -1 : pair_slot_table[ai][aj];
            for (int i = 0; i < 3; ++i) {
                for (int j = same ? i : 0; j < 3; ++j) {
                    double* p = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                    if (p == nullptr) continue;
                    blocks[nblocks++] = {ai, i, aj, j, ps, p};
                }
            }
        }
    }

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const std::size_t out_size = dims_size(out_dims);
    const bool has_full = (config.full_scale != 0.0);
    const bool has_lr = (config.erf_scale != 0.0 && config.omega > 0.0);
    if (bra_pairs.empty() || ket_pairs.empty() || (!has_full && !has_lr)) {
        for (int b = 0; b < nblocks; ++b) {
            std::fill(blocks[b].out_ptr, blocks[b].out_ptr + out_size, 0.0);
        }
        return true;
    }

    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const int nAB = na * nb, nCD = nc * nd;
    const std::size_t n_cart = static_cast<std::size_t>(nAB) * nCD;

    const int la_e = l_ext[0], lb_e = l_ext[1], lc_e = l_ext[2], ld_e = l_ext[3];
    const int mmax_e = la_e + lb_e, nmax_e = lc_e + ld_e;
    const std::size_t ext_axis_size =
        static_cast<std::size_t>(nmax_e + 1) * (lc_e + 1) * (mmax_e + 1) * (la_e + 1);
    const int ext_step[4] = {
        1,
        la_e + 1,
        (mmax_e + 1) * (la_e + 1),
        (lc_e + 1) * (mmax_e + 1) * (la_e + 1),
    };

    const int ab_stride = (lb + 1) * (la + 1);
    const int n1d = (ld + 1) * (lc + 1) * ab_stride;
    constexpr int kMax1D = 7 * 7 * 7 * 7;
    int ext_of_base[kMax1D];
    unsigned char pow_of_base[4][kMax1D];
    for (int p3 = 0; p3 <= ld; ++p3) {
        for (int p2 = 0; p2 <= lc; ++p2) {
            for (int p1 = 0; p1 <= lb; ++p1) {
                for (int p0 = 0; p0 <= la; ++p0) {
                    const int idx = ((p3 * (lc + 1) + p2) * (lb + 1) + p1) * (la + 1) + p0;
                    ext_of_base[idx] =
                        p3 * ext_step[3] + p2 * ext_step[2] + p1 * ext_step[1] + p0;
                    pow_of_base[0][idx] = static_cast<unsigned char>(p0);
                    pow_of_base[1][idx] = static_cast<unsigned char>(p1);
                    pow_of_base[2][idx] = static_cast<unsigned char>(p2);
                    pow_of_base[3][idx] = static_cast<unsigned char>(p3);
                }
            }
        }
    }

    constexpr int kMaxPairCart = 28 * 28;
    unsigned short ab_ax[3][kMaxPairCart];
    for (int ia = 0; ia < na; ++ia) {
        const auto& ca = cart_component(la, ia);
        for (int ib = 0; ib < nb; ++ib) {
            const auto& cb = cart_component(lb, ib);
            const int ab = ia * nb + ib;
            ab_ax[0][ab] = static_cast<unsigned short>(cb.lx * (la + 1) + ca.lx);
            ab_ax[1][ab] = static_cast<unsigned short>(cb.ly * (la + 1) + ca.ly);
            ab_ax[2][ab] = static_cast<unsigned short>(cb.lz * (la + 1) + ca.lz);
        }
    }
    unsigned short cd_ax[3][kMaxPairCart];
    for (int ic = 0; ic < nc; ++ic) {
        const auto& cc = cart_component(lc, ic);
        for (int id = 0; id < nd; ++id) {
            const auto& cdv = cart_component(ld, id);
            const int cd = ic * nd + id;
            cd_ax[0][cd] = static_cast<unsigned short>((cdv.lx * (lc + 1) + cc.lx) * ab_stride);
            cd_ax[1][cd] = static_cast<unsigned short>((cdv.ly * (lc + 1) + cc.ly) * ab_stride);
            cd_ax[2][cd] = static_cast<unsigned short>((cdv.lz * (lc + 1) + cc.lz) * ab_stride);
        }
    }

    const DirectRysFrame frame = prepare_direct_frame_global(
        shells[0]->center.data(), shells[1]->center.data(),
        shells[2]->center.data(), shells[3]->center.data());
    auto& bra_prep = direct_rys_bra_buffer();
    auto& ket_prep = direct_rys_ket_buffer();
    prepare_direct_pairs_in_frame(
        frame, bra_pairs.data(), static_cast<int>(bra_pairs.size()), frame.bra_second, bra_prep);
    prepare_direct_pairs_in_frame(
        frame, ket_pairs.data(), static_cast<int>(ket_pairs.size()), frame.ket_second, ket_prep);

    auto& ext_x = direct_rys_axis_x_buffer();
    auto& ext_y = direct_rys_axis_y_buffer();
    auto& ext_z = direct_rys_axis_z_buffer();
    ext_x.resize(ext_axis_size);
    ext_y.resize(ext_axis_size);
    ext_z.resize(ext_axis_size);

    const int n_slices = 3 + 3 * nact + 3 * nact + 3 * npair;
    static thread_local std::vector<Simd> slice_buf;
    slice_buf.resize(static_cast<std::size_t>(n_slices) * n1d);
    int sl_cur = 0;
    Simd* B_slice[3]{};
    for (int ax = 0; ax < 3; ++ax) B_slice[ax] = slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
    Simd* D1_slice[4][3]{};
    for (int ai = 0; ai < nact; ++ai) {
        for (int ax = 0; ax < 3; ++ax) {
            D1_slice[ai][ax] = slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
        }
    }
    Simd* D2_same_slice[4][3]{};
    for (int ai = 0; ai < nact; ++ai) {
        for (int ax = 0; ax < 3; ++ax) {
            D2_same_slice[ai][ax] = slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
        }
    }
    Simd* D2_pair_slice[6][3]{};
    for (int ps = 0; ps < npair; ++ps) {
        for (int ax = 0; ax < 3; ++ax) {
            D2_pair_slice[ps][ax] = slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
        }
    }

    static thread_local std::vector<double> cart_acc;
    cart_acc.assign(static_cast<std::size_t>(nblocks) * n_cart, 0.0);

    const int nroots = (lsum + 2) / 2 + 1;
    const double omega2 = config.omega * config.omega;
    const Simd one(1.0);
    const int n_bra = static_cast<int>(bra_prep.size());
    const int n_ket = static_cast<int>(ket_prep.size());

    for (int ibp = 0; ibp < n_bra; ++ibp) {
        const auto& bp = bra_prep[static_cast<std::size_t>(ibp)];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        for (int ikp = 0; ikp < n_ket; ++ikp) {
            const auto& kp = ket_prep[static_cast<std::size_t>(ikp)];
            const double alpha[4] = {bp.ex1, bp.ex2, kp.ex1, kp.ex2};
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            alignas(64) double all_t2[2 * rys::N_RYS_MAX + 4];
            alignas(64) double all_prefW[2 * rys::N_RYS_MAX + 4];
            int total_roots = 0;
            if (has_full) {
                rys::roots_weights(nroots, T, all_t2 + total_roots, all_prefW + total_roots);
                const double fp = config.full_scale * base_pref;
                for (int r = 0; r < nroots; ++r) all_prefW[total_roots + r] *= fp;
                total_roots += nroots;
            }
            if (has_lr) {
                const double theta2 = omega2 / (omega2 + rho);
                rys::roots_weights(nroots, theta2 * T, all_t2 + total_roots, all_prefW + total_roots);
                const double lp = config.erf_scale * std::sqrt(theta2) * base_pref;
                for (int r = 0; r < nroots; ++r) {
                    all_t2[total_roots + r] *= theta2;
                    all_prefW[total_roots + r] *= lp;
                }
                total_roots += nroots;
            }
            const int nbatches = (total_roots + 3) / 4;
            for (int r = total_roots; r < nbatches * 4; ++r) {
                all_t2[r] = 0.0;
                all_prefW[r] = 0.0;
            }

            const Simd v_ex41h(0.5 * ex41);
            const Simd v_k_half_inv(kp.half_inv);
            const Simd v_b10t(bp.zeta * kp.half_inv * ex41);
            const Simd v_bp01t(kp.zeta * bp.half_inv * ex41);
            const Simd v_k_m2x(kp.minus_second[0]);
            const Simd v_k_m2y(kp.minus_second[1]);
            const Simd v_k_m2z(kp.minus_second[2]);
            const Simd v_cx(bp.zeta * pqx * ex41);
            const Simd v_cy(bp.zeta * pqy * ex41);
            const Simd v_cz(bp.zeta * pqz * ex41);
            const Simd v_cpx(kp.zeta * pqx * ex41);
            const Simd v_cpy(kp.zeta * pqy * ex41);
            const Simd v_cpz(kp.zeta * pqz * ex41);

            for (int b = 0; b < nbatches; ++b) {
                const Simd v_tr = load_simd(all_t2 + 4 * b);
                const Simd v_seed = load_simd(all_prefW + 4 * b);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, one,
                    v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[0], frame.AB[0], ext_x.data());
                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, one,
                    v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[1], frame.AB[1], ext_y.data());
                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, v_seed,
                    v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[2], frame.AB[2], ext_z.data());

                const Simd* ext_ptrs[3] = {ext_x.data(), ext_y.data(), ext_z.data()};
                for (int ax = 0; ax < 3; ++ax) {
                    const Simd* __restrict__ ie = ext_ptrs[ax];
                    Simd* __restrict__ bs = B_slice[ax];
                    for (int idx = 0; idx < n1d; ++idx) {
                        bs[idx] = ie[ext_of_base[idx]];
                    }
                    for (int ai = 0; ai < nact; ++ai) {
                        const int c = act_centers[ai];
                        const int step = ext_step[c];
                        const double a_c = alpha[c];
                        const double two_a = 2.0 * a_c;
                        const double four_a2 = 4.0 * a_c * a_c;
                        const unsigned char* __restrict__ pw = pow_of_base[c];
                        Simd* __restrict__ d1 = D1_slice[ai][ax];
                        Simd* __restrict__ d2 = D2_same_slice[ai][ax];
                        for (int idx = 0; idx < n1d; ++idx) {
                            const int e = ext_of_base[idx];
                            const int p = pw[idx];
                            const Simd up1 = two_a * ie[e + step];
                            d1[idx] = (p > 0) ? (up1 - static_cast<double>(p) * ie[e - step]) : up1;
                            Simd v2 = four_a2 * ie[e + 2 * step] -
                                      (two_a * static_cast<double>(2 * p + 1)) * ie[e];
                            if (p >= 2) {
                                v2 += static_cast<double>(p * (p - 1)) * ie[e - 2 * step];
                            }
                            d2[idx] = v2;
                        }
                    }
                    int ps = 0;
                    for (int ai = 0; ai < nact; ++ai) {
                        for (int aj = ai + 1; aj < nact; ++aj, ++ps) {
                            const int cX = act_centers[ai];
                            const int cY = act_centers[aj];
                            const int sX = ext_step[cX];
                            const int sY = ext_step[cY];
                            const double two_aX = 2.0 * alpha[cX];
                            const double two_aY = 2.0 * alpha[cY];
                            const double four_aXY = two_aX * two_aY;
                            const unsigned char* __restrict__ pwX = pow_of_base[cX];
                            const unsigned char* __restrict__ pwY = pow_of_base[cY];
                            Simd* __restrict__ d2p = D2_pair_slice[ps][ax];
                            for (int idx = 0; idx < n1d; ++idx) {
                                const int e = ext_of_base[idx];
                                const int pX = pwX[idx];
                                const int pY = pwY[idx];
                                Simd v = four_aXY * ie[e + sX + sY];
                                if (pY > 0) v -= (two_aX * static_cast<double>(pY)) * ie[e + sX - sY];
                                if (pX > 0) v -= (two_aY * static_cast<double>(pX)) * ie[e - sX + sY];
                                if (pX > 0 && pY > 0) {
                                    v += static_cast<double>(pX * pY) * ie[e - sX - sY];
                                }
                                d2p[idx] = v;
                            }
                        }
                    }
                }

                for (int ab = 0; ab < nAB; ++ab) {
                    const int b_off[3] = {ab_ax[0][ab], ab_ax[1][ab], ab_ax[2][ab]};
                    const Simd* __restrict__ bx_p = B_slice[0] + b_off[0];
                    const Simd* __restrict__ by_p = B_slice[1] + b_off[1];
                    const Simd* __restrict__ bz_p = B_slice[2] + b_off[2];
                    const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;

                    int cd = 0;
                    for (; cd + 4 <= nCD; cd += 4) {
                        unsigned short k_off[3][4];
                        for (int ax = 0; ax < 3; ++ax) {
                            for (int u = 0; u < 4; ++u) k_off[ax][u] = cd_ax[ax][cd + u];
                        }
                        const Simd bv[3][4] = {
                            {bx_p[k_off[0][0]], bx_p[k_off[0][1]], bx_p[k_off[0][2]], bx_p[k_off[0][3]]},
                            {by_p[k_off[1][0]], by_p[k_off[1][1]], by_p[k_off[1][2]], by_p[k_off[1][3]]},
                            {bz_p[k_off[2][0]], bz_p[k_off[2][1]], bz_p[k_off[2][2]], bz_p[k_off[2][3]]},
                        };
                        const Simd pair_b[3][4] = {
                            {bv[1][0] * bv[2][0], bv[1][1] * bv[2][1], bv[1][2] * bv[2][2], bv[1][3] * bv[2][3]},
                            {bv[0][0] * bv[2][0], bv[0][1] * bv[2][1], bv[0][2] * bv[2][2], bv[0][3] * bv[2][3]},
                            {bv[0][0] * bv[1][0], bv[0][1] * bv[1][1], bv[0][2] * bv[1][2], bv[0][3] * bv[1][3]},
                        };

                        for (int blk = 0; blk < nblocks; ++blk) {
                            const auto& sp = blocks[blk];
                            double* __restrict__ dst =
                                cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off + cd;
                            if (sp.ax_i == sp.ax_j) {
                                const int mu = sp.ax_i;
                                const Simd* __restrict__ d2 =
                                    ((sp.ai == sp.aj) ? D2_same_slice[sp.ai][mu]
                                                      : D2_pair_slice[sp.pair_slot][mu]) + b_off[mu];
                                hadd4_simd_add_to_dst(
                                    d2[k_off[mu][0]] * pair_b[mu][0],
                                    d2[k_off[mu][1]] * pair_b[mu][1],
                                    d2[k_off[mu][2]] * pair_b[mu][2],
                                    d2[k_off[mu][3]] * pair_b[mu][3], dst);
                            } else {
                                const int ax_i = sp.ax_i, ax_j = sp.ax_j;
                                const int ax_o = 3 - ax_i - ax_j;
                                const Simd* __restrict__ d1i = D1_slice[sp.ai][ax_i] + b_off[ax_i];
                                const Simd* __restrict__ d1j = D1_slice[sp.aj][ax_j] + b_off[ax_j];
                                hadd4_simd_add_to_dst(
                                    (d1i[k_off[ax_i][0]] * d1j[k_off[ax_j][0]]) * bv[ax_o][0],
                                    (d1i[k_off[ax_i][1]] * d1j[k_off[ax_j][1]]) * bv[ax_o][1],
                                    (d1i[k_off[ax_i][2]] * d1j[k_off[ax_j][2]]) * bv[ax_o][2],
                                    (d1i[k_off[ax_i][3]] * d1j[k_off[ax_j][3]]) * bv[ax_o][3], dst);
                            }
                        }
                    }
                    for (; cd < nCD; ++cd) {
                        const unsigned short k_off[3] = {cd_ax[0][cd], cd_ax[1][cd], cd_ax[2][cd]};
                        const Simd bv[3] = {bx_p[k_off[0]], by_p[k_off[1]], bz_p[k_off[2]]};
                        const Simd pair_b[3] = {bv[1] * bv[2], bv[0] * bv[2], bv[0] * bv[1]};
                        for (int blk = 0; blk < nblocks; ++blk) {
                            const auto& sp = blocks[blk];
                            double* __restrict__ dst =
                                cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off + cd;
                            if (sp.ax_i == sp.ax_j) {
                                const int mu = sp.ax_i;
                                const Simd* __restrict__ d2 =
                                    ((sp.ai == sp.aj) ? D2_same_slice[sp.ai][mu]
                                                      : D2_pair_slice[sp.pair_slot][mu]) + b_off[mu];
                                *dst += hsum(d2[k_off[mu]] * pair_b[mu]);
                            } else {
                                const int ax_i = sp.ax_i, ax_j = sp.ax_j;
                                const int ax_o = 3 - ax_i - ax_j;
                                *dst += hsum(
                                    (D1_slice[sp.ai][ax_i][b_off[ax_i] + k_off[ax_i]] *
                                     D1_slice[sp.aj][ax_j][b_off[ax_j] + k_off[ax_j]]) * bv[ax_o]);
                            }
                        }
                    }
                }
            }
        }
    }

    for (int blk = 0; blk < nblocks; ++blk) {
        apply_global_xl_transform_to_modes(
            l_arr, config.axis_modes, config.prescale,
            cart_acc.data() + static_cast<std::size_t>(blk) * n_cart,
            blocks[blk].out_ptr);
    }
    return true;
}

bool compute_rys_quartet_deriv1_direct(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, 12>& out)
{
    if (eval_mask == 0) return true;
    int l_ext[4];
    for (int c = 0; c < 4; ++c) {
        l_ext[c] = shells[static_cast<std::size_t>(c)]->l +
                   (((eval_mask & (1u << c)) != 0) ? 1 : 0);
    }
    const bool swap_ab =
        (l_ext[0] > l_ext[1]) || (l_ext[0] == l_ext[1] && shells[0]->l > shells[1]->l);
    const bool swap_cd =
        (l_ext[2] > l_ext[3]) || (l_ext[2] == l_ext[3] && shells[2]->l > shells[3]->l);
    const std::array<int, 4> pos{
        swap_ab ? 1 : 0, swap_ab ? 0 : 1, swap_cd ? 3 : 2, swap_cd ? 2 : 3};

    const std::array<const md_eri::Shell*, 4> ord_shells{
        shells[static_cast<std::size_t>(pos[0])],
        shells[static_cast<std::size_t>(pos[1])],
        shells[static_cast<std::size_t>(pos[2])],
        shells[static_cast<std::size_t>(pos[3])],
    };
    rys_pool_cache().begin();
    const auto bra_pairs = rys_pool(*ord_shells[0], *ord_shells[1], config.precision);
    const auto ket_pairs = rys_pool(*ord_shells[2], *ord_shells[3], config.precision);
    if (bra_pairs.size() * ket_pairs.size() > k4_limit) return false;

    if (!swap_ab && !swap_cd) {
        return compute_rys_quartet_deriv1_direct_ordered(
            config, shells, eval_mask, bra_pairs, ket_pairs, out);
    }

    QuartetConfig ord_cfg = config;
    unsigned ord_mask = 0;
    for (int k = 0; k < 4; ++k) {
        const int p = pos[static_cast<std::size_t>(k)];
        ord_cfg.axis_modes[static_cast<std::size_t>(k)] =
            config.axis_modes[static_cast<std::size_t>(p)];
        if ((eval_mask & (1u << p)) != 0) ord_mask |= (1u << k);
    }
    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const auto ord_dims = quartet_output_dims(ord_shells, ord_cfg.axis_modes);
    const std::size_t out_size = dims_size(out_dims);

    static thread_local std::vector<double> ord_buf;
    ord_buf.resize(12 * out_size);
    std::array<double*, 12> ord_out{};
    for (int k = 0; k < 4; ++k) {
        if ((ord_mask & (1u << k)) == 0) continue;
        const int p = pos[static_cast<std::size_t>(k)];
        for (int ax = 0; ax < 3; ++ax) {
            if (out[static_cast<std::size_t>(3 * p + ax)] != nullptr) {
                ord_out[static_cast<std::size_t>(3 * k + ax)] =
                    ord_buf.data() + static_cast<std::size_t>(3 * k + ax) * out_size;
            }
        }
    }
    if (!compute_rys_quartet_deriv1_direct_ordered(
            ord_cfg, ord_shells, ord_mask, bra_pairs, ket_pairs, ord_out)) {
        return false;
    }
    for (int k = 0; k < 4; ++k) {
        if ((ord_mask & (1u << k)) == 0) continue;
        const int p = pos[static_cast<std::size_t>(k)];
        for (int ax = 0; ax < 3; ++ax) {
            double* dst = out[static_cast<std::size_t>(3 * p + ax)];
            const double* src = ord_out[static_cast<std::size_t>(3 * k + ax)];
            if (dst != nullptr && src != nullptr) {
                reorder_from_pos_dims(pos, out_dims, ord_dims, src, dst);
            }
        }
    }
    return true;
}

bool compute_rys_quartet_deriv2_direct(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, 144>& out)
{
    if (eval_mask == 0) return true;
    int l_ext[4];
    for (int c = 0; c < 4; ++c) {
        l_ext[c] = shells[static_cast<std::size_t>(c)]->l +
                   (((eval_mask & (1u << c)) != 0) ? 2 : 0);
    }
    const bool swap_ab =
        (l_ext[0] > l_ext[1]) || (l_ext[0] == l_ext[1] && shells[0]->l > shells[1]->l);
    const bool swap_cd =
        (l_ext[2] > l_ext[3]) || (l_ext[2] == l_ext[3] && shells[2]->l > shells[3]->l);
    const std::array<int, 4> pos{
        swap_ab ? 1 : 0, swap_ab ? 0 : 1, swap_cd ? 3 : 2, swap_cd ? 2 : 3};

    const std::array<const md_eri::Shell*, 4> ord_shells{
        shells[static_cast<std::size_t>(pos[0])],
        shells[static_cast<std::size_t>(pos[1])],
        shells[static_cast<std::size_t>(pos[2])],
        shells[static_cast<std::size_t>(pos[3])],
    };
    rys_pool_cache().begin();
    const auto bra_pairs = rys_pool(*ord_shells[0], *ord_shells[1], config.precision);
    const auto ket_pairs = rys_pool(*ord_shells[2], *ord_shells[3], config.precision);
    if (bra_pairs.size() * ket_pairs.size() > k4_limit) return false;

    if (!swap_ab && !swap_cd) {
        return compute_rys_quartet_deriv2_direct_ordered(
            config, shells, eval_mask, bra_pairs, ket_pairs, out);
    }

    int slot_of_in[4]{};
    QuartetConfig ord_cfg = config;
    unsigned ord_mask = 0;
    for (int k = 0; k < 4; ++k) {
        const int p = pos[static_cast<std::size_t>(k)];
        slot_of_in[p] = k;
        ord_cfg.axis_modes[static_cast<std::size_t>(k)] =
            config.axis_modes[static_cast<std::size_t>(p)];
        if ((eval_mask & (1u << p)) != 0) ord_mask |= (1u << k);
    }
    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const auto ord_dims = quartet_output_dims(ord_shells, ord_cfg.axis_modes);
    const std::size_t out_size = dims_size(out_dims);

    struct MapPair {
        const double* src;
        double* dst;
    };
    MapPair maps[78]{};
    int nmaps = 0;
    static thread_local std::vector<double> ord_buf;
    ord_buf.resize(78 * out_size);
    std::array<double*, 144> ord_out{};

    for (int X = 0; X < 4; ++X) {
        if ((eval_mask & (1u << X)) == 0) continue;
        for (int Y = X; Y < 4; ++Y) {
            if ((eval_mask & (1u << Y)) == 0) continue;
            const bool same = (X == Y);
            for (int i = 0; i < 3; ++i) {
                for (int j = same ? i : 0; j < 3; ++j) {
                    double* dst = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                    if (dst == nullptr) continue;
                    int po = 3 * slot_of_in[X] + i;
                    int qo = 3 * slot_of_in[Y] + j;
                    if (po > qo) std::swap(po, qo);
                    double* buf = ord_buf.data() + static_cast<std::size_t>(nmaps) * out_size;
                    ord_out[static_cast<std::size_t>(po * 12 + qo)] = buf;
                    maps[nmaps++] = {buf, dst};
                }
            }
        }
    }
    if (!compute_rys_quartet_deriv2_direct_ordered(
            ord_cfg, ord_shells, ord_mask, bra_pairs, ket_pairs, ord_out)) {
        return false;
    }
    for (int m = 0; m < nmaps; ++m) {
        reorder_from_pos_dims(pos, out_dims, ord_dims, maps[m].src, maps[m].dst);
    }
    return true;
}

}  // namespace

void compute_cartesian_quartet_deriv1(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned center_mask,
    const std::array<double*, 12>& out)
{
    for (int center = 0; center < 4; ++center) {
        if ((center_mask & (1u << center)) == 0) continue;
        const md_eri::Shell& shell = *shells[static_cast<std::size_t>(center)];
        if (shell.l + 1 > kGeneralMaxL) {
            throw std::length_error(
                "gtoint: ERI derivative of angular momentum " + std::to_string(shell.l) +
                " requires l+1 support beyond the engine limit " +
                std::to_string(kGeneralMaxL));
        }
    }

    if (is_unit_shell(*shells[1]) && is_unit_shell(*shells[3]) &&
        !is_unit_shell(*shells[0]) && !is_unit_shell(*shells[2]) &&
        (center_mask & 0b1010u) == 0u) {
        Df2cShiftBlock blocks[6]{};
        int nb = 0;
        for (int c : {0, 2}) {
            if ((center_mask & (1u << c)) == 0) continue;
            const double sgn = (c == 0 ? 1.0 : -1.0) * config.prescale;
            for (int ax = 0; ax < 3; ++ax) {
                double* dst = out[static_cast<std::size_t>(3 * c + ax)];
                if (dst == nullptr) continue;
                blocks[nb++] = {ax == 0 ? 1 : 0, ax == 1 ? 1 : 0, ax == 2 ? 1 : 0, sgn, dst};
            }
        }
        compute_df_2center_blocks(config, *shells[0], *shells[2], 1, blocks, nb);
        return;
    }

    unsigned remaining_mask = center_mask;
    if (!config.rys_hrr_only && config.kernel == nullptr && remaining_mask != 0) {
        const std::array<int, 4> base_l{
            shells[0]->l, shells[1]->l, shells[2]->l, shells[3]->l};
        unsigned non_phmd_mask = 0;
        for (int c = 0; c < 4; ++c) {
            if ((remaining_mask & (1u << c)) == 0) continue;
            auto lr = base_l;
            lr[static_cast<std::size_t>(c)] += 1;
            bool ok = use_phmd_quartet(config, lr);
            if (ok && base_l[static_cast<std::size_t>(c)] > 0) {
                auto ll = base_l;
                ll[static_cast<std::size_t>(c)] -= 1;
                ok = use_phmd_quartet(config, ll);
            }
            if (!ok) non_phmd_mask |= (1u << c);
        }
        if (non_phmd_mask != 0) {
            if (compute_rys_quartet_deriv1_direct(
                    config, shells, remaining_mask, 16u, out)) {
                return;
            }
            if (compute_rys_quartet_deriv1_direct(
                    config, shells, non_phmd_mask, 1024u, out)) {
                remaining_mask &= ~non_phmd_mask;
                if (remaining_mask == 0) return;
            }
        }
    }

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    static thread_local std::array<std::vector<double>, 2> shifted;
    static thread_local std::array<md_eri::Shell, 2> shifted_shell;
    static thread_local std::array<std::vector<double>, 3> work_deriv;

    // The raised / lowered shells are axis independent, so each of them is
    // evaluated once (with the 3 undifferentiated axes already transformed to
    // their final `axis_modes`) and folded into x, y and z.
    for (int center = 0; center < 4; ++center) {
        if ((remaining_mask & (1u << center)) == 0) continue;
        const auto c_idx = static_cast<std::size_t>(center);
        const md_eri::Shell& shell = *shells[c_idx];

        QuartetConfig sub_cfg = config;
        sub_cfg.prescale = 1.0;
        sub_cfg.axis_modes[c_idx] = ShellAxisMode::uniform_cartesian;

        auto work_dims = out_dims;
        work_dims[c_idx] = ncart(shell.l);
        const std::size_t work_size = dims_size(work_dims);
        const ShellAxisMode center_mode = config.axis_modes[c_idx];
        const bool direct_out =
            (center_mode == ShellAxisMode::uniform_cartesian && config.prescale == 1.0);

        std::array<double*, 3> dst_axes{};
        for (int axis = 0; axis < 3; ++axis) {
            if (direct_out) {
                dst_axes[static_cast<std::size_t>(axis)] =
                    out[static_cast<std::size_t>(3 * center + axis)];
                std::fill(dst_axes[static_cast<std::size_t>(axis)],
                          dst_axes[static_cast<std::size_t>(axis)] + work_size, 0.0);
            } else {
                work_deriv[static_cast<std::size_t>(axis)].assign(work_size, 0.0);
                dst_axes[static_cast<std::size_t>(axis)] =
                    work_deriv[static_cast<std::size_t>(axis)].data();
            }
        }

        const int nvariant = (shell.l == 0) ? 1 : 2;  // no lowered s shell
        for (int variant = 0; variant < nvariant; ++variant) {
            make_shifted_shell(shell, variant, shifted_shell[static_cast<std::size_t>(variant)]);
        }
        const bool batched =
            nvariant == 2 &&
            compute_phmd_raised_lowered(sub_cfg, shells, center, shifted_shell[0],
                                        shifted_shell[1], shifted[0], shifted[1]);
        for (int variant = 0; variant < nvariant; ++variant) {
            const auto v = static_cast<std::size_t>(variant);
            auto shifted_shells = shells;
            shifted_shells[c_idx] = &shifted_shell[v];
            if (!batched) compute_shifted_quartet(sub_cfg, shifted_shells, shifted[v]);
            const auto shifted_dims = quartet_output_dims(shifted_shells, sub_cfg.axis_modes);
            for (int axis = 0; axis < 3; ++axis) {
                const auto* term = shift_term(fold_tables(shell.l, axis), variant);
                if (term == nullptr) continue;
                accumulate_folded_shifted_components(
                    dst_axes[static_cast<std::size_t>(axis)], work_dims,
                    shifted[v].data(), shifted_dims, center, *term);
            }
        }

        if (!direct_out) {
            int outer = 1, inner = 1;
            for (int a = 0; a < center; ++a) outer *= out_dims[static_cast<std::size_t>(a)];
            for (int a = center + 1; a < 4; ++a) inner *= out_dims[static_cast<std::size_t>(a)];
            for (int axis = 0; axis < 3; ++axis) {
                transform_uniform_cart_single_axis(
                    dst_axes[static_cast<std::size_t>(axis)],
                    out[static_cast<std::size_t>(3 * center + axis)],
                    outer, shell.l, inner, center_mode, config.prescale);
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
    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    static thread_local std::array<std::vector<double>, 2> shifted;
    static thread_local std::vector<double> mixed;
    static thread_local std::array<std::vector<double>, 9> work_blocks;
    static thread_local std::vector<double> mid_block;
    // first_shell[c][v]: shell c raised (v = 0) / lowered (v = 1)
    static thread_local std::array<std::array<md_eri::Shell, 2>, 4> first_shell;
    // second shift (raised / lowered) of a first-shifted shell, same centre
    static thread_local std::array<md_eri::Shell, 2> second_shell;

    for (int center = 0; center < 4; ++center) {
        if ((center_mask & (1u << center)) == 0) continue;
        const md_eri::Shell& shell = *shells[static_cast<std::size_t>(center)];
        if (shell.l + 2 > kGeneralMaxL) {
            throw std::length_error(
                "gtoint: ERI second derivative of angular momentum " +
                std::to_string(shell.l) + " requires l+2 support beyond the engine limit " +
                std::to_string(kGeneralMaxL));
        }
    }

    if (is_unit_shell(*shells[1]) && is_unit_shell(*shells[3]) &&
        !is_unit_shell(*shells[0]) && !is_unit_shell(*shells[2]) &&
        (center_mask & 0b1010u) == 0u) {
        Df2cShiftBlock blocks[21]{};
        int nb = 0;
        for (int X : {0, 2}) {
            if ((center_mask & (1u << X)) == 0) continue;
            for (int Y : {0, 2}) {
                if (Y < X || (center_mask & (1u << Y)) == 0) continue;
                const bool same = (X == Y);
                const double sgn = (same ? 1.0 : -1.0) * config.prescale;
                for (int i = 0; i < 3; ++i) {
                    for (int j = same ? i : 0; j < 3; ++j) {
                        double* dst = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                        if (dst == nullptr) continue;
                        blocks[nb++] = {
                            (i == 0 ? 1 : 0) + (j == 0 ? 1 : 0),
                            (i == 1 ? 1 : 0) + (j == 1 ? 1 : 0),
                            (i == 2 ? 1 : 0) + (j == 2 ? 1 : 0),
                            sgn, dst};
                    }
                }
            }
        }
        compute_df_2center_blocks(config, *shells[0], *shells[2], 2, blocks, nb);
        return;
    }

    if (!config.rys_hrr_only && config.kernel == nullptr && center_mask != 0) {
        const std::array<int, 4> base_l{
            shells[0]->l, shells[1]->l, shells[2]->l, shells[3]->l};
        bool any_non_phmd = false;
        bool all_non_phmd = true;
        for (int X = 0; X < 4; ++X) {
            if ((center_mask & (1u << X)) == 0) continue;
            for (int Y = X; Y < 4; ++Y) {
                if ((center_mask & (1u << Y)) == 0) continue;
                auto lrr = base_l;
                lrr[static_cast<std::size_t>(X)] += 1;
                lrr[static_cast<std::size_t>(Y)] += 1;
                if (!use_phmd_quartet(config, lrr)) {
                    any_non_phmd = true;
                } else {
                    all_non_phmd = false;
                }
            }
        }
        if (any_non_phmd) {
            const std::size_t k4_limit = all_non_phmd ? 64u : 16u;
            if (compute_rys_quartet_deriv2_direct(
                    config, shells, center_mask, k4_limit, out)) {
                return;
            }
        }
    }

    for (int center = 0; center < 4; ++center) {
        if ((center_mask & (1u << center)) == 0) continue;
        const md_eri::Shell& shell = *shells[static_cast<std::size_t>(center)];
        for (int v = 0; v < 2; ++v) {
            if (v == 1 && shell.l == 0) continue;
            make_shifted_shell(shell, v, first_shell[static_cast<std::size_t>(center)][static_cast<std::size_t>(v)]);
        }
    }

    // First shift at X (axis i), then shift the resulting quartet at Y
    // (axis j).  Undifferentiated axes are transformed directly to `axis_modes`
    // inside the shifted quartet evaluations, and only X (and Y when Y != X)
    // are converted after folding.
    for (int X = 0; X < 4; ++X) {
        if ((center_mask & (1u << X)) == 0) continue;
        const auto Xs = static_cast<std::size_t>(X);
        const int lX = shells[Xs]->l;
        const ShellAxisMode modeX = config.axis_modes[Xs];
        for (int Y = X; Y < 4; ++Y) {
            if ((center_mask & (1u << Y)) == 0) continue;
            const auto Ys = static_cast<std::size_t>(Y);
            const bool same = (X == Y);
            const int lY_orig = shells[Ys]->l;
            const ShellAxisMode modeY = config.axis_modes[Ys];

            QuartetConfig sub_cfg = config;
            sub_cfg.prescale = 1.0;
            sub_cfg.axis_modes[Xs] = ShellAxisMode::uniform_cartesian;
            sub_cfg.axis_modes[Ys] = ShellAxisMode::uniform_cartesian;

            auto work_dims = out_dims;
            work_dims[Xs] = ncart(lX);
            work_dims[Ys] = ncart(lY_orig);
            const std::size_t work_size = dims_size(work_dims);

            const bool need_X = (modeX != ShellAxisMode::uniform_cartesian);
            const bool need_Y = (!same && modeY != ShellAxisMode::uniform_cartesian);
            const bool direct_out = (!need_X && !need_Y && config.prescale == 1.0);

            std::array<double*, 9> block_dst{};
            for (int i = 0; i < 3; ++i) {
                for (int j = same ? i : 0; j < 3; ++j) {
                    const auto b = static_cast<std::size_t>(i * 3 + j);
                    if (direct_out) {
                        double* d = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                        std::fill(d, d + work_size, 0.0);
                        block_dst[b] = d;
                    } else {
                        work_blocks[b].assign(work_size, 0.0);
                        block_dst[b] = work_blocks[b].data();
                    }
                }
            }

            bool mixed_ready = false;
            for (int v1 = 0; v1 < 2; ++v1) {
                if (v1 == 1 && lX == 0) continue;
                const md_eri::Shell& xsh =
                    first_shell[Xs][static_cast<std::size_t>(v1)];
                auto first_shells = shells;
                first_shells[Xs] = &xsh;
                const int lY = same ? xsh.l : lY_orig;

                std::array<const md_eri::Shell*, 2> ysh{nullptr, nullptr};
                for (int v2 = 0; v2 < 2; ++v2) {
                    if (v2 == 1 && lY == 0) continue;
                    const auto v = static_cast<std::size_t>(v2);
                    if (same) {
                        make_shifted_shell(xsh, v2, second_shell[v]);
                        ysh[v] = &second_shell[v];
                    } else {
                        ysh[v] = &first_shell[Ys][v];
                    }
                }
                std::array<const std::vector<double>*, 2> values{nullptr, nullptr};
                std::array<bool, 2> need{ysh[0] != nullptr, ysh[1] != nullptr};
                if (same && v1 == 1 && mixed_ready && need[0]) {
                    values[0] = &mixed;
                    need[0] = false;
                }
                if (need[0] && need[1] &&
                    compute_phmd_raised_lowered(sub_cfg, first_shells, Y, *ysh[0], *ysh[1],
                                                shifted[0], shifted[1])) {
                    values = {&shifted[0], &shifted[1]};
                } else {
                    for (std::size_t v = 0; v < 2; ++v) {
                        if (!need[v]) continue;
                        auto final_shells = first_shells;
                        final_shells[Ys] = ysh[v];
                        compute_shifted_quartet(sub_cfg, final_shells, shifted[v]);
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
                    final_shells[Ys] = ysh[static_cast<std::size_t>(v2)];
                    const auto shifted_dims = quartet_output_dims(final_shells, sub_cfg.axis_modes);
                    const std::vector<double>* const vals = values[static_cast<std::size_t>(v2)];

                    for (int i = 0; i < 3; ++i) {
                        const auto* t1 = shift_term(fold_tables(lX, i), v1);
                        if (t1 == nullptr) continue;
                        for (int j = same ? i : 0; j < 3; ++j) {
                            const auto* t2 = shift_term(fold_tables(lY, j), v2);
                            if (t2 == nullptr) continue;
                            accumulate_second_derivative_term(
                                block_dst[static_cast<std::size_t>(i * 3 + j)], work_dims,
                                vals->data(), shifted_dims,
                                X, *t1, Y, *t2);
                        }
                    }
                }
            }

            if (!direct_out) {
                int outer_X = 1, inner_X = 1;
                for (int a = 0; a < X; ++a) outer_X *= work_dims[static_cast<std::size_t>(a)];
                for (int a = X + 1; a < 4; ++a) inner_X *= work_dims[static_cast<std::size_t>(a)];

                auto mid_dims = work_dims;
                mid_dims[Xs] = out_dims[Xs];
                int outer_Y = 1, inner_Y = 1;
                for (int a = 0; a < Y; ++a) outer_Y *= mid_dims[static_cast<std::size_t>(a)];
                for (int a = Y + 1; a < 4; ++a) inner_Y *= mid_dims[static_cast<std::size_t>(a)];

                if (need_X && need_Y) mid_block.resize(dims_size(mid_dims));

                for (int i = 0; i < 3; ++i) {
                    for (int j = same ? i : 0; j < 3; ++j) {
                        const double* src_b = block_dst[static_cast<std::size_t>(i * 3 + j)];
                        double* final_dst =
                            out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                        if (need_X && need_Y) {
                            transform_uniform_cart_single_axis(
                                src_b, mid_block.data(), outer_X, lX, inner_X, modeX, 1.0);
                            transform_uniform_cart_single_axis(
                                mid_block.data(), final_dst, outer_Y, lY_orig, inner_Y, modeY,
                                config.prescale);
                        } else if (need_X) {
                            transform_uniform_cart_single_axis(
                                src_b, final_dst, outer_X, lX, inner_X, modeX, config.prescale);
                        } else if (need_Y) {
                            transform_uniform_cart_single_axis(
                                src_b, final_dst, outer_Y, lY_orig, inner_Y, modeY,
                                config.prescale);
                        } else {
                            // Only prescale != 1.0
                            for (std::size_t k = 0; k < work_size; ++k) {
                                final_dst[k] = config.prescale * src_b[k];
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace gtoint::engine
