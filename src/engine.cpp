// SPDX-License-Identifier: Apache-2.0
//
// gtoint::Engine: libint2-style front end over the internal integral
// engine (src/engine/).
//
// Pipeline of one compute call:
//   1. libint2 shells -> engine md_eri::Shell (x^l-normalized coefficients
//      passed directly without round-trip renormalization);
//   2. the engine evaluates Cartesian integrals -- two-electron (PH+MD or
//      Rys dispatch, eri_quartet.hpp) or one-electron (McMurchie-Davidson,
//      one_electron.hpp) -- or their first / second derivatives
//      (shift-and-fold) in its per-component normalized Cartesian convention;
//   3. every shell axis is converted to libint2's convention: Cartesian
//      components rescaled to the common x^l normalization, and solid
//      harmonics formed for pure shells;
//   4. shell sets are ordered as libint2 orders geometrical derivatives.

#include "gtoint/engine.h"

#include "engine/eri_quartet.hpp"
#include "engine/md_eri.hpp"
#include "engine/one_electron.hpp"
#include "solid_harmonics.hpp"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <tuple>
#include <typeinfo>
#include <utility>

namespace gtoint {

namespace km = engine::md_eri;

namespace {

// the two-body operators that are 1/r12 with an error-function attenuation:
// evaluated by the optimized kernels, as full / r12 + erf * erf(omega r12) / r12
bool is_coulomb_family(Operator oper)
{
    return oper == Operator::coulomb || oper == Operator::erf_coulomb ||
           oper == Operator::erfc_coulomb || oper == Operator::erfx_coulomb;
}

bool is_1body_operator(Operator oper)
{
    return oper >= Operator::first_1body_oper && oper <= Operator::last_1body_oper;
}

// the operators whose parameters include point charges that are
// differentiated along with the shell centres
bool is_nuclear_family(Operator oper)
{
    return oper == Operator::nuclear || oper == Operator::erf_nuclear ||
           oper == Operator::erfc_nuclear || oper == Operator::erfx_nuclear;
}

bool is_multipole(Operator oper)
{
    return oper == Operator::emultipole1 || oper == Operator::emultipole2 ||
           oper == Operator::emultipole3 || oper == Operator::sphemultipole;
}

// largest order of the Cartesian moments the multipole operator is made of
int multipole_order(Operator oper)
{
    switch (oper) {
    case Operator::emultipole1: return 1;
    case Operator::emultipole2: return 2;
    case Operator::emultipole3: return 3;
    default: return 4;  // sphemultipole
    }
}

unsigned int operator_components(Operator oper)
{
    switch (oper) {
    case Operator::emultipole1: return operator_traits<Operator::emultipole1>::nopers;
    case Operator::emultipole2: return operator_traits<Operator::emultipole2>::nopers;
    case Operator::emultipole3: return operator_traits<Operator::emultipole3>::nopers;
    case Operator::sphemultipole: return operator_traits<Operator::sphemultipole>::nopers;
    case Operator::opVop: return operator_traits<Operator::opVop>::nopers;
    default: return 1;
    }
}

bool is_2body_braket(BraKet b)
{
    return b == BraKet::xx_xx || b == BraKet::xs_xx || b == BraKet::xx_xs ||
           b == BraKet::xs_xs;
}

// Whether the shell at position pos (0, 1 | 2, 3) of a braket stands alone
// on its side, next to a unit shell: the fitting shells of the 3- and
// 2-centre integrals.
bool is_fitting_position(BraKet braket, int pos)
{
    switch (braket) {
    case BraKet::xs_xx: return pos == 0;
    case BraKet::xx_xs: return pos == 2;
    case BraKet::xs_xs: return pos == 0 || pos == 2;
    default: return false;
    }
}

// Largest shell angular momentum for which gtoint computes the integrals:
//   * opVop is built from the integrals of shells raised by one;
//   * a fitting shell of a 3- or 2-centre integral follows max_am_fitting(),
//     one unit above the common limit;
//   * everything else follows the common limits of max_am().
int largest_l(Operator oper, BraKet braket, int deriv_order)
{
    if (oper == Operator::opVop) return GTOINT_MAX_AM - 1;
    const bool fitting = braket == BraKet::xs_xx || braket == BraKet::xx_xs ||
                         braket == BraKet::xs_xs;
    return fitting ? max_am_fitting(deriv_order) : max_am(deriv_order);
}

// libint2's name of the class of integrals ("task"): what client code
// reads from Engine::lmax_exceeded::task_name()
std::string task_name(Operator oper, BraKet braket, int deriv_order)
{
    std::string name;
    switch (oper) {
    case Operator::overlap: name = "overlap"; break;
    case Operator::kinetic: name = "kinetic"; break;
    case Operator::nuclear:
    case Operator::erf_nuclear:
    case Operator::erfc_nuclear:
    case Operator::erfx_nuclear: name = "elecpot"; break;
    case Operator::emultipole1: name = "1emultipole"; break;
    case Operator::emultipole2: name = "2emultipole"; break;
    case Operator::emultipole3: name = "3emultipole"; break;
    case Operator::sphemultipole: name = "sphemultipole"; break;
    case Operator::opVop: name = "opVop"; break;
    default:
        name = braket == BraKet::xs_xs ? "2eri"
             : (braket == BraKet::xs_xx || braket == BraKet::xx_xs) ? "3eri"
                                                                    : "eri";
        break;
    }
    if (deriv_order > 0) name += std::to_string(deriv_order);
    return name;
}

[[noreturn]] void throw_lmax_exceeded(Operator oper, BraKet braket, int deriv_order,
                                      std::size_t largest_supported, std::size_t requested)
{
    // libint2 reports the first unsupported angular momentum as the limit
    throw Engine::lmax_exceeded(task_name(oper, braket, deriv_order).c_str(),
                                largest_supported + 1, requested);
}

// The spherical multipole moments of libint2, N^{+/-}_{l,|m|} of
// J. M. Perez-Jorda and W. Yang, J. Chem. Phys. 104, 8003 (1996), as
// combinations of the Cartesian moments: operator k (orders l = 0..4, and
// m = -l..l within an order) = sum of coef * moment m.
//
// With C_l^m (m >= 0, ~ cos m phi) and S_l^m (m > 0, ~ sin m phi) the real
// regular solid harmonics in Racah's normalization (C_l^0 = z^l on the z
// axis),
//     N^+_{l,m} = (-1)^m C_l^m / sqrt((2 - delta_m0) (l + m)! (l - m)!),
//     N^-_{l,m} = (-1)^m S_l^m / sqrt(2 (l + m)! (l - m)!).
// The rows of cart2pure(l) are these harmonics up to one factor per l, which
// the coefficient of z^l in the m = 0 row fixes.
struct MultipoleTerm {
    int oper;
    int moment;
    double coef;
};

const std::vector<MultipoleTerm>& spherical_multipole_terms()
{
    static const std::vector<MultipoleTerm> terms = [] {
        std::vector<MultipoleTerm> t;
        double factorial[9] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320};
        int oper = 0;
        int first_moment = 0;  // index of the first Cartesian moment of order l
        for (int l = 0; l <= 4; ++l) {
            const int nc = static_cast<int>(ncart(l));
            const auto& C = detail::cart2pure(l);
            // z^l is the last Cartesian function; row l is m = 0
            const double racah = 1.0 / C[static_cast<std::size_t>(l * nc + nc - 1)];
            for (int m = -l; m <= l; ++m, ++oper) {
                const int am = m < 0 ? -m : m;
                const double norm = std::sqrt((m == 0 ? 1.0 : 2.0) * factorial[l + am] *
                                              factorial[l - am]);
                const double scale = (am % 2 == 0 ? 1.0 : -1.0) * racah / norm;
                for (int c = 0; c < nc; ++c) {
                    const double v = C[static_cast<std::size_t>((m + l) * nc + c)];
                    if (v != 0.0) t.push_back({oper, first_moment + c, scale * v});
                }
            }
            first_moment += nc;
        }
        return t;
    }();
    return terms;
}

// which of the four positions hold the unit shell
std::array<bool, 4> unit_positions(BraKet b)
{
    switch (b) {
    case BraKet::xs_xx: return {false, true, false, false};
    case BraKet::xx_xs: return {false, false, false, true};
    case BraKet::xs_xs: return {false, true, false, true};
    default: return {false, false, false, false};
    }
}

void to_engine_shell(const Shell& s, km::Shell& out)
{
    if (s.contr.size() != 1) {
        throw std::invalid_argument(
            "gtoint::Engine: generally contracted shells are not supported "
            "(split them into one contraction per shell)");
    }
    const auto& c = s.contr[0];
    out.l = c.l;
    out.center = s.O;
    out.uid = 0;
    out.uid_shift_depth = 0;
    out.primitives.resize(s.alpha.size());
    for (std::size_t p = 0; p < s.alpha.size(); ++p) {
        out.primitives[p].exponent = s.alpha[p];
        out.primitives[p].coefficient = c.coeff[p];
    }
}

void make_unit_shell(const std::array<double, 3>& center, km::Shell& out)
{
    out.l = 0;
    out.center = center;
    out.uid = 0;
    out.uid_shift_depth = 0;
    out.primitives.resize(1);
    out.primitives[0].exponent = 0.0;
    out.primitives[0].coefficient = 1.0;
}

// Conversion of one shell axis from the engine's Cartesian convention to the
// libint2 output convention, as a sparse operator out[j] += coef * in[k]:
//   Cartesian l >= 2 : out[k] = in[k] / corr[k]   (common x^l normalization)
//                      or the identity for CartesianShellNormalization::uniform,
//                      which is the engine's own convention
//   solid harmonics  : out[m] = sum_k C[m][k] / corr[k] * in[k], the rows in
//                      the order m = -l, ..., l or (Gaussian) 0, 1, -1, ...
//   s, p Cartesian   : identity
struct SparseEntry {
    int out;
    int in;
    double coef;
};

struct AxisOp {
    bool identity = true;
    const SparseEntry* entries = nullptr;
    std::size_t nentries = 0;
    int n_in = 1;
    int n_out = 1;
};

struct AxisTables {
    std::vector<SparseEntry> cart;
    std::vector<SparseEntry> pure;           // m = -l, ..., l
    std::vector<SparseEntry> pure_gaussian;  // m = 0, 1, -1, ..., l, -l
};

const AxisTables& axis_tables(int l)
{
    constexpr int kMaxTableL = engine::kGeneralMaxL;
    static std::array<AxisTables, kMaxTableL + 1> tables;
    static std::array<std::once_flag, kMaxTableL + 1> once;
    std::call_once(once[static_cast<std::size_t>(l)], [l] {
        auto& t = tables[static_cast<std::size_t>(l)];
        const int nc = static_cast<int>(ncart(l));
        const double* corr = engine::cartesian_component_corrections(l);
        for (int c = 0; c < nc; ++c) t.cart.push_back({c, c, 1.0 / corr[c]});
        const auto& C = detail::cart2pure(l);
        const int np = 2 * l + 1;
        for (int row = 0; row < np; ++row) {
            const int m = row - l;
            const int gaussian_row = m == 0 ? 0 : (m > 0 ? 2 * m - 1 : -2 * m);
            for (int c = 0; c < nc; ++c) {
                const double v = C[static_cast<std::size_t>(row * nc + c)];
                if (v == 0.0) continue;
                t.pure.push_back({row, c, v / corr[c]});
                t.pure_gaussian.push_back({gaussian_row, c, v / corr[c]});
            }
        }
    });
    return tables[static_cast<std::size_t>(l)];
}

// How Engine presents the functions of a shell.
struct ShellConvention {
    bool uniform_cartesian = false;  // CartesianShellNormalization::uniform
    bool gaussian_order = false;     // SHGShellOrdering_Gaussian
};

engine::ShellAxisMode to_shell_axis_mode(int l, bool pure, const ShellConvention& convention)
{
    if (l <= 0) return engine::ShellAxisMode::uniform_cartesian;
    if (pure) {
        return convention.gaussian_order ? engine::ShellAxisMode::pure_gaussian
                                         : engine::ShellAxisMode::pure_standard;
    }
    return (l >= 2 && !convention.uniform_cartesian)
               ? engine::ShellAxisMode::xl_cartesian
               : engine::ShellAxisMode::uniform_cartesian;
}

AxisOp make_axis_op(int l, bool pure, const ShellConvention& convention)
{
    AxisOp op;
    op.n_in = static_cast<int>(ncart(l));
    op.n_out = op.n_in;
    if (pure && l >= 1) {
        const auto& tables = axis_tables(l);
        const auto& e = convention.gaussian_order ? tables.pure_gaussian : tables.pure;
        op.identity = false;
        op.entries = e.data();
        op.nentries = e.size();
        op.n_out = 2 * l + 1;
    } else if (l >= 2 && !convention.uniform_cartesian) {
        const auto& e = axis_tables(l).cart;
        op.identity = false;
        op.entries = e.data();
        op.nentries = e.size();
    }
    return op;
}

// dst[o, j, i] = sum_{(j, k, c)} c * src[o, k, i]
void apply_axis(const double* __restrict__ src, double* __restrict__ dst, int outer,
                int inner, const AxisOp& op)
{
    const std::size_t in_block = static_cast<std::size_t>(op.n_in) * inner;
    const std::size_t out_block = static_cast<std::size_t>(op.n_out) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* s = src + static_cast<std::size_t>(o) * in_block;
        double* d = dst + static_cast<std::size_t>(o) * out_block;
        std::fill(d, d + out_block, 0.0);
        for (std::size_t e = 0; e < op.nentries; ++e) {
            const SparseEntry& en = op.entries[e];
            const double c = en.coef;
            const double* sr = s + static_cast<std::size_t>(en.in) * inner;
            double* dr = d + static_cast<std::size_t>(en.out) * inner;
            for (int i = 0; i < inner; ++i) dr[i] += c * sr[i];
        }
    }
}

// Convert one engine Cartesian shell set into the output convention.
void convert_shellset(const std::array<AxisOp, 4>& ops, const double* src,
                      double* dst, double prescale, std::vector<double>& tmp_a,
                      std::vector<double>& tmp_b)
{
    std::array<int, 4> dims{ops[0].n_in, ops[1].n_in, ops[2].n_in, ops[3].n_in};
    int nops = 0;
    for (const auto& op : ops) nops += op.identity ? 0 : 1;
    const double* cur = src;
    int done = 0;
    for (int axis = 0; axis < 4; ++axis) {
        const AxisOp& op = ops[static_cast<std::size_t>(axis)];
        if (op.identity) continue;
        ++done;
        int outer = 1, inner = 1;
        for (int a = 0; a < axis; ++a) outer *= dims[static_cast<std::size_t>(a)];
        for (int a = axis + 1; a < 4; ++a) inner *= dims[static_cast<std::size_t>(a)];
        double* target = dst;
        if (done < nops) {
            auto& buf = (cur == tmp_a.data()) ? tmp_b : tmp_a;
            buf.resize(static_cast<std::size_t>(outer) * op.n_out * inner);
            target = buf.data();
        }
        apply_axis(cur, target, outer, inner, op);
        dims[static_cast<std::size_t>(axis)] = op.n_out;
        cur = target;
    }
    const std::size_t n_out_total =
        static_cast<std::size_t>(dims[0]) * dims[1] * dims[2] * dims[3];
    if (nops == 0) {
        if (prescale == 1.0) {
            std::copy(src, src + n_out_total, dst);
        } else {
            for (std::size_t i = 0; i < n_out_total; ++i) dst[i] = prescale * src[i];
        }
    } else if (prescale != 1.0) {
        for (std::size_t i = 0; i < n_out_total; ++i) dst[i] *= prescale;
    }
}

// Fast arena-backed per-thread cache for ScreeningMethod::Original shell-pair
// estimates when K1 * K2 >= 4 and AB2 > 0.
class OriginalPairScrCache {
public:
    bool lookup(const Shell& s1, const Shell& s2, std::uint64_t key, double& out) const noexcept
    {
        const Slot& sl = slots_[key & (kNumSlots - 1)];
        if (sl.hash != key || sl.idx == kEmpty) return false;
        const Entry& e = entries_[sl.idx];
        if (!same_shell(e.s1, s1) || !same_shell(e.s2, s2)) return false;
        out = e.best;
        return true;
    }

    void insert(const Shell& s1, const Shell& s2, std::uint64_t key, double best)
    {
        if (entries_.size() >= kMaxEntries ||
            prim_arena_.size() + s1.alpha.size() + s2.alpha.size() > kMaxArenaPrims) {
            return;
        }
        if (prim_arena_.empty()) prim_arena_.reserve(kMaxArenaPrims);
        Entry e{};
        e.s1 = store_shell(s1);
        e.s2 = store_shell(s2);
        e.best = best;
        const auto idx = static_cast<std::uint32_t>(entries_.size());
        entries_.push_back(e);
        slots_[key & (kNumSlots - 1)] = {key, idx};
    }

    static std::uint64_t hash_pair(const Shell& s1, const Shell& s2) noexcept
    {
        return hash_one(hash_one(0x9e3779b97f4a7c15ULL, s1), s2) | 1ULL;
    }

private:
    static constexpr std::size_t kNumSlots = 8192;  // direct-mapped 128 KB in L2
    static constexpr std::size_t kMaxEntries = 8192;
    static constexpr std::size_t kMaxArenaPrims = 65536;
    static constexpr std::uint32_t kEmpty = 0xFFFFFFFFu;

    struct Prim {
        double alpha;
        double max_ln_c;
    };
    struct ShellRef {
        std::uint32_t off;
        std::uint32_t n;
        std::array<double, 3> O;
    };
    struct Entry {
        ShellRef s1;
        ShellRef s2;
        double best;
    };
    struct Slot {
        std::uint64_t hash = 0;
        std::uint32_t idx = kEmpty;
    };

    static std::uint64_t double_bits(double x) noexcept
    {
        std::uint64_t b = 0;
        std::memcpy(&b, &x, sizeof(b));
        return b;
    }
    static std::uint64_t mix(std::uint64_t h, std::uint64_t v) noexcept
    {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdULL;
        return h ^ (h >> 33);
    }
    static std::uint64_t hash_one(std::uint64_t h, const Shell& s) noexcept
    {
        for (int k = 0; k < 3; ++k) h = mix(h, double_bits(s.O[static_cast<std::size_t>(k)]));
        const std::size_t n = s.alpha.size();
        h = mix(h, n);
        const bool has_ln = !s.max_ln_coeff.empty();
        for (std::size_t p = 0; p < n; ++p) {
            h = mix(h, double_bits(s.alpha[p]));
            h = mix(h, double_bits(has_ln ? s.max_ln_coeff[p] : 0.0));
        }
        return h;
    }

    ShellRef store_shell(const Shell& s)
    {
        const auto off = static_cast<std::uint32_t>(prim_arena_.size());
        const std::size_t n = s.alpha.size();
        const bool has_ln = !s.max_ln_coeff.empty();
        for (std::size_t p = 0; p < n; ++p) {
            prim_arena_.push_back({s.alpha[p], has_ln ? s.max_ln_coeff[p] : 0.0});
        }
        return {off, static_cast<std::uint32_t>(n), s.O};
    }

    bool same_shell(const ShellRef& r, const Shell& s) const noexcept
    {
        if (r.n != s.alpha.size() || r.O != s.O) return false;
        const Prim* pa = prim_arena_.data() + r.off;
        const bool has_ln = !s.max_ln_coeff.empty();
        for (std::size_t p = 0; p < r.n; ++p) {
            const double c = has_ln ? s.max_ln_coeff[p] : 0.0;
            if (pa[p].alpha != s.alpha[p] || pa[p].max_ln_c != c) return false;
        }
        return true;
    }

    std::array<Slot, kNumSlots> slots_{};
    std::vector<Entry> entries_;
    std::vector<Prim> prim_arena_;
};

// The largest screening estimate (ShellPair's ln_scr) among the primitive
// pairs of two shells.  The Schwarz methods need integrals that an Engine
// does not have at this point: the Conservative bound stands in for them.
double largest_pair_estimate(const Shell& s1, const Shell& s2, ScreeningMethod method,
                             OriginalPairScrCache& scr_cache)
{
    double best = std::numeric_limits<double>::lowest();
    if (method != ScreeningMethod::Original) {
        static thread_local ShellPair pair;
        pair.init(s1, s2, std::numeric_limits<double>::lowest(), ScreeningMethod::Conservative);
        for (const auto& prim : pair.primpairs) best = std::max(best, prim.ln_scr);
        return best;
    }
    const std::size_t n1 = s1.alpha.size();
    const std::size_t n2 = s2.alpha.size();
    if (n1 == 0 || n2 == 0) return best;

    const double dx = s1.O[0] - s2.O[0];
    const double dy = s1.O[1] - s2.O[1];
    const double dz = s1.O[2] - s2.O[2];
    const double AB2 = dx * dx + dy * dy + dz * dz;

    if (n1 == 1 && n2 == 1) {
        const double c1 = s1.max_ln_coeff.empty() ? 0.0 : s1.max_ln_coeff[0];
        const double c2 = s2.max_ln_coeff.empty() ? 0.0 : s2.max_ln_coeff[0];
        if (AB2 == 0.0) return c1 + c2;
        const double a1 = s1.alpha[0], a2 = s2.alpha[0];
        return -a1 * a2 / (a1 + a2) * AB2 + c1 + c2;
    }

    if (AB2 == 0.0) {
        double max1 = s1.max_ln_coeff.empty() ? 0.0 : s1.max_ln_coeff[0];
        for (std::size_t p1 = 1; p1 < s1.max_ln_coeff.size(); ++p1) {
            max1 = std::max(max1, s1.max_ln_coeff[p1]);
        }
        double max2 = s2.max_ln_coeff.empty() ? 0.0 : s2.max_ln_coeff[0];
        for (std::size_t p2 = 1; p2 < s2.max_ln_coeff.size(); ++p2) {
            max2 = std::max(max2, s2.max_ln_coeff[p2]);
        }
        return max1 + max2;
    }

    std::uint64_t hkey = 0;
    if (n1 * n2 >= 4) {
        hkey = OriginalPairScrCache::hash_pair(s1, s2);
        if (scr_cache.lookup(s1, s2, hkey, best)) return best;
    }

    for (std::size_t p1 = 0; p1 < n1; ++p1) {
        const double c1 = s1.max_ln_coeff.empty() ? 0.0 : s1.max_ln_coeff[p1];
        const double a1 = s1.alpha[p1];
        for (std::size_t p2 = 0; p2 < n2; ++p2) {
            const double c2 = s2.max_ln_coeff.empty() ? 0.0 : s2.max_ln_coeff[p2];
            const double a2 = s2.alpha[p2];
            best = std::max(best, -a1 * a2 / (a1 + a2) * AB2 + c1 + c2);
        }
    }
    if (hkey != 0) scr_cache.insert(s1, s2, hkey, best);
    return best;
}

double largest_pair_estimate(const ShellPair& pair)
{
    double best = std::numeric_limits<double>::lowest();
    for (const auto& prim : pair.primpairs) best = std::max(best, prim.ln_scr);
    return best;
}

// Verified collision-free per-thread Shell UID registry + 1024-entry L1 pointer memo.
// Verifies full shell contents (l, O, alpha, coeff, max_ln_coeff) against a flat
// contiguous arena so in-place mutations at the same &Shell address are always detected.
class ShellUidRegistry {
public:
    std::uint32_t get_or_assign(const Shell& s)
    {
        if (s.contr.size() != 1 || s.contr[0].coeff.size() != s.alpha.size()) return 0;
        const auto& c = s.contr[0];
        const std::size_t mslot = static_cast<std::size_t>(
            (reinterpret_cast<std::uintptr_t>(&s) * 11400714819323198485ULL) >> 54);
        Memo& m = memo_[mslot];
        if (m.uid != 0 && m.ptr == &s &&
            same_registered_shell(records_[m.uid - 1], s)) [[likely]] {
            return m.uid;
        }

        std::uint64_t h = 0x9e3779b97f4a7c15ULL;
        h = mix(h, static_cast<std::uint64_t>(c.l));
        for (int k = 0; k < 3; ++k) h = mix(h, bits(s.O[static_cast<std::size_t>(k)]));
        const std::size_t nprim = s.alpha.size();
        const std::size_t nln = s.max_ln_coeff.size();
        h = mix(h, nprim);
        for (std::size_t p = 0; p < nprim; ++p) {
            h = mix(h, bits(s.alpha[p]));
            h = mix(h, bits(c.coeff[p]));
        }
        h = mix(h, nln);
        for (std::size_t p = 0; p < nln; ++p) {
            h = mix(h, bits(s.max_ln_coeff[p]));
        }

        const std::size_t mask = kTableSlots - 1;
        const std::size_t pos = static_cast<std::size_t>(h) & mask;
        for (std::size_t pr = 0; pr < 16; ++pr) {
            const std::size_t idx_slot = (pos + pr) & mask;
            const std::uint32_t uid = table_[idx_slot];
            if (uid == 0) {
                const std::size_t needed = 2 * nprim + nln;
                if (records_.size() >= kMaxShells ||
                    prim_data_.size() + needed > kMaxArenaDoubles) {
                    return 0;
                }
                if (prim_data_.empty()) prim_data_.reserve(8192);
                const auto data_off = static_cast<std::uint32_t>(prim_data_.size());
                prim_data_.insert(prim_data_.end(), s.alpha.begin(), s.alpha.end());
                prim_data_.insert(prim_data_.end(), c.coeff.begin(), c.coeff.end());
                prim_data_.insert(prim_data_.end(), s.max_ln_coeff.begin(), s.max_ln_coeff.end());

                const auto new_uid = static_cast<std::uint32_t>(records_.size() + 1);
                records_.push_back({
                    c.l,
                    data_off,
                    static_cast<std::uint32_t>(nprim),
                    static_cast<std::uint32_t>(nln),
                    s.O,
                });
                table_[idx_slot] = new_uid;
                m = {&s, new_uid};
                return new_uid;
            }
            if (same_registered_shell(records_[uid - 1], s)) {
                m = {&s, uid};
                return uid;
            }
        }
        return 0;
    }

private:
    static constexpr std::size_t kTableSlots = 65536;
    static constexpr std::size_t kMaxShells = 32768;
    static constexpr std::size_t kMaxArenaDoubles = 524288;

    struct Memo {
        const Shell* ptr = nullptr;
        std::uint32_t uid = 0;
    };

    struct Rec {
        int l = 0;
        std::uint32_t data_off = 0;
        std::uint32_t nprim = 0;
        std::uint32_t nln = 0;
        std::array<double, 3> O{};
    };

    static std::uint64_t bits(double x) noexcept
    {
        std::uint64_t b = 0;
        std::memcpy(&b, &x, sizeof(b));
        return b;
    }

    static std::uint64_t mix(std::uint64_t h, std::uint64_t v) noexcept
    {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdULL;
        return h ^ (h >> 33);
    }

    bool same_registered_shell(const Rec& r, const Shell& s) const noexcept
    {
        const auto& c = s.contr[0];
        if (r.l != c.l || r.nprim != s.alpha.size() || r.nln != s.max_ln_coeff.size() ||
            r.O != s.O) {
            return false;
        }
        const double* pa = prim_data_.data() + r.data_off;
        const double* pc = pa + r.nprim;
        const double* pl = pc + r.nprim;
        for (std::size_t p = 0; p < r.nprim; ++p) {
            if (pa[p] != s.alpha[p] || pc[p] != c.coeff[p]) return false;
        }
        for (std::size_t p = 0; p < r.nln; ++p) {
            if (pl[p] != s.max_ln_coeff[p]) return false;
        }
        return true;
    }

    std::array<Memo, 1024> memo_{};
    std::array<std::uint32_t, kTableSlots> table_{};
    std::vector<Rec> records_;
    std::vector<double> prim_data_;
};

struct UidPairScrCache {
    struct Slot {
        std::uint64_t pair_uid = 0;
        double best = 0.0;
    };
    static constexpr std::size_t kSlots = 16384;
    std::array<Slot, kSlots> slots_{};

    bool lookup(std::uint64_t puid, double& out) const noexcept
    {
        const std::size_t idx =
            static_cast<std::size_t>((puid * 11400714819323198485ULL) >> 50);
        const Slot& sl = slots_[idx];
        if (sl.pair_uid != puid) return false;
        out = sl.best;
        return true;
    }

    void insert(std::uint64_t puid, double best) noexcept
    {
        const std::size_t idx =
            static_cast<std::size_t>((puid * 11400714819323198485ULL) >> 50);
        slots_[idx] = {puid, best};
    }
};

struct ThreadScratch {
    ShellUidRegistry uid_reg;
    UidPairScrCache uid_scr_cache;
    std::array<km::Shell, 4> shells;
    std::vector<engine::PointCharge> charges;
    std::vector<double> cart;
    std::vector<double> cart_erf;
    std::vector<double> tmp_a;
    std::vector<double> tmp_b;
    engine::TwoBodyKernel kernel;
    OriginalPairScrCache scr_cache;
};

ThreadScratch& thread_scratch()
{
    static thread_local ThreadScratch scratch;
    return scratch;
}

// Fill the output shell sets of real-centre index `dropped_center` (0..ncenter-1)
// from those of the evaluated centres directly in libint2 output layout (`out_size`).
void fill_output_by_translational_invariance(int deriv_order, int ncenter, int dropped_center,
                                             std::size_t out_size, std::vector<double>& storage)
{
    const int ncoord = 3 * ncenter;
    if (deriv_order == 1) {
        for (int axis = 0; axis < 3; ++axis) {
            double* dst =
                storage.data() + static_cast<std::size_t>(3 * dropped_center + axis) * out_size;
            std::fill(dst, dst + out_size, 0.0);
            for (int c = 0; c < ncenter; ++c) {
                if (c == dropped_center) continue;
                const double* src =
                    storage.data() + static_cast<std::size_t>(3 * c + axis) * out_size;
                for (std::size_t i = 0; i < out_size; ++i) dst[i] -= src[i];
            }
        }
        return;
    }
    // second derivatives: H is symmetric, upper triangle over ncoord = 3 * ncenter
    auto sym_set = [&](int P, int Q) -> double* {
        if (P > Q) std::swap(P, Q);
        const std::size_t idx =
            static_cast<std::size_t>(P * (2 * ncoord - P + 1) / 2 + (Q - P));
        return storage.data() + idx * out_size;
    };
    // H(Xi, Dj) = -sum_{Y != D} H(Xi, Yj)
    for (int cX = 0; cX < ncenter; ++cX) {
        if (cX == dropped_center) continue;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                double* dst = sym_set(3 * cX + i, 3 * dropped_center + j);
                std::fill(dst, dst + out_size, 0.0);
                for (int cY = 0; cY < ncenter; ++cY) {
                    if (cY == dropped_center) continue;
                    const double* src = sym_set(3 * cX + i, 3 * cY + j);
                    for (std::size_t k = 0; k < out_size; ++k) dst[k] -= src[k];
                }
            }
        }
    }
    // H(Di, Dj) = -sum_{X != D} H(Xi, Dj)
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            double* dst = sym_set(3 * dropped_center + i, 3 * dropped_center + j);
            std::fill(dst, dst + out_size, 0.0);
            for (int cX = 0; cX < ncenter; ++cX) {
                if (cX == dropped_center) continue;
                const double* src = sym_set(3 * cX + i, 3 * dropped_center + j);
                for (std::size_t k = 0; k < out_size; ++k) dst[k] -= src[k];
            }
        }
    }
}

}  // namespace

Engine::Engine() = default;
Engine::~Engine() = default;

Engine::Engine(const Engine& other)
    : oper_(other.oper_),
      braket_(other.braket_),
      deriv_order_(other.deriv_order_),
      max_nprim_(other.max_nprim_),
      max_l_(other.max_l_),
      precision_(other.precision_),
      ln_precision_(other.ln_precision_),
      prescale_(other.prescale_),
      screening_method_(other.screening_method_),
      cartesian_normalization_(other.cartesian_normalization_),
      solid_harmonics_ordering_(other.solid_harmonics_ordering_),
      rys_mode_(other.rys_mode_),
      params_kind_(other.params_kind_),
      omega_(other.omega_),
      triple_(other.triple_),
      charges_(other.charges_),
      geminal_(other.geminal_),
      targets_(other.targets_.size(), nullptr)
{
}

Engine::Engine(Engine&& other) noexcept = default;

Engine& Engine::operator=(const Engine& other)
{
    if (this != &other) {
        oper_ = other.oper_;
        braket_ = other.braket_;
        deriv_order_ = other.deriv_order_;
        max_nprim_ = other.max_nprim_;
        max_l_ = other.max_l_;
        precision_ = other.precision_;
        ln_precision_ = other.ln_precision_;
        prescale_ = other.prescale_;
        screening_method_ = other.screening_method_;
        cartesian_normalization_ = other.cartesian_normalization_;
        solid_harmonics_ordering_ = other.solid_harmonics_ordering_;
        rys_mode_ = other.rys_mode_;
        params_kind_ = other.params_kind_;
        omega_ = other.omega_;
        triple_ = other.triple_;
        charges_ = other.charges_;
        geminal_ = other.geminal_;
        storage_.clear();
        targets_.assign(other.targets_.size(), nullptr);
    }
    return *this;
}

Engine& Engine::operator=(Engine&& other) noexcept = default;

void Engine::validate(Operator oper, BraKet braket, int deriv_order, int max_l)
{
    if (oper < Operator::first_oper || oper > Operator::last_oper) {
        throw std::invalid_argument("gtoint::Engine: invalid operator");
    }
    const bool one_body = is_1body_operator(oper);
    if (one_body) {
        if (braket != BraKet::x_x) {
            throw std::invalid_argument(
                "gtoint::Engine: invalid braket for a one-body operator");
        }
    } else if (!is_2body_braket(braket)) {
        throw std::invalid_argument("gtoint::Engine: invalid braket for a two-body operator");
    }
    if (deriv_order < 0 || deriv_order > GTOINT_MAX_DERIV_ORDER) {
        throw std::invalid_argument(
            "gtoint::Engine: deriv_order must be 0, 1 or 2");
    }
    if (oper == Operator::opVop && deriv_order != 0) {
        throw std::invalid_argument(
            "gtoint::Engine: geometrical derivatives of Operator::opVop are not implemented");
    }
    if (max_l < 0) {
        throw std::invalid_argument("gtoint::Engine: max_l must be non-negative");
    }
    const int limit = largest_l(oper, braket, deriv_order);
    if (max_l > limit) {
        throw_lmax_exceeded(oper, braket, deriv_order, static_cast<std::size_t>(limit),
                            static_cast<std::size_t>(max_l));
    }
}

void Engine::finish_construction(bool default_params)
{
    if (oper_ < Operator::first_oper || oper_ > Operator::last_oper) {
        throw std::invalid_argument("gtoint::Engine: invalid operator");
    }
    const BraKet braket =
        braket_ != BraKet::invalid ? braket_
        : is_1body_operator(oper_) ? BraKet::x_x
                                   : BraKet::xx_xx;
    validate(oper_, braket, deriv_order_, max_l_);
    braket_ = braket;
    solid_harmonics_ordering_ = ::gtoint::solid_harmonics_ordering();  // the global setting
    // no parameters given: those of the operator's operator_traits
    if (default_params && params_kind_ == ParamsKind::none) store_default_params();
    check_params(false);
    targets_.assign(nshellsets(), nullptr);
}

void Engine::store_any(const any& params)
{
    using number_charges = std::tuple<scalar_type, point_charges_type>;
    using triple_charges = std::tuple<triple_type, point_charges_type>;
    if (const auto* number = any_cast<scalar_type>(&params)) {
        store(ParamsKind::number, {{*number, 0, 0}}, {}, {});
    } else if (const auto* charges = any_cast<point_charges_type>(&params)) {
        store(ParamsKind::charges, {{0, 0, 0}}, *charges, {});
    } else if (const auto* nc = any_cast<number_charges>(&params)) {
        store(ParamsKind::number_charges, {{std::get<0>(*nc), 0, 0}}, std::get<1>(*nc), {});
    } else if (const auto* tc = any_cast<triple_charges>(&params)) {
        store(ParamsKind::triple_charges, std::get<0>(*tc), std::get<1>(*tc), {});
    } else if (const auto* triple = any_cast<triple_type>(&params)) {
        store(ParamsKind::triple, *triple, {}, {});
    } else if (const auto* geminal = any_cast<ContractedGaussianGeminal>(&params)) {
        store(ParamsKind::geminal, {{0, 0, 0}}, {}, *geminal);
    } else if (params.has_value() &&
               (params.type() == typeid(detail::default_operator_traits::oper_params_type) ||
                params.type() == typeid(empty_pod))) {
        store(ParamsKind::none, {{0, 0, 0}}, {}, {});
    } else {
        store(ParamsKind::other, {{0, 0, 0}}, {}, {});  // an empty `any` included
    }
}

void Engine::store(ParamsKind kind, const triple_type& numbers, point_charges_type charges,
                   ContractedGaussianGeminal geminal)
{
    params_kind_ = kind;
    omega_ = numbers[0];
    triple_ = numbers;
    charges_ = std::move(charges);
    geminal_ = std::move(geminal);
}

// operator_traits<oper_>::default_params()
void Engine::store_default_params()
{
    switch (oper_) {
    case Operator::nuclear:
    case Operator::opVop:
        store(ParamsKind::charges, {{0, 0, 0}}, {}, {});
        break;
    case Operator::erf_nuclear:
    case Operator::erfc_nuclear:
        store(ParamsKind::number_charges, {{0, 0, 0}}, {}, {});
        break;
    case Operator::erfx_nuclear:
        store(ParamsKind::triple_charges, {{0, 0, 0}}, {}, {});
        break;
    case Operator::emultipole1:
    case Operator::emultipole2:
    case Operator::emultipole3:
    case Operator::sphemultipole:
    case Operator::erfx_coulomb:
        store(ParamsKind::triple, {{0, 0, 0}}, {}, {});
        break;
    case Operator::erf_coulomb:
    case Operator::erfc_coulomb:
    case Operator::stg:
    case Operator::stg_x_coulomb:
        store(ParamsKind::number, {{0, 0, 0}}, {}, {});
        break;
    case Operator::cgtg:
    case Operator::cgtg_x_coulomb:
    case Operator::delcgtg2:
        store(ParamsKind::geminal, {{0, 0, 0}}, {}, {});
        break;
    default:
        break;
    }
}

void Engine::params_changed()
{
    // the number of shell sets of the point-charge operators depends on the
    // charges
    targets_.assign(nshellsets(), nullptr);
}

void Engine::check_params(bool for_compute) const
{
    const char* held = "a value of another type";
    switch (params_kind_) {
    case ParamsKind::none: held = "no parameters"; break;
    case ParamsKind::number: held = "a number"; break;
    case ParamsKind::charges: held = "point charges"; break;
    case ParamsKind::number_charges: held = "a number and point charges"; break;
    case ParamsKind::triple_charges: held = "three numbers and point charges"; break;
    case ParamsKind::triple: held = "three numbers"; break;
    case ParamsKind::geminal: held = "a contracted Gaussian geminal"; break;
    default: break;
    }
    // what the operator takes, and the kind of the slot that provides it
    ParamsKind wanted = ParamsKind::none;
    const char* what = nullptr;
    const char* how = nullptr;
    switch (oper_) {
    case Operator::nuclear:
    case Operator::opVop:
        wanted = ParamsKind::charges;
        what = "point charges (Engine::point_charges_type)";
        how = "set_params(make_point_charges(atoms))";
        break;
    case Operator::erf_nuclear:
    case Operator::erfc_nuclear:
        wanted = ParamsKind::number_charges;
        what = "the attenuation parameter omega and point charges "
               "(std::tuple<double, Engine::point_charges_type>)";
        how = "set_params(std::make_tuple(omega, make_point_charges(atoms)))";
        break;
    case Operator::erfx_nuclear:
        wanted = ParamsKind::triple_charges;
        what = "(omega, lambda, sigma) and point charges "
               "(std::tuple<std::array<double, 3>, Engine::point_charges_type>)";
        how = "set_params(std::make_tuple(std::array<double, 3>{omega, lambda, sigma}, "
              "make_point_charges(atoms)))";
        break;
    case Operator::emultipole1:
    case Operator::emultipole2:
    case Operator::emultipole3:
    case Operator::sphemultipole:
        wanted = ParamsKind::triple;
        what = "the origin of the multipole expansion (std::array<double, 3>)";
        how = "set_params(std::array<double, 3>{Ox, Oy, Oz})";
        break;
    case Operator::erf_coulomb:
    case Operator::erfc_coulomb:
        wanted = ParamsKind::number;
        what = "a number, the range-separation parameter omega,";
        how = "set_params(omega)";
        break;
    case Operator::stg:
    case Operator::stg_x_coulomb:
        wanted = ParamsKind::number;
        what = "a number, the exponent zeta of the Slater-type geminal,";
        how = "set_params(zeta)";
        break;
    case Operator::erfx_coulomb:
        wanted = ParamsKind::triple;
        what = "(omega, lambda, sigma) (std::array<double, 3>)";
        how = "set_params(std::array<double, 3>{omega, lambda, sigma})";
        break;
    case Operator::cgtg:
    case Operator::cgtg_x_coulomb:
    case Operator::delcgtg2:
        wanted = ParamsKind::geminal;
        what = "a contracted Gaussian geminal (ContractedGaussianGeminal: exponents and "
               "coefficients)";
        how = "set_params(geminal)";
        break;
    default:
        return;  // no parameters: whatever the slot holds is ignored
    }
    // An empty slot is the default of the operators whose default is usable
    // as it is: the origin (0, 0, 0), or no point charges at all (an error
    // only once integrals are asked for).
    const bool empty_is_default =
        is_multipole(oper_) || oper_ == Operator::nuclear || oper_ == Operator::opVop;
    if (params_kind_ != wanted && !(empty_is_default && params_kind_ == ParamsKind::none)) {
        throw bad_params(std::string("gtoint::Engine: this operator takes ") + what +
                         " but was given " + held + "; call " + how);
    }
    if (for_compute && (is_nuclear_family(oper_) || oper_ == Operator::opVop) &&
        charges_.empty()) {
        throw std::logic_error(
            "gtoint::Engine: this operator requires point charges, but none were given; "
            "forgot to call set_params()?");
    }
}

std::array<scalar_type, 3> Engine::origin() const
{
    return params_kind_ == ParamsKind::triple ? triple_ : triple_type{{0, 0, 0}};
}

unsigned int Engine::nopers() const
{
    return operator_components(oper_);
}

unsigned int Engine::nparams() const
{
    return (is_nuclear_family(oper_) || oper_ == Operator::opVop)
               ? static_cast<unsigned int>(charges_.size())
               : 1;
}

unsigned int Engine::nshellsets() const
{
    if (oper_ == Operator::invalid || braket_ == BraKet::invalid) return 0;
    // for two-body brakets rank() counts the real (non-unit) shells
    auto ncenter = static_cast<std::size_t>(rank(braket_));
    // the positions of the point charges are differentiated as well
    if (is_nuclear_family(oper_)) ncenter += charges_.size();
    return static_cast<unsigned int>(
        operator_components(oper_) *
        num_geometrical_derivatives(ncenter, static_cast<std::size_t>(deriv_order_)));
}

Engine& Engine::set(Operator new_oper)
{
    if (new_oper == oper_) return *this;
    if (new_oper < Operator::first_oper || new_oper > Operator::last_oper) {
        throw std::invalid_argument("gtoint::Engine: invalid operator");
    }
    const BraKet braket = is_1body_operator(new_oper) ? BraKet::x_x : BraKet::xx_xx;
    validate(new_oper, braket, deriv_order_, max_l_);
    oper_ = new_oper;
    braket_ = braket;
    targets_.assign(nshellsets(), nullptr);
    return *this;
}

Engine& Engine::set(BraKet new_braket)
{
    if (new_braket == braket_) return *this;
    validate(oper_, new_braket, deriv_order_, max_l_);
    braket_ = new_braket;
    targets_.assign(nshellsets(), nullptr);
    return *this;
}

Engine& Engine::set(CartesianShellNormalization norm)
{
    cartesian_normalization_ = norm;
    return *this;
}

Engine& Engine::set_precision(scalar_type prec)
{
    precision_ = prec > 0 ? prec : 0;
    ln_precision_ = precision_ > 0 ? std::log(precision_) : std::numeric_limits<scalar_type>::lowest();
    return *this;
}

Engine& Engine::prescale_by(scalar_type sc)
{
    prescale_ = sc;
    return *this;
}

Engine& Engine::set_max_nprim(std::size_t n)
{
    if (n > max_nprim_) max_nprim_ = n;
    return *this;
}

Engine& Engine::set_max_l(std::size_t L)
{
    if (L > static_cast<std::size_t>(max_l_)) {
        const auto limit = static_cast<std::size_t>(largest_l(oper_, braket_, deriv_order_));
        if (L > limit) throw_lmax_exceeded(oper_, braket_, deriv_order_, limit, L);
        max_l_ = static_cast<int>(L);
    }
    return *this;
}

const std::vector<Engine::compute2_ptr_type>& Engine::compute2_ptrs() const
{
    static const std::vector<compute2_ptr_type> table = [] {
        std::vector<compute2_ptr_type> t(nopers_2body * nbrakets_2body * nderivorders_2body,
                                         nullptr);
        for (std::size_t o = 0; o < nopers_2body; ++o) {
            const auto oper = static_cast<Operator>(
                static_cast<int>(Operator::first_2body_oper) + static_cast<int>(o));
            (void)oper;  // every two-body operator is implemented
            for (std::size_t k = 0; k < nbrakets_2body * nderivorders_2body; ++k) {
                t[o * nbrakets_2body * nderivorders_2body + k] = &Engine::compute2_impl;
            }
        }
        return t;
    }();
    return table;
}

const Engine::target_ptr_vec& Engine::compute1(const Shell& s1, const Shell& s2)
{
    if (oper_ == Operator::invalid) throw using_default_initialized();
    if (!is_1body_operator(oper_)) {
        throw std::logic_error(
            "gtoint::Engine::compute1: the engine holds a two-body operator");
    }
    const bool nuclear = is_nuclear_family(oper_);
    check_params(true);

    ThreadScratch& scr = thread_scratch();
    const ShellConvention convention{
        cartesian_normalization_ == CartesianShellNormalization::uniform,
        solid_harmonics_ordering_ != SHGShellOrdering_Standard};
    const std::array<const Shell*, 2> in{&s1, &s2};
    std::array<AxisOp, 4> ops{};
    std::size_t out_size = 1;
    std::size_t cart_size = 1;
    for (std::size_t p = 0; p < 2; ++p) {
        const Shell& s = *in[p];
        to_engine_shell(s, scr.shells[p]);  // rejects general contractions
        const int l = s.contr[0].l;
        if (l > max_l_) {
            throw_lmax_exceeded(oper_, braket_, deriv_order_, static_cast<std::size_t>(max_l_),
                                static_cast<std::size_t>(l));
        }
        for (const double exponent : s.alpha) {
            if (!(exponent > 0.0)) {
                throw std::invalid_argument(
                    "gtoint::Engine: one-body integrals need shells with positive "
                    "exponents (the unit shell is not one)");
            }
        }
        ops[p] = make_axis_op(l, s.contr[0].pure, convention);
        out_size *= static_cast<std::size_t>(ops[p].n_out);
        cart_size *= static_cast<std::size_t>(ops[p].n_in);
    }

    // the engine's operator and its parameters
    engine::OneBodyOperator oper = engine::OneBodyOperator::overlap;
    engine::OneBodyParams params;
    std::size_t ncharges = 0;
    if (nuclear || oper_ == Operator::opVop) {
        oper = nuclear ? engine::OneBodyOperator::nuclear : engine::OneBodyOperator::opVop;
        ncharges = charges_.size();
        scr.charges.resize(ncharges);
        for (std::size_t c = 0; c < ncharges; ++c) {
            scr.charges[c].charge = charges_[c].first;
            scr.charges[c].center = charges_[c].second;
        }
        params.charges = scr.charges.data();
        params.ncharges = ncharges;
        // v(r) = full / r + erf * erf(omega r) / r
        if (oper_ == Operator::erf_nuclear) {
            params.potential = {0.0, 1.0, omega_};
        } else if (oper_ == Operator::erfc_nuclear) {
            params.potential = {1.0, -1.0, omega_};
        } else if (oper_ == Operator::erfx_nuclear) {
            // (omega, lambda, sigma): lambda erf + sigma erfc
            params.potential = {triple_[2], triple_[1] - triple_[2], triple_[0]};
        }
    } else if (is_multipole(oper_)) {
        oper = engine::OneBodyOperator::multipole;
        params.origin = origin();
        params.multipole_order = multipole_order(oper_);
    } else if (oper_ == Operator::kinetic) {
        oper = engine::OneBodyOperator::kinetic;
    }

    // integrals in the engine's Cartesian convention: for an operator with
    // several components, set d * ncomp + m is component m of derivative d
    const std::size_t ncomp = engine::cartesian_pair_component_count(oper, params);
    const std::size_t ncart_sets = engine::cartesian_pair_set_count(oper, deriv_order_, params);
    scr.cart.resize(ncart_sets * cart_size);
    engine::compute_cartesian_pair(oper, deriv_order_, scr.shells[0], scr.shells[1], params,
                                   scr.cart.data());

    const unsigned nsets = nshellsets();
    targets_.resize(nsets);

    if (oper_ == Operator::sphemultipole) {
        // spherical moments = combinations of the Cartesian ones, derivative
        // by derivative
        const std::size_t nopers = operator_components(oper_);
        const std::size_t nderiv = ncart_sets / ncomp;
        scr.cart_erf.assign(nderiv * nopers * cart_size, 0.0);
        for (std::size_t d = 0; d < nderiv; ++d) {
            const double* src = scr.cart.data() + d * ncomp * cart_size;
            double* dst = scr.cart_erf.data() + d * nopers * cart_size;
            for (const MultipoleTerm& term : spherical_multipole_terms()) {
                const double* s = src + static_cast<std::size_t>(term.moment) * cart_size;
                double* t = dst + static_cast<std::size_t>(term.oper) * cart_size;
                for (std::size_t i = 0; i < cart_size; ++i) t[i] += term.coef * s[i];
            }
        }
        scr.cart.swap(scr.cart_erf);
    }

    if (!(nuclear && deriv_order_ == 2)) {
        // the engine's shell sets are already in libint2's order
        const std::size_t needed = static_cast<std::size_t>(nsets) * out_size;
        if (storage_.size() < needed) storage_.resize(needed);
        for (unsigned t = 0; t < nsets; ++t) {
            double* dst = storage_.data() + static_cast<std::size_t>(t) * out_size;
            targets_[t] = dst;
            convert_shellset(ops, scr.cart.data() + static_cast<std::size_t>(t) * cart_size,
                             dst, prescale_, scr.tmp_a, scr.tmp_b);
        }
        return targets_;
    }

    // Second derivatives of the point-charge operators: the engine stores the
    // shell block (21 sets) and 24 sets per charge; libint2's layout is the
    // upper triangle over the coordinates of (bra, ket, charge 0, ...), in
    // which the sets of two different charges are zero.  Block 0 of the
    // storage is that shared zero set.
    storage_.resize((1 + ncart_sets) * out_size);
    std::fill(storage_.begin(), storage_.begin() + static_cast<std::ptrdiff_t>(out_size), 0.0);
    for (std::size_t k = 0; k < ncart_sets; ++k) {
        convert_shellset(ops, scr.cart.data() + k * cart_size,
                         storage_.data() + (1 + k) * out_size, prescale_, scr.tmp_a,
                         scr.tmp_b);
    }
    const double* const zero = storage_.data();
    auto engine_set = [&](std::size_t k) -> const double* {
        return storage_.data() + (1 + k) * out_size;
    };
    const std::size_t ncoord = 6 + 3 * ncharges;
    std::size_t t = 0;
    for (std::size_t P = 0; P < ncoord; ++P) {
        for (std::size_t Q = P; Q < ncoord; ++Q, ++t) {
            const double* ptr = zero;
            if (Q < 6) {
                ptr = engine_set(P * 6 - P * (P - 1) / 2 + (Q - P));
            } else {
                const std::size_t cq = (Q - 6) / 3;
                const std::size_t j = (Q - 6) % 3;
                if (P < 6) {
                    // d2/dA_i dC_j at 3*i + j, d2/dB_i dC_j at 9 + 3*i + j
                    ptr = engine_set(21 + 24 * cq + 3 * P + j);
                } else if ((P - 6) / 3 == cq) {
                    const std::size_t i = (P - 6) % 3;
                    ptr = engine_set(21 + 24 * cq + 18 + (i * 3 - i * (i - 1) / 2 + (j - i)));
                }
            }
            targets_[t] = ptr;
        }
    }
    return targets_;
}

const Engine::target_ptr_vec& Engine::compute_n(std::size_t nargs, const Shell* const* shells)
{
    if (oper_ == Operator::invalid) throw using_default_initialized();
    if (is_1body_operator(oper_)) {
        if (nargs == 2) return compute1(*shells[0], *shells[1]);
        throw std::invalid_argument(
            "gtoint::Engine::compute: one-body operators take 2 shells");
    }
    const Shell& unit = Shell::unit();
    if (nargs == 4) {
        return compute2_impl(*shells[0], *shells[1], *shells[2], *shells[3], nullptr, nullptr);
    }
    if (nargs == 3) {
        if (braket_ == BraKet::xs_xx) {
            return compute2_impl(*shells[0], unit, *shells[1], *shells[2], nullptr, nullptr);
        }
        if (braket_ == BraKet::xx_xs) {
            return compute2_impl(*shells[0], *shells[1], *shells[2], unit, nullptr, nullptr);
        }
        throw std::invalid_argument(
            "gtoint::Engine::compute: 3 shells require BraKet::xs_xx or BraKet::xx_xs");
    }
    if (nargs == 2) {
        if (braket_ == BraKet::xs_xs) {
            return compute2_impl(*shells[0], unit, *shells[1], unit, nullptr, nullptr);
        }
        throw std::invalid_argument(
            "gtoint::Engine::compute: 2 shells require BraKet::xs_xs "
            "(or a one-body operator)");
    }
    throw std::invalid_argument("gtoint::Engine::compute: wrong number of shells");
}

const Engine::target_ptr_vec& Engine::compute2_impl(const Shell& bra1, const Shell& bra2,
                                                    const Shell& ket1, const Shell& ket2,
                                                    const ShellPair* spbra,
                                                    const ShellPair* spket)
{
    if (oper_ == Operator::invalid) throw using_default_initialized();
    if (is_1body_operator(oper_)) {
        throw std::logic_error(
            "gtoint::Engine::compute2: the engine holds a one-body operator");
    }
    check_params(true);

    const std::array<const Shell*, 4> in{&bra1, &bra2, &ket1, &ket2};
    const auto unit = unit_positions(braket_);
    const unsigned nsets = nshellsets();

    // fully screened shell pairs: report "no integrals" like libint2
    if ((spbra != nullptr && spbra->primpairs.empty()) ||
        (spket != nullptr && spket->primpairs.empty())) {
        targets_.assign(nsets, nullptr);
        return targets_;
    }

    ThreadScratch& scr = thread_scratch();
    const ShellConvention convention{
        cartesian_normalization_ == CartesianShellNormalization::uniform,
        solid_harmonics_ordering_ != SHGShellOrdering_Standard};
    std::array<const km::Shell*, 4> kshells{};
    std::array<engine::ShellAxisMode, 4> axis_modes{
        engine::ShellAxisMode::uniform_cartesian,
        engine::ShellAxisMode::uniform_cartesian,
        engine::ShellAxisMode::uniform_cartesian,
        engine::ShellAxisMode::uniform_cartesian,
    };
    std::array<int, 4> center_of_pos{-1, -1, -1, -1};
    unsigned center_mask = 0;
    int ncenter = 0;
    std::size_t out_size = 1;
    for (int pos = 0; pos < 4; ++pos) {
        const auto p = static_cast<std::size_t>(pos);
        if (unit[p]) continue;
        const Shell& s = *in[p];
        if (s.contr.size() != 1) {
            throw std::invalid_argument(
                "gtoint::Engine: generally contracted shells are not supported");
        }
        const int l = s.contr[0].l;
        // only a fitting shell may use the extra unit of a 3- / 2-centre engine
        const int limit = is_fitting_position(braket_, pos)
                              ? max_l_
                              : std::min(max_l_, max_am(deriv_order_));
        if (l > limit) {
            throw_lmax_exceeded(oper_, braket_, deriv_order_, static_cast<std::size_t>(limit),
                                static_cast<std::size_t>(l));
        }
    }
    std::array<std::uint32_t, 4> in_uid{0, 0, 0, 0};
    std::array<bool, 4> uid_ready{false, false, false, false};
    auto get_uid = [&](std::size_t p) -> std::uint32_t {
        if (!uid_ready[p]) {
            uid_ready[p] = true;
            if (!unit[p]) in_uid[p] = scr.uid_reg.get_or_assign(*in[p]);
        }
        return in_uid[p];
    };
    auto pair_est_uid = [&](std::size_t p1, std::size_t p2) -> double {
        const Shell& s1 = *in[p1];
        const Shell& s2 = *in[p2];
        if (screening_method_ == ScreeningMethod::Original &&
            !unit[p1] && !unit[p2] &&
            s1.alpha.size() * s2.alpha.size() >= 4 && s1.O != s2.O) {
            const std::uint32_t u1 = get_uid(p1);
            const std::uint32_t u2 = get_uid(p2);
            if (u1 != 0 && u2 != 0) {
                const std::uint64_t puid = (static_cast<std::uint64_t>(u1) << 32) | u2;
                double best = 0.0;
                if (scr.uid_scr_cache.lookup(puid, best)) return best;
                const double dx = s1.O[0] - s2.O[0];
                const double dy = s1.O[1] - s2.O[1];
                const double dz = s1.O[2] - s2.O[2];
                const double AB2 = dx * dx + dy * dy + dz * dz;
                best = std::numeric_limits<double>::lowest();
                for (std::size_t i1 = 0; i1 < s1.alpha.size(); ++i1) {
                    const double c1 = s1.max_ln_coeff.empty() ? 0.0 : s1.max_ln_coeff[i1];
                    const double a1 = s1.alpha[i1];
                    for (std::size_t i2 = 0; i2 < s2.alpha.size(); ++i2) {
                        const double c2 = s2.max_ln_coeff.empty() ? 0.0 : s2.max_ln_coeff[i2];
                        const double a2 = s2.alpha[i2];
                        best = std::max(best, -a1 * a2 / (a1 + a2) * AB2 + c1 + c2);
                    }
                }
                scr.uid_scr_cache.insert(puid, best);
                return best;
            }
        }
        return largest_pair_estimate(s1, s2, screening_method_, scr.scr_cache);
    };

    // Screening, as libint2 defines it: checked BEFORE copying shells.
    if (precision_ > 0) {
        const double ln_precision = ln_precision_;
        const double bra = spbra != nullptr
                               ? largest_pair_estimate(*spbra)
                               : pair_est_uid(0, 1);
        if (bra < ln_precision) {
            targets_.assign(nsets, nullptr);
            return targets_;
        }
        const double ket = spket != nullptr
                               ? largest_pair_estimate(*spket)
                               : pair_est_uid(2, 3);
        if (ket < ln_precision || !(bra + ket > ln_precision)) {
            targets_.assign(nsets, nullptr);
            return targets_;
        }
    }
    for (int pos = 0; pos < 4; ++pos) {
        const auto p = static_cast<std::size_t>(pos);
        if (unit[p]) {
            const std::size_t partner = (pos == 1) ? 0 : 2;
            make_unit_shell(in[partner]->O, scr.shells[p]);
            kshells[p] = &scr.shells[p];
            continue;
        }
        const Shell& s = *in[p];
        const int l = s.contr[0].l;
        const std::uint32_t suid = get_uid(p);
        if (suid != 0 && scr.shells[p].uid == suid && scr.shells[p].uid_shift_depth == 0) {
            // scr.shells[p] already holds this exact verified shell
        } else {
            to_engine_shell(s, scr.shells[p]);
            scr.shells[p].uid = suid;
            scr.shells[p].uid_shift_depth = 0;
        }
        kshells[p] = &scr.shells[p];
        axis_modes[p] = to_shell_axis_mode(l, s.contr[0].pure, convention);
        center_of_pos[p] = ncenter++;
        center_mask |= 1u << pos;
        out_size *= static_cast<std::size_t>(engine::axis_output_dim(l, axis_modes[p]));
    }

    // Translational invariance (as in libint2): the derivatives with respect
    // to one centre follow from the others, d/dD = -(d/dA + d/dB + d/dC).
    // Opportunity-cost centre selector chooses which active centre to omit:
    // minimizes 1-pass Direct Rys VRR volume when active, and breaks max-l
    // ties by partner angular momentum and side contraction depth.
    int dropped = -1;
    if (deriv_order_ >= 1 && ncenter >= 2) {
        const std::array<int, 4> bl{
            scr.shells[0].l, scr.shells[1].l, scr.shells[2].l, scr.shells[3].l};
        const std::array<int, 4> np{
            static_cast<int>(scr.shells[0].primitives.size()),
            static_cast<int>(scr.shells[1].primitives.size()),
            static_cast<int>(scr.shells[2].primitives.size()),
            static_cast<int>(scr.shells[3].primitives.size())};
        const int k_ab = np[0] * np[1];
        const int k_cd = np[2] * np[3];
        const int k4 = k_ab * k_cd;
        const int lsum = bl[0] + bl[1] + bl[2] + bl[3];

        int max_act_l = -1;
        int n_max_ties = 0;
        int first_max_pos = -1;
        for (int pos = 0; pos < 4; ++pos) {
            if ((center_mask & (1u << pos)) == 0) continue;
            if (bl[pos] > max_act_l) {
                max_act_l = bl[pos];
                n_max_ties = 1;
                first_max_pos = pos;
            } else if (bl[pos] == max_act_l) {
                ++n_max_ties;
            }
        }

        const bool coulomb_auto =
            is_coulomb_family(oper_) && (rys_mode_ != RysMode::hrr);
        const int ltot_phmd_max = (std::min(max_l_, engine::kEngineMaxL) <= 2) ? 9 : 8;
        unsigned f_or_higher_mask = 0;
        for (int pos = 0; pos < 4; ++pos) {
            if ((center_mask & (1u << pos)) != 0 && bl[pos] >= 3) {
                f_or_higher_mask |= (1u << pos);
            }
        }
        const bool direct_rys_1pass =
            coulomb_auto && ncenter == 4 &&
            ((deriv_order_ == 1 && k4 <= 16 &&
              (max_act_l >= 4 || (max_act_l == 3 && lsum >= 7))) ||
             (deriv_order_ == 2 && k4 <= 64 &&
              (max_act_l >= 4 || lsum + 2 > ltot_phmd_max)));

        if (direct_rys_1pass) {
            const int d_shift = deriv_order_;
            const int a0 = (bl[0] <= bl[1]) ? 0 : 1, a1 = 1 - a0;
            const int c0 = (bl[2] <= bl[3]) ? 2 : 3, c1 = 5 - c0;
            double best_cost = std::numeric_limits<double>::infinity();
            for (int pos = 0; pos < 4; ++pos) {
                if ((center_mask & (1u << pos)) == 0) continue;
                const unsigned m = center_mask & ~(1u << pos);
                if (deriv_order_ == 1 && max_act_l == 3 && lsum + 1 <= ltot_phmd_max &&
                    (m & f_or_higher_mask) == 0u) {
                    continue;
                }
                const int la_e = bl[a0] + ((m & (1u << a0)) ? d_shift : 0);
                const int lb_e = bl[a1] + ((m & (1u << a1)) ? d_shift : 0);
                const int lc_e = bl[c0] + ((m & (1u << c0)) ? d_shift : 0);
                const int ld_e = bl[c1] + ((m & (1u << c1)) ? d_shift : 0);
                const int max_e = std::max(std::max(la_e, lb_e), std::max(lc_e, ld_e));
                if (max_e > engine::kEngineMaxL) continue;
                double cost = static_cast<double>(lc_e + ld_e + 1) * (lc_e + 1) *
                              (la_e + lb_e + 1) * (la_e + 1);
                for (int c = 0; c < 4; ++c) {
                    if (m & (1u << c)) cost += 0.35 * engine::ncart(bl[c]);
                }
                if (cost < best_cost) {
                    best_cost = cost;
                    dropped = pos;
                }
            }
        }

        if (dropped < 0) {
            if (n_max_ties <= 1) {
                dropped = first_max_pos;
            } else {
                int best_score = -1000000000;
                const int L_raised = lsum + deriv_order_;
                for (int pos = 0; pos < 4; ++pos) {
                    if ((center_mask & (1u << pos)) == 0 || bl[pos] != max_act_l) continue;
                    const int partner = pos ^ 1;
                    const int side_k = (pos < 2) ? k_ab : k_cd;
                    const int other_k = (pos < 2) ? k_cd : k_ab;
                    int score = 10000 * bl[partner];
                    if (L_raised <= 3) {
                        score += 64 * side_k + 8 * np[pos];
                    } else if (L_raised >= 5) {
                        score += 64 * other_k + 4 * np[pos];
                    } else {
                        score += 8 * np[pos] + side_k;
                    }
                    if (score > best_score) {
                        best_score = score;
                        dropped = pos;
                    }
                }
            }
        }
    }
    const unsigned eval_mask = dropped >= 0 ? (center_mask & ~(1u << dropped)) : center_mask;

    engine::QuartetConfig config;
    config.basis_lmax = std::min(max_l_, engine::kEngineMaxL);
    config.rys_hrr_only = (rys_mode_ == RysMode::hrr);
    config.precision = precision_;
    config.prescale = prescale_;
    config.axis_modes = axis_modes;
    // the operator as full / r12 + erf * erf(omega r12) / r12
    double full = 1.0;
    double erf = 0.0;
    double omega = 0.0;
    if (oper_ == Operator::erf_coulomb) {
        full = 0.0, erf = 1.0, omega = omega_;
    } else if (oper_ == Operator::erfc_coulomb) {
        full = 1.0, erf = -1.0, omega = omega_;
    } else if (oper_ == Operator::erfx_coulomb) {
        // (omega, lambda, sigma): lambda erf + sigma erfc
        full = triple_[2], erf = triple_[1] - triple_[2], omega = triple_[0];
    }
    if (omega < 0.0) { omega = -omega; erf = -erf; }
    if (omega == 0.0) erf = 0.0;  // erf(0) = 0
    if (std::isinf(omega)) { full += erf; erf = 0.0; omega = 0.0; }  // erf(inf) = 1
    if (erf == 0.0) omega = 0.0;
    // any other operator: its kernel, for the general / PH+MD path
    engine::TwoBodyKernel& kernel = scr.kernel;
    kernel.terms.clear();
    using engine::KernelKind;
    switch (oper_) {
    case Operator::cgtg:
        for (const auto& g : geminal_) {
            kernel.terms.push_back({KernelKind::gaussian, g.second, g.first});
        }
        break;
    case Operator::cgtg_x_coulomb:
        for (const auto& g : geminal_) {
            kernel.terms.push_back({KernelKind::gaussian_coulomb, g.second, g.first});
        }
        break;
    case Operator::delcgtg2:
        // |grad sum_i c_i exp(-g_i r^2)|^2 = sum_ij 4 g_i g_j c_i c_j r^2 exp(-(g_i + g_j) r^2)
        for (std::size_t i = 0; i < geminal_.size(); ++i) {
            for (std::size_t j = i; j < geminal_.size(); ++j) {
                const double c = (i == j ? 4.0 : 8.0) * geminal_[i].first * geminal_[j].first *
                                 geminal_[i].second * geminal_[j].second;
                kernel.terms.push_back(
                    {KernelKind::r2_gaussian, c, geminal_[i].first + geminal_[j].first});
            }
        }
        break;
    case Operator::delta: kernel.terms.push_back({KernelKind::delta, 1.0, 0.0}); break;
    case Operator::r12: kernel.terms.push_back({KernelKind::r12, 1.0, 0.0}); break;
    case Operator::stg: kernel.terms.push_back({KernelKind::slater, 1.0, omega_}); break;
    case Operator::stg_x_coulomb:
        kernel.terms.push_back({KernelKind::yukawa, 1.0, omega_});
        break;
    default: break;
    }
    const bool general = !is_coulomb_family(oper_);
    if (general) {
        config.kernel = &kernel;
        full = 1.0, erf = 0.0, omega = 0.0;
    }
    config.full_scale = full;
    config.erf_scale = erf;
    config.omega = omega;
    const bool zero_operator = general ? kernel.terms.empty() : (full == 0.0 && erf == 0.0);

    const std::size_t needed = static_cast<std::size_t>(nsets) * out_size;
    if (storage_.size() < needed) storage_.resize(needed);
    if (targets_.size() != nsets) targets_.resize(nsets);
    for (unsigned t = 0; t < nsets; ++t) {
        targets_[t] = storage_.data() + static_cast<std::size_t>(t) * out_size;
    }
    if (zero_operator) {
        std::fill_n(storage_.data(), needed, 0.0);
        return targets_;
    }

    if (deriv_order_ == 0) {
        engine::compute_cartesian_quartet(
            config, *kshells[0], *kshells[1], *kshells[2], *kshells[3], storage_.data());
    } else if (deriv_order_ == 1) {
        std::array<double*, 12> out_ptrs{};
        for (int pos = 0; pos < 4; ++pos) {
            if ((eval_mask & (1u << pos)) == 0) continue;
            const int c = center_of_pos[static_cast<std::size_t>(pos)];
            for (int axis = 0; axis < 3; ++axis) {
                out_ptrs[static_cast<std::size_t>(3 * pos + axis)] =
                    storage_.data() + static_cast<std::size_t>(3 * c + axis) * out_size;
            }
        }
        engine::compute_cartesian_quartet_deriv1(config, kshells, eval_mask, out_ptrs);
    } else {
        const int ncoord = 3 * ncenter;
        std::array<double*, 144> out_ptrs{};
        for (int p = 0; p < 12; ++p) {
            const int pos_p = p / 3;
            if ((eval_mask & (1u << pos_p)) == 0) continue;
            const int P = 3 * center_of_pos[static_cast<std::size_t>(pos_p)] + (p % 3);
            for (int q = p; q < 12; ++q) {
                const int pos_q = q / 3;
                if ((eval_mask & (1u << pos_q)) == 0) continue;
                const int Q = 3 * center_of_pos[static_cast<std::size_t>(pos_q)] + (q % 3);
                const std::size_t idx =
                    static_cast<std::size_t>(P * (2 * ncoord - P + 1) / 2 + (Q - P));
                out_ptrs[static_cast<std::size_t>(p * 12 + q)] = storage_.data() + idx * out_size;
            }
        }
        engine::compute_cartesian_quartet_deriv2(config, kshells, eval_mask, out_ptrs);
    }

    if (dropped >= 0) {
        const int dropped_center = center_of_pos[static_cast<std::size_t>(dropped)];
        fill_output_by_translational_invariance(deriv_order_, ncenter, dropped_center,
                                                out_size, storage_);
    }
    return targets_;
}

}  // namespace gtoint
