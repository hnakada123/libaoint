// SPDX-License-Identifier: Apache-2.0

// Small md_eri helper functions (num_cartesian, cartesian_components,
// build_cart2sph_matrix, primitive_cartesian_normalization, etc.).
//
// Extracted from the MD repo backup (external/md/src/md_eri.cpp of the
// earlier tree). The heavy compute_shell_quartet template code is NOT
// provided — only the small helpers used by the RHF 1e / PH+MD paths.

#include "md_eri.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace liberi::kagami::md_eri {

namespace {

constexpr double kPi = std::numbers::pi_v<double>;

inline int double_factorial_minus_one_int(int n)
{
    if (n <= 0) return 1;
    int result = 1;
    for (int k = 2 * n - 1; k >= 1; k -= 2) result *= k;
    return result;
}

std::uint64_t double_bits(double value)
{
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

std::uint64_t splitmix64(std::uint64_t value)
{
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

double positive_integer_power(double base, int exponent)
{
    double result = 1.0;
    while (exponent > 0) {
        if ((exponent & 1) != 0) {
            result *= base;
        }
        exponent >>= 1;
        if (exponent != 0) {
            base *= base;
        }
    }
    return result;
}

double shell_common_normalization_uncached(double exponent, int l)
{
    const double x = 2.0 * exponent / kPi;
    const double pref = std::sqrt(x * std::sqrt(x));
    const double base = 4.0 * exponent;
    double angular = positive_integer_power(base, l / 2);
    if ((l & 1) != 0) {
        angular *= std::sqrt(base);
    }
    return pref * angular;
}

struct ShellCommonNormalizationCacheEntry {
    bool valid = false;
    std::uint64_t key = 0;
    double value = 0.0;
};

double cached_shell_common_normalization(double exponent, int l)
{
    constexpr std::size_t kCacheSize = 4096;
    static thread_local std::array<ShellCommonNormalizationCacheEntry, kCacheSize>
        cache{};
    const std::uint64_t key =
        splitmix64(double_bits(exponent)) ^
        (static_cast<std::uint64_t>(static_cast<unsigned int>(l)) *
         0x9e3779b97f4a7c15ULL);
    auto& entry = cache[splitmix64(key) & (kCacheSize - 1)];
    if (entry.valid && entry.key == key) {
        return entry.value;
    }
    const double value = shell_common_normalization_uncached(exponent, l);
    entry.valid = true;
    entry.key = key;
    entry.value = value;
    return value;
}

double cartesian_component_norm_shape(const AngularIndex& component)
{
    constexpr int kDim = kMaxAngularMomentum + 1;
    constexpr int kShapeCount = kDim * kDim * kDim;
    static const auto table = [] {
        std::array<double, kShapeCount> values{};
        for (int lx = 0; lx <= kMaxAngularMomentum; ++lx) {
            for (int ly = 0; ly <= kMaxAngularMomentum; ++ly) {
                for (int lz = 0; lz <= kMaxAngularMomentum; ++lz) {
                    const double df =
                        static_cast<double>(double_factorial_minus_one_int(lx)) *
                        static_cast<double>(double_factorial_minus_one_int(ly)) *
                        static_cast<double>(double_factorial_minus_one_int(lz));
                    values[(lx * kDim + ly) * kDim + lz] = 1.0 / std::sqrt(df);
                }
            }
        }
        return values;
    }();
    if (component.lx >= 0 && component.lx <= kMaxAngularMomentum &&
        component.ly >= 0 && component.ly <= kMaxAngularMomentum &&
        component.lz >= 0 && component.lz <= kMaxAngularMomentum) {
        return table[(component.lx * kDim + component.ly) * kDim + component.lz];
    }
    const double df =
        static_cast<double>(double_factorial_minus_one_int(component.lx)) *
        static_cast<double>(double_factorial_minus_one_int(component.ly)) *
        static_cast<double>(double_factorial_minus_one_int(component.lz));
    return 1.0 / std::sqrt(df);
}

// Cart2Sph sparse transformation: (spherical_index, cartesian_index, coeff).
// Convention: the engine's Cartesian components are individually normalized
// (component mu carries 1/sqrt((2lx-1)!!(2ly-1)!!(2lz-1)!!) relative to the
// raw monomial, the "off-diagonal d's carry a sqrt(3) prefactor" convention).
// Each stored row therefore equals the polynomial-coefficient vector of a
// real solid harmonic R_{l,m} times sqrt((2lx-1)!!(2ly-1)!!(2lz-1)!!) per
// component, normalized so every spherical function has unit norm. Rows are
// exactly orthonormal, and each row is a pure-l (harmonic) combination: the
// resulting spherical functions carry no lower-l contaminants.
// The l >= 3 tables were regenerated on 2026-07-20. The previous entries
// used per-component weights sqrt(2*max(lx,ly,lz)-1) instead of the correct
// sqrt of the double-factorial product; the two agree for every component
// that can appear at l <= 2 (and for x^2y-type components), but differ for
// y^3-type (sqrt5 vs sqrt15) and x^2y^2-type (sqrt3 vs 3) components, so
// every l >= 3 row mixing such components produced impure "spherical"
// functions with lower-l contamination (e.g. cc-pVTZ spherical f:
// <p|f> overlap 1.38, water RHF energy 1.5e-5 Eh below the true value).
struct C2SEntry {
    int sph;
    int cart;
    double coeff;
};

template <int L>
struct Cart2SphTable;

template <>
struct Cart2SphTable<0> {
    static constexpr int n_entries = 1;
    static constexpr std::array<C2SEntry, 1> entries{{
        {0, 0, 1.0},
    }};
};

template <>
struct Cart2SphTable<1> {
    // p: keep the same component order as Cartesian p shells: Px, Py, Pz.
    static constexpr int n_entries = 3;
    static constexpr std::array<C2SEntry, 3> entries{{
        {0, 0, 1.0},
        {1, 1, 1.0},
        {2, 2, 1.0},
    }};
};

template <>
struct Cart2SphTable<2> {
    // d: 6 cart -> 5 sph. The m=0 row was rescaled by 1/sqrt(3) on
    // 2026-07-20 so that ALL spherical functions carry unit norm (the old
    // (-s3/2, -s3/2, s3) row gave the d_z2 function norm sqrt(3) while every
    // other spherical AO had norm 1; energies are invariant to the row scale
    // but external exports -- molden and friends -- assume the standard
    // normalization).
    static constexpr double s3 = 1.7320508075688772; // √3
    static constexpr int n_entries = 8;
    static constexpr std::array<C2SEntry, 8> entries{{
        {0, 1, 1.0},
        {1, 4, 1.0},
        {2, 0, -0.5},
        {2, 3, -0.5},
        {2, 5, 1.0},
        {3, 2, 1.0},
        {4, 0, s3 / 2.0},
        {4, 3, -s3 / 2.0},
    }};
};

template <>
struct Cart2SphTable<3> {
    static constexpr int n_entries = 16;
    static constexpr std::array<C2SEntry, 16> entries{{
        // m=-3
        { 0,  1, 1.0606601717798212},  // 3*sqrt(2)/4
        { 0,  6, -0.79056941504209488},  // -sqrt(10)/4
        // m=-2
        { 1,  4, 1},  // 1
        // m=-1
        { 2,  1, -0.27386127875258304},  // -sqrt(30)/20
        { 2,  6, -0.61237243569579447},  // -sqrt(6)/4
        { 2,  8, 1.0954451150103321},  // sqrt(30)/5
        // m=+0
        { 3,  2, -0.67082039324993692},  // -3*sqrt(5)/10
        { 3,  7, -0.67082039324993692},  // -3*sqrt(5)/10
        { 3,  9, 1},  // 1
        // m=+1
        { 4,  0, -0.61237243569579447},  // -sqrt(6)/4
        { 4,  3, -0.27386127875258304},  // -sqrt(30)/20
        { 4,  5, 1.0954451150103321},  // sqrt(30)/5
        // m=+2
        { 5,  2, 0.8660254037844386},  // sqrt(3)/2
        { 5,  7, -0.8660254037844386},  // -sqrt(3)/2
        // m=+3
        { 6,  0, 0.79056941504209488},  // sqrt(10)/4
        { 6,  3, -1.0606601717798212},  // -3*sqrt(2)/4
    }};
};

template <>
struct Cart2SphTable<4> {
    static constexpr int n_entries = 28;
    static constexpr std::array<C2SEntry, 28> entries{{
        // m=-4
        { 0,  1, 1.1180339887498949},  // sqrt(5)/2
        { 0,  6, -1.1180339887498949},  // -sqrt(5)/2
        // m=-3
        { 1,  4, 1.0606601717798212},  // 3*sqrt(2)/4
        { 1, 11, -0.79056941504209488},  // -sqrt(10)/4
        // m=-2
        { 2,  1, -0.42257712736425829},  // -sqrt(35)/14
        { 2,  6, -0.42257712736425829},  // -sqrt(35)/14
        { 2,  8, 1.1338934190276817},  // 3*sqrt(7)/7
        // m=-1
        { 3,  4, -0.40089186286863659},  // -3*sqrt(14)/28
        { 3, 11, -0.89642145700079523},  // -3*sqrt(70)/28
        { 3, 13, 1.1952286093343936},  // sqrt(70)/7
        // m=+0
        { 4,  0, 0.375},  // 3/8
        { 4,  3, 0.21957751641341997},  // 3*sqrt(105)/140
        { 4,  5, -0.87831006565367986},  // -3*sqrt(105)/35
        { 4, 10, 0.375},  // 3/8
        { 4, 12, -0.87831006565367986},  // -3*sqrt(105)/35
        { 4, 14, 1},  // 1
        // m=+1
        { 5,  2, -0.89642145700079523},  // -3*sqrt(70)/28
        { 5,  7, -0.40089186286863659},  // -3*sqrt(14)/28
        { 5,  9, 1.1952286093343936},  // sqrt(70)/7
        // m=+2
        { 6,  0, -0.55901699437494745},  // -sqrt(5)/4
        { 6,  5, 0.98198050606196574},  // 3*sqrt(21)/14
        { 6, 10, 0.55901699437494745},  // sqrt(5)/4
        { 6, 12, -0.98198050606196574},  // -3*sqrt(21)/14
        // m=+3
        { 7,  2, 0.79056941504209488},  // sqrt(10)/4
        { 7,  7, -1.0606601717798212},  // -3*sqrt(2)/4
        // m=+4
        { 8,  0, 0.73950997288745202},  // sqrt(35)/8
        { 8,  3, -1.299038105676658},  // -3*sqrt(3)/4
        { 8, 10, 0.73950997288745202},  // sqrt(35)/8
    }};
};

template <>
struct Cart2SphTable<5> {
    static constexpr int n_entries = 46;
    static constexpr std::array<C2SEntry, 46> entries{{
        // m=-5
        { 0,  1, 1.1692679333668567},  // 5*sqrt(14)/16
        { 0,  6, -1.5309310892394863},  // -5*sqrt(6)/8
        { 0, 15, 0.70156076002011403},  // 3*sqrt(14)/16
        // m=-4
        { 1,  4, 1.1180339887498949},  // sqrt(5)/2
        { 1, 11, -1.1180339887498949},  // -sqrt(5)/2
        // m=-3
        { 2,  1, -0.52291251658379723},  // -sqrt(70)/16
        { 2,  6, -0.22821773229381923},  // -sqrt(30)/24
        { 2,  8, 1.2247448713915889},  // sqrt(6)/2
        { 2, 15, 0.52291251658379723},  // sqrt(70)/16
        { 2, 17, -0.9128709291752769},  // -sqrt(30)/6
        // m=-2
        { 3,  4, -0.6454972243679028},  // -sqrt(15)/6
        { 3, 11, -0.6454972243679028},  // -sqrt(15)/6
        { 3, 13, 1.2909944487358056},  // sqrt(15)/3
        // m=-1
        { 4,  1, 0.1613743060919757},  // sqrt(15)/24
        { 4,  6, 0.21128856368212914},  // sqrt(35)/28
        { 4,  8, -0.56694670951384085},  // -3*sqrt(7)/14
        { 4, 15, 0.48412291827592713},  // sqrt(15)/8
        { 4, 17, -1.2677313820927749},  // -3*sqrt(35)/14
        { 4, 19, 1.2909944487358056},  // sqrt(15)/3
        // m=+0
        { 5,  2, 0.625},  // 5/8
        { 5,  7, 0.36596252735569995},  // sqrt(105)/28
        { 5,  9, -1.0910894511799618},  // -5*sqrt(21)/21
        { 5, 16, 0.625},  // 5/8
        { 5, 18, -1.0910894511799618},  // -5*sqrt(21)/21
        { 5, 20, 1},  // 1
        // m=+1
        { 6,  0, 0.48412291827592713},  // sqrt(15)/8
        { 6,  3, 0.21128856368212914},  // sqrt(35)/28
        { 6,  5, -1.2677313820927749},  // -3*sqrt(35)/14
        { 6, 10, 0.1613743060919757},  // sqrt(15)/24
        { 6, 12, -0.56694670951384085},  // -3*sqrt(7)/14
        { 6, 14, 1.2909944487358056},  // sqrt(15)/3
        // m=+2
        { 7,  2, -0.8539125638299665},  // -sqrt(105)/12
        { 7,  9, 1.1180339887498949},  // sqrt(5)/2
        { 7, 16, 0.8539125638299665},  // sqrt(105)/12
        { 7, 18, -1.1180339887498949},  // -sqrt(5)/2
        // m=+3
        { 8,  0, -0.52291251658379723},  // -sqrt(70)/16
        { 8,  3, 0.22821773229381923},  // sqrt(30)/24
        { 8,  5, 0.9128709291752769},  // sqrt(30)/6
        { 8, 10, 0.52291251658379723},  // sqrt(70)/16
        { 8, 12, -1.2247448713915889},  // -sqrt(6)/2
        // m=+4
        { 9,  2, 0.73950997288745202},  // sqrt(35)/8
        { 9,  7, -1.299038105676658},  // -3*sqrt(3)/4
        { 9, 16, 0.73950997288745202},  // sqrt(35)/8
        // m=+5
        {10,  0, 0.70156076002011403},  // 3*sqrt(14)/16
        {10,  3, -1.5309310892394863},  // -5*sqrt(6)/8
        {10, 10, 1.1692679333668567},  // 5*sqrt(14)/16
    }};
};

template <>
struct Cart2SphTable<6> {
    static constexpr int n_entries = 70;
    static constexpr std::array<C2SEntry, 70> entries{{
        // m=-6
        { 0,  1, 1.2151388809514738},  // 3*sqrt(42)/16
        { 0,  6, -1.976423537605237},  // -5*sqrt(10)/8
        { 0, 15, 1.2151388809514738},  // 3*sqrt(42)/16
        // m=-5
        { 1,  4, 1.1692679333668567},  // 5*sqrt(14)/16
        { 1, 11, -1.5309310892394863},  // -5*sqrt(6)/8
        { 1, 22, 0.70156076002011403},  // 3*sqrt(14)/16
        // m=-4
        { 2,  1, -0.59829302641309923},  // -3*sqrt(77)/44
        { 2,  8, 1.3055824196677337},  // 5*sqrt(33)/22
        { 2, 15, 0.59829302641309923},  // 3*sqrt(77)/44
        { 2, 17, -1.3055824196677337},  // -5*sqrt(33)/22
        // m=-3
        { 3,  4, -0.81924646641122156},  // -3*sqrt(2310)/176
        { 3, 11, -0.35754847096709713},  // -3*sqrt(110)/88
        { 3, 13, 1.4301938838683885},  // 3*sqrt(110)/22
        { 3, 22, 0.81924646641122156},  // 3*sqrt(2310)/176
        { 3, 24, -1.0660035817780522},  // -5*sqrt(22)/22
        // m=-2
        { 4,  1, 0.27308215547040715},  // sqrt(2310)/176
        { 4,  6, 0.26650089544451305},  // 5*sqrt(22)/88
        { 4,  8, -0.95346258924559235},  // -sqrt(110)/11
        { 4, 15, 0.27308215547040715},  // sqrt(2310)/176
        { 4, 17, -0.95346258924559235},  // -sqrt(110)/11
        { 4, 19, 1.4564381625088383},  // sqrt(2310)/33
        // m=-1
        { 5,  4, 0.28785386654489892},  // 5*sqrt(231)/264
        { 5, 11, 0.37688918072220451},  // 5*sqrt(11)/44
        { 5, 13, -0.75377836144440902},  // -5*sqrt(11)/22
        { 5, 22, 0.86356159963469681},  // 5*sqrt(231)/88
        { 5, 24, -1.6854996561581053},  // -5*sqrt(55)/22
        { 5, 26, 1.3816985594155149},  // sqrt(231)/11
        // m=+0
        { 6,  0, -0.3125},  // -5/16
        { 6,  3, -0.16319780245846671},  // -5*sqrt(33)/176
        { 6,  5, 0.97918681475080038},  // 15*sqrt(33)/88
        { 6, 10, -0.16319780245846671},  // -5*sqrt(33)/176
        { 6, 12, 0.57335309036732873},  // 9*sqrt(385)/308
        { 6, 14, -1.3055824196677337},  // -5*sqrt(33)/22
        { 6, 21, -0.3125},  // -5/16
        { 6, 23, 0.97918681475080038},  // 15*sqrt(33)/88
        { 6, 25, -1.3055824196677337},  // -5*sqrt(33)/22
        { 6, 27, 1},  // 1
        // m=+1
        { 7,  2, 0.86356159963469681},  // 5*sqrt(231)/88
        { 7,  7, 0.37688918072220451},  // 5*sqrt(11)/44
        { 7,  9, -1.6854996561581053},  // -5*sqrt(55)/22
        { 7, 16, 0.28785386654489892},  // 5*sqrt(231)/264
        { 7, 18, -0.75377836144440902},  // -5*sqrt(11)/22
        { 7, 20, 1.3816985594155149},  // sqrt(231)/11
        // m=+2
        { 8,  0, 0.45285552331841994},  // sqrt(210)/32
        { 8,  3, 0.078832027985861405},  // sqrt(770)/352
        { 8,  5, -1.2613124477737825},  // -sqrt(770)/22
        { 8, 10, -0.078832027985861405},  // -sqrt(770)/352
        { 8, 14, 1.2613124477737825},  // sqrt(770)/22
        { 8, 21, -0.45285552331841994},  // -sqrt(210)/32
        { 8, 23, 1.2613124477737825},  // sqrt(770)/22
        { 8, 25, -1.2613124477737825},  // -sqrt(770)/22
        // m=+3
        { 9,  2, -0.81924646641122156},  // -3*sqrt(2310)/176
        { 9,  7, 0.35754847096709713},  // 3*sqrt(110)/88
        { 9,  9, 1.0660035817780522},  // 5*sqrt(22)/22
        { 9, 16, 0.81924646641122156},  // 3*sqrt(2310)/176
        { 9, 18, -1.4301938838683885},  // -3*sqrt(110)/22
        // m=+4
        {10,  0, -0.49607837082461076},  // -3*sqrt(7)/16
        {10,  3, 0.4317807998173484},  // 5*sqrt(231)/176
        {10,  5, 0.86356159963469681},  // 5*sqrt(231)/88
        {10, 10, 0.4317807998173484},  // 5*sqrt(231)/176
        {10, 12, -1.5169496905422948},  // -9*sqrt(55)/44
        {10, 21, -0.49607837082461076},  // -3*sqrt(7)/16
        {10, 23, 0.86356159963469681},  // 5*sqrt(231)/88
        // m=+5
        {11,  2, 0.70156076002011403},  // 3*sqrt(14)/16
        {11,  7, -1.5309310892394863},  // -5*sqrt(6)/8
        {11, 16, 1.1692679333668567},  // 5*sqrt(14)/16
        // m=+6
        {12,  0, 0.67169328938139616},  // sqrt(462)/32
        {12,  3, -1.7539019000502851},  // -15*sqrt(14)/32
        {12, 10, 1.7539019000502851},  // 15*sqrt(14)/32
        {12, 21, -0.67169328938139616},  // -sqrt(462)/32
    }};
};

}  // namespace

int num_cartesian(int l)
{
    if (l < 0 || l > kMaxAngularMomentum) {
        throw std::out_of_range("angular momentum out of range");
    }
    return (l + 1) * (l + 2) / 2;
}

int num_spherical(int l)
{
    if (l < 0 || l > kMaxAngularMomentum) {
        throw std::out_of_range("angular momentum out of range");
    }
    return 2 * l + 1;
}

void build_cart2sph_matrix(int l, double* T)
{
    const int n_sph = 2 * l + 1;
    const int n_cart = (l + 1) * (l + 2) / 2;
    for (int k = 0; k < n_sph * n_cart; ++k) T[k] = 0.0;
    auto fill = [&](const C2SEntry* entries, int n) {
        for (int i = 0; i < n; ++i) {
            T[entries[i].sph * n_cart + entries[i].cart] = entries[i].coeff;
        }
    };
    switch (l) {
        case 0: fill(Cart2SphTable<0>::entries.data(), Cart2SphTable<0>::n_entries); break;
        case 1: fill(Cart2SphTable<1>::entries.data(), Cart2SphTable<1>::n_entries); break;
        case 2: fill(Cart2SphTable<2>::entries.data(), Cart2SphTable<2>::n_entries); break;
        case 3: fill(Cart2SphTable<3>::entries.data(), Cart2SphTable<3>::n_entries); break;
        case 4: fill(Cart2SphTable<4>::entries.data(), Cart2SphTable<4>::n_entries); break;
        case 5: fill(Cart2SphTable<5>::entries.data(), Cart2SphTable<5>::n_entries); break;
        case 6: fill(Cart2SphTable<6>::entries.data(), Cart2SphTable<6>::n_entries); break;
        default:
            throw std::invalid_argument("build_cart2sph_matrix: l > 6 not supported");
    }
}

const std::vector<AngularIndex>& cartesian_components(int l)
{
    static const auto table = [] {
        std::vector<std::vector<AngularIndex>> result(kMaxAngularMomentum + 1);
        for (int am = 0; am <= kMaxAngularMomentum; ++am) {
            for (int lx = am; lx >= 0; --lx) {
                for (int ly = am - lx; ly >= 0; --ly) {
                    result[am].push_back({lx, ly, am - lx - ly});
                }
            }
        }
        return result;
    }();

    if (l < 0 || l > kMaxAngularMomentum) {
        throw std::out_of_range("angular momentum out of range");
    }
    return table[l];
}

int e_index(int i, int j, int t, int jmax, int tmax)
{
    return i * (jmax + 1) * (tmax + 1) + j * (tmax + 1) + t;
}

double primitive_cartesian_normalization(
    double exponent,
    const AngularIndex& component)
{
    const int lsum = component.lx + component.ly + component.lz;
    return cached_shell_common_normalization(exponent, lsum) *
        cartesian_component_norm_shape(component);
}

double shell_common_normalization(double exponent, int l)
{
    return cached_shell_common_normalization(exponent, l);
}

std::string format_component_order(int l)
{
    std::ostringstream oss;
    oss << "[";
    const auto& comps = cartesian_components(l);
    for (std::size_t i = 0; i < comps.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "(" << comps[i].lx << "," << comps[i].ly << "," << comps[i].lz << ")";
    }
    oss << "]";
    return oss.str();
}

}  // namespace liberi::kagami::md_eri
