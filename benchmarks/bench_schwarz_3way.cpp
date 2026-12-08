// SPDX-License-Identifier: Apache-2.0
//
// Unified single-threaded accuracy and performance benchmark comparing:
//   1. libaoint (with Cauchy-Schwarz upper-bound screening: SchwarzBounds,
//      significant_pairs_d0, Deriv1Screener [Bilinear+BOUND], Deriv2Screener)
//   2. libint2 2.14.1 (unscreened prec=0, prec=1e-15, and Engine::set_precision(tau)
//      with ScreeningMethod::Original & Conservative)
//   3. qcint 6.2.0 (AVX2/FMA SIMDD=4 with CINTOpt and preallocated aligned cache)
//
// Scope:
//   4-centre two-electron repulsion integrals (d0), 1st nuclear derivatives (d1),
//   and 2nd nuclear derivatives (d2), including element-wise __float128 4-fold
//   precision arbitration, strict zero-false-omission verification, and contracted
//   2e RHF Fock / nuclear gradient / nuclear Hessian accuracy.
//
// Memory discipline:
//   All data structures scale strictly as O(N_shell^2) or O(N_bf^2); no O(N_shell^4)
//   buffers are ever allocated.

#include <libaoint.hpp>
#include <libint2.hpp>

static_assert(LIBINT_MAJOR_VERSION == 2 && LIBINT_MINOR_VERSION >= 14,
              "bench_schwarz_3way requires libint2 >= 2.14 for 4-centre ERI d2");

extern "C" {
#include <cint.h>
#include <cint_funcs.h>
}

#include "reference_eri.hpp"

#include <quadmath.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mm_malloc.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using SteadyClock = std::chrono::steady_clock;

double elapsed_sec(SteadyClock::time_point t0)
{
    return std::chrono::duration<double>(SteadyClock::now() - t0).count();
}

// Lexicographic upper-triangle index (0 <= p <= q < 12) among 78 d2 shell sets.
inline std::size_t deriv2_flat_index(int p, int q) noexcept
{
    if (p > q) std::swap(p, q);
    return static_cast<std::size_t>(p * (23 - p) / 2 + q);
}

inline std::size_t tri_pair_index(int i, int j) noexcept
{
    if (i < j) std::swap(i, j);
    return static_cast<std::size_t>(i) * static_cast<std::size_t>(i + 1) / 2 +
           static_cast<std::size_t>(j);
}

// ---------------------------------------------------------------------------
// Molecular geometries (in Angstrom, read via read_dotxyz)
// ---------------------------------------------------------------------------

std::string make_molecule_xyz(const std::string& name)
{
    if (name == "water") {
        return "3\nwater\n"
               "O  0.000000  0.000000  0.117000\n"
               "H  0.000000  0.757000 -0.469000\n"
               "H  0.000000 -0.757000 -0.469000\n";
    }
    if (name == "benzene") {
        return "12\nbenzene\n"
               "C  0.000  1.396  0.000\nC  1.209  0.698  0.000\nC  1.209 -0.698  0.000\n"
               "C  0.000 -1.396  0.000\nC -1.209 -0.698  0.000\nC -1.209  0.698  0.000\n"
               "H  0.000  2.479  0.000\nH  2.147  1.240  0.000\nH  2.147 -1.240  0.000\n"
               "H  0.000 -2.479  0.000\nH -2.147 -1.240  0.000\nH -2.147  1.240  0.000\n";
    }
    if (name.rfind("alkane_", 0) == 0) {
        const int nc = std::atoi(name.c_str() + 7);
        if (nc < 2 || nc > 30) {
            throw std::invalid_argument("alkane_N requires 2 <= N <= 30");
        }
        // Standard staggered all-trans 3D alkane chain C_n H_{2n+2}
        // Backbone in x-y plane, methylene hydrogens out-of-plane (+z / -z) so
        // coordinates are genuinely 3D non-coplanar.
        constexpr double r_cc = 1.535;
        constexpr double r_ch = 1.094;
        constexpr double pi = 3.14159265358979323846;
        const double theta_ccc = 112.4 * pi / 180.0;
        const double half_ccc = 0.5 * theta_ccc;
        const double dx = r_cc * std::sin(half_ccc);
        const double dy = r_cc * std::cos(half_ccc);
        const double half_hch = 0.5 * (107.8 * pi / 180.0);
        const double ch_in = r_ch * std::cos(half_hch);
        const double ch_out = r_ch * std::sin(half_hch);

        struct Pt { const char* sym; double x, y, z; };
        std::vector<Pt> pts;
        std::vector<std::array<double, 3>> cpos(static_cast<std::size_t>(nc));
        for (int i = 0; i < nc; ++i) {
            const double x = i * dx;
            const double y = (i % 2 == 0) ? 0.0 : dy;
            cpos[static_cast<std::size_t>(i)] = {x, y, 0.0};
            pts.push_back({"C", x, y, 0.0});
        }
        for (int i = 0; i < nc; ++i) {
            const auto& c = cpos[static_cast<std::size_t>(i)];
            const double sgn_y = (i % 2 == 0) ? -1.0 : +1.0;
            // Two out-of-plane C-H bonds
            pts.push_back({"H", c[0], c[1] + sgn_y * ch_in, +ch_out});
            pts.push_back({"H", c[0], c[1] + sgn_y * ch_in, -ch_out});
            // Terminal methyl C-H bonds
            if (i == 0) {
                pts.push_back({"H", c[0] - r_ch * std::sin(half_ccc),
                               c[1] + r_ch * std::cos(half_ccc), 0.0});
            }
            if (i == nc - 1) {
                const double terminal_dy = (i % 2 == 0) ? +r_ch * std::cos(half_ccc)
                                                        : -r_ch * std::cos(half_ccc);
                pts.push_back({"H", c[0] + r_ch * std::sin(half_ccc),
                               c[1] + terminal_dy, 0.0});
            }
        }
        std::ostringstream os;
        os << pts.size() << "\n" << name << "\n";
        char line[128];
        for (const auto& p : pts) {
            std::snprintf(line, sizeof(line), "%s %12.6f %12.6f %12.6f\n",
                          p.sym, p.x, p.y, p.z);
            os << line;
        }
        return os.str();
    }
    throw std::invalid_argument("unknown molecule: " + name);
}

// ---------------------------------------------------------------------------
// __float128 independent 4-fold precision single-element evaluator
// ---------------------------------------------------------------------------

std::vector<std::pair<int, int>> deriv_coords_4c(int deriv_order, std::size_t set_idx)
{
    auto coord = [](int p) { return std::make_pair(p / 3, p % 3); };
    if (deriv_order == 0) return {};
    if (deriv_order == 1) return {coord(static_cast<int>(set_idx))};
    int p = 0;
    std::size_t rem = set_idx;
    while (rem >= static_cast<std::size_t>(12 - p)) {
        rem -= static_cast<std::size_t>(12 - p);
        ++p;
    }
    return {coord(p), coord(p + static_cast<int>(rem))};
}

std::vector<std::pair<int, double>> shg_cart_terms(const libaoint::Shell& sh, int f)
{
    const int l = sh.contr[0].l;
    const bool pure = sh.contr[0].pure;
    if (!pure) return {{f, 1.0}};
    std::vector<std::pair<int, double>> terms;
    const int nc = (l + 1) * (l + 2) / 2;
    const auto& C = libaoint::detail::cart2pure(l);
    for (int c = 0; c < nc; ++c) {
        const double w = C[static_cast<std::size_t>(f * nc + c)];
        if (w != 0.0) terms.push_back({c, w});
    }
    return terms;
}

ref::real eval_q128_4c(
    const libaoint::BasisContext& ctx,
    int i, int j, int k, int l,
    int deriv_order,
    std::size_t set_idx,
    std::size_t elem_idx)
{
    const auto& s0 = ctx.shell(i);
    const auto& s1 = ctx.shell(j);
    const auto& s2 = ctx.shell(k);
    const auto& s3 = ctx.shell(l);
    ref::Engine re(
        {ref::from_libaoint(s0), ref::from_libaoint(s1),
         ref::from_libaoint(s2), ref::from_libaoint(s3)},
        {false, false, false, false},
        deriv_order);

    const std::array<std::size_t, 4> n{
        ctx.shell_size(i), ctx.shell_size(j), ctx.shell_size(k), ctx.shell_size(l)};
    std::array<int, 4> f{};
    f[3] = static_cast<int>(elem_idx % n[3]);
    f[2] = static_cast<int>((elem_idx / n[3]) % n[2]);
    f[1] = static_cast<int>((elem_idx / (n[3] * n[2])) % n[1]);
    f[0] = static_cast<int>(elem_idx / (n[3] * n[2] * n[1]));

    const auto t0 = shg_cart_terms(s0, f[0]);
    const auto t1 = shg_cart_terms(s1, f[1]);
    const auto t2 = shg_cart_terms(s2, f[2]);
    const auto t3 = shg_cart_terms(s3, f[3]);
    const auto dcoords = deriv_coords_4c(deriv_order, set_idx);

    ref::real sum = 0;
    for (const auto& a : t0)
        for (const auto& b : t1)
            for (const auto& c : t2)
                for (const auto& d : t3) {
                    const ref::real w =
                        ref::real(a.second) * ref::real(b.second) *
                        ref::real(c.second) * ref::real(d.second);
                    sum += w * re.cart({a.first, b.first, c.first, d.first}, dcoords);
                }
    return sum;
}

// ---------------------------------------------------------------------------
// qcint 6.2.0 environment + pre-initialized CINTOpt + aligned cache
// ---------------------------------------------------------------------------

struct QcintContext {
    FINT natm = 0;
    FINT nbas = 0;
    std::vector<FINT> atm;
    std::vector<FINT> bas;
    std::vector<double> env;

    CINTOpt* opt_d0 = nullptr;
    CINTOpt* opt_ip1 = nullptr;
    CINTOpt* opt_ipip1 = nullptr;
    CINTOpt* opt_ipvip1 = nullptr;
    CINTOpt* opt_ip1ip2 = nullptr;

    double* cache = nullptr;
    std::size_t cache_doubles = 0;
    std::vector<double> raw_buf;
    std::vector<std::size_t> fmap;

    QcintContext(const std::vector<libaoint::Atom>& atoms,
                 const libaoint::BasisContext& ctx,
                 int max_deriv)
    {
        natm = static_cast<FINT>(atoms.size());
        nbas = static_cast<FINT>(ctx.nshells());
        atm.assign(static_cast<std::size_t>(natm * ATM_SLOTS), 0);
        bas.assign(static_cast<std::size_t>(nbas * BAS_SLOTS), 0);
        env.assign(PTR_ENV_START, 0.0);

        for (FINT a = 0; a < natm; ++a) {
            const auto& at = atoms[static_cast<std::size_t>(a)];
            atm[static_cast<std::size_t>(a * ATM_SLOTS + CHARGE_OF)] = at.atomic_number;
            const FINT ptr_c = static_cast<FINT>(env.size());
            atm[static_cast<std::size_t>(a * ATM_SLOTS + PTR_COORD)] = ptr_c;
            atm[static_cast<std::size_t>(a * ATM_SLOTS + NUC_MOD_OF)] = POINT_NUC;
            env.push_back(at.x);
            env.push_back(at.y);
            env.push_back(at.z);
        }

        for (FINT s = 0; s < nbas; ++s) {
            const auto& sh = ctx.shell(s);
            const int l = sh.contr[0].l;
            const int nprim = static_cast<int>(sh.nprim());
            const int atom_idx = std::max(0, ctx.shell_atom(s));

            bas[static_cast<std::size_t>(s * BAS_SLOTS + ATOM_OF)] = atom_idx;
            bas[static_cast<std::size_t>(s * BAS_SLOTS + ANG_OF)] = l;
            bas[static_cast<std::size_t>(s * BAS_SLOTS + NPRIM_OF)] = nprim;
            bas[static_cast<std::size_t>(s * BAS_SLOTS + NCTR_OF)] = 1;
            bas[static_cast<std::size_t>(s * BAS_SLOTS + KAPPA_OF)] = 0;

            const FINT ptr_exp = static_cast<FINT>(env.size());
            bas[static_cast<std::size_t>(s * BAS_SLOTS + PTR_EXP)] = ptr_exp;
            for (int p = 0; p < nprim; ++p) {
                env.push_back(sh.alpha[static_cast<std::size_t>(p)]);
            }
            const FINT ptr_coef = static_cast<FINT>(env.size());
            bas[static_cast<std::size_t>(s * BAS_SLOTS + PTR_COEFF)] = ptr_coef;
            for (int p = 0; p < nprim; ++p) {
                const double a = sh.alpha[static_cast<std::size_t>(p)];
                const double cn = sh.coeff_normalized(0, static_cast<std::size_t>(p));
                env.push_back(cn * CINTgto_norm(l, a));
            }
        }

        int2e_optimizer(&opt_d0, atm.data(), natm, bas.data(), nbas, env.data());
        if (max_deriv >= 1) {
            int2e_ip1_optimizer(&opt_ip1, atm.data(), natm, bas.data(), nbas, env.data());
        }
        if (max_deriv >= 2) {
            int2e_ipip1_optimizer(&opt_ipip1, atm.data(), natm, bas.data(), nbas, env.data());
            int2e_ipvip1_optimizer(&opt_ipvip1, atm.data(), natm, bas.data(), nbas, env.data());
            int2e_ip1ip2_optimizer(&opt_ip1ip2, atm.data(), natm, bas.data(), nbas, env.data());
        }

        // Query maximum required cache size across highest-l shell self-quartet
        int best_sh = 0;
        for (int s = 0; s < nbas; ++s) {
            if (ctx.shell_l(s) > ctx.shell_l(best_sh)) best_sh = s;
        }
        FINT qmax[4] = {best_sh, best_sh, best_sh, best_sh};
        CACHE_SIZE_T req = int2e_sph(nullptr, nullptr, qmax, atm.data(), natm,
                                     bas.data(), nbas, env.data(), opt_d0, nullptr);
        if (max_deriv >= 1) {
            req = std::max(req, int2e_ip1_sph(nullptr, nullptr, qmax, atm.data(), natm,
                                              bas.data(), nbas, env.data(), opt_ip1, nullptr));
        }
        if (max_deriv >= 2) {
            req = std::max(req, int2e_ipip1_sph(nullptr, nullptr, qmax, atm.data(), natm,
                                                bas.data(), nbas, env.data(), opt_ipip1, nullptr));
            req = std::max(req, int2e_ipvip1_sph(nullptr, nullptr, qmax, atm.data(), natm,
                                                 bas.data(), nbas, env.data(), opt_ipvip1, nullptr));
            req = std::max(req, int2e_ip1ip2_sph(nullptr, nullptr, qmax, atm.data(), natm,
                                                 bas.data(), nbas, env.data(), opt_ip1ip2, nullptr));
        }
        cache_doubles = static_cast<std::size_t>(std::max<CACHE_SIZE_T>(req * 2 + 4096, 65536));
        cache = static_cast<double*>(_mm_malloc(cache_doubles * sizeof(double), 64));

        const std::size_t msz = ctx.max_shell_size();
        raw_buf.resize(9 * msz * msz * msz * msz);
        fmap.resize(msz * msz * msz * msz);
    }

    ~QcintContext()
    {
        if (opt_d0) CINTdel_optimizer(&opt_d0);
        if (opt_ip1) CINTdel_optimizer(&opt_ip1);
        if (opt_ipip1) CINTdel_optimizer(&opt_ipip1);
        if (opt_ipvip1) CINTdel_optimizer(&opt_ipvip1);
        if (opt_ip1ip2) CINTdel_optimizer(&opt_ip1ip2);
        if (cache) _mm_free(cache);
    }

    QcintContext(const QcintContext&) = delete;
    QcintContext& operator=(const QcintContext&) = delete;

    // Build mapping c_idx -> Fortran index in qcint output for permuted shells `perm`
    void build_fmap(const std::array<std::size_t, 4>& n,
                    const std::array<int, 4>& perm) noexcept
    {
        const std::array<std::size_t, 4> np{
            n[static_cast<std::size_t>(perm[0])],
            n[static_cast<std::size_t>(perm[1])],
            n[static_cast<std::size_t>(perm[2])],
            n[static_cast<std::size_t>(perm[3])],
        };
        std::size_t c_idx = 0;
        std::array<std::size_t, 4> idx{};
        for (idx[0] = 0; idx[0] < n[0]; ++idx[0]) {
            for (idx[1] = 0; idx[1] < n[1]; ++idx[1]) {
                for (idx[2] = 0; idx[2] < n[2]; ++idx[2]) {
                    for (idx[3] = 0; idx[3] < n[3]; ++idx[3]) {
                        const std::size_t ip0 = idx[static_cast<std::size_t>(perm[0])];
                        const std::size_t ip1 = idx[static_cast<std::size_t>(perm[1])];
                        const std::size_t ip2 = idx[static_cast<std::size_t>(perm[2])];
                        const std::size_t ip3 = idx[static_cast<std::size_t>(perm[3])];
                        fmap[c_idx++] = ((ip3 * np[2] + ip2) * np[1] + ip1) * np[0] + ip0;
                    }
                }
            }
        }
    }

    int choose_dropped_slot(const libaoint::BasisContext& ctx,
                            const std::array<int, 4>& q) const noexcept
    {
        int best = 3;
        int best_l = ctx.shell_l(q[3]);
        for (int c = 2; c >= 0; --c) {
            const int lc = ctx.shell_l(q[static_cast<std::size_t>(c)]);
            if (lc > best_l) {
                best_l = lc;
                best = c;
            }
        }
        return best;
    }

    // Kernel-only timing calls (no C-order unpack overhead charged to qcint)
    double call_kernel_d0(int i, int j, int k, int l) noexcept
    {
        // Reverse order {l, k, j, i} writes C row-major directly!
        FINT shls[4] = {l, k, j, i};
        int2e_sph(raw_buf.data(), nullptr, shls, atm.data(), natm,
                  bas.data(), nbas, env.data(), opt_d0, cache);
        return raw_buf[0];
    }

    double call_kernel_d1(const libaoint::BasisContext& ctx, int i, int j, int k, int l) noexcept
    {
        static constexpr std::array<std::array<int, 4>, 4> kPerms{{
            {{0, 1, 2, 3}},
            {{1, 0, 2, 3}},
            {{2, 3, 0, 1}},
            {{3, 2, 0, 1}},
        }};
        const std::array<int, 4> q{i, j, k, l};
        const int dropped = choose_dropped_slot(ctx, q);
        double acc = 0.0;
        for (int c = 0; c < 4; ++c) {
            if (c == dropped) continue;
            const auto& pm = kPerms[static_cast<std::size_t>(c)];
            FINT shls[4] = {q[static_cast<std::size_t>(pm[0])],
                            q[static_cast<std::size_t>(pm[1])],
                            q[static_cast<std::size_t>(pm[2])],
                            q[static_cast<std::size_t>(pm[3])]};
            int2e_ip1_sph(raw_buf.data(), nullptr, shls, atm.data(), natm,
                          bas.data(), nbas, env.data(), opt_ip1, cache);
            acc += raw_buf[0];
        }
        return acc;
    }

    double call_kernel_d2(const libaoint::BasisContext& ctx, int i, int j, int k, int l) noexcept
    {
        const std::array<int, 4> q{i, j, k, l};
        const int dropped = choose_dropped_slot(ctx, q);
        std::array<int, 4> p{};
        if (dropped == 3)      p = {0, 1, 2, 3};
        else if (dropped == 2) p = {0, 1, 3, 2};
        else if (dropped == 1) p = {2, 3, 0, 1};
        else                   p = {2, 3, 1, 0};

        const int s0 = q[static_cast<std::size_t>(p[0])];
        const int s1 = q[static_cast<std::size_t>(p[1])];
        const int s2 = q[static_cast<std::size_t>(p[2])];
        const int s3 = q[static_cast<std::size_t>(p[3])];

        double acc = 0.0;
        FINT sh0[4] = {s0, s1, s2, s3};
        FINT sh1[4] = {s1, s0, s2, s3};
        FINT sh2[4] = {s2, s3, s0, s1};

        int2e_ipip1_sph(raw_buf.data(), nullptr, sh0, atm.data(), natm,
                        bas.data(), nbas, env.data(), opt_ipip1, cache);
        acc += raw_buf[0];
        int2e_ipip1_sph(raw_buf.data(), nullptr, sh1, atm.data(), natm,
                        bas.data(), nbas, env.data(), opt_ipip1, cache);
        acc += raw_buf[0];
        int2e_ipip1_sph(raw_buf.data(), nullptr, sh2, atm.data(), natm,
                        bas.data(), nbas, env.data(), opt_ipip1, cache);
        acc += raw_buf[0];
        int2e_ipvip1_sph(raw_buf.data(), nullptr, sh0, atm.data(), natm,
                         bas.data(), nbas, env.data(), opt_ipvip1, cache);
        acc += raw_buf[0];
        int2e_ip1ip2_sph(raw_buf.data(), nullptr, sh0, atm.data(), natm,
                         bas.data(), nbas, env.data(), opt_ip1ip2, cache);
        acc += raw_buf[0];
        int2e_ip1ip2_sph(raw_buf.data(), nullptr, sh1, atm.data(), natm,
                         bas.data(), nbas, env.data(), opt_ip1ip2, cache);
        acc += raw_buf[0];
        return acc;
    }

    // Full C-row-major shell-set reconstruction for element-by-element accuracy checks
    void eval_full_c_order(
        const libaoint::BasisContext& ctx,
        int i, int j, int k, int l,
        int deriv_order,
        double* out_c)
    {
        const std::array<int, 4> q{i, j, k, l};
        const std::array<std::size_t, 4> n{
            ctx.shell_size(i), ctx.shell_size(j), ctx.shell_size(k), ctx.shell_size(l)};
        const std::size_t nf = n[0] * n[1] * n[2] * n[3];

        if (deriv_order == 0) {
            FINT shls[4] = {l, k, j, i};
            int2e_sph(out_c, nullptr, shls, atm.data(), natm,
                      bas.data(), nbas, env.data(), opt_d0, cache);
            return;
        }

        if (deriv_order == 1) {
            static constexpr std::array<std::array<int, 4>, 4> kPerms{{
                {{0, 1, 2, 3}},
                {{1, 0, 2, 3}},
                {{2, 3, 0, 1}},
                {{3, 2, 0, 1}},
            }};
            const int dropped = choose_dropped_slot(ctx, q);
            for (int c = 0; c < 4; ++c) {
                if (c == dropped) continue;
                const auto& pm = kPerms[static_cast<std::size_t>(c)];
                FINT shls[4] = {q[static_cast<std::size_t>(pm[0])],
                                q[static_cast<std::size_t>(pm[1])],
                                q[static_cast<std::size_t>(pm[2])],
                                q[static_cast<std::size_t>(pm[3])]};
                int2e_ip1_sph(raw_buf.data(), nullptr, shls, atm.data(), natm,
                              bas.data(), nbas, env.data(), opt_ip1, cache);
                build_fmap(n, pm);
                for (int u = 0; u < 3; ++u) {
                    const double* src = raw_buf.data() + static_cast<std::size_t>(u) * nf;
                    double* dst = out_c + static_cast<std::size_t>(3 * c + u) * nf;
                    for (std::size_t m = 0; m < nf; ++m) {
                        dst[m] = -src[fmap[m]];
                    }
                }
            }
            for (int u = 0; u < 3; ++u) {
                double* dst = out_c + static_cast<std::size_t>(3 * dropped + u) * nf;
                std::fill(dst, dst + nf, 0.0);
                for (int c = 0; c < 4; ++c) {
                    if (c == dropped) continue;
                    const double* src = out_c + static_cast<std::size_t>(3 * c + u) * nf;
                    for (std::size_t m = 0; m < nf; ++m) dst[m] -= src[m];
                }
            }
            return;
        }

        // deriv_order == 2: 6 qcint calls + translational invariance -> all 78 blocks
        const int dropped = choose_dropped_slot(ctx, q);
        std::array<int, 4> p{};
        if (dropped == 3)      p = {0, 1, 2, 3};
        else if (dropped == 2) p = {0, 1, 3, 2};
        else if (dropped == 1) p = {2, 3, 0, 1};
        else                   p = {2, 3, 1, 0};

        const std::array<int, 4> perm0{p[0], p[1], p[2], p[3]};
        const std::array<int, 4> perm1{p[1], p[0], p[2], p[3]};
        const std::array<int, 4> perm2{p[2], p[3], p[0], p[1]};

        FINT sh0[4] = {q[static_cast<std::size_t>(perm0[0])],
                       q[static_cast<std::size_t>(perm0[1])],
                       q[static_cast<std::size_t>(perm0[2])],
                       q[static_cast<std::size_t>(perm0[3])]};
        FINT sh1[4] = {q[static_cast<std::size_t>(perm1[0])],
                       q[static_cast<std::size_t>(perm1[1])],
                       q[static_cast<std::size_t>(perm1[2])],
                       q[static_cast<std::size_t>(perm1[3])]};
        FINT sh2[4] = {q[static_cast<std::size_t>(perm2[0])],
                       q[static_cast<std::size_t>(perm2[1])],
                       q[static_cast<std::size_t>(perm2[2])],
                       q[static_cast<std::size_t>(perm2[3])]};

        auto copy_diag = [&](int cA, const std::array<int, 4>& pm) {
            build_fmap(n, pm);
            for (int u = 0; u < 3; ++u) {
                for (int v = u; v < 3; ++v) {
                    const double* src = raw_buf.data() + static_cast<std::size_t>(3 * u + v) * nf;
                    double* dst = out_c + deriv2_flat_index(3 * cA + u, 3 * cA + v) * nf;
                    for (std::size_t m = 0; m < nf; ++m) dst[m] = src[fmap[m]];
                }
            }
        };
        auto copy_cross = [&](int cA, int cB, const std::array<int, 4>& pm) {
            build_fmap(n, pm);
            for (int u = 0; u < 3; ++u) {
                for (int v = 0; v < 3; ++v) {
                    const double* src = raw_buf.data() + static_cast<std::size_t>(3 * u + v) * nf;
                    double* dst = out_c + deriv2_flat_index(3 * cA + u, 3 * cB + v) * nf;
                    for (std::size_t m = 0; m < nf; ++m) dst[m] = src[fmap[m]];
                }
            }
        };

        int2e_ipip1_sph(raw_buf.data(), nullptr, sh0, atm.data(), natm,
                        bas.data(), nbas, env.data(), opt_ipip1, cache);
        copy_diag(p[0], perm0);

        int2e_ipip1_sph(raw_buf.data(), nullptr, sh1, atm.data(), natm,
                        bas.data(), nbas, env.data(), opt_ipip1, cache);
        copy_diag(p[1], perm1);

        int2e_ipip1_sph(raw_buf.data(), nullptr, sh2, atm.data(), natm,
                        bas.data(), nbas, env.data(), opt_ipip1, cache);
        copy_diag(p[2], perm2);

        int2e_ipvip1_sph(raw_buf.data(), nullptr, sh0, atm.data(), natm,
                         bas.data(), nbas, env.data(), opt_ipvip1, cache);
        copy_cross(p[0], p[1], perm0);

        int2e_ip1ip2_sph(raw_buf.data(), nullptr, sh0, atm.data(), natm,
                         bas.data(), nbas, env.data(), opt_ip1ip2, cache);
        copy_cross(p[0], p[2], perm0);

        int2e_ip1ip2_sph(raw_buf.data(), nullptr, sh1, atm.data(), natm,
                         bas.data(), nbas, env.data(), opt_ip1ip2, cache);
        copy_cross(p[1], p[2], perm1);

        // Translational invariance for blocks involving `dropped`
        for (int cX = 0; cX < 4; ++cX) {
            if (cX == dropped) continue;
            for (int u = 0; u < 3; ++u) {
                for (int v = 0; v < 3; ++v) {
                    double* dst = out_c + deriv2_flat_index(3 * cX + u, 3 * dropped + v) * nf;
                    std::fill(dst, dst + nf, 0.0);
                    for (int cY = 0; cY < 4; ++cY) {
                        if (cY == dropped) continue;
                        const double* src =
                            out_c + deriv2_flat_index(3 * cX + u, 3 * cY + v) * nf;
                        for (std::size_t m = 0; m < nf; ++m) dst[m] -= src[m];
                    }
                }
            }
        }
        for (int u = 0; u < 3; ++u) {
            for (int v = u; v < 3; ++v) {
                double* dst = out_c + deriv2_flat_index(3 * dropped + u, 3 * dropped + v) * nf;
                std::fill(dst, dst + nf, 0.0);
                for (int cX = 0; cX < 4; ++cX) {
                    if (cX == dropped) continue;
                    const double* src =
                        out_c + deriv2_flat_index(3 * cX + u, 3 * dropped + v) * nf;
                    for (std::size_t m = 0; m < nf; ++m) dst[m] -= src[m];
                }
            }
        }
    }
};

// Verify 1e overlap agreement across libaoint, libint2, and qcint (< 1e-13)
double verify_overlap_3way(
    const libaoint::BasisContext& ctx,
    const libint2::BasisSet& lbs,
    QcintContext& qc)
{
    libaoint::Evaluator ev_s(ctx, libaoint::Operator::overlap, 0);
    libaoint::Workspace ws;
    libint2::Engine le_s(libint2::Operator::overlap, lbs.max_nprim(),
                         static_cast<int>(lbs.max_l()), 0);
    std::vector<double> ao_buf(ctx.max_shell_size() * ctx.max_shell_size());
    std::vector<double> qc_buf(ctx.max_shell_size() * ctx.max_shell_size());

    double max_diff = 0.0;
    const int nsh = ctx.nshells();
    for (int i = 0; i < nsh; ++i) {
        const std::size_t ni = ctx.shell_size(i);
        for (int j = 0; j <= i; ++j) {
            const std::size_t nj = ctx.shell_size(j);
            ev_s.compute1(i, j, ao_buf.data(), ws);
            const auto& lres = le_s.compute(lbs[static_cast<std::size_t>(i)],
                                            lbs[static_cast<std::size_t>(j)]);
            FINT shls[2] = {j, i};  // reversed -> C row-major
            int1e_ovlp_sph(qc_buf.data(), nullptr, shls, qc.atm.data(), qc.natm,
                           qc.bas.data(), qc.nbas, qc.env.data(), nullptr, qc.cache);
            for (std::size_t m = 0; m < ni * nj; ++m) {
                max_diff = std::max(max_diff, std::abs(ao_buf[m] - lres[0][m]));
                max_diff = std::max(max_diff, std::abs(ao_buf[m] - qc_buf[m]));
            }
        }
    }
    return max_diff;
}

// ---------------------------------------------------------------------------
// Mode 1: Element-by-element 3-way unscreened accuracy + __float128 arbitration
// ---------------------------------------------------------------------------

struct PairwiseDiff {
    double max_abs = 0.0;
    long double sum_sq = 0.0;
    double max_rel_1e6 = 0.0;
    int wi = 0, wj = 0, wk = 0, wl = 0;
    std::size_t wset = 0, widx = 0;
    double va = 0.0, vb = 0.0;

    void update(double a, double b, int i, int j, int k, int l,
                std::size_t t, std::size_t m) noexcept
    {
        const double d = std::abs(a - b);
        sum_sq += static_cast<long double>(d) * static_cast<long double>(d);
        const double mag = std::max(std::abs(a), std::abs(b));
        if (mag >= 1.0e-6) {
            max_rel_1e6 = std::max(max_rel_1e6, d / mag);
        }
        if (d > max_abs) {
            max_abs = d;
            wi = i; wj = j; wk = k; wl = l;
            wset = t; widx = m;
            va = a; vb = b;
        }
    }
};

void run_accuracy_mode(const std::string& mol_name,
                       const std::string& basis_name,
                       int max_deriv)
{
    const std::string xyz = make_molecule_xyz(mol_name);
    std::istringstream is1(xyz), is2(xyz);
    const auto la = libint2::read_dotxyz(is1);
    const auto ma = libaoint::read_dotxyz(is2);
    libint2::BasisSet lb(basis_name, la);
    libaoint::BasisSet mb(basis_name, ma);
    libaoint::BasisContext ctx(mb);

    const int eff_max_d = [&]() {
        int dm = -1;
        for (int d = 0; d <= max_deriv; ++d) {
            if (ctx.max_l() <= libaoint::max_am(d)) dm = d;
        }
        return dm;
    }();

    QcintContext qc(ma, ctx, std::max(0, eff_max_d));
    const double ovlp_diff = verify_overlap_3way(ctx, lb, qc);
    if (ovlp_diff > 1.0e-12) {
        throw std::runtime_error("1e overlap mismatch > 1e-12: " + std::to_string(ovlp_diff));
    }

    const int nsh = ctx.nshells();
    static constexpr char kAmSym[] = "spdfghi";

    for (int d = 0; d <= eff_max_d; ++d) {
        libaoint::Evaluator ev_ao(ctx, libaoint::Operator::coulomb, d, 0.0);
        libaoint::Workspace ws_ao;
        libint2::Engine eng_li(libint2::Operator::coulomb, lb.max_nprim(),
                               static_cast<int>(lb.max_l()), d, 0.0);

        const std::size_t nsets = ev_ao.nshellsets();
        std::vector<double> ao_buf(ev_ao.max_buffer_size());
        std::vector<double> qc_buf(ev_ao.max_buffer_size());

        PairwiseDiff ao_li, ao_qc, li_qc;
        std::uint64_t total_elems = 0;
        std::uint64_t total_quartets = 0;

        for (int i = 0; i < nsh; ++i) {
            for (int j = 0; j <= i; ++j) {
                for (int k = 0; k <= i; ++k) {
                    const int lmax = (k == i) ? j : k;
                    for (int l = 0; l <= lmax; ++l) {
                        ++total_quartets;
                        const std::size_t nf = ev_ao.shellset_size(i, j, k, l);
                        ev_ao.compute2(i, j, k, l, ao_buf.data(), ws_ao, 0.0);
                        const auto& lres = eng_li.compute(
                            lb[static_cast<std::size_t>(i)],
                            lb[static_cast<std::size_t>(j)],
                            lb[static_cast<std::size_t>(k)],
                            lb[static_cast<std::size_t>(l)]);
                        const bool l_zero = (lres[0] == nullptr);
                        qc.eval_full_c_order(ctx, i, j, k, l, d, qc_buf.data());

                        for (std::size_t t = 0; t < nsets; ++t) {
                            const double* p_ao = ao_buf.data() + t * nf;
                            const double* p_qc = qc_buf.data() + t * nf;
                            const double* p_li = l_zero ? nullptr : lres[t];
                            for (std::size_t m = 0; m < nf; ++m) {
                                const double va = p_ao[m];
                                const double vl = p_li ? p_li[m] : 0.0;
                                const double vq = p_qc[m];
                                ao_li.update(va, vl, i, j, k, l, t, m);
                                ao_qc.update(va, vq, i, j, k, l, t, m);
                                li_qc.update(vl, vq, i, j, k, l, t, m);
                            }
                        }
                        total_elems += nsets * nf;
                    }
                }
            }
        }

        // Arbitrate the worst element across any pair using __float128 reference!
        // Evaluate q128 at both worst(ao_li) and worst(ao_qc) so every library gets
        // exact 4-fold precision error at the overall worst-discrepancy element.
        const PairwiseDiff* worst_pair = &ao_li;
        if (ao_qc.max_abs > worst_pair->max_abs) worst_pair = &ao_qc;
        if (li_qc.max_abs > worst_pair->max_abs) worst_pair = &li_qc;

        const int wi = worst_pair->wi, wj = worst_pair->wj;
        const int wk = worst_pair->wk, wl = worst_pair->wl;
        const std::size_t wset = worst_pair->wset, widx = worst_pair->widx;
        const std::size_t wnf = ev_ao.shellset_size(wi, wj, wk, wl);

        ev_ao.compute2(wi, wj, wk, wl, ao_buf.data(), ws_ao, 0.0);
        const auto& wlres = eng_li.compute(
            lb[static_cast<std::size_t>(wi)], lb[static_cast<std::size_t>(wj)],
            lb[static_cast<std::size_t>(wk)], lb[static_cast<std::size_t>(wl)]);
        qc.eval_full_c_order(ctx, wi, wj, wk, wl, d, qc_buf.data());

        const double w_ao = ao_buf[wset * wnf + widx];
        const double w_li = (wlres[0] == nullptr) ? 0.0 : wlres[wset][widx];
        const double w_qc = qc_buf[wset * wnf + widx];
        const ref::real q128_w = eval_q128_4c(ctx, wi, wj, wk, wl, d, wset, widx);

        const double err_q128_ao = static_cast<double>(fabsq(ref::real(w_ao) - q128_w));
        const double err_q128_li = static_cast<double>(fabsq(ref::real(w_li) - q128_w));
        const double err_q128_qc = static_cast<double>(fabsq(ref::real(w_qc) - q128_w));

        // Also evaluate q128 specifically at worst(ao_qc) if different from worst_pair
        double ao_qc_q128_ao = err_q128_ao;
        double ao_qc_q128_qc = err_q128_qc;
        if (ao_qc.wi != wi || ao_qc.wj != wj || ao_qc.wk != wk || ao_qc.wl != wl ||
            ao_qc.wset != wset || ao_qc.widx != widx) {
            const ref::real q2 = eval_q128_4c(
                ctx, ao_qc.wi, ao_qc.wj, ao_qc.wk, ao_qc.wl, d, ao_qc.wset, ao_qc.widx);
            ao_qc_q128_ao = static_cast<double>(fabsq(ref::real(ao_qc.va) - q2));
            ao_qc_q128_qc = static_cast<double>(fabsq(ref::real(ao_qc.vb) - q2));
        }

        char qtype[16];
        std::snprintf(qtype, sizeof(qtype), "(%c%c|%c%c)",
                      kAmSym[ctx.shell_l(wi)], kAmSym[ctx.shell_l(wj)],
                      kAmSym[ctx.shell_l(wk)], kAmSym[ctx.shell_l(wl)]);

        const double rms_ao_li = std::sqrt(static_cast<double>(ao_li.sum_sq / total_elems));
        const double rms_ao_qc = std::sqrt(static_cast<double>(ao_qc.sum_sq / total_elems));
        const double rms_li_qc = std::sqrt(static_cast<double>(li_qc.sum_sq / total_elems));

        std::printf(
            "JSON:{\"mode\":\"accuracy\",\"mol\":\"%s\",\"basis\":\"%s\",\"nshells\":%d,"
            "\"nbf\":%zu,\"max_l\":%d,\"deriv\":%d,\"quartets\":%llu,\"elements\":%llu,"
            "\"ovlp_max_diff\":%.3e,"
            "\"ao_vs_li_max\":%.3e,\"ao_vs_li_rms\":%.3e,"
            "\"ao_vs_qc_max\":%.3e,\"ao_vs_qc_rms\":%.3e,"
            "\"li_vs_qc_max\":%.3e,\"li_vs_qc_rms\":%.3e,"
            "\"worst_type\":\"%s\","
            "\"q128_err_ao\":%.3e,\"q128_err_li\":%.3e,\"q128_err_qc\":%.3e,"
            "\"ao_qc_q128_ao\":%.3e,\"ao_qc_q128_qc\":%.3e}\n",
            mol_name.c_str(), basis_name.c_str(), nsh, ctx.nbf(), ctx.max_l(), d,
            static_cast<unsigned long long>(total_quartets),
            static_cast<unsigned long long>(total_elems),
            ovlp_diff,
            ao_li.max_abs, rms_ao_li,
            ao_qc.max_abs, rms_ao_qc,
            li_qc.max_abs, rms_li_qc,
            qtype,
            err_q128_ao, err_q128_li, err_q128_qc,
            ao_qc_q128_ao, ao_qc_q128_qc);
        std::fflush(stdout);
    }
}

// ---------------------------------------------------------------------------
// Adaptive timing helper (repeats fast workloads until >= min_sec)
// ---------------------------------------------------------------------------

template <class Fn>
double measure_adaptive_sec(Fn&& fn, double min_sec = 0.16)
{
    const auto t_first = SteadyClock::now();
    fn();  // warm-up pass (or single pass if already >= 0.5 s)
    const double first_sec = elapsed_sec(t_first);
    if (first_sec >= 0.5 && first_sec >= min_sec) {
        return first_sec;
    }
    for (int reps = 1;; reps *= 2) {
        const auto t0 = SteadyClock::now();
        for (int r = 0; r < reps; ++r) {
            fn();
        }
        const double sec = elapsed_sec(t0);
        if (sec >= min_sec || reps >= 64) {
            return sec / static_cast<double>(reps);
        }
    }
}

// ---------------------------------------------------------------------------
// Mode 2: Baseline unscreened (prec = 0) 3-way timing
// ---------------------------------------------------------------------------

void run_timing_baseline_mode(const std::string& mol_name,
                              const std::string& basis_name,
                              int max_deriv)
{
    const std::string xyz = make_molecule_xyz(mol_name);
    std::istringstream is1(xyz), is2(xyz);
    const auto la = libint2::read_dotxyz(is1);
    const auto ma = libaoint::read_dotxyz(is2);
    libint2::BasisSet lb(basis_name, la);
    libaoint::BasisSet mb(basis_name, ma);
    libaoint::BasisContext ctx(mb);

    const int eff_max_d = [&]() {
        int dm = -1;
        for (int d = 0; d <= max_deriv; ++d) {
            if (ctx.max_l() <= libaoint::max_am(d)) dm = d;
        }
        return dm;
    }();

    QcintContext qc(ma, ctx, std::max(0, eff_max_d));
    const int nsh = ctx.nshells();
    const std::size_t npair =
        static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh + 1) / 2;
    const std::uint64_t nquartets =
        static_cast<std::uint64_t>(npair) * static_cast<std::uint64_t>(npair + 1) / 2;

    volatile double sink = 0.0;

    for (int d = 0; d <= eff_max_d; ++d) {
        libaoint::Evaluator ev_ao(ctx, libaoint::Operator::coulomb, d, 0.0);
        libaoint::Workspace ws_ao;
        std::vector<double> ao_buf(ev_ao.max_buffer_size());

        const double t_ao = measure_adaptive_sec([&]() {
            double acc = 0.0;
            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j <= i; ++j)
                    for (int k = 0; k <= i; ++k)
                        for (int l = 0; l <= (k == i ? j : k); ++l) {
                            ev_ao.compute2(i, j, k, l, ao_buf.data(), ws_ao, 0.0);
                            acc += ao_buf[0];
                        }
            sink = acc;
        });

        libint2::Engine eng_li(libint2::Operator::coulomb, lb.max_nprim(),
                               static_cast<int>(lb.max_l()), d, 0.0);
        const double t_li = measure_adaptive_sec([&]() {
            double acc = 0.0;
            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j <= i; ++j)
                    for (int k = 0; k <= i; ++k)
                        for (int l = 0; l <= (k == i ? j : k); ++l) {
                            const auto& res = eng_li.compute(
                                lb[static_cast<std::size_t>(i)],
                                lb[static_cast<std::size_t>(j)],
                                lb[static_cast<std::size_t>(k)],
                                lb[static_cast<std::size_t>(l)]);
                            if (res[0]) acc += res[0][0];
                        }
            sink = acc;
        });

        const double t_qc = measure_adaptive_sec([&]() {
            double acc = 0.0;
            if (d == 0) {
                for (int i = 0; i < nsh; ++i)
                    for (int j = 0; j <= i; ++j)
                        for (int k = 0; k <= i; ++k)
                            for (int l = 0; l <= (k == i ? j : k); ++l)
                                acc += qc.call_kernel_d0(i, j, k, l);
            } else if (d == 1) {
                for (int i = 0; i < nsh; ++i)
                    for (int j = 0; j <= i; ++j)
                        for (int k = 0; k <= i; ++k)
                            for (int l = 0; l <= (k == i ? j : k); ++l)
                                acc += qc.call_kernel_d1(ctx, i, j, k, l);
            } else {
                for (int i = 0; i < nsh; ++i)
                    for (int j = 0; j <= i; ++j)
                        for (int k = 0; k <= i; ++k)
                            for (int l = 0; l <= (k == i ? j : k); ++l)
                                acc += qc.call_kernel_d2(ctx, i, j, k, l);
            }
            sink = acc;
        });
        (void)sink;

        std::printf(
            "JSON:{\"mode\":\"timing_baseline\",\"mol\":\"%s\",\"basis\":\"%s\","
            "\"nshells\":%d,\"nbf\":%zu,\"max_l\":%d,\"deriv\":%d,\"quartets\":%llu,"
            "\"t_libaoint_s\":%.6f,\"t_libint2_s\":%.6f,\"t_qcint_s\":%.6f,"
            "\"ratio_ao_li\":%.4f,\"ratio_ao_qc\":%.4f}\n",
            mol_name.c_str(), basis_name.c_str(), nsh, ctx.nbf(), ctx.max_l(), d,
            static_cast<unsigned long long>(nquartets),
            t_ao, t_li, t_qc, t_ao / t_li, t_ao / t_qc);
        std::fflush(stdout);
    }
}

// ---------------------------------------------------------------------------
// Mode 3: Cauchy-Schwarz screening accuracy & timing sweep (d0, d1, d2)
// ---------------------------------------------------------------------------

// Physical spatially-localized positive-definite model density matrix D_{mu,nu}
// with max |D_{mu,nu}| <= 0.5, so unit-density screening (P_max = 1.0) also
// bounds contracted Fock, gradient, and Hessian contributions cleanly.
std::vector<double> build_model_density(const libaoint::BasisContext& ctx)
{
    const std::size_t nbf = ctx.nbf();
    const int nsh = ctx.nshells();
    std::vector<std::array<double, 3>> bf_pos(nbf);
    for (int s = 0; s < nsh; ++s) {
        const auto pos = ctx.shell_origin(s);
        const std::size_t off = ctx.shell_bf_offset(s);
        const std::size_t sz = ctx.shell_size(s);
        for (std::size_t a = 0; a < sz; ++a) {
            bf_pos[off + a] = pos;
        }
    }
    std::vector<double> dm(nbf * nbf, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
            const double dx = bf_pos[mu][0] - bf_pos[nu][0];
            const double dy = bf_pos[mu][1] - bf_pos[nu][1];
            const double dz = bf_pos[mu][2] - bf_pos[nu][2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double di = static_cast<double>(mu) - static_cast<double>(nu);
            dm[mu * nbf + nu] = 0.45 * std::exp(-0.18 * r2 - 0.03 * di * di);
        }
    }
    return dm;
}

void accum_fock_quartet(
    const libaoint::BasisContext& ctx,
    int i, int j, int k, int l,
    const double* eri,
    const std::vector<double>& dm,
    std::vector<double>& fock)
{
    const std::size_t nbf = ctx.nbf();
    const std::size_t ni = ctx.shell_size(i), nj = ctx.shell_size(j);
    const std::size_t nk = ctx.shell_size(k), nl = ctx.shell_size(l);
    const std::size_t oi = ctx.shell_bf_offset(i), oj = ctx.shell_bf_offset(j);
    const std::size_t ok = ctx.shell_bf_offset(k), ol = ctx.shell_bf_offset(l);

    double deg = 1.0;
    if (i != j) deg *= 2.0;
    if (k != l) deg *= 2.0;
    if (tri_pair_index(i, j) != tri_pair_index(k, l)) deg *= 2.0;

    std::size_t idx = 0;
    for (std::size_t a = 0; a < ni; ++a) {
        const std::size_t mu = oi + a;
        for (std::size_t b = 0; b < nj; ++b) {
            const std::size_t nu = oj + b;
            for (std::size_t c = 0; c < nk; ++c) {
                const std::size_t ka = ok + c;
                for (std::size_t d = 0; d < nl; ++d, ++idx) {
                    const std::size_t la = ol + d;
                    const double v = 0.125 * deg * eri[idx];
                    // Symmetrized 8-fold RHF 2e Fock G = J - 0.5 K
                    fock[mu * nbf + nu] += 4.0 * v * dm[ka * nbf + la];
                    fock[nu * nbf + mu] += 4.0 * v * dm[ka * nbf + la];
                    fock[ka * nbf + la] += 4.0 * v * dm[mu * nbf + nu];
                    fock[la * nbf + ka] += 4.0 * v * dm[mu * nbf + nu];
                    fock[mu * nbf + ka] -= v * dm[nu * nbf + la];
                    fock[ka * nbf + mu] -= v * dm[nu * nbf + la];
                    fock[mu * nbf + la] -= v * dm[nu * nbf + ka];
                    fock[la * nbf + mu] -= v * dm[nu * nbf + ka];
                    fock[nu * nbf + ka] -= v * dm[mu * nbf + la];
                    fock[ka * nbf + nu] -= v * dm[mu * nbf + la];
                    fock[nu * nbf + la] -= v * dm[mu * nbf + ka];
                    fock[la * nbf + nu] -= v * dm[mu * nbf + ka];
                }
            }
        }
    }
}

void build_quartet_pdm(
    const libaoint::BasisContext& ctx,
    int i, int j, int k, int l,
    const std::vector<double>& dm,
    std::vector<double>& w_pdm)
{
    const std::size_t nbf = ctx.nbf();
    const std::size_t ni = ctx.shell_size(i), nj = ctx.shell_size(j);
    const std::size_t nk = ctx.shell_size(k), nl = ctx.shell_size(l);
    const std::size_t oi = ctx.shell_bf_offset(i), oj = ctx.shell_bf_offset(j);
    const std::size_t ok = ctx.shell_bf_offset(k), ol = ctx.shell_bf_offset(l);
    w_pdm.resize(ni * nj * nk * nl);

    double deg = 1.0;
    if (i != j) deg *= 2.0;
    if (k != l) deg *= 2.0;
    if (tri_pair_index(i, j) != tri_pair_index(k, l)) deg *= 2.0;

    std::size_t idx = 0;
    for (std::size_t a = 0; a < ni; ++a) {
        const std::size_t mu = oi + a;
        for (std::size_t b = 0; b < nj; ++b) {
            const std::size_t nu = oj + b;
            const double d_mn = dm[mu * nbf + nu];
            for (std::size_t c = 0; c < nk; ++c) {
                const std::size_t ka = ok + c;
                const double d_mk = dm[mu * nbf + ka];
                const double d_nk = dm[nu * nbf + ka];
                for (std::size_t d = 0; d < nl; ++d, ++idx) {
                    const std::size_t la = ol + d;
                    const double gamma =
                        0.5 * d_mn * dm[ka * nbf + la] -
                        0.125 * (d_mk * dm[nu * nbf + la] + d_nk * dm[mu * nbf + la]);
                    w_pdm[idx] = deg * gamma;
                }
            }
        }
    }
}

std::pair<double, double> vec_diff_stats(const std::vector<double>& a,
                                         const std::vector<double>& b)
{
    double mx = 0.0;
    long double s2 = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = std::abs(a[i] - b[i]);
        mx = std::max(mx, d);
        s2 += static_cast<long double>(d) * static_cast<long double>(d);
    }
    const double rms = a.empty() ? 0.0 : std::sqrt(static_cast<double>(s2 / a.size()));
    return {mx, rms};
}

void run_schwarz_sweep_mode(const std::string& mol_name,
                            const std::string& basis_name,
                            int max_deriv,
                            bool audit_omitted)
{
    const std::string xyz = make_molecule_xyz(mol_name);
    std::istringstream is1(xyz), is2(xyz);
    const auto la = libint2::read_dotxyz(is1);
    const auto ma = libaoint::read_dotxyz(is2);
    libint2::BasisSet lb(basis_name, la);
    libaoint::BasisSet mb(basis_name, ma);
    libaoint::BasisContext ctx(mb);

    const int eff_max_d = [&]() {
        int dm = -1;
        for (int d = 0; d <= max_deriv; ++d) {
            if (ctx.max_l() <= libaoint::max_am(d)) dm = d;
        }
        return dm;
    }();
    if (eff_max_d < 0) return;

    QcintContext qc(ma, ctx, eff_max_d);

    const int nsh = ctx.nshells();
    const std::size_t nbf = ctx.nbf();
    const int natoms = ctx.natoms();
    const std::size_t npair =
        static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh + 1) / 2;
    const std::uint64_t total_quartets =
        static_cast<std::uint64_t>(npair) * static_cast<std::uint64_t>(npair + 1) / 2;

    const auto dm = build_model_density(ctx);
    const std::array<double, 3> taus{{1.0e-12, 1.0e-10, 1.0e-8}};
    volatile double sink = 0.0;

    // Measure SchwarzBounds table construction times for order 0, 1, 2
    const double t_build_b0 = measure_adaptive_sec([&]() {
        libaoint::SchwarzBounds b(ctx, libaoint::Operator::coulomb, 0);
        sink = b.emax();
    }, 0.05);
    const double t_build_b1 = (eff_max_d >= 1) ? measure_adaptive_sec([&]() {
        libaoint::SchwarzBounds b(ctx, libaoint::Operator::coulomb, 1);
        sink = b.dmax();
    }, 0.05) : 0.0;
    const double t_build_b2 = (eff_max_d >= 2) ? measure_adaptive_sec([&]() {
        libaoint::SchwarzBounds b(ctx, libaoint::Operator::coulomb, 2);
        sink = b.hmax();
    }, 0.05) : 0.0;

    libaoint::SchwarzBounds bounds(ctx, libaoint::Operator::coulomb, eff_max_d);

    std::printf(
        "JSON:{\"mode\":\"schwarz_setup\",\"mol\":\"%s\",\"basis\":\"%s\","
        "\"nshells\":%d,\"nbf\":%zu,\"natoms\":%d,\"npairs\":%zu,\"quartets\":%llu,"
        "\"build_d0_ms\":%.4f,\"build_d1_ms\":%.4f,\"build_d2_ms\":%.4f}\n",
        mol_name.c_str(), basis_name.c_str(), nsh, nbf, natoms, npair,
        static_cast<unsigned long long>(total_quartets),
        t_build_b0 * 1e3, t_build_b1 * 1e3, t_build_b2 * 1e3);
    std::fflush(stdout);

    // =========================================================================
    // d0: Two-electron repulsion integrals + 2e Fock matrix
    // =========================================================================
    {
        libaoint::Evaluator ev0(ctx, libaoint::Operator::coulomb, 0, 0.0);
        libaoint::Workspace ws0;
        std::vector<double> buf0(ev0.max_buffer_size());

        const double t_ao_unscr = measure_adaptive_sec([&]() {
            double acc = 0.0;
            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j <= i; ++j)
                    for (int k = 0; k <= i; ++k)
                        for (int l = 0; l <= (k == i ? j : k); ++l) {
                            ev0.compute2(i, j, k, l, buf0.data(), ws0, 0.0);
                            acc += buf0[0];
                        }
            sink = acc;
        });

        libint2::Engine li0_unscr(libint2::Operator::coulomb, lb.max_nprim(),
                                  static_cast<int>(lb.max_l()), 0, 0.0);
        const double t_li_unscr = measure_adaptive_sec([&]() {
            double acc = 0.0;
            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j <= i; ++j)
                    for (int k = 0; k <= i; ++k)
                        for (int l = 0; l <= (k == i ? j : k); ++l) {
                            const auto& r = li0_unscr.compute(
                                lb[static_cast<std::size_t>(i)], lb[static_cast<std::size_t>(j)],
                                lb[static_cast<std::size_t>(k)], lb[static_cast<std::size_t>(l)]);
                            if (r[0]) acc += r[0][0];
                        }
            sink = acc;
        });

        const double t_qc_unscr = measure_adaptive_sec([&]() {
            double acc = 0.0;
            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j <= i; ++j)
                    for (int k = 0; k <= i; ++k)
                        for (int l = 0; l <= (k == i ? j : k); ++l)
                            acc += qc.call_kernel_d0(i, j, k, l);
            sink = acc;
        });

        // Reference unscreened Fock matrix + optional per-quartet exact max|I| (O(N_sh^2) NOT O(N^4):
        // stream omitted-error audit directly without storing N_quartets array!)
        std::vector<double> fock_ref(nbf * nbf, 0.0);
        if (audit_omitted) {
            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j <= i; ++j)
                    for (int k = 0; k <= i; ++k)
                        for (int l = 0; l <= (k == i ? j : k); ++l) {
                            ev0.compute2(i, j, k, l, buf0.data(), ws0, 0.0);
                            accum_fock_quartet(ctx, i, j, k, l, buf0.data(), dm, fock_ref);
                        }
        }

        for (double tau : taus) {
            std::uint64_t kept_ao = 0;
            const double t_ao_scr_eval = measure_adaptive_sec([&]() {
                const auto pairs = bounds.significant_pairs_d0(tau);
                const std::size_t np = pairs.size();
                double acc = 0.0;
                std::uint64_t cnt = 0;
                for (std::size_t a = 0; a < np; ++a) {
                    const auto& pa = pairs[a];
                    if (pa.norm * pairs[0].norm < tau) break;
                    const std::size_t ij_tri = tri_pair_index(pa.i, pa.j);
                    for (std::size_t b = 0; b < np; ++b) {
                        const auto& pb = pairs[b];
                        if (pa.norm * pb.norm < tau) break;
                        const std::size_t kl_tri = tri_pair_index(pb.i, pb.j);
                        if (kl_tri > ij_tri) continue;
                        ev0.compute2(pa.i, pa.j, pb.i, pb.j, buf0.data(), ws0, 0.0);
                        acc += buf0[0];
                        ++cnt;
                    }
                }
                kept_ao = cnt;
                sink = acc;
            });
            const double t_ao_scr_tot = t_build_b0 + t_ao_scr_eval;

            // libint2 built-in primitive screening (Original heuristic)
            libint2::Engine li0_tau(
                libint2::Operator::coulomb, lb.max_nprim(),
                static_cast<int>(lb.max_l()), 0, tau,
                libint2::operator_traits<libint2::Operator::coulomb>::default_params(),
                libint2::BraKet::invalid,
                libint2::ScreeningMethod::Original);
            std::uint64_t kept_li = 0;
            const double t_li_scr = measure_adaptive_sec([&]() {
                double acc = 0.0;
                std::uint64_t cnt = 0;
                for (int i = 0; i < nsh; ++i)
                    for (int j = 0; j <= i; ++j)
                        for (int k = 0; k <= i; ++k)
                            for (int l = 0; l <= (k == i ? j : k); ++l) {
                                const auto& r = li0_tau.compute(
                                    lb[static_cast<std::size_t>(i)], lb[static_cast<std::size_t>(j)],
                                    lb[static_cast<std::size_t>(k)], lb[static_cast<std::size_t>(l)]);
                                if (r[0]) {
                                    acc += r[0][0];
                                    ++cnt;
                                }
                            }
                kept_li = cnt;
                sink = acc;
            });

            // Apple-to-apple external Schwarz pair list driving libint2 and qcint (at tau = 1e-10)
            double t_li_ext = 0.0;
            double t_qc_ext = 0.0;
            if (std::abs(tau - 1.0e-10) < 1.0e-15) {
                libint2::Engine li0_ext(libint2::Operator::coulomb, lb.max_nprim(),
                                        static_cast<int>(lb.max_l()), 0, 0.0);
                t_li_ext = measure_adaptive_sec([&]() {
                    const auto pairs = bounds.significant_pairs_d0(tau);
                    const std::size_t np = pairs.size();
                    double acc = 0.0;
                    for (std::size_t a = 0; a < np; ++a) {
                        const auto& pa = pairs[a];
                        if (pa.norm * pairs[0].norm < tau) break;
                        const std::size_t ij_tri = tri_pair_index(pa.i, pa.j);
                        for (std::size_t b = 0; b < np; ++b) {
                            const auto& pb = pairs[b];
                            if (pa.norm * pb.norm < tau) break;
                            if (tri_pair_index(pb.i, pb.j) > ij_tri) continue;
                            const auto& r = li0_ext.compute(
                                lb[static_cast<std::size_t>(pa.i)], lb[static_cast<std::size_t>(pa.j)],
                                lb[static_cast<std::size_t>(pb.i)], lb[static_cast<std::size_t>(pb.j)]);
                            if (r[0]) acc += r[0][0];
                        }
                    }
                    sink = acc;
                });

                t_qc_ext = measure_adaptive_sec([&]() {
                    const auto pairs = bounds.significant_pairs_d0(tau);
                    const std::size_t np = pairs.size();
                    double acc = 0.0;
                    for (std::size_t a = 0; a < np; ++a) {
                        const auto& pa = pairs[a];
                        if (pa.norm * pairs[0].norm < tau) break;
                        const std::size_t ij_tri = tri_pair_index(pa.i, pa.j);
                        for (std::size_t b = 0; b < np; ++b) {
                            const auto& pb = pairs[b];
                            if (pa.norm * pb.norm < tau) break;
                            if (tri_pair_index(pb.i, pb.j) > ij_tri) continue;
                            acc += qc.call_kernel_d0(pa.i, pa.j, pb.i, pb.j);
                        }
                    }
                    sink = acc;
                });
            }

            // Audit omitted errors & contracted Fock accuracy (streaming, O(N_bf^2) memory!)
            double ao_max_omit = 0.0;
            std::uint64_t ao_false_omit = 0;
            double li_max_err = 0.0;
            std::uint64_t li_false_omit = 0;
            double fock_ao_max = 0.0, fock_ao_rms = 0.0;
            double fock_li_max = 0.0, fock_li_rms = 0.0;

            if (audit_omitted) {
                std::vector<double> fock_ao(nbf * nbf, 0.0);
                std::vector<double> fock_li(nbf * nbf, 0.0);
                for (int i = 0; i < nsh; ++i)
                    for (int j = 0; j <= i; ++j)
                        for (int k = 0; k <= i; ++k)
                            for (int l = 0; l <= (k == i ? j : k); ++l) {
                                const std::size_t nf = ev0.shellset_size(i, j, k, l);
                                ev0.compute2(i, j, k, l, buf0.data(), ws0, 0.0);
                                double qmax = 0.0;
                                for (std::size_t m = 0; m < nf; ++m) {
                                    qmax = std::max(qmax, std::abs(buf0[m]));
                                }
                                if (bounds.quartet_bound_d0(i, j, k, l) >= tau) {
                                    accum_fock_quartet(ctx, i, j, k, l, buf0.data(), dm, fock_ao);
                                } else {
                                    ao_max_omit = std::max(ao_max_omit, qmax);
                                    if (qmax >= tau * (1.0 + 1e-11)) ++ao_false_omit;
                                }

                                const auto& lr = li0_tau.compute(
                                    lb[static_cast<std::size_t>(i)], lb[static_cast<std::size_t>(j)],
                                    lb[static_cast<std::size_t>(k)], lb[static_cast<std::size_t>(l)]);
                                if (lr[0] != nullptr) {
                                    accum_fock_quartet(ctx, i, j, k, l, lr[0], dm, fock_li);
                                    for (std::size_t m = 0; m < nf; ++m) {
                                        li_max_err = std::max(li_max_err, std::abs(buf0[m] - lr[0][m]));
                                    }
                                } else {
                                    li_max_err = std::max(li_max_err, qmax);
                                    if (qmax >= tau * (1.0 + 1e-11)) ++li_false_omit;
                                }
                            }
                std::tie(fock_ao_max, fock_ao_rms) = vec_diff_stats(fock_ao, fock_ref);
                std::tie(fock_li_max, fock_li_rms) = vec_diff_stats(fock_li, fock_ref);
            }

            std::printf(
                "JSON:{\"mode\":\"schwarz_d0\",\"mol\":\"%s\",\"basis\":\"%s\","
                "\"nshells\":%d,\"nbf\":%zu,\"quartets\":%llu,\"tau\":%.1e,"
                "\"t_ao_unscr_s\":%.6f,\"t_li_unscr_s\":%.6f,\"t_qc_unscr_s\":%.6f,"
                "\"t_ao_schwarz_eval_s\":%.6f,\"t_ao_schwarz_tot_s\":%.6f,"
                "\"t_li_builtin_s\":%.6f,\"t_li_ext_schwarz_s\":%.6f,\"t_qc_ext_schwarz_s\":%.6f,"
                "\"kept_ao\":%llu,\"kept_li\":%llu,"
                "\"ao_max_omit\":%.3e,\"ao_false_omit\":%llu,"
                "\"li_max_err\":%.3e,\"li_false_omit\":%llu,"
                "\"fock_ao_max\":%.3e,\"fock_ao_rms\":%.3e,"
                "\"fock_li_max\":%.3e,\"fock_li_rms\":%.3e}\n",
                mol_name.c_str(), basis_name.c_str(), nsh, nbf,
                static_cast<unsigned long long>(total_quartets), tau,
                t_ao_unscr, t_li_unscr, t_qc_unscr,
                t_ao_scr_eval, t_ao_scr_tot,
                t_li_scr, t_li_ext, t_qc_ext,
                static_cast<unsigned long long>(kept_ao),
                static_cast<unsigned long long>(kept_li),
                ao_max_omit, static_cast<unsigned long long>(ao_false_omit),
                li_max_err, static_cast<unsigned long long>(li_false_omit),
                fock_ao_max, fock_ao_rms,
                fock_li_max, fock_li_rms);
            std::fflush(stdout);
        }
    }

    // =========================================================================
    // d1: 1st nuclear derivatives + 2e RHF nuclear gradient
    //     Compares: Bilinear+BOUND (`compute_deriv1_atoms`), Class+BOUND,
    //     libint2 (unscreened & prec=tau), and qcint 6.2.0
    // =========================================================================
    if (eff_max_d >= 1) {
        libaoint::Evaluator ev1(ctx, libaoint::Operator::coulomb, 1, 0.0);
        libaoint::Workspace ws1;
        std::vector<double> buf1(ev1.max_buffer_size());

        const double t_ao_unscr = measure_adaptive_sec([&]() {
            double acc = 0.0;
            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j <= i; ++j)
                    for (int k = 0; k <= i; ++k)
                        for (int l = 0; l <= (k == i ? j : k); ++l) {
                            ev1.compute2(i, j, k, l, buf1.data(), ws1, 0.0);
                            acc += buf1[0];
                        }
            sink = acc;
        });

        libint2::Engine li1_unscr(libint2::Operator::coulomb, lb.max_nprim(),
                                  static_cast<int>(lb.max_l()), 1, 0.0);
        const double t_li_unscr = measure_adaptive_sec([&]() {
            double acc = 0.0;
            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j <= i; ++j)
                    for (int k = 0; k <= i; ++k)
                        for (int l = 0; l <= (k == i ? j : k); ++l) {
                            const auto& r = li1_unscr.compute(
                                lb[static_cast<std::size_t>(i)], lb[static_cast<std::size_t>(j)],
                                lb[static_cast<std::size_t>(k)], lb[static_cast<std::size_t>(l)]);
                            if (r[0]) acc += r[0][0];
                        }
            sink = acc;
        });

        const double t_qc_unscr = measure_adaptive_sec([&]() {
            double acc = 0.0;
            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j <= i; ++j)
                    for (int k = 0; k <= i; ++k)
                        for (int l = 0; l <= (k == i ? j : k); ++l)
                            acc += qc.call_kernel_d1(ctx, i, j, k, l);
            sink = acc;
        });

        std::vector<double> grad_ref(static_cast<std::size_t>(natoms * 3), 0.0);
        std::vector<double> w_pdm;
        if (audit_omitted) {
            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j <= i; ++j)
                    for (int k = 0; k <= i; ++k)
                        for (int l = 0; l <= (k == i ? j : k); ++l) {
                            const std::size_t nf = ev1.shellset_size(i, j, k, l);
                            ev1.compute2(i, j, k, l, buf1.data(), ws1, 0.0);
                            build_quartet_pdm(ctx, i, j, k, l, dm, w_pdm);
                            const std::array<int, 4> ats{
                                ctx.shell_atom(i), ctx.shell_atom(j),
                                ctx.shell_atom(k), ctx.shell_atom(l)};
                            for (int slot = 0; slot < 4; ++slot) {
                                const int at = ats[static_cast<std::size_t>(slot)];
                                if (at < 0) continue;
                                for (int u = 0; u < 3; ++u) {
                                    const double* blk =
                                        buf1.data() + static_cast<std::size_t>(3 * slot + u) * nf;
                                    double dot = 0.0;
                                    for (std::size_t m = 0; m < nf; ++m) dot += w_pdm[m] * blk[m];
                                    grad_ref[static_cast<std::size_t>(at * 3 + u)] += dot;
                                }
                            }
                        }
        }

        for (double tau : taus) {
            // 1. Bilinear + BOUND (`Deriv1Screener` + `compute_deriv1_atoms`)
            std::uint64_t kept_bil = 0;
            const double t_ao_bil_eval = measure_adaptive_sec([&]() {
                libaoint::Deriv1Screener scr(bounds, tau, 1.0);
                double acc = 0.0;
                std::uint64_t cnt = 0;
                std::array<double*, 12> ptrs{};
                scr.for_each_candidate([&](const libaoint::Deriv1QuartetCandidate& c) {
                    const auto pl = ev1.plan_deriv1_atoms(
                        c.i, c.j, c.k, c.l, c.axis_mask, &bounds, tau, 1.0);
                    if (pl.active_axes == 0u) return;
                    const std::size_t nf = ev1.shellset_size(c.i, c.j, c.k, c.l);
                    ptrs.fill(nullptr);
                    for (int g = 0; g < pl.group_count; ++g) {
                        if (g == pl.skipped_group) continue;
                        const std::uint8_t gm = pl.axis_mask_of_group[static_cast<std::size_t>(g)];
                        for (int u = 0; u < 3; ++u) {
                            if (gm & (1u << u)) {
                                ptrs[static_cast<std::size_t>(3 * g + u)] =
                                    buf1.data() + static_cast<std::size_t>(3 * g + u) * nf;
                            }
                        }
                    }
                    if (ev1.compute_deriv1_atoms(c.i, c.j, c.k, c.l, pl, ptrs.data(), ws1, 0.0)) {
                        acc += buf1[0];
                        ++cnt;
                    }
                });
                kept_bil = cnt;
                sink = acc;
            });
            const double t_ao_bil_tot = t_build_b1 + t_ao_bil_eval;

            // 2. libint2 built-in primitive screening (prec = tau)
            libint2::Engine li1_tau(
                libint2::Operator::coulomb, lb.max_nprim(),
                static_cast<int>(lb.max_l()), 1, tau,
                libint2::operator_traits<libint2::Operator::coulomb>::default_params(),
                libint2::BraKet::invalid,
                libint2::ScreeningMethod::Original);
            std::uint64_t kept_li = 0;
            const double t_li_scr = measure_adaptive_sec([&]() {
                double acc = 0.0;
                std::uint64_t cnt = 0;
                for (int i = 0; i < nsh; ++i)
                    for (int j = 0; j <= i; ++j)
                        for (int k = 0; k <= i; ++k)
                            for (int l = 0; l <= (k == i ? j : k); ++l) {
                                const auto& r = li1_tau.compute(
                                    lb[static_cast<std::size_t>(i)], lb[static_cast<std::size_t>(j)],
                                    lb[static_cast<std::size_t>(k)], lb[static_cast<std::size_t>(l)]);
                                if (r[0]) {
                                    acc += r[0][0];
                                    ++cnt;
                                }
                            }
                kept_li = cnt;
                sink = acc;
            });

            // 3. Apple-to-apple: feed surviving Bilinear candidate list to libint2 & qcint (at tau = 1e-10)
            double t_li_ext = 0.0;
            double t_qc_ext = 0.0;
            if (std::abs(tau - 1.0e-10) < 1.0e-15) {
                libint2::Engine li1_ext(libint2::Operator::coulomb, lb.max_nprim(),
                                        static_cast<int>(lb.max_l()), 1, 0.0);
                t_li_ext = measure_adaptive_sec([&]() {
                    libaoint::Deriv1Screener scr(bounds, tau, 1.0);
                    double acc = 0.0;
                    scr.for_each_candidate([&](const libaoint::Deriv1QuartetCandidate& c) {
                        const auto& r = li1_ext.compute(
                            lb[static_cast<std::size_t>(c.i)], lb[static_cast<std::size_t>(c.j)],
                            lb[static_cast<std::size_t>(c.k)], lb[static_cast<std::size_t>(c.l)]);
                        if (r[0]) acc += r[0][0];
                    });
                    sink = acc;
                });

                t_qc_ext = measure_adaptive_sec([&]() {
                    libaoint::Deriv1Screener scr(bounds, tau, 1.0);
                    double acc = 0.0;
                    scr.for_each_candidate([&](const libaoint::Deriv1QuartetCandidate& c) {
                        acc += qc.call_kernel_d1(ctx, c.i, c.j, c.k, c.l);
                    });
                    sink = acc;
                });
            }

            // Audit zero false omissions (per-atom derivative blocks) & 2e RHF gradient error
            double ao_max_omit = 0.0;
            std::uint64_t ao_false_omit = 0;
            double li_max_err = 0.0;
            std::uint64_t li_false_omit = 0;
            double grad_bil_max = 0.0, grad_bil_rms = 0.0;
            double grad_li_max = 0.0, grad_li_rms = 0.0;

            if (audit_omitted) {
                std::vector<double> grad_bil(static_cast<std::size_t>(natoms * 3), 0.0);
                std::vector<double> grad_li(static_cast<std::size_t>(natoms * 3), 0.0);
                std::vector<double> grp_buf(ev1.max_buffer_size());

                // Accumulate Bilinear+BOUND gradient + audit per-atom omitted error vs exact
                for (int i = 0; i < nsh; ++i)
                    for (int j = 0; j <= i; ++j)
                        for (int k = 0; k <= i; ++k)
                            for (int l = 0; l <= (k == i ? j : k); ++l) {
                                const std::size_t nf = ev1.shellset_size(i, j, k, l);
                                ev1.compute2(i, j, k, l, buf1.data(), ws1, 0.0);
                                build_quartet_pdm(ctx, i, j, k, l, dm, w_pdm);
                                const std::array<int, 4> ats{
                                    ctx.shell_atom(i), ctx.shell_atom(j),
                                    ctx.shell_atom(k), ctx.shell_atom(l)};

                                // Exact per-atom blocks on this quartet
                                const auto full_pl = ev1.plan_deriv1_atoms(i, j, k, l);
                                const auto scr_pl = ev1.plan_deriv1_atoms(
                                    i, j, k, l, 0x07u, &bounds, tau, 1.0);

                                std::fill(grp_buf.begin(),
                                          grp_buf.begin() + static_cast<std::size_t>(full_pl.group_count * 3) * nf,
                                          0.0);
                                if (scr_pl.group_count >= 2 && scr_pl.active_axes != 0u) {
                                    std::array<double*, 12> ptrs{};
                                    for (int g = 0; g < scr_pl.group_count; ++g) {
                                        if (g == scr_pl.skipped_group) continue;
                                        const std::uint8_t gm =
                                            scr_pl.axis_mask_of_group[static_cast<std::size_t>(g)];
                                        for (int u = 0; u < 3; ++u) {
                                            if (gm & (1u << u)) {
                                                ptrs[static_cast<std::size_t>(3 * g + u)] =
                                                    grp_buf.data() +
                                                    static_cast<std::size_t>(3 * g + u) * nf;
                                            }
                                        }
                                    }
                                    ev1.compute_deriv1_atoms(
                                        i, j, k, l, scr_pl, ptrs.data(), ws1, 0.0);
                                    if (scr_pl.skipped_group >= 0) {
                                        for (int u = 0; u < 3; ++u) {
                                            double* dst_sk =
                                                grp_buf.data() +
                                                static_cast<std::size_t>(3 * scr_pl.skipped_group + u) * nf;
                                            for (int g = 0; g < scr_pl.group_count; ++g) {
                                                if (g == scr_pl.skipped_group) continue;
                                                if ((scr_pl.axis_mask_of_group[static_cast<std::size_t>(g)] &
                                                     (1u << u)) == 0u) continue;
                                                const double* src =
                                                    grp_buf.data() +
                                                    static_cast<std::size_t>(3 * g + u) * nf;
                                                for (std::size_t m = 0; m < nf; ++m) dst_sk[m] -= src[m];
                                            }
                                        }
                                    }
                                    for (int g = 0; g < scr_pl.group_count; ++g) {
                                        const int at = scr_pl.atom_of_group[static_cast<std::size_t>(g)];
                                        if (at < 0) continue;
                                        for (int u = 0; u < 3; ++u) {
                                            const double* blk =
                                                grp_buf.data() +
                                                static_cast<std::size_t>(3 * g + u) * nf;
                                            double dot = 0.0;
                                            for (std::size_t m = 0; m < nf; ++m) dot += w_pdm[m] * blk[m];
                                            grad_bil[static_cast<std::size_t>(at * 3 + u)] += dot;
                                        }
                                    }
                                }

                                // Compare exact atomic group blocks vs screened atomic group blocks
                                if (full_pl.group_count >= 2) {
                                    for (int g = 0; g < full_pl.group_count; ++g) {
                                        const std::uint8_t cm =
                                            full_pl.center_mask_of_group[static_cast<std::size_t>(g)];
                                        for (int u = 0; u < 3; ++u) {
                                            const double* scr_blk =
                                                grp_buf.data() +
                                                static_cast<std::size_t>(3 * g + u) * nf;
                                            double g_err = 0.0;
                                            for (std::size_t m = 0; m < nf; ++m) {
                                                double ex = 0.0;
                                                for (int pos = 0; pos < 4; ++pos) {
                                                    if (cm & (1u << pos)) {
                                                        ex += buf1[static_cast<std::size_t>(3 * pos + u) * nf + m];
                                                    }
                                                }
                                                g_err = std::max(g_err, std::abs(ex - scr_blk[m]));
                                            }
                                            ao_max_omit = std::max(ao_max_omit, g_err);
                                            if (g_err >= tau * (1.0 + 1e-11)) ++ao_false_omit;
                                        }
                                    }
                                }

                                // libint2 audit
                                const auto& lr = li1_tau.compute(
                                    lb[static_cast<std::size_t>(i)], lb[static_cast<std::size_t>(j)],
                                    lb[static_cast<std::size_t>(k)], lb[static_cast<std::size_t>(l)]);
                                if (lr[0] != nullptr) {
                                    for (int slot = 0; slot < 4; ++slot) {
                                        const int at = ats[static_cast<std::size_t>(slot)];
                                        for (int u = 0; u < 3; ++u) {
                                            const std::size_t t = static_cast<std::size_t>(3 * slot + u);
                                            for (std::size_t m = 0; m < nf; ++m) {
                                                li_max_err = std::max(
                                                    li_max_err,
                                                    std::abs(buf1[t * nf + m] - lr[t][m]));
                                            }
                                            if (at >= 0) {
                                                double dot = 0.0;
                                                for (std::size_t m = 0; m < nf; ++m) dot += w_pdm[m] * lr[t][m];
                                                grad_li[static_cast<std::size_t>(at * 3 + u)] += dot;
                                            }
                                        }
                                    }
                                } else {
                                    double qmax = 0.0;
                                    for (std::size_t m = 0; m < 12 * nf; ++m) {
                                        qmax = std::max(qmax, std::abs(buf1[m]));
                                    }
                                    li_max_err = std::max(li_max_err, qmax);
                                    if (qmax >= tau * (1.0 + 1e-11)) ++li_false_omit;
                                }
                            }
                std::tie(grad_bil_max, grad_bil_rms) = vec_diff_stats(grad_bil, grad_ref);
                std::tie(grad_li_max, grad_li_rms) = vec_diff_stats(grad_li, grad_ref);
            }

            std::printf(
                "JSON:{\"mode\":\"schwarz_d1\",\"mol\":\"%s\",\"basis\":\"%s\","
                "\"nshells\":%d,\"nbf\":%zu,\"quartets\":%llu,\"tau\":%.1e,"
                "\"t_ao_unscr_s\":%.6f,\"t_li_unscr_s\":%.6f,\"t_qc_unscr_s\":%.6f,"
                "\"t_ao_bilinear_eval_s\":%.6f,\"t_ao_bilinear_tot_s\":%.6f,"
                "\"t_li_builtin_s\":%.6f,\"t_li_ext_schwarz_s\":%.6f,\"t_qc_ext_schwarz_s\":%.6f,"
                "\"kept_bilinear\":%llu,\"kept_li\":%llu,"
                "\"ao_max_omit\":%.3e,\"ao_false_omit\":%llu,"
                "\"li_max_err\":%.3e,\"li_false_omit\":%llu,"
                "\"grad_ao_max\":%.3e,\"grad_ao_rms\":%.3e,"
                "\"grad_li_max\":%.3e,\"grad_li_rms\":%.3e}\n",
                mol_name.c_str(), basis_name.c_str(), nsh, nbf,
                static_cast<unsigned long long>(total_quartets), tau,
                t_ao_unscr, t_li_unscr, t_qc_unscr,
                t_ao_bil_eval, t_ao_bil_tot,
                t_li_scr, t_li_ext, t_qc_ext,
                static_cast<unsigned long long>(kept_bil),
                static_cast<unsigned long long>(kept_li),
                ao_max_omit, static_cast<unsigned long long>(ao_false_omit),
                li_max_err, static_cast<unsigned long long>(li_false_omit),
                grad_bil_max, grad_bil_rms,
                grad_li_max, grad_li_rms);
            std::fflush(stdout);
        }
    }

    // =========================================================================
    // d2: 2nd nuclear derivatives + 2e RHF nuclear Hessian
    // =========================================================================
    if (eff_max_d >= 2) {
        libaoint::Evaluator ev2(ctx, libaoint::Operator::coulomb, 2, 0.0);
        libaoint::Workspace ws2;
        std::vector<double> buf2(ev2.max_buffer_size());

        const double t_ao_unscr = measure_adaptive_sec([&]() {
            double acc = 0.0;
            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j <= i; ++j)
                    for (int k = 0; k <= i; ++k)
                        for (int l = 0; l <= (k == i ? j : k); ++l) {
                            ev2.compute2(i, j, k, l, buf2.data(), ws2, 0.0);
                            acc += buf2[0];
                        }
            sink = acc;
        });

        libint2::Engine li2_unscr(libint2::Operator::coulomb, lb.max_nprim(),
                                  static_cast<int>(lb.max_l()), 2, 0.0);
        const double t_li_unscr = measure_adaptive_sec([&]() {
            double acc = 0.0;
            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j <= i; ++j)
                    for (int k = 0; k <= i; ++k)
                        for (int l = 0; l <= (k == i ? j : k); ++l) {
                            const auto& r = li2_unscr.compute(
                                lb[static_cast<std::size_t>(i)], lb[static_cast<std::size_t>(j)],
                                lb[static_cast<std::size_t>(k)], lb[static_cast<std::size_t>(l)]);
                            if (r[0]) acc += r[0][0];
                        }
            sink = acc;
        });

        const double t_qc_unscr = measure_adaptive_sec([&]() {
            double acc = 0.0;
            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j <= i; ++j)
                    for (int k = 0; k <= i; ++k)
                        for (int l = 0; l <= (k == i ? j : k); ++l)
                            acc += qc.call_kernel_d2(ctx, i, j, k, l);
            sink = acc;
        });

        const int ncoord = natoms * 3;
        std::vector<double> hess_ref(static_cast<std::size_t>(ncoord * ncoord), 0.0);
        std::vector<double> w_pdm;
        auto accum_hess = [&](int i, int j, int k, int l,
                              const double* const* ptrs78,
                              const double* flat78,
                              std::size_t nf,
                              std::vector<double>& hess) {
            build_quartet_pdm(ctx, i, j, k, l, dm, w_pdm);
            const std::array<int, 4> ats{
                ctx.shell_atom(i), ctx.shell_atom(j), ctx.shell_atom(k), ctx.shell_atom(l)};
            for (int p = 0; p < 12; ++p) {
                const int ap = ats[static_cast<std::size_t>(p / 3)];
                if (ap < 0) continue;
                const int cp = ap * 3 + (p % 3);
                for (int q = 0; q < 12; ++q) {
                    const int aq = ats[static_cast<std::size_t>(q / 3)];
                    if (aq < 0) continue;
                    const int cq = aq * 3 + (q % 3);
                    const std::size_t tid = deriv2_flat_index(p, q);
                    const double* blk = ptrs78 ? ptrs78[tid] : (flat78 + tid * nf);
                    double dot = 0.0;
                    for (std::size_t m = 0; m < nf; ++m) dot += w_pdm[m] * blk[m];
                    hess[static_cast<std::size_t>(cp * ncoord + cq)] += dot;
                }
            }
        };

        // Single-pass audit across all 3 taus so ev2.compute2(..., 0.0) runs ONCE!
        std::array<double, 3> ao_max_omit_arr{{0.0, 0.0, 0.0}};
        std::array<std::uint64_t, 3> ao_false_omit_arr{{0, 0, 0}};
        std::array<double, 3> li_max_err_arr{{0.0, 0.0, 0.0}};
        std::array<std::uint64_t, 3> li_false_omit_arr{{0, 0, 0}};
        std::array<double, 3> hess_ao_max_arr{{0.0, 0.0, 0.0}};
        std::array<double, 3> hess_ao_rms_arr{{0.0, 0.0, 0.0}};
        std::array<double, 3> hess_li_max_arr{{0.0, 0.0, 0.0}};
        std::array<double, 3> hess_li_rms_arr{{0.0, 0.0, 0.0}};

        if (audit_omitted) {
            std::array<libint2::Engine, 3> li2_taus{{
                libint2::Engine(libint2::Operator::coulomb, lb.max_nprim(),
                                static_cast<int>(lb.max_l()), 2, taus[0],
                                libint2::operator_traits<libint2::Operator::coulomb>::default_params(),
                                libint2::BraKet::invalid, libint2::ScreeningMethod::Original),
                libint2::Engine(libint2::Operator::coulomb, lb.max_nprim(),
                                static_cast<int>(lb.max_l()), 2, taus[1],
                                libint2::operator_traits<libint2::Operator::coulomb>::default_params(),
                                libint2::BraKet::invalid, libint2::ScreeningMethod::Original),
                libint2::Engine(libint2::Operator::coulomb, lb.max_nprim(),
                                static_cast<int>(lb.max_l()), 2, taus[2],
                                libint2::operator_traits<libint2::Operator::coulomb>::default_params(),
                                libint2::BraKet::invalid, libint2::ScreeningMethod::Original),
            }};
            std::array<std::vector<double>, 3> hess_ao_arr;
            std::array<std::vector<double>, 3> hess_li_arr;
            for (std::size_t ti = 0; ti < 3; ++ti) {
                hess_ao_arr[ti].assign(static_cast<std::size_t>(ncoord * ncoord), 0.0);
                hess_li_arr[ti].assign(static_cast<std::size_t>(ncoord * ncoord), 0.0);
            }

            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j <= i; ++j)
                    for (int k = 0; k <= i; ++k)
                        for (int l = 0; l <= (k == i ? j : k); ++l) {
                            const std::size_t nf = ev2.shellset_size(i, j, k, l);
                            ev2.compute2(i, j, k, l, buf2.data(), ws2, 0.0);
                            accum_hess(i, j, k, l, nullptr, buf2.data(), nf, hess_ref);

                            double qmax = 0.0;
                            for (std::size_t m = 0; m < 78 * nf; ++m) {
                                qmax = std::max(qmax, std::abs(buf2[m]));
                            }
                            const bool same_atom =
                                (ctx.shell_atom(i) >= 0 &&
                                 ctx.shell_atom(i) == ctx.shell_atom(j) &&
                                 ctx.shell_atom(i) == ctx.shell_atom(k) &&
                                 ctx.shell_atom(i) == ctx.shell_atom(l));
                            const double bnd2 = bounds.max_quartet_bound_d2(i, j, k, l);

                            for (std::size_t ti = 0; ti < 3; ++ti) {
                                const double tau = taus[ti];
                                if (bnd2 >= tau) {
                                    if (!same_atom) {
                                        accum_hess(i, j, k, l, nullptr, buf2.data(), nf, hess_ao_arr[ti]);
                                    }
                                } else {
                                    ao_max_omit_arr[ti] = std::max(ao_max_omit_arr[ti], qmax);
                                    if (qmax >= tau * (1.0 + 1e-11)) ++ao_false_omit_arr[ti];
                                }

                                const auto& lr = li2_taus[ti].compute(
                                    lb[static_cast<std::size_t>(i)], lb[static_cast<std::size_t>(j)],
                                    lb[static_cast<std::size_t>(k)], lb[static_cast<std::size_t>(l)]);
                                if (lr[0] != nullptr) {
                                    accum_hess(i, j, k, l, lr.data(), nullptr, nf, hess_li_arr[ti]);
                                    for (std::size_t t = 0; t < 78; ++t) {
                                        for (std::size_t m = 0; m < nf; ++m) {
                                            li_max_err_arr[ti] = std::max(
                                                li_max_err_arr[ti],
                                                std::abs(buf2[t * nf + m] - lr[t][m]));
                                        }
                                    }
                                } else {
                                    li_max_err_arr[ti] = std::max(li_max_err_arr[ti], qmax);
                                    if (qmax >= tau * (1.0 + 1e-11)) ++li_false_omit_arr[ti];
                                }
                            }
                        }
            for (std::size_t ti = 0; ti < 3; ++ti) {
                std::tie(hess_ao_max_arr[ti], hess_ao_rms_arr[ti]) =
                    vec_diff_stats(hess_ao_arr[ti], hess_ref);
                std::tie(hess_li_max_arr[ti], hess_li_rms_arr[ti]) =
                    vec_diff_stats(hess_li_arr[ti], hess_ref);
            }
        }

        for (std::size_t ti = 0; ti < 3; ++ti) {
            const double tau = taus[ti];
            std::uint64_t kept_ao_raw = 0;
            const double t_ao_raw_eval = measure_adaptive_sec([&]() {
                libaoint::Deriv2Screener scr(bounds, tau, 1.0, false);
                double acc = 0.0;
                std::uint64_t cnt = 0;
                scr.for_each_candidate([&](const libaoint::Deriv2QuartetCandidate& c) {
                    ev2.compute2(c.i, c.j, c.k, c.l, buf2.data(), ws2, 0.0);
                    acc += buf2[0];
                    ++cnt;
                });
                kept_ao_raw = cnt;
                sink = acc;
            });
            const double t_ao_raw_tot = t_build_b2 + t_ao_raw_eval;

            std::uint64_t kept_ao_hess = 0;
            const double t_ao_hess_eval = measure_adaptive_sec([&]() {
                libaoint::Deriv2Screener scr(bounds, tau, 1.0, true);
                double acc = 0.0;
                std::uint64_t cnt = 0;
                scr.for_each_candidate([&](const libaoint::Deriv2QuartetCandidate& c) {
                    ev2.compute2(c.i, c.j, c.k, c.l, buf2.data(), ws2, 0.0);
                    acc += buf2[0];
                    ++cnt;
                });
                kept_ao_hess = cnt;
                sink = acc;
            });
            const double t_ao_hess_tot = t_build_b2 + t_ao_hess_eval;

            libint2::Engine li2_tau(
                libint2::Operator::coulomb, lb.max_nprim(),
                static_cast<int>(lb.max_l()), 2, tau,
                libint2::operator_traits<libint2::Operator::coulomb>::default_params(),
                libint2::BraKet::invalid,
                libint2::ScreeningMethod::Original);
            std::uint64_t kept_li = 0;
            const double t_li_scr = measure_adaptive_sec([&]() {
                double acc = 0.0;
                std::uint64_t cnt = 0;
                for (int i = 0; i < nsh; ++i)
                    for (int j = 0; j <= i; ++j)
                        for (int k = 0; k <= i; ++k)
                            for (int l = 0; l <= (k == i ? j : k); ++l) {
                                const auto& r = li2_tau.compute(
                                    lb[static_cast<std::size_t>(i)], lb[static_cast<std::size_t>(j)],
                                    lb[static_cast<std::size_t>(k)], lb[static_cast<std::size_t>(l)]);
                                if (r[0]) {
                                    acc += r[0][0];
                                    ++cnt;
                                }
                            }
                kept_li = cnt;
                sink = acc;
            });

            // Apple-to-apple external Deriv2Screener driving libint2 and qcint (at tau = 1e-10)
            double t_li_ext = 0.0;
            double t_qc_ext = 0.0;
            if (std::abs(tau - 1.0e-10) < 1.0e-15) {
                libint2::Engine li2_ext(libint2::Operator::coulomb, lb.max_nprim(),
                                        static_cast<int>(lb.max_l()), 2, 0.0);
                t_li_ext = measure_adaptive_sec([&]() {
                    libaoint::Deriv2Screener scr(bounds, tau, 1.0, true);
                    double acc = 0.0;
                    scr.for_each_candidate([&](const libaoint::Deriv2QuartetCandidate& c) {
                        const auto& r = li2_ext.compute(
                            lb[static_cast<std::size_t>(c.i)], lb[static_cast<std::size_t>(c.j)],
                            lb[static_cast<std::size_t>(c.k)], lb[static_cast<std::size_t>(c.l)]);
                        if (r[0]) acc += r[0][0];
                    });
                    sink = acc;
                });

                t_qc_ext = measure_adaptive_sec([&]() {
                    libaoint::Deriv2Screener scr(bounds, tau, 1.0, true);
                    double acc = 0.0;
                    scr.for_each_candidate([&](const libaoint::Deriv2QuartetCandidate& c) {
                        acc += qc.call_kernel_d2(ctx, c.i, c.j, c.k, c.l);
                    });
                    sink = acc;
                });
            }

            const double ao_max_omit = ao_max_omit_arr[ti];
            const std::uint64_t ao_false_omit = ao_false_omit_arr[ti];
            const double li_max_err = li_max_err_arr[ti];
            const std::uint64_t li_false_omit = li_false_omit_arr[ti];
            const double hess_ao_max = hess_ao_max_arr[ti];
            const double hess_ao_rms = hess_ao_rms_arr[ti];
            const double hess_li_max = hess_li_max_arr[ti];
            const double hess_li_rms = hess_li_rms_arr[ti];

            std::printf(
                "JSON:{\"mode\":\"schwarz_d2\",\"mol\":\"%s\",\"basis\":\"%s\","
                "\"nshells\":%d,\"nbf\":%zu,\"quartets\":%llu,\"tau\":%.1e,"
                "\"t_ao_unscr_s\":%.6f,\"t_li_unscr_s\":%.6f,\"t_qc_unscr_s\":%.6f,"
                "\"t_ao_raw_eval_s\":%.6f,\"t_ao_raw_tot_s\":%.6f,"
                "\"t_ao_hess_eval_s\":%.6f,\"t_ao_hess_tot_s\":%.6f,"
                "\"t_li_builtin_s\":%.6f,\"t_li_ext_schwarz_s\":%.6f,\"t_qc_ext_schwarz_s\":%.6f,"
                "\"kept_ao_raw\":%llu,\"kept_ao_hess\":%llu,\"kept_li\":%llu,"
                "\"ao_max_omit\":%.3e,\"ao_false_omit\":%llu,"
                "\"li_max_err\":%.3e,\"li_false_omit\":%llu,"
                "\"hess_ao_max\":%.3e,\"hess_ao_rms\":%.3e,"
                "\"hess_li_max\":%.3e,\"hess_li_rms\":%.3e}\n",
                mol_name.c_str(), basis_name.c_str(), nsh, nbf,
                static_cast<unsigned long long>(total_quartets), tau,
                t_ao_unscr, t_li_unscr, t_qc_unscr,
                t_ao_raw_eval, t_ao_raw_tot,
                t_ao_hess_eval, t_ao_hess_tot,
                t_li_scr, t_li_ext, t_qc_ext,
                static_cast<unsigned long long>(kept_ao_raw),
                static_cast<unsigned long long>(kept_ao_hess),
                static_cast<unsigned long long>(kept_li),
                ao_max_omit, static_cast<unsigned long long>(ao_false_omit),
                li_max_err, static_cast<unsigned long long>(li_false_omit),
                hess_ao_max, hess_ao_rms,
                hess_li_max, hess_li_rms);
            std::fflush(stdout);
        }
    }
    (void)sink;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 5) {
        std::fprintf(
            stderr,
            "Usage: %s <accuracy|timing_baseline|schwarz_sweep|schwarz_timing> "
            "<mol> <basis> <max_deriv>\n",
            argv[0]);
        return 1;
    }
    setenv("LIBINT_DATA_PATH", "/home/nakada/libint2/share/libint/2.14.1/basis", 0);

    const std::string mode = argv[1];
    const std::string mol = argv[2];
    const std::string basis = argv[3];
    const int max_deriv = std::atoi(argv[4]);

    libint2::initialize();
    libaoint::initialize();

    int rc = 0;
    try {
        if (mode == "accuracy") {
            run_accuracy_mode(mol, basis, max_deriv);
        } else if (mode == "timing_baseline") {
            run_timing_baseline_mode(mol, basis, max_deriv);
        } else if (mode == "schwarz_sweep") {
            run_schwarz_sweep_mode(mol, basis, max_deriv, /*audit_omitted=*/true);
        } else if (mode == "schwarz_timing") {
            run_schwarz_sweep_mode(mol, basis, max_deriv, /*audit_omitted=*/false);
        } else {
            throw std::invalid_argument("unknown mode: " + mode);
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ERROR: %s\n", ex.what());
        rc = 1;
    }

    libaoint::finalize();
    libint2::finalize();
    return rc;
}
