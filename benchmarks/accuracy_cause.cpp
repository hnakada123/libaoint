// SPDX-License-Identifier: Apache-2.0
//
// Why does the error of libaoint grow with the angular momentum of a shell
// quartet?  accuracy_q128 measures the error; this program finds where it
// comes from.  The reference is the same quadruple-precision
// McMurchie-Davidson code (tests/reference_eri.hpp).
//
// libaoint computes a 4-centre Coulomb quartet on one of three paths
// (src/engine/eri_quartet.cpp): generated McMurchie-Davidson kernels in a
// Pople-Hehre frame (PH+MD; low angular momentum), Rys quadrature ("direct
// Rys"; everything else up to i shells), and a general McMurchie-Davidson
// path for other kernels g(r12).  The general path computes 1/r12 as well
// when it is given the geminal exp(-0 r12^2) / r12, which makes the same
// integral available from two unrelated double-precision algorithms.
//
// Parts (one JSON object per line):
//
//   roots     the Rys roots and weights of the library against quadruple
//             precision (tests/reference_rys.hpp)
//   paths     sampled quartets of real molecules (benzene and ethanol,
//             cc-pV6Z), drawn as accuracy_q128 draws them; of the largest and
//             three random values of each quartet the error of the default
//             path, of the default path with exact Rys roots and with roots
//             changed in the last bit, of the general path, of the default
//             path with the shell of smaller (larger) exponent first in each
//             pair, and the size of the cancellation in the Cartesian ->
//             solid-harmonic transformation
//   transfer  a controlled test of the horizontal transfer of the direct Rys
//             path: one-primitive shells a (exponent ea) at A and b (eb) at
//             B = A + R n, as (a b | s s), (b a | s s), (a b | a b) and
//             (b a | b a).  The direct Rys path builds the angular momentum
//             of a pair on its second centre and moves it to the first with
//             I(i, j) = I(i - 1, j + 1) - (A - B) I(i - 1, j), a difference of
//             nearly equal numbers when the centre P of the Gaussian product
//             is far from the second centre compared with the first.  For
//             collinear centres every step loses the factor
//             (|P - second| + |AB|) / |P - first| = (2 e_first + e_second) / e_second,
//             printed as K = factor^l (squared for both pairs).  Integrals
//             and first derivatives (three of the twelve derivative sets).
//             The general path is compared for the integrals only: for the
//             derivatives of this kernel the library uses Rys quadrature
//             too, so it is not an independent algorithm there.  (The Rys
//             derivative code orders a pair of equal angular momentum by
//             exponent, should_swap_deriv_pair in rys_direct_deriv.cpp; the
//             integral code keeps the order it is given.)
//   timing    time of the default and the general path per quartet (rough)
//
// "rys" in the output is the number of calls of the Rys root finder during
// one shell quartet: 0 means the quartet was computed without Rys quadrature.
//
//   accuracy_cause [--parts roots,paths,transfer,timing] [--threads N]
//                  [--scale S] [--out cause.jsonl]
//
// The Rys roots are replaced at link time (accuracy_rys_override.cpp).

#include "accuracy_common.hpp"

#include "reference_rys.hpp"
#include "rys_cheb_coeffs.hpp"
#include "rys_quad.hpp"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <set>
#include <thread>
#include <tuple>

namespace accuracy_cause {  // accuracy_rys_override.cpp
void set_rys_mode(int mode);
long take_rys_calls();
}

namespace {

using namespace accuracy_bench;

using ShellPtrs = std::array<const libaoint::Shell*, 4>;

const OpSpec& coulomb_default()
{
    static const OpSpec op{"coulomb", libaoint::Operator::coulomb, 0, {{0, 0, 0}}, {}};
    return op;
}

// 1/r12 as exp(-0 r12^2) / r12: the general McMurchie-Davidson path
const OpSpec& coulomb_general()
{
    static const OpSpec op{"coulomb_general", libaoint::Operator::cgtg_x_coulomb, 0, {{0, 0, 0}},
                           libaoint::ContractedGaussianGeminal{{0.0, 1.0}}};
    return op;
}

std::size_t set_size(const ShellPtrs& sh)
{
    std::size_t n = 1;
    for (const auto* s : sh) n *= s->size();
    return n;
}

// The shell sets (sh0 sh1 | sh2 sh3) of libaoint, no screening: one set for
// deriv = 0, twelve (3 * position + axis) for deriv = 1.
std::vector<std::vector<double>> shell_sets(const OpSpec& op, const ShellPtrs& sh, int deriv,
                                            int rys_mode = 0, long* rys_calls = nullptr)
{
    int max_l = 0;
    std::size_t nprim = 1;
    for (const auto* s : sh) {
        max_l = std::max(max_l, shell_l(*s));
        nprim = std::max(nprim, s->nprim());
    }
    libaoint::Engine engine = make_engine(op, nprim, max_l, deriv, 0.0, libaoint::BraKet::xx_xx,
                                          libaoint::ScreeningMethod::Original);
    accuracy_cause::set_rys_mode(rys_mode);
    accuracy_cause::take_rys_calls();
    auto out = copy_sets(engine.compute(*sh[0], *sh[1], *sh[2], *sh[3]), set_size(sh), nullptr);
    const long calls = accuracy_cause::take_rys_calls();
    if (rys_calls != nullptr) *rys_calls = calls;
    accuracy_cause::set_rys_mode(0);
    return out;
}

std::vector<double> shell_set(const OpSpec& op, const ShellPtrs& sh, int rys_mode = 0,
                              long* rys_calls = nullptr)
{
    return shell_sets(op, sh, 0, rys_mode, rys_calls)[0];
}

std::array<int, 4> functions_of(std::size_t idx, const ShellPtrs& sh)
{
    std::array<int, 4> f{};
    for (int p = 3; p >= 0; --p) {
        const std::size_t n = sh[static_cast<std::size_t>(p)]->size();
        f[static_cast<std::size_t>(p)] = static_cast<int>(idx % n);
        idx /= n;
    }
    return f;
}

std::size_t index_of(const std::array<int, 4>& f, const ShellPtrs& sh)
{
    std::size_t idx = 0;
    for (std::size_t p = 0; p < 4; ++p) idx = idx * sh[p]->size() + static_cast<std::size_t>(f[p]);
    return idx;
}

// Reference value of one element and the sum of the magnitudes of the terms
// of its Cartesian -> solid-harmonic transformation.
struct RefValue {
    real value = 0;
    real sum_abs = 0;
};

RefValue reference_value(ref::Engine& re, const ShellPtrs& sh, const std::array<int, 4>& f,
                         const std::vector<std::pair<int, int>>& derivs = {})
{
    std::array<std::vector<std::pair<int, double>>, 4> terms;
    for (std::size_t p = 0; p < 4; ++p) terms[p] = cart_terms(*sh[p], f[p]);
    RefValue r;
    for (const auto& a : terms[0])
        for (const auto& b : terms[1])
            for (const auto& c : terms[2])
                for (const auto& d : terms[3]) {
                    const real term = real(a.second) * real(b.second) * real(c.second) *
                                      real(d.second) *
                                      re.cart({a.first, b.first, c.first, d.first}, derivs);
                    r.value += term;
                    r.sum_abs += fabsq(term);
                }
    return r;
}

double distance(const libaoint::Shell& a, const libaoint::Shell& b)
{
    double s = 0;
    for (std::size_t x = 0; x < 3; ++x) s += (a.O[x] - b.O[x]) * (a.O[x] - b.O[x]);
    return std::sqrt(s);
}

double largest_exponent(const libaoint::Shell& s)
{
    return *std::max_element(s.alpha.begin(), s.alpha.end());
}

double abs_diff(double x, real v) { return static_cast<double>(fabsq(real(x) - v)); }

// ---------------------------------------------------------------------------
// Tasks: each returns its output lines; they run on a thread pool, costliest
// first, and are printed in the order they were added.
// ---------------------------------------------------------------------------

struct Job {
    double cost = 0;
    std::function<std::string()> run;
};

std::string format(const char* fmt, ...)
{
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    return buf;
}

void run_jobs(std::FILE* out, const std::vector<Job>& jobs, unsigned nthreads)
{
    std::vector<std::size_t> order(jobs.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t x, std::size_t y) { return jobs[x].cost > jobs[y].cost; });
    std::vector<std::string> results(jobs.size());
    std::atomic<std::size_t> next{0}, done{0};
    std::mutex mutex;
    std::string first_error;
    auto worker = [&] {
        for (;;) {
            const std::size_t k = next.fetch_add(1);
            if (k >= order.size()) return;
            try {
                results[order[k]] = jobs[order[k]].run();
            } catch (const std::exception& e) {
                const std::lock_guard<std::mutex> lock(mutex);
                if (first_error.empty()) first_error = e.what();
            }
            const std::size_t d = done.fetch_add(1) + 1;
            if (d % 50 == 0) std::fprintf(stderr, "  %zu / %zu jobs\n", d, order.size());
        }
    };
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < nthreads; ++t) threads.emplace_back(worker);
    for (auto& t : threads) t.join();
    if (!first_error.empty()) throw std::runtime_error(first_error);
    for (const auto& r : results) std::fputs(r.c_str(), out);
    std::fflush(out);
}

// ---------------------------------------------------------------------------
// roots: the library's Rys roots and weights against quadruple precision
// ---------------------------------------------------------------------------

// The quadruple-precision roots against the Boys function of the reference.
std::string roots_reference_check()
{
    double worst = 0;
    for (const int N : {1, 2, 5, 9, 13}) {
        for (const double T : {0.0, 1e-3, 0.5, 3.0, 17.0, 40.0, 95.0, 300.0, 5000.0}) {
            real x[13], w[13];
            ref::rys_roots_weights(N, T, x, w);
            std::vector<real> F;
            ref::boys(2 * N - 1, T, F);
            for (int k = 0; k < 2 * N; ++k) {
                real s = 0;
                for (int i = 0; i < N; ++i) s += w[i] * powq(x[i], k);
                worst = std::max(worst, static_cast<double>(
                                            fabsq(s / F[static_cast<std::size_t>(k)] - 1)));
            }
        }
    }
    return format("{\"type\":\"roots_reference\",\"max_moment_error\":%.3e}\n", worst);
}

std::string roots_of_order(int N, int nsamples)
{
    namespace rys = libaoint::engine::rys;
    std::mt19937_64 rng(mix(20261211 + 100 + static_cast<std::uint64_t>(N)));
    std::uniform_real_distribution<double> u(0, 1);
    double max_x = 0, max_w = 0, sum_x = 0, sum_w = 0, t_x = 0, t_w = 0;
    long count = 0;
    for (int s = 0; s < nsamples; ++s) {
        double T = 0;
        switch (s % 4) {
        case 0: T = 60 * u(rng); break;
        case 1: T = std::pow(10.0, -6 + 8.5 * u(rng)); break;
        case 2: T = 200 * u(rng); break;
        default: {  // around the switch to the asymptotic formula of one root
            const int a = std::min(N, 1 + static_cast<int>(u(rng) * N));
            T = rys::cheb::tmax(N, a) * (1 + 0.02 * (u(rng) - 0.5));
        }
        }
        double t2[rys::N_MAX + 3], W[rys::N_MAX + 3];
        rys::roots_weights(N, T, t2, W);
        std::vector<std::pair<double, double>> lib;
        for (int i = 0; i < N; ++i) lib.emplace_back(t2[i], W[i]);
        std::sort(lib.begin(), lib.end());
        real x[rys::N_MAX], w[rys::N_MAX];
        ref::rys_roots_weights(N, T, x, w);
        for (int i = 0; i < N; ++i) {
            const auto& [lx, lw] = lib[static_cast<std::size_t>(i)];
            const double dx = static_cast<double>(fabsq((real(lx) - x[i]) / x[i]));
            const double dw = static_cast<double>(fabsq((real(lw) - w[i]) / w[i]));
            if (dx > max_x) {
                max_x = dx;
                t_x = T;
            }
            if (dw > max_w) {
                max_w = dw;
                t_w = T;
            }
            sum_x += dx * dx;
            sum_w += dw * dw;
            ++count;
        }
    }
    return format("{\"type\":\"roots\",\"N\":%d,\"T_values\":%d,\"values\":%ld,"
                  "\"max_root\":%.3e,\"rms_root\":%.3e,\"T_max_root\":%.6g,"
                  "\"max_weight\":%.3e,\"rms_weight\":%.3e,\"T_max_weight\":%.6g}\n",
                  N, nsamples, count, max_x, std::sqrt(sum_x / static_cast<double>(count)), t_x,
                  max_w, std::sqrt(sum_w / static_cast<double>(count)), t_w);
}

// ---------------------------------------------------------------------------
// paths: one sampled quartet on the paths of the library
// ---------------------------------------------------------------------------

std::string path_quartet(const BasisData& B, const char* cls, int L, const std::vector<int>& shells,
                         int nrand, std::uint64_t seed)
{
    ShellPtrs sh{};
    for (std::size_t p = 0; p < 4; ++p) sh[p] = &B.bs[static_cast<std::size_t>(shells[p])];
    const std::size_t n = set_size(sh);

    long rys = 0, rys_general = 0;
    const auto out = shell_set(coulomb_default(), sh, 0, &rys);
    const auto out_exact = shell_set(coulomb_default(), sh, 1);
    const auto out_noise = shell_set(coulomb_default(), sh, 2);
    const auto out_general = shell_set(coulomb_general(), sh, 0, &rys_general);

    // The same quartet with the shells of each pair ordered by their largest
    // exponent: perm[p] is the position, in the sampled quartet, of the shell
    // at position p.
    const auto reordered = [&](bool diffuse_first) {
        std::array<int, 4> perm{{0, 1, 2, 3}};
        for (const int p : {0, 2}) {
            const double e0 = largest_exponent(*sh[static_cast<std::size_t>(p)]);
            const double e1 = largest_exponent(*sh[static_cast<std::size_t>(p) + 1]);
            if (diffuse_first ? e0 > e1 : e0 < e1) {
                std::swap(perm[static_cast<std::size_t>(p)], perm[static_cast<std::size_t>(p) + 1]);
            }
        }
        return perm;
    };
    const std::array<int, 4> perm_diffuse = reordered(true), perm_tight = reordered(false);
    const auto permuted = [&](const std::array<int, 4>& perm) {
        ShellPtrs s{};
        for (std::size_t p = 0; p < 4; ++p) s[p] = sh[static_cast<std::size_t>(perm[p])];
        return s;
    };
    const ShellPtrs sh_diffuse = permuted(perm_diffuse), sh_tight = permuted(perm_tight);
    const auto out_diffuse = shell_set(coulomb_default(), sh_diffuse, 0);
    const auto out_tight = shell_set(coulomb_default(), sh_tight, 0);
    const auto out_diffuse_noise = shell_set(coulomb_default(), sh_diffuse, 2);

    std::array<ref::Shell, 4> rs;
    for (std::size_t p = 0; p < 4; ++p) rs[p] = ref::from_libaoint(*sh[p]);
    ref::Engine re(rs, std::array<bool, 4>{}, 0, ref::CoreFn{});

    double bmax = 0;
    std::size_t imax = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (std::abs(out[i]) > bmax) {
            bmax = std::abs(out[i]);
            imax = i;
        }
    }
    std::mt19937_64 rng(seed);
    std::vector<std::size_t> idx{imax};
    for (const std::size_t i : draw_distinct(n, static_cast<std::size_t>(nrand), rng)) {
        if (i != imax) idx.push_back(i);
    }
    // one line per quartet; "elements": [index, reference value, error of the
    // default path, with exact roots, with roots changed in the last bit, of
    // the general path, with the diffuse shell first, with the tight shell
    // first, sum of the magnitudes of the terms of the transformation, error
    // with the diffuse shell first and roots changed in the last bit]
    std::string line = format(
        "{\"type\":\"path\",\"mol\":\"%s\",\"basis\":\"%s\",\"cls\":\"%s\",\"L\":%d,"
        "\"shells\":[%d,%d,%d,%d],\"l\":[%d,%d,%d,%d],\"e\":[%.5g,%.5g,%.5g,%.5g],"
        "\"nprim\":[%zu,%zu,%zu,%zu],\"dAB\":%.4f,\"dCD\":%.4f,\"rys\":%ld,\"rys_general\":%ld,"
        "\"bmax\":%.4e,\"elements\":[",
        B.mol.c_str(), B.basis.c_str(), cls, L, shells[0], shells[1], shells[2], shells[3],
        shell_l(*sh[0]), shell_l(*sh[1]), shell_l(*sh[2]), shell_l(*sh[3]),
        largest_exponent(*sh[0]), largest_exponent(*sh[1]), largest_exponent(*sh[2]),
        largest_exponent(*sh[3]), sh[0]->nprim(), sh[1]->nprim(), sh[2]->nprim(), sh[3]->nprim(),
        distance(*sh[0], *sh[1]), distance(*sh[2], *sh[3]), rys, rys_general, bmax);
    bool first = true;
    for (const std::size_t i : idx) {
        const std::array<int, 4> f = functions_of(i, sh);
        const RefValue r = reference_value(re, sh, f);
        const auto at = [&](const std::vector<double>& o, const std::array<int, 4>& perm,
                            const ShellPtrs& s) {
            std::array<int, 4> g{};
            for (std::size_t p = 0; p < 4; ++p) g[p] = f[static_cast<std::size_t>(perm[p])];
            return o[index_of(g, s)];
        };
        line += format("%s[%zu,%.4e,%.2e,%.2e,%.2e,%.2e,%.2e,%.2e,%.3e,%.2e]", first ? "" : ",", i,
                       static_cast<double>(r.value), abs_diff(out[i], r.value),
                       abs_diff(out_exact[i], r.value), abs_diff(out_noise[i], r.value),
                       abs_diff(out_general[i], r.value),
                       abs_diff(at(out_diffuse, perm_diffuse, sh_diffuse), r.value),
                       abs_diff(at(out_tight, perm_tight, sh_tight), r.value),
                       static_cast<double>(r.sum_abs),
                       abs_diff(at(out_diffuse_noise, perm_diffuse, sh_diffuse), r.value));
        first = false;
    }
    return line + "]}\n";
}

// Distinct quartets of one stratum, drawn as accuracy_q128 draws them.
std::vector<std::vector<int>> draw_quartets(const BasisData& B, int L, bool top, int count,
                                            std::uint64_t seed)
{
    const std::vector<const BasisData*> pos_basis(4, &B);
    const std::vector<int> pos_lmax(4, B.max_l);
    std::mt19937_64 rng(seed);
    std::set<std::vector<int>> seen;
    std::vector<std::vector<int>> out;
    for (int attempt = 0; attempt < 50 * count && static_cast<int>(out.size()) < count; ++attempt) {
        std::vector<int> shells;
        if (!draw_tuple(pos_basis, pos_lmax, L, top, rng, shells)) break;
        if (seen.insert(shells).second) out.push_back(shells);
    }
    return out;
}

// ---------------------------------------------------------------------------
// transfer: the controlled test
// ---------------------------------------------------------------------------

libaoint::Shell primitive_shell(int l, double exponent, const std::array<double, 3>& O)
{
    return libaoint::Shell{{exponent}, {libaoint::Shell::Contraction{l, l >= 2, {1.0}}}, O};
}

std::string transfer_case(bool both_pairs, int l, double ea, double eb, double R, bool a_first,
                          int deriv, int max_elements)
{
    const std::array<double, 3> dir{{1.0 / 3, 2.0 / 3, 2.0 / 3}};
    const std::array<double, 3> A{{0.1, -0.2, 0.3}};
    const std::array<double, 3> Bc{{A[0] + R * dir[0], A[1] + R * dir[1], A[2] + R * dir[2]}};
    const std::array<double, 3> S{{0.7, 0.4, -0.5}};
    const libaoint::Shell a = primitive_shell(l, ea, A), b = primitive_shell(l, eb, Bc);
    const libaoint::Shell s1 = primitive_shell(0, 0.8, S), s2 = primitive_shell(0, 1.3, S);
    const libaoint::Shell& first = a_first ? a : b;
    const libaoint::Shell& second = a_first ? b : a;
    const double e1 = a_first ? ea : eb, e2 = a_first ? eb : ea;
    double K = std::pow((2 * e1 + e2) / e2, l);
    if (both_pairs) K *= K;
    const ShellPtrs sh = both_pairs ? ShellPtrs{&first, &second, &first, &second}
                                    : ShellPtrs{&first, &second, &s1, &s2};
    const std::size_t n = set_size(sh);
    long rys = 0, rys_general = 0;
    const auto out = shell_sets(coulomb_default(), sh, deriv, 0, &rys);
    const bool with_general = deriv == 0;
    const auto out_general =
        with_general ? shell_sets(coulomb_general(), sh, deriv, 0, &rys_general) : out;
    const auto out_exact = with_general ? shell_sets(coulomb_default(), sh, deriv, 1) : out;
    const auto out_noise = with_general ? shell_sets(coulomb_default(), sh, deriv, 2) : out;
    std::array<ref::Shell, 4> rs;
    for (std::size_t p = 0; p < 4; ++p) rs[p] = ref::from_libaoint(*sh[p]);
    ref::Engine re(rs, std::array<bool, 4>{}, deriv, ref::CoreFn{});
    // derivative sets compared: the integrals, or d/dx of position 0, d/dz of
    // position 1 and d/dy of position 2
    const std::vector<int> sets = deriv == 0 ? std::vector<int>{0} : std::vector<int>{0, 5, 7};
    double err = 0, err_general = 0, err_exact = 0, err_noise = 0, bmax = 0;
    real ref_max = 0;
    std::size_t values = 0;
    std::mt19937_64 rng(4242);
    for (const int set : sets) {
        const auto& o = out[static_cast<std::size_t>(set)];
        const auto& g = out_general[static_cast<std::size_t>(set)];
        const auto& ox = out_exact[static_cast<std::size_t>(set)];
        const auto& on = out_noise[static_cast<std::size_t>(set)];
        std::size_t imax = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (std::abs(o[i]) > std::abs(o[imax])) imax = i;
        }
        bmax = std::max(bmax, std::abs(o[imax]));
        std::vector<std::size_t> idx;
        if (n <= static_cast<std::size_t>(max_elements)) {
            for (std::size_t i = 0; i < n; ++i) idx.push_back(i);
        } else {
            idx.push_back(imax);
            for (const std::size_t i :
                 draw_distinct(n, static_cast<std::size_t>(max_elements), rng)) {
                if (i != imax) idx.push_back(i);
            }
        }
        std::vector<std::pair<int, int>> derivs;
        if (deriv == 1) derivs.push_back({set / 3, set % 3});
        for (const std::size_t i : idx) {
            const real v = reference_value(re, sh, functions_of(i, sh), derivs).value;
            ref_max = std::max(ref_max, fabsq(v));
            err = std::max(err, abs_diff(o[i], v));
            err_general = std::max(err_general, abs_diff(g[i], v));
            err_exact = std::max(err_exact, abs_diff(ox[i], v));
            err_noise = std::max(err_noise, abs_diff(on[i], v));
            ++values;
        }
    }
    const std::string general = with_general ? format("%.3e", err_general) : "null";
    const std::string exact = with_general ? format("%.3e", err_exact) : "null";
    const std::string noise = with_general ? format("%.3e", err_noise) : "null";
    return format("{\"type\":\"transfer\",\"kind\":\"%s\",\"deriv\":%d,\"l\":%d,\"ea\":%.6g,"
                  "\"eb\":%.6g,\"R\":%.3f,\"order\":\"%s\",\"K\":%.4e,\"values\":%zu,"
                  "\"ref_max\":%.6e,\"bmax\":%.6e,\"err\":%.3e,\"err_general\":%s,"
                  "\"err_exact_roots\":%s,\"err_noisy_roots\":%s,\"rys\":%ld,\"rys_general\":%ld}\n",
                  both_pairs ? "quad" : "pair", deriv, l, ea, eb, R, a_first ? "ab" : "ba", K,
                  values, static_cast<double>(ref_max), bmax, err, general.c_str(), exact.c_str(),
                  noise.c_str(), rys, rys_general);
}

// ---------------------------------------------------------------------------
// timing
// ---------------------------------------------------------------------------

double seconds_per_call(const OpSpec& op, const ShellPtrs& sh)
{
    int max_l = 0;
    std::size_t nprim = 1;
    for (const auto* s : sh) {
        max_l = std::max(max_l, shell_l(*s));
        nprim = std::max(nprim, s->nprim());
    }
    libaoint::Engine engine = make_engine(op, nprim, max_l, 0, 0.0, libaoint::BraKet::xx_xx,
                                          libaoint::ScreeningMethod::Original);
    engine.compute(*sh[0], *sh[1], *sh[2], *sh[3]);  // warm up
    double best = 1e300;
    for (int rep = 0; rep < 5; ++rep) {
        int calls = 0;
        const auto t0 = Clock::now();
        double elapsed = 0;
        do {
            engine.compute(*sh[0], *sh[1], *sh[2], *sh[3]);
            ++calls;
            elapsed = seconds_since(t0);
        } while (elapsed < 2e-3);
        best = std::min(best, elapsed / calls);
    }
    return best;
}

double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv)
{
    std::vector<std::string> parts{"roots", "paths", "transfer", "timing"};
    unsigned nthreads = std::max(1u, std::thread::hardware_concurrency());
    double scale = 1.0;
    std::string out_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value after %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--parts") {
            parts.clear();
            std::stringstream ss(next());
            for (std::string g; std::getline(ss, g, ',');) parts.push_back(g);
        } else if (a == "--threads") {
            nthreads = static_cast<unsigned>(std::max(1, std::atoi(next().c_str())));
        } else if (a == "--scale") {
            scale = std::atof(next().c_str());
        } else if (a == "--out") {
            out_path = next();
        } else {
            std::fprintf(stderr,
                         "usage: %s [--parts roots,paths,transfer,timing] [--threads N] "
                         "[--scale S] [--out cause.jsonl]\n", argv[0]);
            return a == "--help" || a == "-h" ? 0 : 2;
        }
    }
    std::FILE* out = stdout;
    if (!out_path.empty()) {
        out = std::fopen(out_path.c_str(), "w");
        if (out == nullptr) {
            std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
            return 1;
        }
    }
    libaoint::initialize();
    const std::uint64_t seed0 = 20261211;
    const auto scaled = [&](int count) { return std::max(1, static_cast<int>(count * scale + 0.5)); };
    const auto t_start = Clock::now();
    int status = 0;
    try {
        const BasisData benzene = load_basis("benzene", "cc-pv6z");
        const BasisData ethanol = load_basis("ethanol", "cc-pv6z");
        std::vector<Job> jobs;

        if (has(parts, "roots")) {
            jobs.push_back({1, [] { return roots_reference_check(); }});
            const int nsamples = scaled(3000);
            for (int N = 1; N <= 13; ++N) {
                jobs.push_back({100.0 * N, [N, nsamples] { return roots_of_order(N, nsamples); }});
            }
        }
        if (has(parts, "paths")) {
            // (class, L, quartets): "top" has four shells of l = L, "mix" one
            const std::vector<std::tuple<const char*, int, int>> strata{
                {"top", 2, 160}, {"top", 3, 160}, {"top", 4, 160}, {"top", 5, 120},
                {"top", 6, 120}, {"mix", 3, 120}, {"mix", 4, 120}, {"mix", 5, 120},
                {"mix", 6, 120}};
            int stratum = 0;
            for (const BasisData* B : {&benzene, &ethanol}) {
                for (const auto& [cls, L, count] : strata) {
                    const std::uint64_t seed = mix(seed0 + 1000 + static_cast<std::uint64_t>(stratum++));
                    const bool top = std::string(cls) == "top";
                    int k = 0;
                    for (const auto& shells : draw_quartets(*B, L, top, scaled(count), seed)) {
                        const std::uint64_t s = mix(seed + static_cast<std::uint64_t>(++k));
                        jobs.push_back({std::pow(4.0, L) * (top ? 4 : 1),
                                        [B, cls = cls, L = L, shells, s] {
                                            return path_quartet(*B, cls, L, shells, 3, s);
                                        }});
                    }
                }
            }
        }
        if (has(parts, "transfer")) {
            // (ea, eb, R): equal exponents at growing distance, then unequal
            // exponents 3 bohr apart
            const std::vector<std::array<double, 3>> cases{
                {1, 1, 0.0}, {1, 1, 0.5}, {1, 1, 1.0}, {1, 1, 2.0}, {1, 1, 3.0}, {1, 1, 4.0},
                {1, 1, 6.0}, {3, 1, 3.0}, {9, 1, 3.0}, {27, 1, 3.0}};
            for (const int deriv : {0, 1}) {
                for (const bool both : {false, true}) {
                    // first derivatives are available up to h shells
                    for (int l = 2; l <= (deriv == 0 ? 6 : 5); ++l) {
                        for (const auto& c : cases) {
                            for (const bool a_first : {true, false}) {
                                const int elements = both ? (deriv == 0 ? 12 : 5)
                                                          : (deriv == 0 ? 200 : 40);
                                jobs.push_back({std::pow(4.0, l) * (both ? 8 : 0.1) * (1 + 5 * deriv),
                                                [both, l, c, a_first, deriv, elements] {
                                                    return transfer_case(both, l, c[0], c[1], c[2],
                                                                         a_first, deriv, elements);
                                                }});
                            }
                        }
                    }
                }
            }
        }
        std::fprintf(stderr, "%zu jobs on %u threads\n", jobs.size(), nthreads);
        run_jobs(out, jobs, nthreads);

        if (has(parts, "timing")) {
            // one thread, after the pool has finished
            for (int L = 3; L <= 6; ++L) {
                std::vector<double> t_default, t_general;
                for (const auto& shells :
                     draw_quartets(benzene, L, true, scaled(40), mix(seed0 + 2000 + static_cast<std::uint64_t>(L)))) {
                    ShellPtrs sh{};
                    for (std::size_t p = 0; p < 4; ++p) {
                        sh[p] = &benzene.bs[static_cast<std::size_t>(shells[p])];
                    }
                    t_default.push_back(seconds_per_call(coulomb_default(), sh));
                    t_general.push_back(seconds_per_call(coulomb_general(), sh));
                }
                std::fprintf(out,
                             "{\"type\":\"timing\",\"mol\":\"benzene\",\"basis\":\"cc-pv6z\","
                             "\"cls\":\"top\",\"L\":%d,\"quartets\":%zu,\"default_us\":%.3f,"
                             "\"general_us\":%.3f}\n",
                             L, t_default.size(), 1e6 * median(t_default), 1e6 * median(t_general));
            }
        }
        std::fprintf(out, "{\"type\":\"run\",\"threads\":%u,\"scale\":%g,\"wall_seconds\":%.0f}\n",
                     nthreads, scale, seconds_since(t_start));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        status = 1;
    }
    if (out != stdout) std::fclose(out);
    libaoint::finalize();
    return status;
}
