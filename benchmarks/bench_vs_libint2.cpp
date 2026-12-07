// SPDX-License-Identifier: Apache-2.0
//
// Timing of libaoint vs libint2 (single thread): the one-body operators
// overlap, kinetic and nuclear over all shell pairs s1 >= s2, then the
// two-electron integrals over all symmetry-unique shell quartets, plain
// integrals and first derivatives.
//
//   bench_vs_libint2 [basis] [xyz-file] [deriv_order_max]
//
// Default: benzene / cc-pVDZ.

#include <libaoint.hpp>
#include <libint2.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace {

const char* kBenzene =
    "12\nbenzene\n"
    "C 0.000 1.396 0.000\nC 1.209 0.698 0.000\nC 1.209 -0.698 0.000\n"
    "C 0.000 -1.396 0.000\nC -1.209 -0.698 0.000\nC -1.209 0.698 0.000\n"
    "H 0.000 2.479 0.000\nH 2.147 1.240 0.000\nH 2.147 -1.240 0.000\n"
    "H 0.000 -2.479 0.000\nH -2.147 -1.240 0.000\nH -2.147 1.240 0.000\n";

template <class Engine, class Basis>
double run(Engine& eng, const Basis& bs, double& checksum)
{
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t n = bs.size();
    checksum = 0;
    for (std::size_t s1 = 0; s1 < n; ++s1)
        for (std::size_t s2 = 0; s2 <= s1; ++s2)
            for (std::size_t s3 = 0; s3 <= s1; ++s3)
                for (std::size_t s4 = 0; s4 <= (s3 == s1 ? s2 : s3); ++s4) {
                    const auto& buf = eng.compute(bs[s1], bs[s2], bs[s3], bs[s4]);
                    if (buf[0] == nullptr) continue;
                    checksum += buf[0][0] + buf.back()[0];
                }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// All shell pairs s1 >= s2, repeated until the measurement takes ~0.2 s;
// returns the seconds of one pass.
template <class Engine, class Basis>
double run_pairs(Engine& eng, const Basis& bs, double& checksum)
{
    using clock = std::chrono::steady_clock;
    const std::size_t n = bs.size();
    double seconds = 0;
    for (int reps = 1;; reps *= 4) {
        checksum = 0;
        const auto t0 = clock::now();
        for (int r = 0; r < reps; ++r)
            for (std::size_t s1 = 0; s1 < n; ++s1)
                for (std::size_t s2 = 0; s2 <= s1; ++s2) {
                    const auto& buf = eng.compute(bs[s1], bs[s2]);
                    if (r == 0) checksum += buf[0][0] + buf.back()[0];
                }
        seconds = std::chrono::duration<double>(clock::now() - t0).count();
        if (seconds > 0.2) return seconds / reps;
    }
}

template <class LAtoms, class MAtoms, class LBasis, class MBasis>
void one_body(const LAtoms& la, const MAtoms& ma, const LBasis& lb, const MBasis& mb)
{
    const char* names[3] = {"overlap", "kinetic", "nuclear"};
    const libint2::Operator lops[3] = {libint2::Operator::overlap, libint2::Operator::kinetic,
                                       libint2::Operator::nuclear};
    const libaoint::Operator mops[3] = {libaoint::Operator::overlap, libaoint::Operator::kinetic,
                                      libaoint::Operator::nuclear};
    const int lmax = static_cast<int>(mb.max_l());
    for (int o = 0; o < 3; ++o) {
        for (int d = 0; d <= 2 && lmax <= libaoint::max_am(d); ++d) {
            libaoint::Engine me(mops[o], mb.max_nprim(), lmax, d);
            if (o == 2) me.set_params(libaoint::make_point_charges(ma));
            double cl = 0, cm = 0;
            const double tm = run_pairs(me, mb, cm);
            // libint2 for comparison where this build has the integrals
            const int libint_1e_lmax =
                d == 0 ? (o == 0 ? LIBINT2_MAX_AM_overlap
                                 : (o == 1 ? LIBINT2_MAX_AM_kinetic : LIBINT2_MAX_AM_elecpot))
#if LIBINT2_DERIV_ONEBODY_ORDER >= 1
              : d == 1 ? (o == 0 ? LIBINT2_MAX_AM_overlap1
                                 : (o == 1 ? LIBINT2_MAX_AM_kinetic1 : LIBINT2_MAX_AM_elecpot1))
#endif
#if LIBINT2_DERIV_ONEBODY_ORDER >= 2
              : d == 2 ? (o == 0 ? LIBINT2_MAX_AM_overlap2
                                 : (o == 1 ? LIBINT2_MAX_AM_kinetic2 : LIBINT2_MAX_AM_elecpot2))
#endif
                       : -1;
            if (d <= LIBINT2_DERIV_ONEBODY_ORDER && lmax <= libint_1e_lmax) {
                libint2::Engine le(lops[o], lb.max_nprim(), lmax, d);
                if (o == 2) le.set_params(libint2::make_point_charges(la));
                const double tl = run_pairs(le, lb, cl);
                std::printf("%s deriv %d: libint2 %.3f ms   libaoint %.3f ms   (libaoint/libint2 = %.2f)"
                            "  checksums %.10e / %.10e\n",
                            names[o], d, tl * 1e3, tm * 1e3, tm / tl, cl, cm);
            } else {
                std::printf("%s deriv %d: libaoint %.3f ms   (%u shell sets per pair)\n", names[o],
                            d, tm * 1e3, me.nshellsets());
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv)
{
    const std::string name = argc > 1 ? argv[1] : "cc-pvdz";
    std::string xyz = kBenzene;
    if (argc > 2) {
        std::ifstream is(argv[2]);
        if (!is) {
            std::fprintf(stderr, "bench_vs_libint2: cannot open %s\n", argv[2]);
            return 1;
        }
        std::stringstream ss;
        ss << is.rdbuf();
        xyz = ss.str();
    }
    const int dmax = std::max(0, argc > 3 ? std::atoi(argv[3]) : 1);
    libint2::initialize();
    libaoint::initialize();
    std::istringstream is1(xyz), is2(xyz);
    const auto la = libint2::read_dotxyz(is1);
    const auto ma = libaoint::read_dotxyz(is2);
    libint2::BasisSet lb(name, la);
    libaoint::BasisSet mb(name, ma);
    std::printf("%s: %zu shells, %ld functions, max l %ld\n", name.c_str(), mb.size(), mb.nbf(),
                mb.max_l());
    one_body(la, ma, lb, mb);
    const double prec = 1e-15;  // practically no screening in either library
    for (int d = 0; d <= dmax; ++d) {
        if (d > LIBAOINT_MAX_DERIV_ORDER || static_cast<int>(mb.max_l()) > libaoint::max_am(d)) {
            std::printf("deriv %d: basis exceeds libaoint's limits\n", d);
            continue;
        }
        libaoint::Engine me(libaoint::Operator::coulomb, mb.max_nprim(), static_cast<int>(mb.max_l()),
                          d, prec);
        double cm = 0;
        const double tm = run(me, mb, cm);

        const int libint_eri_lmax = d == 0 ? LIBINT2_MAX_AM_eri
#if LIBINT2_DERIV_ERI_ORDER >= 1
                                  : d == 1 ? LIBINT2_MAX_AM_eri1
#endif
#if LIBINT2_DERIV_ERI_ORDER >= 2
                                  : d == 2 ? LIBINT2_MAX_AM_eri2
#endif
                                           : -1;
        if (d > LIBINT2_DERIV_ERI_ORDER || static_cast<int>(lb.max_l()) > libint_eri_lmax) {
            std::printf("deriv %d: libaoint %.3f s  checksum %.10e"
                        "  (basis/order exceeds the installed libint2's limits)\n",
                        d, tm, cm);
            continue;
        }
        libint2::Engine le(libint2::Operator::coulomb, lb.max_nprim(), static_cast<int>(lb.max_l()),
                           d, prec);
        double cl = 0;
        const double tl = run(le, lb, cl);
        std::printf(
            "deriv %d: libint2 %.3f s   libaoint %.3f s   (libaoint/libint2 = %.2f)  checksums %.10e / "
            "%.10e\n",
            d, tl, tm, tm / tl, cl, cm);
    }
    libint2::finalize();
    libaoint::finalize();
    return 0;
}
