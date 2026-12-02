// SPDX-License-Identifier: Apache-2.0
//
// Timing of gtoint vs libint2: all symmetry-unique shell quartets of a
// molecule, plain integrals and first derivatives (single thread).
//
//   bench_vs_libint2 [basis] [xyz-file] [deriv_order_max]
//
// Default: benzene / cc-pVDZ.

#include <gtoint.hpp>
#include <libint2.hpp>

#include <chrono>
#include <cstdio>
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

}  // namespace

int main(int argc, char** argv)
{
    const std::string name = argc > 1 ? argv[1] : "cc-pvdz";
    std::string xyz = kBenzene;
    if (argc > 2) {
        std::ifstream is(argv[2]);
        std::stringstream ss;
        ss << is.rdbuf();
        xyz = ss.str();
    }
    const int dmax = argc > 3 ? std::atoi(argv[3]) : 1;
    libint2::initialize();
    gtoint::initialize();
    std::istringstream is1(xyz), is2(xyz);
    const auto la = libint2::read_dotxyz(is1);
    const auto ma = gtoint::read_dotxyz(is2);
    libint2::BasisSet lb(name, la);
    gtoint::BasisSet mb(name, ma);
    std::printf("%s: %zu shells, %ld functions, max l %zu\n", name.c_str(), mb.size(), mb.nbf(),
                mb.max_l());
    const double prec = 1e-15;  // practically no screening in either library
    for (int d = 0; d <= dmax; ++d) {
        if (static_cast<int>(lb.max_l()) > (d == 0 ? LIBINT2_MAX_AM_eri : LIBINT2_MAX_AM_eri1)) {
            std::printf("deriv %d: basis exceeds the installed libint2's limits\n", d);
            continue;
        }
        libint2::Engine le(libint2::Operator::coulomb, lb.max_nprim(), static_cast<int>(lb.max_l()), d, prec);
        gtoint::Engine me(gtoint::Operator::coulomb, mb.max_nprim(), static_cast<int>(mb.max_l()), d, prec);
        double cl = 0, cm = 0;
        const double tl = run(le, lb, cl);
        const double tm = run(me, mb, cm);
        std::printf("deriv %d: libint2 %.3f s   gtoint %.3f s   (gtoint/libint2 = %.2f)  checksums %.10e / %.10e\n",
                    d, tl, tm, tm / tl, cl, cm);
    }
    libint2::finalize();
    gtoint::finalize();
    return 0;
}
