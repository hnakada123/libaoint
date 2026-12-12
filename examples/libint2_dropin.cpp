// SPDX-License-Identifier: Apache-2.0
//
// libint2 source compatibility: this file is written against libint2
// (`#include <libint2.hpp>`, `libint2::...`) and is compiled with
// include/libaoint/compat on the include path, so it runs on libaoint unchanged.

#include <libint2.hpp>

#include <cstdio>

int main()
{
    libint2::initialize();

    // two shells of a hypothetical molecule (exponents/coefficients of
    // normalized primitives; the constructor normalizes the contraction)
    // H STO-3G values match Basis Set Exchange data version 0 (Hehre et al., 1969, DOI 10.1063/1.1672392).
    libint2::Shell s{{3.42525091, 0.62391373, 0.16885540},
                     {{0, false, {0.15432897, 0.53532814, 0.44463454}}},
                     {{0.0, 0.0, 0.0}}};
    libint2::Shell d{{0.8}, {{2, true, {1.0}}}, {{0.0, 1.4, 0.3}}};

    libint2::Engine eri(libint2::Operator::coulomb, 3, 2, 0);
    const auto& buf = eri.compute(s, s, s, s);
    std::printf("(ss|ss)           = %.12f\n", buf[0][0]);

    libint2::Engine eri1(libint2::Operator::coulomb, 3, 2, 1);
    const auto& g = eri1.compute(d, s, s, s);
    std::printf("d/dA_x (d0 s|s s) = %.12f   (%u shell sets)\n", g[0][0], eri1.nshellsets());

    libint2::Engine eri2(libint2::Operator::coulomb, 3, 2, 2, 1e-15,
                         libint2::default_params(libint2::Operator::coulomb),
                         libint2::BraKet::xs_xx);
    const auto& h = eri2.compute(d, s, s);
    // h[0] = d^2/dA_x^2 of (d|ss); element 2 is the m = 0 (z^2) component
    std::printf("3-centre Hessian: %u shell sets, d2/dA_x^2 (d_z2|ss) = %.12f\n",
                eri2.nshellsets(), h[0][2]);

    libint2::finalize();
    return 0;
}
