// SPDX-License-Identifier: Apache-2.0
//
// libint2 API conformance tests: solid harmonic transforms and lightweight
// integral helpers (Tensor, DerivMapGenerator).

#include "test_libint2_api_common.hpp"

#include <libint2/deriv_map.h>
#include <libint2/tensor.h>
#if SHIM
#include <libint2.h>
#include <libint2/engine.impl.h>
#include <libint2/numeric.h>
#include <libint2/statics_definition.h>
#include <libint2/util/small_vector.h>
static_assert(std::is_same_v<libint2::value_type, double>);
static_assert(std::is_same_v<libint2::scalar_type, double>);
static_assert(sizeof(libint2::svector<double>) > 0);
#endif

// Reopening namespace libint2 for client helpers must work both with the real
// libint2 and with libaoint's compatibility shim.
namespace libint2 {
struct client_namespace_probe {
    int value = 7;
};
}  // namespace libint2

namespace libint2_api_test {

// ---------------------------------------------------------------------------
void check_solidharmonics()
{
    section("solid harmonics");
    namespace sh = libint2::solidharmonics;
    using Coefs = sh::SolidHarmonicsCoefficients<double>;
    {
        const Coefs& c2 = Coefs::instance(2);
        // rows m = -2..2 over (xx, xy, xz, yy, yz, zz), Cartesians normalized like xx
        const double r3 = std::sqrt(3.0);
        bool ok = c2.nnz(0) == 1 && c2.row_idx(0)[0] == 1 && close(c2.row_values(0)[0], r3) &&
                  c2.nnz(1) == 1 && c2.row_idx(1)[0] == 4 && close(c2.row_values(1)[0], r3) &&
                  c2.nnz(2) == 3 && c2.row_idx(2)[0] == 0 && c2.row_idx(2)[1] == 3 &&
                  c2.row_idx(2)[2] == 5 && close(c2.row_values(2)[0], -0.5) &&
                  close(c2.row_values(2)[1], -0.5) && close(c2.row_values(2)[2], 1.0) &&
                  c2.nnz(3) == 1 && c2.row_idx(3)[0] == 2 && close(c2.row_values(3)[0], r3) &&
                  c2.nnz(4) == 2 && c2.row_idx(4)[0] == 0 && c2.row_idx(4)[1] == 3 &&
                  close(c2.row_values(4)[0], 0.5 * r3) && close(c2.row_values(4)[1], -0.5 * r3);
        expect(ok, "SolidHarmonicsCoefficients<double>::instance(2): sparse rows");
        const Coefs c1 = Coefs::make_instance(1);
        Coefs c3;
        c3.init(3);
        expect(c1.nnz(0) == 1 && c1.row_idx(0)[0] == 1 && c1.row_idx(1)[0] == 2 && c1.row_idx(2)[0] == 0 &&
                   c3.nnz(0) == 2 && c3.row_idx(0)[0] == 1 && c3.row_idx(0)[1] == 6 &&
                   close(c3.row_values(0)[0], 2.371708245126, 1e-11) &&
                   close(c3.row_values(0)[1], -0.790569415042, 1e-11) && c3.nnz(3) == 3 &&
                   close(c3.row_values(3)[2], 1.0),
               "make_instance(), init(); l = 1 is (y, z, x); l = 3 rows");
        expect(close(Coefs::coeff(2, 0, 0, 0, 2), 1.0) && close(Coefs::coeff(2, 0, 2, 0, 0), -0.5) &&
                   close(Coefs::coeff(2, -2, 1, 1, 0), r3) &&
                   close(Coefs::coeff(3, 3, 3, 0, 0), 0.790569415042, 1e-11) &&
                   Coefs::coeff(2, 1, 2, 0, 0) == 0.0,
               "SolidHarmonicsCoefficients::coeff(l, m, lx, ly, lz)");
    }
    {
        // every transform agrees with the dense coefficient matrix
        auto dense = [](int l) {
            const Coefs& c = Coefs::instance(static_cast<unsigned>(l));
            const int nc = (l + 1) * (l + 2) / 2, np = 2 * l + 1;
            std::vector<double> m(static_cast<std::size_t>(np * nc), 0.0);
            for (int r = 0; r < np; ++r)
                for (unsigned k = 0; k < c.nnz(static_cast<std::size_t>(r)); ++k)
                    m[static_cast<std::size_t>(r * nc) + c.row_idx(static_cast<std::size_t>(r))[k]] =
                        c.row_values(static_cast<std::size_t>(r))[k];
            return m;
        };
        const int l1 = 2, l2 = 3, n = 4;
        const int nc1 = 6, np1 = 5, nc2 = 10, np2 = 7;
        const auto C1 = dense(l1), C2 = dense(l2);
        auto fill = [](std::size_t size) {
            std::vector<double> v(size);
            for (std::size_t i = 0; i < size; ++i) v[i] = std::sin(0.37 * static_cast<double>(i + 1));
            return v;
        };
        auto max_diff = [](const std::vector<double>& x, const std::vector<double>& y) {
            double d = x.size() == y.size() ? 0.0 : 1.0;
            for (std::size_t i = 0; i < x.size() && i < y.size(); ++i) d = std::max(d, std::abs(x[i] - y[i]));
            return d;
        };
        double worst = 0;
        {
            // rows: (nc1, n) -> (np1, n)
            const auto src = fill(static_cast<std::size_t>(nc1 * n));
            std::vector<double> ref(static_cast<std::size_t>(np1 * n), 0.0), a(ref.size()), b(ref.size());
            for (int r = 0; r < np1; ++r)
                for (int c = 0; c < nc1; ++c)
                    for (int i = 0; i < n; ++i) ref[r * n + i] += C1[r * nc1 + c] * src[c * n + i];
            sh::tform_rows(l1, static_cast<std::size_t>(n), src.data(), a.data());
            sh::transform_first(static_cast<std::size_t>(l1), static_cast<std::size_t>(n), src.data(), b.data());
            worst = std::max({worst, max_diff(a, ref), max_diff(b, ref)});
        }
        {
            // columns: (n, nc2) -> (n, np2)
            const auto src = fill(static_cast<std::size_t>(n * nc2));
            std::vector<double> ref(static_cast<std::size_t>(n * np2), 0.0), a(ref.size()), b(ref.size());
            for (int i = 0; i < n; ++i)
                for (int r = 0; r < np2; ++r)
                    for (int c = 0; c < nc2; ++c) ref[i * np2 + r] += C2[r * nc2 + c] * src[i * nc2 + c];
            sh::tform_cols(static_cast<std::size_t>(n), l2, src.data(), a.data());
            sh::transform_last(static_cast<std::size_t>(n), static_cast<std::size_t>(l2), src.data(), b.data());
            worst = std::max({worst, max_diff(a, ref), max_diff(b, ref)});
        }
        {
            // middle index: (n, nc1, n) -> (n, np1, n)
            const auto src = fill(static_cast<std::size_t>(n * nc1 * n));
            std::vector<double> ref(static_cast<std::size_t>(n * np1 * n), 0.0), a(ref.size());
            for (int i = 0; i < n; ++i)
                for (int r = 0; r < np1; ++r)
                    for (int c = 0; c < nc1; ++c)
                        for (int k = 0; k < n; ++k)
                            ref[(i * np1 + r) * n + k] += C1[r * nc1 + c] * src[(i * nc1 + c) * n + k];
            sh::transform_inner(static_cast<std::size_t>(n), static_cast<std::size_t>(l1),
                                static_cast<std::size_t>(n), src.data(), a.data());
            worst = std::max(worst, max_diff(a, ref));
        }
        {
            // both indices of a matrix, and the first / last two of a rank-3 block
            const auto src = fill(static_cast<std::size_t>(nc1 * nc2));
            std::vector<double> ref(static_cast<std::size_t>(np1 * np2), 0.0), a(ref.size()), b(ref.size());
            for (int r1 = 0; r1 < np1; ++r1)
                for (int r2 = 0; r2 < np2; ++r2)
                    for (int c1 = 0; c1 < nc1; ++c1)
                        for (int c2 = 0; c2 < nc2; ++c2)
                            ref[r1 * np2 + r2] += C1[r1 * nc1 + c1] * C2[r2 * nc2 + c2] * src[c1 * nc2 + c2];
            sh::tform(l1, l2, src.data(), a.data());
            const libint2::Shell::Contraction row{l1, true, {1.0}}, col{l2, true, {1.0}};
            sh::tform(row, col, src.data(), b.data());
            worst = std::max({worst, max_diff(a, ref), max_diff(b, ref)});

            const auto src3 = fill(static_cast<std::size_t>(nc1 * nc2 * n));
            std::vector<double> ref3(static_cast<std::size_t>(np1 * np2 * n), 0.0), a3(ref3.size());
            for (int r1 = 0; r1 < np1; ++r1)
                for (int r2 = 0; r2 < np2; ++r2)
                    for (int c1 = 0; c1 < nc1; ++c1)
                        for (int c2 = 0; c2 < nc2; ++c2)
                            for (int k = 0; k < n; ++k)
                                ref3[(r1 * np2 + r2) * n + k] += C1[r1 * nc1 + c1] * C2[r2 * nc2 + c2] *
                                                                 src3[(c1 * nc2 + c2) * n + k];
            sh::transform_first2(l1, l2, static_cast<std::size_t>(n), src3.data(), a3.data());
            worst = std::max(worst, max_diff(a3, ref3));

            const auto src4 = fill(static_cast<std::size_t>(n * nc1 * nc2));
            std::vector<double> ref4(static_cast<std::size_t>(n * np1 * np2), 0.0), a4(ref4.size());
            for (int i = 0; i < n; ++i)
                for (int r1 = 0; r1 < np1; ++r1)
                    for (int r2 = 0; r2 < np2; ++r2)
                        for (int c1 = 0; c1 < nc1; ++c1)
                            for (int c2 = 0; c2 < nc2; ++c2)
                                ref4[(i * np1 + r1) * np2 + r2] += C1[r1 * nc1 + c1] * C2[r2 * nc2 + c2] *
                                                                   src4[(i * nc1 + c1) * nc2 + c2];
            sh::tform_last2(static_cast<std::size_t>(n), l1, l2, src4.data(), a4.data());
            worst = std::max(worst, max_diff(a4, ref4));
        }
        {
            // mixed Cartesian / pure contractions transform only the pure index
            const auto src = fill(static_cast<std::size_t>(nc1 * nc2));
            const libint2::Shell::Contraction pure_row{l1, true, {1.0}}, cart_col{l2, false, {1.0}};
            const libint2::Shell::Contraction cart_row{l1, false, {1.0}}, pure_col{l2, true, {1.0}};
            std::vector<double> a(static_cast<std::size_t>(np1 * nc2)), b(a.size());
            sh::tform(pure_row, cart_col, src.data(), a.data());
            sh::tform_rows(l1, static_cast<std::size_t>(nc2), src.data(), b.data());
            worst = std::max(worst, max_diff(a, b));
            std::vector<double> c(static_cast<std::size_t>(nc1 * np2)), d(c.size());
            sh::tform(cart_row, pure_col, src.data(), c.data());
            sh::tform_cols(static_cast<std::size_t>(nc1), l2, src.data(), d.data());
            worst = std::max(worst, max_diff(c, d));
        }
        expect(worst < 1e-13,
               "tform, tform_rows, tform_cols, tform_last2, transform_first / first2 / inner / last");
    }
    {
        // the engine's pure shells are these transforms of its Cartesian shells
        using libint2::Engine;
        using libint2::Operator;
        using libint2::Shell;
        const std::array<double, 3> A{{0.1, -0.3, 0.2}}, B{{0.4, 0.5, -0.6}};
        const Shell fc{{0.7, 0.2}, {{3, false, {0.4, 0.8}}}, A}, fp{{0.7, 0.2}, {{3, true, {0.4, 0.8}}}, A};
        const Shell dc{{0.9}, {{2, false, {1.0}}}, B}, dp{{0.9}, {{2, true, {1.0}}}, B};
        Engine S(Operator::overlap, 2, 3);
        const std::vector<double> cart(S.compute(fc, dc)[0], S.compute(fc, dc)[0] + 60);
        std::vector<double> tformed(35);
        sh::tform(3, 2, cart.data(), tformed.data());
        const auto& pure = S.compute(fp, dp);
        double dev = 0;
        for (std::size_t i = 0; i < 35; ++i) dev = std::max(dev, std::abs(pure[0][i] - tformed[i]));
        expect(dev < 1e-14, "Engine: pure shells = solidharmonics::tform of Cartesian shells");
    }
}

// ---------------------------------------------------------------------------
void check_utilities()
{
    section("utility headers");
    {
        expect(libint2::client_namespace_probe{}.value == 7,
               "reopening namespace libint2 for client helpers");

        // Tensor: row-major storage
        libint2::Tensor<int> t(2, 3, 4);
        expect(t.data(0, 0, 1) - t.data() == 1 && t.data(0, 1, 0) - t.data() == 4 &&
                   t.data(1, 0, 0) - t.data() == 12 && t.data(1, 2, 3) - t.data() == 23,
               "Tensor: the last index runs fastest");
        *t.data(1, 2, 3) = 7;
        expect(t(1, 2, 3) == 7 && t(0, 0, 0) == 0, "Tensor: operator(), zero-initialized");

        // Derivative maps: map(swap_braket, swap_bra, swap_ket, i) is the
        // number, among the derivatives of the permuted integral, of
        // derivative i of the original one
        auto& map = libint2::DerivMapGenerator::instance(1, libint2::BraKet::xx_xx);
        bool identity = true, braket = true, bra = true, ket = true, both = true;
        for (int i = 0; i < 12; ++i) {
            const int centre = i / 3, xyz = i % 3;
            identity = identity && map(0, 0, 0, i) == static_cast<std::size_t>(i);
            braket = braket && map(1, 0, 0, i) == static_cast<std::size_t>(((centre + 2) % 4) * 3 + xyz);
            const int in_bra[4] = {1, 0, 2, 3}, in_ket[4] = {0, 1, 3, 2};
            bra = bra && map(0, 1, 0, i) == static_cast<std::size_t>(in_bra[centre] * 3 + xyz);
            ket = ket && map(0, 0, 1, i) == static_cast<std::size_t>(in_ket[centre] * 3 + xyz);
            both = both &&
                   map(0, 1, 1, i) == static_cast<std::size_t>(in_ket[in_bra[centre]] * 3 + xyz);
        }
        expect(identity && braket && bra && ket && both,
               "DerivMapGenerator, xx_xx, first derivatives");
        auto& map3 = libint2::DerivMapGenerator::instance(1, libint2::BraKet::xs_xx);
        bool three = true;
        for (int i = 0; i < 9; ++i) {
            const int centre = i / 3, xyz = i % 3;
            const int in_ket[3] = {0, 2, 1};
            three = three && map3(0, 0, 0, i) == static_cast<std::size_t>(i) &&
                    map3(0, 0, 1, i) == static_cast<std::size_t>(in_ket[centre] * 3 + xyz);
        }
        expect(three, "DerivMapGenerator, xs_xx, first derivatives");
        expect(!libint2::DerivMapGenerator::braket_xx_xx().empty() &&
                   !libint2::DerivMapGenerator::braket_xs_xx().empty(),
               "DerivMapGenerator::braket_xx_xx(), braket_xs_xx()");

        // ... applied: d(ab|cd)/dR_i = d(cd|ab)/dR_map(i), with the pairs of
        // function indices exchanged
        const libint2::Shell a{{1.1}, {{1, false, {1.0}}}, {{0.1, -0.3, 0.2}}};
        const libint2::Shell b{{0.7}, {{0, false, {1.0}}}, {{0.5, 0.4, -0.6}}};
        const libint2::Shell c{{0.9}, {{1, false, {1.0}}}, {{-0.4, 0.2, 0.7}}};
        const libint2::Shell d{{1.4}, {{0, false, {1.0}}}, {{0.3, -0.5, -0.2}}};
        libint2::Engine engine(libint2::Operator::coulomb, 1, 1, 1);
        const auto& results = engine.results();
        engine.compute(a, b, c, d);
        std::vector<std::vector<double>> abcd;
        for (int i = 0; i < 12; ++i) abcd.emplace_back(results[i], results[i] + 9);
        engine.compute(c, d, a, b);
        bool applied = true;
        for (int i = 0; i < 12; ++i) {
            const double* cdab = results[map(1, 0, 0, i)];
            for (int fa = 0; fa < 3; ++fa) {
                for (int fc = 0; fc < 3; ++fc) {
                    applied = applied &&
                              close(abcd[static_cast<std::size_t>(i)][static_cast<std::size_t>(fa * 3 + fc)],
                                    cdab[fc * 3 + fa], 1e-11);
                }
            }
        }
        expect(applied, "DerivMapGenerator: maps the derivatives of (ab|cd) to those of (cd|ab)");
    }
}

}  // namespace libint2_api_test
