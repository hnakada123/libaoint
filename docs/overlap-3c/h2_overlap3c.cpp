// SPDX-License-Identifier: Apache-2.0
#include <libaoint.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

int main()
{
    using namespace libaoint;
    std::ifstream xyz("h2.xyz");
    if (!xyz) {
        std::cerr << "実行ディレクトリの h2.xyz を開けません。\n";
        return 1;
    }

    try {
        initialize();
        const std::vector<Atom> atoms = read_dotxyz(xyz);  // Å から bohr に変換
        const BasisSet obs("sto-3g", atoms, true);          // 軌道基底（μ, ν）
        const BasisSet aux("cc-pvdz", atoms, true);         // 補助基底（P）
        const std::size_t nbf = obs.nbf();
        const std::size_t naux = aux.nbf();
        const auto& obs_bf = obs.shell2bf();                // 各シェルの先頭の基底関数の添字
        const auto& aux_bf = aux.shell2bf();

        ThreeCenterOverlapEngine engine(static_cast<int>(std::max(obs.max_l(), aux.max_l())));
        std::vector<double> T(nbf * nbf * naux);            // ⟨μν | P⟩ は T[(mu * nbf + nu) * naux + P]
        for (std::size_t s1 = 0; s1 < obs.size(); ++s1) {
            for (std::size_t s2 = 0; s2 < obs.size(); ++s2) {
                for (std::size_t s3 = 0; s3 < aux.size(); ++s3) {
                    const double* buf = engine.compute(obs[s1], obs[s2], aux[s3])[0];
                    const std::size_t n1 = obs[s1].size();
                    const std::size_t n2 = obs[s2].size();
                    const std::size_t n3 = aux[s3].size();
                    for (std::size_t i = 0; i < n1; ++i) {
                        for (std::size_t j = 0; j < n2; ++j) {
                            for (std::size_t k = 0; k < n3; ++k) {
                                const std::size_t mu = obs_bf[s1] + i;
                                const std::size_t nu = obs_bf[s2] + j;
                                const std::size_t P = aux_bf[s3] + k;
                                T[(mu * nbf + nu) * naux + P] = buf[(i * n2 + j) * n3 + k];
                            }
                        }
                    }
                }
            }
        }

        // 対称性から 0 になる値は丸め誤差（1e-17 程度）を含むので、0 として表示する
        auto show = [](double v) { return std::abs(v) < 1e-12 ? 0.0 : v; };
        std::cout << "<mu nu|P>  nbf = " << nbf << ", naux = " << naux << '\n'
                  << "  P" << std::setw(14) << "(0,0)" << std::setw(14) << "(0,1)"
                  << std::setw(14) << "(1,1)" << '\n'
                  << std::fixed << std::setprecision(8);
        for (std::size_t P = 0; P < naux; ++P) {
            std::cout << std::setw(3) << P
                      << std::setw(14) << show(T[(0 * nbf + 0) * naux + P])
                      << std::setw(14) << show(T[(0 * nbf + 1) * naux + P])
                      << std::setw(14) << show(T[(1 * nbf + 1) * naux + P]) << '\n';
        }
        finalize();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
