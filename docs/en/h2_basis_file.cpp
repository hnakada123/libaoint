// SPDX-License-Identifier: Apache-2.0
#include <libaoint.hpp>

#include <cstddef>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[])
{
    using namespace libaoint;
    if (argc > 2) {
        std::cerr << "Usage: h2_basis_file [basis-name]\n";
        return 1;
    }
    const std::string basis_name = argc == 2 ? argv[1] : "6-31g";
    std::ifstream xyz("h2.xyz");
    if (!xyz) {
        std::cerr << "Cannot open h2.xyz in the current directory.\n";
        return 1;
    }

    try {
        const std::vector<Atom> atoms = read_dotxyz(xyz);  // convert Å to bohr
        const BasisSet basis(basis_name, atoms, true);     // place the basis set on each atom
        const BasisContext context(basis);
        const std::size_t nbf = context.nbf();
        std::vector<double> S(nbf * nbf);
        Workspace workspace;
        const Evaluator overlap(context, Operator::overlap);
        overlap.compute_matrix(S.data(), workspace);

        std::cout << basis_name << "  S (" << nbf << " x " << nbf << ")\n";
        std::cout << std::fixed << std::setprecision(8);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t nu = 0; nu < nbf; ++nu) {
                std::cout << std::setw(12) << S[mu * nbf + nu];
            }
            std::cout << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
