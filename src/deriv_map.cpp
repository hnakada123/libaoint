// SPDX-License-Identifier: Apache-2.0

#include "libaoint/deriv_map.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace libaoint {

namespace {

std::size_t count_multi_indices(std::size_t order, std::size_t ncoords) noexcept
{
    std::size_t count = 1;
    for (std::size_t i = 0; i < order; ++i) count = count * (ncoords + i) / (i + 1);
    return count;
}

std::vector<std::vector<std::size_t>> list_multi_indices(std::size_t ncoords, std::size_t order)
{
    std::vector<std::vector<std::size_t>> all;
    std::vector<std::size_t> index(order, 0);
    while (true) {
        all.push_back(index);
        std::size_t pos = order;
        while (pos > 0 && index[pos - 1] == ncoords - 1) --pos;
        if (pos == 0) break;
        const std::size_t value = index[pos - 1] + 1;
        for (std::size_t j = pos - 1; j < order; ++j) index[j] = value;
    }
    return all;
}

Tensor<std::size_t> permutation_map(std::size_t order, BraKet braket)
{
    const std::size_t ncentres = braket == BraKet::xx_xx ? 4 : 3;
    const std::size_t ncoords = 3 * ncentres;
    const std::size_t nderivs = count_multi_indices(order, ncoords);
    const auto multi_indices = list_multi_indices(ncoords, order);
    Tensor<std::size_t> map(2, 2, 2, nderivs);
    for (int swap_braket = 0; swap_braket < 2; ++swap_braket) {
        for (int swap_bra = 0; swap_bra < 2; ++swap_bra) {
            for (int swap_ket = 0; swap_ket < 2; ++swap_ket) {
                std::array<std::size_t, 4> to{0, 1, 2, 3};
                if (braket == BraKet::xx_xx) {
                    for (std::size_t c = 0; c < 4; ++c) {
                        std::size_t target = c;
                        if (swap_braket) target = (target + 2) % 4;
                        if (swap_bra && target < 2) target = 1 - target;
                        if (swap_ket && target >= 2) target = 5 - target;
                        to[c] = target;
                    }
                } else {
                    if (swap_braket || swap_bra) continue;
                    if (swap_ket) to = {0, 2, 1, 3};
                }
                for (std::size_t i = 0; i < nderivs; ++i) {
                    std::vector<std::size_t> permuted(order);
                    for (std::size_t j = 0; j < order; ++j) {
                        const std::size_t coord = multi_indices[i][j];
                        permuted[j] = 3 * to[coord / 3] + coord % 3;
                    }
                    std::sort(permuted.begin(), permuted.end());
                    const auto found =
                        std::lower_bound(multi_indices.begin(), multi_indices.end(), permuted);
                    *map.data(swap_braket, swap_bra, swap_ket, i) =
                        static_cast<std::size_t>(found - multi_indices.begin());
                }
            }
        }
    }
    return map;
}

std::vector<Tensor<std::size_t>> generate_all(BraKet braket)
{
    std::vector<Tensor<std::size_t>> maps;
    maps.reserve(LIBAOINT_MAX_DERIV_ORDER);
    for (int d = 1; d <= LIBAOINT_MAX_DERIV_ORDER; ++d) {
        maps.push_back(permutation_map(static_cast<std::size_t>(d), braket));
    }
    return maps;
}

}  // namespace

void DerivMapGenerator::initialize()
{
    (void)braket_xx_xx();
    (void)braket_xs_xx();
}

const std::vector<Tensor<std::size_t>>& DerivMapGenerator::braket_xx_xx()
{
    static const std::vector<Tensor<std::size_t>> maps = generate_all(BraKet::xx_xx);
    return maps;
}

const std::vector<Tensor<std::size_t>>& DerivMapGenerator::braket_xs_xx()
{
    static const std::vector<Tensor<std::size_t>> maps = generate_all(BraKet::xs_xx);
    return maps;
}

const Tensor<std::size_t>& DerivMapGenerator::instance(int deriv_order, BraKet braket)
{
    if (deriv_order < 1 || deriv_order > LIBAOINT_MAX_DERIV_ORDER) {
        throw std::invalid_argument("libaoint::DerivMapGenerator: derivative order out of range");
    }
    const auto slot = static_cast<std::size_t>(deriv_order - 1);
    switch (braket) {
    case BraKet::xx_xx: return braket_xx_xx()[slot];
    case BraKet::xs_xx: return braket_xs_xx()[slot];
    default:
        throw std::invalid_argument(
            "libaoint::DerivMapGenerator: there are maps for BraKet::xx_xx and xs_xx only");
    }
}

}  // namespace libaoint
