// SPDX-License-Identifier: Apache-2.0
//
// How the indices of geometrical derivatives change when the shells of a
// two-body integral are permuted.  Same interface as libint2's
// <libint2/deriv_map.h>.
//
// The derivative shell sets of order n are numbered by the multi-indices
// (i1 <= i2 <= ... <= in) of the differentiated coordinates, 3 per centre, in
// lexicographic order.  A map is a Tensor of dimensions 2 x 2 x 2 x nderivs:
//     map(swap_braket, swap_bra, swap_ket, i)
// is the number, among the derivatives of the permuted integral, of
// derivative i of the original one, the permutation being first the exchange
// of bra and ket and then the exchange of the two shells within the bra
// and/or within the ket.  For BraKet::xs_xx, which has one shell in the bra,
// only the exchange within the ket exists; the other entries are 0.

#pragma once

#include "libaoint/braket.h"
#include "libaoint/config.h"
#include "libaoint/tensor.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace libaoint {

class DerivMapGenerator {
public:
    /// Builds the maps (they are also built on first use).
    static void initialize()
    {
        (void)braket_xx_xx();
        (void)braket_xs_xx();
    }

    /// The maps of BraKet::xx_xx for derivative orders 1..LIBAOINT_MAX_DERIV_ORDER.
    static const std::vector<Tensor<std::size_t>>& braket_xx_xx()
    {
        static const std::vector<Tensor<std::size_t>> maps = generate_all(BraKet::xx_xx);
        return maps;
    }

    /// The maps of BraKet::xs_xx.
    static const std::vector<Tensor<std::size_t>>& braket_xs_xx()
    {
        static const std::vector<Tensor<std::size_t>> maps = generate_all(BraKet::xs_xx);
        return maps;
    }

    /// @throw std::invalid_argument for another braket or a derivative order
    ///        outside 1..LIBAOINT_MAX_DERIV_ORDER
    static const Tensor<std::size_t>& instance(int deriv_order, BraKet braket)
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

private:
    static std::vector<Tensor<std::size_t>> generate_all(BraKet braket)
    {
        std::vector<Tensor<std::size_t>> maps;
        for (int d = 1; d <= LIBAOINT_MAX_DERIV_ORDER; ++d) {
            maps.push_back(permutation_map(static_cast<std::size_t>(d), braket));
        }
        return maps;
    }

    // number of multi-indices i1 <= ... <= i_order over ncoords coordinates
    static std::size_t count_multi_indices(std::size_t order, std::size_t ncoords)
    {
        std::size_t count = 1;
        for (std::size_t i = 0; i < order; ++i) count = count * (ncoords + i) / (i + 1);
        return count;
    }

    // all multi-indices i1 <= ... <= i_order over ncoords coordinates, in
    // lexicographic order
    static std::vector<std::vector<std::size_t>> list_multi_indices(std::size_t ncoords,
                                                                    std::size_t order)
    {
        std::vector<std::vector<std::size_t>> all;
        std::vector<std::size_t> index(order, 0);
        while (true) {
            all.push_back(index);
            // next: raise the last index that can be raised, reset those after it
            std::size_t pos = order;
            while (pos > 0 && index[pos - 1] == ncoords - 1) --pos;
            if (pos == 0) break;
            const std::size_t value = index[pos - 1] + 1;
            for (std::size_t j = pos - 1; j < order; ++j) index[j] = value;
        }
        return all;
    }

    // the map of one derivative order and braket (see the top of the file)
    static Tensor<std::size_t> permutation_map(std::size_t order, BraKet braket)
    {
        const std::size_t ncentres = braket == BraKet::xx_xx ? 4 : 3;
        const std::size_t ncoords = 3 * ncentres;
        const std::size_t nderivs = count_multi_indices(order, ncoords);
        const auto multi_indices = list_multi_indices(ncoords, order);
        Tensor<std::size_t> map(2, 2, 2, nderivs);
        for (int swap_braket = 0; swap_braket < 2; ++swap_braket) {
            for (int swap_bra = 0; swap_bra < 2; ++swap_bra) {
                for (int swap_ket = 0; swap_ket < 2; ++swap_ket) {
                    // where each centre goes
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
                        if (swap_braket || swap_bra) continue;  // not defined: left 0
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
};

}  // namespace libaoint
