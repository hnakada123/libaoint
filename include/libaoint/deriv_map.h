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
    static const Tensor<std::size_t>& instance(int deriv_order_, BraKet braket_)
    {
        if (deriv_order_ < 1 || deriv_order_ > LIBAOINT_MAX_DERIV_ORDER) {
            throw std::invalid_argument("libaoint::DerivMapGenerator: derivative order out of range");
        }
        const auto order = static_cast<std::size_t>(deriv_order_ - 1);
        switch (braket_) {
        case BraKet::xx_xx: return braket_xx_xx()[order];
        case BraKet::xs_xx: return braket_xs_xx()[order];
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
            maps.push_back(generate_deriv_index_map(static_cast<std::size_t>(d), braket));
        }
        return maps;
    }

    // number of multi-indices i1 <= ... <= ik over n coordinates
    static std::size_t how_many_derivs(std::size_t k, std::size_t n)
    {
        std::size_t result = 1;
        for (std::size_t i = 0; i < k; ++i) result = result * (n + i) / (i + 1);
        return result;
    }

    // all multi-indices i1 <= ... <= ik over n coordinates, in lexicographic order
    static std::vector<std::vector<std::size_t>> generate_multi_index_lookup(std::size_t nparams,
                                                                             std::size_t deriv_order)
    {
        std::vector<std::vector<std::size_t>> result;
        std::vector<std::size_t> index(deriv_order, 0);
        while (true) {
            result.push_back(index);
            // next: raise the last index that can be raised, reset those after it
            std::size_t pos = deriv_order;
            while (pos > 0 && index[pos - 1] == nparams - 1) --pos;
            if (pos == 0) break;
            const std::size_t value = index[pos - 1] + 1;
            for (std::size_t j = pos - 1; j < deriv_order; ++j) index[j] = value;
        }
        return result;
    }

    static Tensor<std::size_t> generate_deriv_index_map(std::size_t deriv_order, BraKet braket_)
    {
        const std::size_t ncentres = braket_ == BraKet::xx_xx ? 4 : 3;
        const std::size_t ncoords = 3 * ncentres;
        const std::size_t nderivs = how_many_derivs(deriv_order, ncoords);
        const auto lookup = generate_multi_index_lookup(ncoords, deriv_order);
        Tensor<std::size_t> map(2, 2, 2, nderivs);
        for (int swap_braket = 0; swap_braket < 2; ++swap_braket) {
            for (int swap_bra = 0; swap_bra < 2; ++swap_bra) {
                for (int swap_ket = 0; swap_ket < 2; ++swap_ket) {
                    // where each centre goes
                    std::array<std::size_t, 4> to{0, 1, 2, 3};
                    if (braket_ == BraKet::xx_xx) {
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
                        std::vector<std::size_t> permuted(deriv_order);
                        for (std::size_t j = 0; j < deriv_order; ++j) {
                            const std::size_t coord = lookup[i][j];
                            permuted[j] = 3 * to[coord / 3] + coord % 3;
                        }
                        std::sort(permuted.begin(), permuted.end());
                        const auto found = std::lower_bound(lookup.begin(), lookup.end(), permuted);
                        *map.data(swap_braket, swap_bra, swap_ket, i) =
                            static_cast<std::size_t>(found - lookup.begin());
                    }
                }
            }
        }
        return map;
    }
};

}  // namespace libaoint
