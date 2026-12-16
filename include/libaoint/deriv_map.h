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

#include <cstddef>
#include <vector>

namespace libaoint {

class DerivMapGenerator {
public:
    /// Builds the maps (they are also built on first use).
    static void initialize();

    /// The maps of BraKet::xx_xx for derivative orders 1..LIBAOINT_MAX_DERIV_ORDER.
    static const std::vector<Tensor<std::size_t>>& braket_xx_xx();

    /// The maps of BraKet::xs_xx.
    static const std::vector<Tensor<std::size_t>>& braket_xs_xx();

    /// @throw std::invalid_argument for another braket or a derivative order
    ///        outside 1..LIBAOINT_MAX_DERIV_ORDER
    static const Tensor<std::size_t>& instance(int deriv_order, BraKet braket);
};

}  // namespace libaoint
