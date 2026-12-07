// SPDX-License-Identifier: Apache-2.0
//
// libint2 compatibility shim: <libint2/diis.h> -- DIIS (needs Eigen).

#pragma once

#include "config.h"
#include "../../diis.h"

namespace libint2 {
namespace diis {

using ::gtoint::diis::axpy;
using ::gtoint::diis::dot_product;
using ::gtoint::diis::zero;

template <typename D>
struct traits : ::gtoint::diis::traits<D> {};

namespace detail {
struct compat_ops {
    template <typename D>
    static auto dot(const D& a, const D& b)
    {
        using namespace ::libint2::diis;
        return dot_product(a, b);
    }
    template <typename D>
    static void make_zero(D& target)
    {
        using namespace ::libint2::diis;
        zero(target);
    }
    template <typename D, typename Factor>
    static void add_scaled(D& y, Factor a, const D& x)
    {
        using namespace ::libint2::diis;
        axpy(y, a, x);
    }
};
}  // namespace detail

}  // namespace diis

template <typename D>
using DIIS = ::gtoint::DIIS<D, ::libint2::diis::traits<D>, ::libint2::diis::detail::compat_ops>;

}  // namespace libint2
