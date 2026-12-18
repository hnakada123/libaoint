// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <utility>

// Controlled internal bridge to private Pimpl accessors on public classes
// (`BasisContext`, `Workspace`, `Evaluator`, `SchwarzBounds`,
// `Deriv1ScreenerScratch`, `Deriv2ScreenerScratch`, `GridPotentialEngine`,
// `ThreeCenterOverlapEngine`).

namespace libaoint::detail {

struct InternalAccess {
    template <class T>
    using ImplType = typename T::Impl;

    template <class T>
    static auto& impl(T& obj)
    {
        return obj.impl();
    }

    template <class T>
    static const auto& impl(const T& obj)
    {
        return obj.impl();
    }

    template <class T, class... Args>
    static std::unique_ptr<T> make_unique_private(Args&&... args)
    {
        return std::unique_ptr<T>(new T(std::forward<Args>(args)...));
    }
};

template <class T>
using ImplOf = typename InternalAccess::template ImplType<T>;

template <class T>
inline auto& impl_of(T& obj)
{
    return InternalAccess::impl(obj);
}

template <class T>
inline const auto& impl_of(const T& obj)
{
    return InternalAccess::impl(obj);
}

}  // namespace libaoint::detail
