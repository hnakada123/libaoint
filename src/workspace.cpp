// SPDX-License-Identifier: Apache-2.0

#include "libaoint/workspace.h"

#include "workspace_internal.hpp"

#include <utility>

namespace libaoint {

Workspace::Workspace()
    : impl_(std::make_unique<Impl>())
{
}

Workspace::Workspace(std::size_t reserve_doubles)
    : impl_(std::make_unique<Impl>())
{
    if (reserve_doubles > 0) {
        impl_->scratch.reserve(reserve_doubles);
    }
}

Workspace::Workspace(const Workspace& other)
    : impl_(other.impl_ ? std::make_unique<Impl>(*other.impl_) : std::make_unique<Impl>())
{
}

Workspace::Workspace(Workspace&&) noexcept = default;

Workspace& Workspace::operator=(const Workspace& other)
{
    if (this != &other) {
        if (!impl_) {
            impl_ = std::make_unique<Impl>();
        }
        if (other.impl_) {
            *impl_ = *other.impl_;
        } else {
            impl_->release();
        }
    }
    return *this;
}

Workspace& Workspace::operator=(Workspace&&) noexcept = default;
Workspace::~Workspace() = default;

void Workspace::reserve(std::size_t reserve_doubles)
{
    if (reserve_doubles > 0) {
        impl().scratch.reserve(reserve_doubles);
    }
}

void Workspace::release() noexcept
{
    if (impl_) {
        impl_->release();
    }
}

Workspace::Impl& Workspace::impl()
{
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    return *impl_;
}

const Workspace::Impl& Workspace::impl() const
{
    if (!impl_) {
        throw std::logic_error("libaoint::Workspace: operation on moved-from Workspace");
    }
    return *impl_;
}

}  // namespace libaoint
