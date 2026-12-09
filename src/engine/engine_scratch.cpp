// SPDX-License-Identifier: Apache-2.0

#include "engine_scratch.hpp"

namespace libaoint::engine {

thread_local EngineScratch* g_bound_engine_scratch = nullptr;

namespace {

EngineScratch& thread_default_instance() noexcept
{
    static thread_local EngineScratch s;
    return s;
}

}  // namespace

EngineScratch& default_thread_engine_scratch() noexcept
{
    return thread_default_instance();
}

void release_thread_engine_scratch() noexcept
{
    thread_default_instance().release();
}

}  // namespace libaoint::engine
