// SPDX-License-Identifier: Apache-2.0

#include "libaoint/initialize.h"
#include "libaoint/operator_params.h"
#include "libaoint/shell.h"

#include "initialize_internal.hpp"
#include "shell_screening_cache.hpp"

#include "engine/engine_scratch.hpp"

#include <atomic>
#include <iostream>
#include <mutex>
#include <stdexcept>

namespace libaoint {

namespace {

std::mutex g_init_mutex;
std::atomic<bool> g_initialized{false};
std::atomic<bool> g_verbose{false};
std::atomic<std::ostream*> g_verbose_stream{nullptr};  // nullptr = std::clog
std::atomic<SHGShellOrdering> g_solid_harmonics_ordering{SHGShellOrdering_Standard};
std::atomic<bool> g_enforce_unit_normalization{true};
std::atomic<ScreeningMethod> g_default_screening_method{ScreeningMethod::Original};

}  // namespace

bool initialized() { return g_initialized.load(std::memory_order_acquire); }

void initialize(bool verbose)
{
    const std::lock_guard<std::mutex> lock(g_init_mutex);
    if (g_initialized.load(std::memory_order_relaxed)) return;
    g_verbose_stream.store(nullptr, std::memory_order_release);
    g_verbose.store(verbose, std::memory_order_release);
    g_initialized.store(true, std::memory_order_release);
}

void initialize(std::ostream& os)
{
    const std::lock_guard<std::mutex> lock(g_init_mutex);
    if (g_initialized.load(std::memory_order_relaxed)) return;
    g_verbose_stream.store(&os, std::memory_order_release);
    g_verbose.store(true, std::memory_order_release);
    g_initialized.store(true, std::memory_order_release);
}

void finalize()
{
    {
        const std::lock_guard<std::mutex> lock(g_init_mutex);
        g_verbose.store(false, std::memory_order_release);
        g_verbose_stream.store(nullptr, std::memory_order_release);
        g_solid_harmonics_ordering.store(SHGShellOrdering_Standard, std::memory_order_release);
        g_enforce_unit_normalization.store(true, std::memory_order_release);
        g_default_screening_method.store(ScreeningMethod::Original, std::memory_order_release);
        g_initialized.store(false, std::memory_order_release);
    }
    detail::release_engine_thread_cache();
    engine::release_thread_engine_scratch();
}

void set_solid_harmonics_ordering(SHGShellOrdering sho)
{
    detail::validate_shg_ordering(sho, "libaoint::set_solid_harmonics_ordering");
    g_solid_harmonics_ordering.store(sho, std::memory_order_release);
}

SHGShellOrdering solid_harmonics_ordering()
{
    return g_solid_harmonics_ordering.load(std::memory_order_acquire);
}

bool Shell::do_enforce_unit_normalization(bool flag)
{
    g_enforce_unit_normalization.store(flag, std::memory_order_release);
    return flag;
}

bool Shell::do_enforce_unit_normalization()
{
    return g_enforce_unit_normalization.load(std::memory_order_acquire);
}

ScreeningMethod default_screening_method()
{
    return g_default_screening_method.load(std::memory_order_acquire);
}

void default_screening_method(ScreeningMethod screening_method)
{
    detail::validate_screening_method(screening_method, "libaoint::default_screening_method");
    g_default_screening_method.store(screening_method, std::memory_order_release);
}

std::ostream& verbose_stream()
{
    if (!g_initialized.load(std::memory_order_acquire)) return std::clog;
    std::ostream* os = g_verbose_stream.load(std::memory_order_acquire);
    return os != nullptr ? *os : std::clog;
}

bool verbose()
{
    return g_initialized.load(std::memory_order_acquire) &&
           g_verbose.load(std::memory_order_acquire);
}

namespace detail {

void write_verbose_line(const std::string& message)
{
    const std::lock_guard<std::mutex> lock(g_init_mutex);
    if (!g_initialized.load(std::memory_order_relaxed) ||
        !g_verbose.load(std::memory_order_relaxed)) {
        return;
    }
    std::ostream* os = g_verbose_stream.load(std::memory_order_relaxed);
    std::ostream& target = (os != nullptr) ? *os : std::clog;
    target << message << std::endl;
}

}  // namespace detail

}  // namespace libaoint
