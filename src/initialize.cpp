// SPDX-License-Identifier: Apache-2.0

#include "gtoint/initialize.h"

#include <atomic>
#include <iostream>
#include <stdexcept>

namespace gtoint {

namespace {

std::atomic<bool> g_initialized{false};
std::atomic<bool> g_verbose{false};
std::atomic<std::ostream*> g_verbose_stream{nullptr};  // nullptr = std::clog
std::atomic<SHGShellOrdering> g_solid_harmonics_ordering{SHGShellOrdering_Standard};

}  // namespace

bool initialized() { return g_initialized.load(); }

void initialize(bool verbose)
{
    bool expected = false;
    if (g_initialized.compare_exchange_strong(expected, true)) g_verbose.store(verbose);
}

void initialize(std::ostream& os)
{
    bool expected = false;
    if (g_initialized.compare_exchange_strong(expected, true)) {
        g_verbose.store(true);
        g_verbose_stream.store(&os);
    }
}

void finalize()
{
    bool expected = true;
    if (g_initialized.compare_exchange_strong(expected, false)) {
        g_verbose.store(false);
        g_verbose_stream.store(nullptr);
        g_solid_harmonics_ordering.store(SHGShellOrdering_Standard);
    }
}

void set_solid_harmonics_ordering(SHGShellOrdering sho)
{
    if (sho != SHGShellOrdering_Standard && sho != SHGShellOrdering_Gaussian &&
        sho != SHGShellOrdering_MOLDEN) {
        throw std::invalid_argument(
            "gtoint::set_solid_harmonics_ordering: not a solid harmonics ordering");
    }
    g_solid_harmonics_ordering.store(sho);
}

SHGShellOrdering solid_harmonics_ordering() { return g_solid_harmonics_ordering.load(); }

std::ostream& verbose_stream()
{
    std::ostream* os = g_verbose_stream.load();
    return os != nullptr ? *os : std::clog;
}

bool verbose() { return g_initialized.load() && g_verbose.load(); }

}  // namespace gtoint
