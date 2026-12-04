// SPDX-License-Identifier: Apache-2.0
//
// A set of stopwatches, with the interface of libint2::Timers
// (libint2/util/timer.h).

#pragma once

#include <array>
#include <chrono>
#include <cstddef>

namespace gtoint {

/// N stopwatches that accumulate the time between start(t) and stop(t).
/// Not thread-safe: use one object per thread.
template <std::size_t N>
class Timers {
public:
    typedef std::chrono::duration<double> dur_t;
    typedef std::chrono::high_resolution_clock clock_t;
    typedef std::chrono::time_point<clock_t> time_point_t;

    Timers()
    {
        clear();
        set_now_overhead(0);
    }

    /// The current time.
    static time_point_t now() { return clock_t::now(); }

    /// The cost of one now() call in nanoseconds; stop() subtracts it from
    /// the duration it reports and accumulates.
    void set_now_overhead(std::size_t ns)
    {
        overhead_ = std::chrono::duration_cast<dur_t>(
            std::chrono::nanoseconds(static_cast<std::chrono::nanoseconds::rep>(ns)));
    }

    /// Starts stopwatch t.
    void start(std::size_t t) { tstart_[t] = now(); }

    /// Stops stopwatch t and returns the time since start(t).
    dur_t stop(std::size_t t)
    {
        const dur_t elapsed = dur_t(now() - tstart_[t]) - overhead_;
        timers_[t] += elapsed;
        return elapsed;
    }

    /// The time accumulated by stopwatch t, in seconds.
    double read(std::size_t t) const { return timers_[t].count(); }

    /// Sets every stopwatch to zero.
    void clear()
    {
        for (std::size_t t = 0; t != N; ++t) {
            timers_[t] = dur_t::zero();
            tstart_[t] = time_point_t();
        }
    }

private:
    std::array<dur_t, N> timers_;
    std::array<time_point_t, N> tstart_;
    dur_t overhead_;
};

}  // namespace gtoint
