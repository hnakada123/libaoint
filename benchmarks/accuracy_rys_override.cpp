// SPDX-License-Identifier: Apache-2.0
//
// Link-time replacement of libaoint::engine::rys::roots_weights, for
// accuracy_cause only: it lets the Rys path of the library run with roots and
// weights that are correct to the last bit, to tell an error of the roots
// from an error of what is computed from them.
//
// The library's own implementation is compiled into this file from its source
// (src/engine/rys_quad.cpp, renamed), with the compile options of the library
// (benchmarks/CMakeLists.txt), so that mode 0 reproduces the library.  The
// object file must precede the static library on the link line; the linker
// then never pulls rys_quad.o out of the archive.
//
//   mode 0  the library's roots and weights
//   mode 1  quadruple-precision roots and weights (tests/reference_rys.hpp),
//           rounded to double
//   mode 2  the library's values times (1 + u), u uniform in [-eps, eps]:
//           how much a last-bit change of the roots and weights moves the
//           result
//
// It also counts the calls, which tells whether a shell quartet was computed
// by Rys quadrature at all.

#include <quadmath.h>

#include <limits>
#include <random>

#define roots_weights roots_weights_library
#include "rys_quad.cpp"
#undef roots_weights

#include "reference_rys.hpp"

namespace accuracy_cause {

thread_local int rys_mode = 0;
thread_local long rys_calls = 0;
thread_local std::mt19937_64 rys_rng;

// Every use of mode 2 starts from the same random numbers, so that the
// output does not depend on which thread computed what before.
void set_rys_mode(int mode)
{
    rys_mode = mode;
    if (mode == 2) rys_rng.seed(987654321);
}

// number of calls of roots_weights on this thread since the last call of this function
long take_rys_calls()
{
    const long n = rys_calls;
    rys_calls = 0;
    return n;
}

}  // namespace accuracy_cause

namespace libaoint::engine::rys {

void roots_weights(int N, double T, double* t2_out, double* W_out)
{
    roots_weights_library(N, T, t2_out, W_out);
    ++accuracy_cause::rys_calls;
    const int mode = accuracy_cause::rys_mode;
    if (mode == 0) return;
    if (mode == 1) {
        // The quadruple-precision roots are ascending; keep the library's order.
        int perm[N_MAX];
        for (int i = 0; i < N; ++i) {
            int j = i;
            for (; j > 0 && t2_out[perm[j - 1]] > t2_out[i]; --j) perm[j] = perm[j - 1];
            perm[j] = i;
        }
        __float128 x[N_MAX], w[N_MAX];
        ref::rys_roots_weights(N, T, x, w);
        for (int i = 0; i < N; ++i) {
            t2_out[perm[i]] = static_cast<double>(x[i]);
            W_out[perm[i]] = static_cast<double>(w[i]);
        }
        return;
    }
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    const double eps = std::numeric_limits<double>::epsilon();
    for (int i = 0; i < N; ++i) {
        t2_out[i] *= 1.0 + eps * u(accuracy_cause::rys_rng);
        W_out[i] *= 1.0 + eps * u(accuracy_cause::rys_rng);
    }
}

}  // namespace libaoint::engine::rys
