// SPDX-License-Identifier: Apache-2.0
//
// The Boys function F_m(T) = int_0^1 t^(2m) exp(-T t^2) dt for the public
// evaluators of libaoint/boys.h.  (The integral engine has its own tabulated
// evaluation, tuned for speed.)
//
// Two standard formulas, each used where it is stable:
//   * T <= mmax + 12: the series
//         F_m(T) = exp(-T) sum_{k>=0} (2T)^k / ((2m+1)(2m+3)...(2m+2k+1)),
//     all of whose terms are positive, for m = mmax, followed by the
//     downward recursion F_(m-1) = (2T F_m + exp(-T)) / (2m - 1), which only
//     adds positive numbers;
//   * T > mmax + 12: F_0(T) = sqrt(pi/T) erf(sqrt(T)) / 2 followed by the
//     upward recursion F_(m+1) = ((2m+1) F_m - exp(-T)) / (2T).  The
//     subtraction is harmless there: exp(-T) is below 3 % of (2m+1) F_m for
//     every m < mmax.
// Everything is evaluated in long double.

#include "libaoint/boys.h"

#include <cmath>

namespace libaoint::detail {

void boys_function(long double T, int mmax, long double* F)
{
    if (!(T >= 0) || mmax < 0 || mmax > boys_max_m) {
        throw std::invalid_argument(
            "libaoint: the Boys function needs T >= 0 and 0 <= m <= 128");
    }
    if (T == 0) {
        for (int m = 0; m <= mmax; ++m) F[m] = 1.0L / (2 * m + 1);
        return;
    }
    const long double exp_mT = std::exp(-T);
    if (T > mmax + 12) {
        const long double pi = 3.141592653589793238462643383279502884L;
        const long double sqrt_T = std::sqrt(T);
        F[0] = 0.5L * std::sqrt(pi) * std::erf(sqrt_T) / sqrt_T;
        for (int m = 0; m < mmax; ++m) F[m + 1] = ((2 * m + 1) * F[m] - exp_mT) / (2 * T);
        return;
    }
    long double denominator = 2 * mmax + 1;
    long double term = 1 / denominator;
    long double sum = term;
    const long double eps = std::numeric_limits<long double>::epsilon();
    // the terms decrease once 2T < denominator, i.e. after at most 12 steps
    for (int k = 0; k < 100000; ++k) {
        denominator += 2;
        const long double next = term * (2 * T) / denominator;
        sum += next;
        if (next < term && next < eps * sum) break;
        term = next;
    }
    F[mmax] = exp_mT * sum;
    for (int m = mmax; m > 0; --m) F[m - 1] = (2 * T * F[m] + exp_mT) / (2 * m - 1);
}

}  // namespace libaoint::detail
