// SPDX-License-Identifier: Apache-2.0
//
// libint2 compatibility shim: factorials, double factorials and binomial
// coefficients (`libint2::math`).

#pragma once

#include "config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace libint2 {

namespace math {

namespace detail {
constexpr std::array<std::int64_t, 21> make_fac()
{
    std::array<std::int64_t, 21> t{};
    t[0] = 1;
    for (std::size_t k = 1; k < t.size(); ++k) t[k] = t[k - 1] * static_cast<std::int64_t>(k);
    return t;
}
constexpr std::array<std::int64_t, 35> make_df_Kminus1()
{
    std::array<std::int64_t, 35> t{};
    t[0] = 1;  // (-1)!!
    t[1] = 1;  // 0!!
    for (std::size_t k = 2; k < t.size(); ++k) t[k] = t[k - 2] * static_cast<std::int64_t>(k - 1);
    return t;
}
constexpr std::array<long double, 171> make_fac_ld()
{
    std::array<long double, 171> t{};
    t[0] = 1;
    for (std::size_t k = 1; k < t.size(); ++k) t[k] = t[k - 1] * static_cast<long double>(k);
    return t;
}
constexpr std::array<long double, 302> make_df_Kminus1_ld()
{
    std::array<long double, 302> t{};
    t[0] = 1;
    t[1] = 1;
    for (std::size_t k = 2; k < t.size(); ++k) t[k] = t[k - 2] * static_cast<long double>(k - 1);
    return t;
}
}  // namespace detail

/// fac[k] = k!, 0 <= k <= 20
inline constexpr std::array<std::int64_t, 21> fac = detail::make_fac();
/// fac_ld[k] = k! as long double, 0 <= k <= 170.
inline constexpr std::array<long double, 171> fac_ld = detail::make_fac_ld();
/// df_Kminus1[k] = (k-1)!!, 0 <= k <= 34
inline constexpr std::array<std::int64_t, 35> df_Kminus1 = detail::make_df_Kminus1();
/// df_Kminus1_ld[k] = (k-1)!! as long double, 0 <= k <= 301
inline constexpr std::array<long double, 302> df_Kminus1_ld = detail::make_df_Kminus1_ld();

namespace detail {
template <typename Int>
constexpr bool in_table_range(Int k, std::size_t limit) noexcept
{
    if constexpr (std::is_signed_v<Int>) {
        if (k < 0) return false;
    }
    return static_cast<std::uintmax_t>(k) < static_cast<std::uintmax_t>(limit);
}

template <typename Int>
constexpr bool valid_bc_args(Int i, Int j) noexcept
{
    if constexpr (std::is_signed_v<Int>) {
        if (i < 0 || j < 0) return false;
    }
    return static_cast<std::uintmax_t>(j) <= static_cast<std::uintmax_t>(i);
}
}  // namespace detail

/// k!; @throw std::out_of_range unless 0 <= k <= 20
template <typename Int>
constexpr std::int64_t fac_int(Int k)
{
    return detail::in_table_range(k, fac.size())
               ? fac[static_cast<std::size_t>(k)]
               : throw std::out_of_range("libint2::math::fac_int: k! does not fit in 64 bits");
}

/// k! as a floating-point number; @throw std::out_of_range unless 0 <= k <= 170
template <typename Real, typename Int>
constexpr Real fac_real(Int k)
{
    return detail::in_table_range(k, fac.size())
               ? static_cast<Real>(fac[static_cast<std::size_t>(k)])
           : detail::in_table_range(k, fac_ld.size())
               ? static_cast<Real>(fac_ld[static_cast<std::size_t>(k)])
               : throw std::out_of_range("libint2::math::fac_real: k out of range");
}

/// (k-1)!!; @throw std::out_of_range unless 0 <= k <= 34
template <typename Int>
constexpr std::int64_t df_Kminus1_int(Int k)
{
    return detail::in_table_range(k, df_Kminus1.size())
               ? df_Kminus1[static_cast<std::size_t>(k)]
               : throw std::out_of_range(
                     "libint2::math::df_Kminus1_int: (k-1)!! does not fit in 64 bits");
}

/// (k-1)!! as a floating-point number; @throw std::out_of_range unless 0 <= k <= 301
template <typename Real, typename Int>
constexpr Real df_Kminus1_real(Int k)
{
    return detail::in_table_range(k, df_Kminus1.size())
               ? static_cast<Real>(df_Kminus1[static_cast<std::size_t>(k)])
           : detail::in_table_range(k, df_Kminus1_ld.size())
               ? static_cast<Real>(df_Kminus1_ld[static_cast<std::size_t>(k)])
               : throw std::out_of_range("libint2::math::df_Kminus1_real: k out of range");
}

/// Binomial coefficient i! / (j! (i-j)!), 0 <= j <= i <= 20.
template <typename Int>
constexpr std::int64_t bc_int(Int i, Int j)
{
    return detail::valid_bc_args(i, j)
               ? fac_int(i) / (fac_int(j) * fac_int(i - j))
               : throw std::out_of_range("libint2::math::bc_int: need 0 <= j <= i");
}

/// Binomial coefficient as a floating-point number, 0 <= j <= i <= 170.
template <typename Real, typename Int>
constexpr Real bc_real(Int i, Int j)
{
    return detail::valid_bc_args(i, j)
               ? static_cast<Real>(fac_real<long double>(i) /
                                   (fac_real<long double>(j) * fac_real<long double>(i - j)))
               : throw std::out_of_range("libint2::math::bc_real: need 0 <= j <= i");
}

}  // namespace math

}  // namespace libint2
