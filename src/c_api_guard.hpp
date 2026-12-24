// SPDX-License-Identifier: Apache-2.0

#pragma once

// Single-source header-only C++ exception -> `libaoint_status_t` translator
// shared between the CPU C ABI (`libaoint`) and GPU C ABI (`libaoint_gpu`).
// Parameterized on error-buffer callbacks so each shared library maintains its
// own thread-local error buffer while guaranteeing identical status-code
// semantics across CPU and GPU entry points.

#include "libaoint/c_api.h"
#include "libaoint/operator_params.h"

#include <exception>
#include <new>
#include <stdexcept>

namespace libaoint::c_api_common {

template <class ClearFn, class RecordFn, class Fn>
inline int translate_exceptions(ClearFn&& clear_fn, RecordFn&& record_fn, Fn&& fn) noexcept
{
    try {
        clear_fn();
        fn();
        return LIBAOINT_OK;
    } catch (const libaoint::lmax_exceeded& e) {
        return record_fn(LIBAOINT_ERR_LMAX, e.what());
    } catch (const libaoint::bad_params& e) {
        return record_fn(LIBAOINT_ERR_BAD_PARAMS, e.what());
    } catch (const std::invalid_argument& e) {
        return record_fn(LIBAOINT_ERR_INVALID_ARG, e.what());
    } catch (const std::out_of_range& e) {
        return record_fn(LIBAOINT_ERR_INVALID_ARG, e.what());
    } catch (const std::overflow_error& e) {
        return record_fn(LIBAOINT_ERR_OVERFLOW, e.what());
    } catch (const std::length_error& e) {
        return record_fn(LIBAOINT_ERR_OVERFLOW, e.what());
    } catch (const std::logic_error& e) {
        return record_fn(LIBAOINT_ERR_LOGIC, e.what());
    } catch (const std::bad_alloc& e) {
        return record_fn(LIBAOINT_ERR_OOM, e.what());
    } catch (const std::exception& e) {
        return record_fn(LIBAOINT_ERR_RUNTIME, e.what());
    } catch (...) {
        return record_fn(LIBAOINT_ERR_RUNTIME, "unknown C++ exception");
    }
}

// Variant that intercepts `ExtraException` before the standard catch chain.
template <class ExtraException, int ExtraStatus, class ClearFn, class RecordFn, class Fn>
inline int guard_with_extra(
    ClearFn&& clear_fn, RecordFn&& record_fn, Fn&& fn) noexcept
{
    try {
        clear_fn();
        fn();
        return LIBAOINT_OK;
    } catch (const ExtraException& e) {
        return record_fn(ExtraStatus, e.what());
    } catch (...) {
        return translate_exceptions(
            []() noexcept {},
            record_fn,
            []() { throw; });
    }
}

}  // namespace libaoint::c_api_common
