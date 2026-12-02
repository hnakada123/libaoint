// SPDX-License-Identifier: Apache-2.0
//
// Drop-in shim: put <prefix>/include/gtoint/compat on the include path so
// that existing `#include <libint2.hpp>` / `libint2::...` code builds against
// gtoint.  Do not use together with the real libint2 headers.

#pragma once

#include "../../gtoint.hpp"

namespace libint2 = ::gtoint;
