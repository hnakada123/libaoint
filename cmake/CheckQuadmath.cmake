# SPDX-License-Identifier: Apache-2.0
#
# Probe whether __float128 and libquadmath are usable with the C++ compiler.

include_guard(GLOBAL)
include(CheckCXXSourceCompiles)

function(libaoint_check_quadmath)
  set(CMAKE_REQUIRED_LIBRARIES quadmath)
  check_cxx_source_compiles([=[
#include <quadmath.h>
int main() { __float128 x = 2; return sqrtq(x) > 1 ? 0 : 1; }
]=] LIBAOINT_HAVE_QUADMATH)
  set(LIBAOINT_HAVE_QUADMATH "${LIBAOINT_HAVE_QUADMATH}" PARENT_SCOPE)
endfunction()
