// SPDX-License-Identifier: Apache-2.0
//
// libint2 compatibility shim: <libint2/engine.impl.h>.
//
// With libint2 this header holds the definitions of Engine's member
// functions; code that defines LIBINT2_DOES_NOT_INLINE_ENGINE includes it in
// one translation unit.  libaoint's Engine is compiled into the library, so
// there is nothing to add here.

#pragma once

#include "engine.h"
