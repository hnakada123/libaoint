// SPDX-License-Identifier: Apache-2.0
//
// liberi: two-electron repulsion integrals and their first and second
// derivatives with respect to nuclear coordinates, computed by the KAGAMI
// PH+MD / Rys engine and exposed through a libint2-compatible interface.
//
//   #include <liberi.hpp>
//   liberi::initialize();
//   liberi::BasisSet obs("cc-pvdz", atoms);
//   liberi::Engine eng(liberi::Operator::coulomb, obs.max_nprim(), obs.max_l(), 1);
//   const auto& buf = eng.compute(obs[s1], obs[s2], obs[s3], obs[s4]);
//   // buf[0..11]: d/dA_x .. d/dD_z shell sets
//   liberi::finalize();

#pragma once

#include "liberi/atom.h"
#include "liberi/basis.h"
#include "liberi/config.h"
#include "liberi/engine.h"
#include "liberi/shell.h"
#include "liberi/shellpair.h"
