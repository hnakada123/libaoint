// SPDX-License-Identifier: Apache-2.0
//
// gtoint: integrals over Gaussian-type orbitals -- two-electron repulsion
// integrals and their first and second derivatives with respect to nuclear
// coordinates, computed with Pople-Hehre + McMurchie-Davidson (PH+MD)
// kernels and Rys quadrature, behind a libint2-compatible interface.
//
//   #include <gtoint.hpp>
//   gtoint::initialize();
//   gtoint::BasisSet obs("cc-pvdz", atoms);
//   gtoint::Engine eng(gtoint::Operator::coulomb, obs.max_nprim(), obs.max_l(), 1);
//   const auto& buf = eng.compute(obs[s1], obs[s2], obs[s3], obs[s4]);
//   // buf[0..11]: d/dA_x .. d/dD_z shell sets
//   gtoint::finalize();

#pragma once

#include "gtoint/atom.h"
#include "gtoint/basis.h"
#include "gtoint/config.h"
#include "gtoint/engine.h"
#include "gtoint/shell.h"
#include "gtoint/shellpair.h"
