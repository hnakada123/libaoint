// SPDX-License-Identifier: Apache-2.0
//
// gtoint: integrals over Gaussian-type orbitals behind a libint2-compatible
// interface --
//   * two-electron repulsion integrals, computed with Pople-Hehre +
//     McMurchie-Davidson (PH+MD) kernels and Rys quadrature,
//   * one-electron integrals (overlap, kinetic energy, attraction by point
//     charges), computed with the McMurchie-Davidson scheme,
// and their first and second derivatives with respect to nuclear coordinates.
//
//   #include <gtoint.hpp>
//   gtoint::initialize();
//   gtoint::BasisSet obs("cc-pvdz", atoms);
//   gtoint::Engine eng(gtoint::Operator::coulomb, obs.max_nprim(), obs.max_l(), 1);
//   const auto& buf = eng.compute(obs[s1], obs[s2], obs[s3], obs[s4]);
//   // buf[0..11]: d/dA_x .. d/dD_z shell sets
//
//   gtoint::Engine v(gtoint::Operator::nuclear, obs.max_nprim(), obs.max_l());
//   v.set_params(gtoint::make_point_charges(atoms));
//   const auto& vbuf = v.compute(obs[s1], obs[s2]);
//   gtoint::finalize();

#pragma once

#include "gtoint/atom.h"
#include "gtoint/basis.h"
#include "gtoint/boys.h"
#include "gtoint/braket.h"
#include "gtoint/chemistry/elements.h"
#include "gtoint/config.h"
#include "gtoint/configuration.h"
#include "gtoint/engine.h"
#include "gtoint/initialize.h"
#include "gtoint/shell.h"
#include "gtoint/shellpair.h"
#include "gtoint/solidharmonics.h"
#include "gtoint/timer.h"
