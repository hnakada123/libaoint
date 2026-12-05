// SPDX-License-Identifier: Apache-2.0
//
// gtoint: integrals over Gaussian-type orbitals behind a libint2-compatible
// interface --
//   * two-electron repulsion integrals, computed with Pople-Hehre +
//     McMurchie-Davidson (PH+MD) kernels and Rys quadrature, and the other
//     two-body operators of libint2 (attenuated Coulomb, Gaussian geminals,
//     Slater / Yukawa, delta, r12) with a general McMurchie-Davidson path,
//   * one-electron integrals (overlap, kinetic energy, potentials of point
//     charges, multipole moments, opVop), computed with the
//     McMurchie-Davidson scheme,
// and their first and second derivatives with respect to nuclear coordinates.
//
// This header includes the integral interface.  The utilities of libint2
// that are headers of their own there are so here too: <gtoint/diis.h>,
// <gtoint/soad_fock.h>, <gtoint/dfbs_generator.h>, <gtoint/lcao/molden.h>,
// <gtoint/pivoted_cholesky.h> (these need Eigen), <gtoint/deriv_map.h>,
// <gtoint/tensor.h>, <gtoint/chemistry/sto3g_atomic_density.h>.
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
