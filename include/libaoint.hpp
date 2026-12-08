// SPDX-License-Identifier: Apache-2.0
//
// libaoint: integrals over Gaussian-type orbitals behind a libint2-compatible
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
// that are headers of their own there are so here too: <libaoint/diis.h>,
// <libaoint/soad_fock.h>, <libaoint/dfbs_generator.h>, <libaoint/lcao/molden.h>,
// <libaoint/pivoted_cholesky.h> (these need Eigen), <libaoint/deriv_map.h>,
// <libaoint/tensor.h>, <libaoint/chemistry/sto3g_atomic_density.h>.
//
//   #include <libaoint.hpp>
//   libaoint::initialize();
//   libaoint::BasisSet obs("cc-pvdz", atoms);
//   libaoint::Engine eng(libaoint::Operator::coulomb, obs.max_nprim(), obs.max_l(), 1);
//   const auto& buf = eng.compute(obs[s1], obs[s2], obs[s3], obs[s4]);
//   // buf[0..11]: d/dA_x .. d/dD_z shell sets
//
//   libaoint::Engine v(libaoint::Operator::nuclear, obs.max_nprim(), obs.max_l());
//   v.set_params(libaoint::make_point_charges(atoms));
//   const auto& vbuf = v.compute(obs[s1], obs[s2]);
//   libaoint::finalize();

#pragma once

#include "libaoint/atom.h"
#include "libaoint/basis.h"
#include "libaoint/boys.h"
#include "libaoint/braket.h"
#include "libaoint/chemistry/elements.h"
#include "libaoint/config.h"
#include "libaoint/configuration.h"
#include "libaoint/engine.h"
#include "libaoint/grid_potential.h"
#include "libaoint/initialize.h"
#include "libaoint/overlap_3c.h"
#include "libaoint/shell.h"
#include "libaoint/shellpair.h"
#include "libaoint/solidharmonics.h"
#include "libaoint/timer.h"
