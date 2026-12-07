// SPDX-License-Identifier: Apache-2.0
//
// libint2 compatibility shim: <libint2/lcao/1body.h> is not provided.
//
// In libint2 (2.13.1) this file is not an interface but the source of its
// Hartree-Fock example program: it defines int main(), needs the BTAS tensor
// library and stops with #error without it.  No program can include it as a
// header, so there is nothing to be compatible with.  The integrals it
// computes are available through Engine (overlap, kinetic, nuclear, coulomb,
// their derivatives); the SOAD guess through <libint2/soad_fock.h>, DIIS
// through <libint2/diis.h>.

#error "<libint2/lcao/1body.h> is libint2's Hartree-Fock example program (it defines main()), not a library header; libaoint's shim does not provide it"
