#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Generate compact scalar PH+MD kernels for d-containing ERI shell quartets.

Implements the Pople-Hehre + McMurchie-Davidson algorithm of

    K. Ishimura & S. Nagase,
    "A new algorithm of two-electron repulsion integral calculations:
     a combination of Pople-Hehre and McMurchie-Davidson methods"
    Theor Chem Account (2008) 120:185-189.
    DOI: 10.1007/s00214-007-0295-5.

The caller rotates the Cartesian axes so that `AB` aligns with the new z
axis and `AB x CD` aligns with the new y axis (paper Fig. 1). In the
rotated frame the bra has `PA_x = PA_y = PB_x = PB_y = 0` and the ket
has `QC_y = QD_y = 0`; the generator exploits those zeros at codegen
time, emitting only the surviving (even-parity) E coefficients.

The kernels use **cross-component CSE**: every Cartesian component is
algebraically derived as a polynomial in the atoms
(PAz, PBz, sigma_b, QCx, QDx, QCz, QDz, sigma_k, PQx, PQy, PQz, rho, F_m),
and terms that share the same `(m, PQz^j, bra_monomial)` triple are
accumulated once per bra primitive into a shared variable. The
assembly of each ERI component is then a linear combination of those
shared accumulators times a ket-only polynomial. See
`tools/phmd_cse_prototype.py` for the standalone derivation and the
SymPy cross-check that establishes algebraic equivalence with the
direct (per-component) expansion of paper Eqs. (13)-(17).

Generation modes (see tools/regenerate.py for the files gtoint builds):
  python3 gen_eri_kernels.py d_kern_ph_L<N>      -> s/p/d PH+MD kernels with L_total == N
  python3 gen_eri_kernels.py f_kern_ph_L<N>      -> selected f-containing kernels, L_total == N
  python3 gen_eri_kernels.py f_kern_ph_L8_hot    -> selected L_total == 8 f kernels
  python3 gen_eri_kernels.py d_kern_ph_pairs     -> batched raised/lowered pair kernels
  python3 gen_eri_kernels.py pair_<abcd>_<abcd>[_ket] -> one batched pair kernel
  python3 gen_eri_kernels.py quartet_<abcd>      -> one quartet kernel
  python3 gen_eri_kernels.py quartet_<abcd>_split DIR [BLOCK] -> one kernel split
                                                    into a driver and blocks
Output is a complete gtoint translation unit (SPDX line, includes,
namespace gtoint::engine); the split mode writes its files into DIR.
"""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codegen_common import wrap_translation_unit
from phmd_cse_prototype import (
    build_accumulator_table,
    CART,
    NF,
)


# ---- Helpers ---------------------------------------------------------------

BRA_ATOM_NAMES = ('PAz', 'PBz', 'sigma_b')
KET_ATOM_NAMES = ('QCx', 'QDx', 'QCz', 'QDz', 'sigma_k', 'PQx', 'PQy')


# The per-primitive scalars every kernel declares before it knows which atoms
# its polynomials use (and the reciprocals they are derived from).  A kernel
# whose body never reads one would draw -Wunused-variable, so its declaration
# is dropped from the finished function.
PRUNABLE_LOCALS = ('sigma_k', 'QDx', 'QDz', 'sigma_b', 'PBz', 'inv_eta', 'inv_zeta')
_DECL_RE = re.compile(r"\s*const double (\w+)\s*=")


def _drop_unused_locals(text):
    """Remove the declarations of PRUNABLE_LOCALS that nothing in their
    scope reads, repeating until none is left (dropping one declaration can
    leave the variable it was computed from unread)."""
    lines = text.split("\n")
    while True:
        code = [ln.split("//", 1)[0] for ln in lines]
        drop = None
        for i, ln in enumerate(code):
            m = _DECL_RE.match(ln)
            if not m or m.group(1) not in PRUNABLE_LOCALS:
                continue
            name = re.compile(r"\b%s\b" % m.group(1))
            depth = 0
            used = False
            for later in code[i + 1:]:
                if name.search(later):
                    used = True
                    break
                depth += later.count("{") - later.count("}")
                if depth < 0:  # end of the declaring block
                    break
            if not used:
                drop = i
                break
        if drop is None:
            return "\n".join(lines)
        del lines[drop]


def _bra_tag(bra_tuple):
    return f"{bra_tuple[0]}{bra_tuple[1]}{bra_tuple[2]}"


# Short flat-indexed names (e.g. `h42`, `k17`, `b3`) keep the generated
# source compact enough for LTO. The index is stable per kernel and the
# surrounding comment records the (m, j, bra_tuple) triple so the code
# is still human-readable.

def _hacc_name(acc_index):
    return f"h{acc_index}"


def _bra_mono_name(bra_index):
    return f"b{bra_index}"


def _ket_mono_cxx(ket_tuple):
    """Build the C++ product `QCx^a * QDx^b * ... * PQy^g` for a ket tuple."""
    atoms = []
    for i, p in enumerate(ket_tuple):
        for _ in range(p):
            atoms.append(KET_ATOM_NAMES[i])
    return "*".join(atoms)


def _bra_mono_cxx(bra_tuple):
    atoms = []
    for i, p in enumerate(bra_tuple):
        for _ in range(p):
            atoms.append(BRA_ATOM_NAMES[i])
    return "*".join(atoms)


def _format_int_coef(n):
    """Render a signed integer as a C double literal."""
    return f"{n}.0"


def _ket_mono_name(ket_index):
    """Stable short name for a pre-computed ket monomial variable."""
    return f"k{ket_index}"


def _ket_factor_expr(ket_factors, ket_mono_indices):
    """Build a C++ expression for `sum_{ket_tuple} coef * ket_monomial`.

    `ket_mono_indices` is a dict `ket_tuple -> index` recording which
    tuples have been hoisted into `k{index}` variables at the ket-loop
    head. Hoisted tuples are referenced by name; non-hoisted tuples
    are inlined.

    Returns the sum expression (without outer parentheses). Produces
    "0.0" if the sum is empty."""
    terms = []
    for ket_tuple in sorted(ket_factors, key=lambda t: (sum(t), t)):
        coef = ket_factors[ket_tuple]
        if coef == 0:
            continue
        if any(ket_tuple) and ket_tuple in ket_mono_indices:
            mono = _ket_mono_name(ket_mono_indices[ket_tuple])
        else:
            mono = _ket_mono_cxx(ket_tuple)
        if not mono:
            terms.append(_format_int_coef(coef))
        elif coef == 1:
            terms.append(mono)
        elif coef == -1:
            terms.append(f"-{mono}")
        else:
            terms.append(f"{_format_int_coef(coef)} * {mono}")
    if not terms:
        return "0.0"
    return " + ".join(terms).replace("+ -", "- ")


def _ket_mono_build_expr(ket_tuple, ket_mono_indices):
    """Build the RHS for hoisting `k{index}`.

    Reuses already-emitted `k*` variables when a sub-monomial exists,
    so `k12 = k5 * PQx` instead of `QCx*PQx`. Hoisted tuples are
    visited in non-decreasing total degree by the caller, so any
    predecessor we find has already been emitted."""
    for i, p in enumerate(ket_tuple):
        if p == 0:
            continue
        sub = list(ket_tuple)
        sub[i] -= 1
        sub_t = tuple(sub)
        if any(sub_t) and sub_t in ket_mono_indices:
            return f"{_ket_mono_name(ket_mono_indices[sub_t])} * {KET_ATOM_NAMES[i]}"
    return _ket_mono_cxx(ket_tuple)


def _ket_mono_build_expr_with(ket_tuple, ket_mono_indices, ket_name):
    """Variant of _ket_mono_build_expr with a caller-supplied k-name style."""
    for i, p in enumerate(ket_tuple):
        if p == 0:
            continue
        sub = list(ket_tuple)
        sub[i] -= 1
        sub_t = tuple(sub)
        if any(sub_t) and sub_t in ket_mono_indices:
            return f"{ket_name(ket_mono_indices[sub_t])} * {KET_ATOM_NAMES[i]}"
    return _ket_mono_cxx(ket_tuple)


def _ket_factor_expr_with(ket_factors, ket_mono_indices, ket_name):
    """Build a ket polynomial using caller-supplied hoisted k names."""
    terms = []
    for ket_tuple in sorted(ket_factors, key=lambda t: (sum(t), t)):
        coef = ket_factors[ket_tuple]
        if coef == 0:
            continue
        if any(ket_tuple) and ket_tuple in ket_mono_indices:
            mono = ket_name(ket_mono_indices[ket_tuple])
        else:
            mono = _ket_mono_cxx(ket_tuple)
        if not mono:
            terms.append(_format_int_coef(coef))
        elif coef == 1:
            terms.append(mono)
        elif coef == -1:
            terms.append(f"-{mono}")
        else:
            terms.append(f"{_format_int_coef(coef)} * {mono}")
    if not terms:
        return "0.0"
    return " + ".join(terms).replace("+ -", "- ")


def _normalize_ket_factors(ket_factors):
    """Extract (scale, normalized_dict) with canonical sign and unit-GCD."""
    from math import gcd as _gcd

    if not ket_factors:
        return 0, {}
    g = 0
    for c in ket_factors.values():
        g = _gcd(g, abs(c))
    if g == 0:
        return 0, {}
    normed = {k: c // g for k, c in ket_factors.items()}
    lead_key = min(normed.keys(), key=lambda t: (sum(t), t))
    if normed[lead_key] < 0:
        g = -g
        normed = {k: -c for k, c in normed.items()}
    return g, normed


def _build_ph_cse_plan(la, lb, lc, ld):
    """Build the symbolic CSE structures shared by monolithic and split PH kernels."""
    na = len(CART[la])
    nb = len(CART[lb])
    nc = len(CART[lc])
    nd = len(CART[ld])
    neri = na * nb * nc * nd
    L_total = la + lb + lc + ld

    tbl = build_accumulator_table(la, lb, lc, ld)
    acc_keys = tbl['acc_keys']
    groups = tbl['groups']

    mj_pairs = sorted({(m, j) for (m, j, _) in acc_keys})
    max_m = max((m for (m, _, _) in acc_keys), default=0)
    max_j = max((j for (_, j, _) in acc_keys), default=0)

    bra_tuples = sorted({bt for (_, _, bt) in acc_keys})
    nontriv_bra = [bt for bt in bra_tuples if any(bt)]
    bra_mono_index = {bt: i for i, bt in enumerate(nontriv_bra)}
    acc_index = {key: i for i, key in enumerate(acc_keys)}

    reduced_groups = {}
    for idx, g in groups.items():
        rg = {}
        for acc_key, ket_factors in g.items():
            m = acc_key[0]
            div = (-2) ** m
            rf = {}
            for kt, c in ket_factors.items():
                if c == 0:
                    continue
                if c % div != 0:
                    raise RuntimeError(
                        f"Ket coef {c} not divisible by (-2)^{m} in "
                        f"{acc_key} / idx={idx}")
                rf[kt] = c // div
            if rf:
                rg[acc_key] = rf
        reduced_groups[idx] = rg

    def _canonical_signature(g):
        if not g:
            return None
        return tuple(
            (acc_key, tuple(sorted(ket_factors.items())))
            for acc_key, ket_factors in sorted(g.items())
        )

    from collections import defaultdict as _dd_sig
    sig_to_idxs = _dd_sig(list)
    for idx in sorted(reduced_groups):
        sig_to_idxs[_canonical_signature(reduced_groups[idx])].append(idx)
    representative_of = {}
    for sig, idxs in sig_to_idxs.items():
        rep = min(idxs)
        for idx in idxs:
            representative_of[idx] = rep

    ket_tuple_counts = {}
    for g in reduced_groups.values():
        for ket_factors in g.values():
            for kt, coef in ket_factors.items():
                if coef == 0 or not any(kt):
                    continue
                ket_tuple_counts[kt] = ket_tuple_counts.get(kt, 0) + 1
    # Stage-2 can be emitted into split translation units. Hoist every
    # non-constant ket monomial, including degree-1 atoms such as sigma_k, so
    # split blocks only need h[], k[], and result_rotated[] in their signature.
    hoisted = sorted(ket_tuple_counts, key=lambda t: (sum(t), t))
    ket_mono_indices = {kt: i for i, kt in enumerate(hoisted)}

    return {
        'la': la, 'lb': lb, 'lc': lc, 'ld': ld,
        'na': na, 'nb': nb, 'nc': nc, 'nd': nd,
        'neri': neri, 'L_total': L_total,
        'acc_keys': acc_keys, 'mj_pairs': mj_pairs,
        'max_m': max_m, 'max_j': max_j,
        'nontriv_bra': nontriv_bra,
        'bra_mono_index': bra_mono_index,
        'acc_index': acc_index,
        'reduced_groups': reduced_groups,
        'representative_of': representative_of,
        'hoisted': hoisted,
        'ket_mono_indices': ket_mono_indices,
    }


# ---- Kernel generator -----------------------------------------------------

def gen_ph_header():
    lines = []
    W = lines.append
    W("// Auto-generated compact scalar PH+MD ERI kernels.")
    W("//")
    W("// Algorithm: Pople-Hehre axis rotation + McMurchie-Davidson Hermite")
    W("// expansion, per")
    W("//   K. Ishimura & S. Nagase,")
    W('//   "A new algorithm of two-electron repulsion integral calculations:')
    W('//    a combination of Pople-Hehre and McMurchie-Davidson methods"')
    W("//   Theor Chem Account (2008) 120:185-189.")
    W("//   DOI: 10.1007/s00214-007-0295-5.")
    W("// Specifically Eq. 13 (bra E recurrence), Eq. 14 (ket E recurrence),")
    W("// Eq. 16 ([r]^(m) Hermite vertex), Eq. 17 ([0]^(m) base integral),")
    W("// Eqs. 18, 20-22 (Boys F_m(T)), and Fig. 2 (pseudocode).")
    W("//")
    W("// Cross-component CSE: each Cartesian component is expanded into a")
    W("// polynomial in the atoms (PAz, PBz, sigma_b, QCx, QDx, QCz, QDz,")
    W("// sigma_k, PQx, PQy, PQz, rho, F_m), and monomials that share the")
    W("// same (Boys order m, PQz^j, bra_monomial) triple are accumulated")
    W("// once per bra primitive into a shared variable. This scheme is")
    W("// derived in tools/phmd_cse_prototype.py and cross-checked against")
    W("// SymPy for small quartets; the algebra is independent of any")
    W("// third-party implementation.")
    W("//")
    W("// Generated by tools/gen_eri_kernels.py. PH rotation zeros")
    W("// (PA_x = PA_y = PB_x = PB_y = 0; QC_y = QD_y = 0) are applied at")
    W("// codegen time so the inner loop contains no redundant zero")
    W("// multiplications.")
    W('#include "md_eri_simd.hpp"  // boys_func_scalar, PrimPairD, PhRotation, kTwoPi52')
    W("#include <cmath>")
    W("")
    return "\n".join(lines)


def gen_kernel_ph(la, lb, lc, ld):
    """Generate one scalar PH+MD kernel with cross-component CSE."""
    name = f"compute_eri_{la}{lb}{lc}{ld}_ph"
    na = len(CART[la])
    nb = len(CART[lb])
    nc = len(CART[lc])
    nd = len(CART[ld])
    neri = na * nb * nc * nd
    L_total = la + lb + lc + ld

    tbl = build_accumulator_table(la, lb, lc, ld)
    acc_keys = tbl['acc_keys']
    groups = tbl['groups']

    # Distinct (m, j) pairs that appear -- used for `scale_m{m}_j{j}`.
    mj_pairs = sorted({(m, j) for (m, j, _) in acc_keys})
    max_m = max((m for (m, _, _) in acc_keys), default=0)
    max_j = max((j for (_, j, _) in acc_keys), default=0)

    # Distinct bra monomials (excluding trivial (0,0,0) -> "1").
    bra_tuples = sorted({bt for (_, _, bt) in acc_keys})
    nontriv_bra = [bt for bt in bra_tuples if any(bt)]
    bra_mono_index = {bt: i for i, bt in enumerate(nontriv_bra)}

    # Flat index for accumulators: `acc_keys[i]` is emitted as `h{i}`.
    acc_index = {key: i for i, key in enumerate(acc_keys)}

    # Absorb (-2)^m into the accumulator: the raw decomposition has a
    # factor of (-2)^m in every ket coef (the Eq. 17 seed is (-2 rho)^m).
    # Dividing that out here keeps Stage-2 integer coefs compact.
    reduced_groups = {}
    for idx, g in groups.items():
        rg = {}
        for acc_key, ket_factors in g.items():
            m = acc_key[0]
            div = (-2) ** m
            rf = {}
            for kt, c in ket_factors.items():
                if c == 0:
                    continue
                if c % div != 0:
                    raise RuntimeError(
                        f"Ket coef {c} not divisible by (-2)^{m} in "
                        f"{acc_key} / idx={idx}")
                rf[kt] = c // div
            if rf:
                rg[acc_key] = rf
        reduced_groups[idx] = rg

    # Cylindrical-symmetry equivalence classes (Phase 5). Two components
    # whose reduced_groups dicts match term-for-term produce identical
    # polynomial expansions — the canonical example is
    # (p_x^A p_y^B | s s) = (p_y^A p_x^B | s s), which holds because the
    # PH-zero E coefficients on the x and y bra axes are structurally
    # identical (bEx^{1,0}[1] = bEy^{0,1}[1] = sigma_b). Only the
    # lowest-index representative of each class is assembled inside the
    # ket loop; equivalent components are filled by a copy after the ket
    # loop, cutting Stage-2 line count by ~17-25% for (dp|*)/(dd|*) kernels.
    def _canonical_signature(g):
        if not g:
            return None
        return tuple(
            (acc_key, tuple(sorted(ket_factors.items())))
            for acc_key, ket_factors in sorted(g.items())
        )

    from collections import defaultdict as _dd_sig
    sig_to_idxs = _dd_sig(list)
    for idx in sorted(reduced_groups):
        sig_to_idxs[_canonical_signature(reduced_groups[idx])].append(idx)
    representative_of = {}
    for sig, idxs in sig_to_idxs.items():
        rep = min(idxs)
        for idx in idxs:
            representative_of[idx] = rep

    # Unique ket monomials across all component assemblies. Hoisting these
    # into named `k{idx}` variables once per ket-loop iteration dramatically
    # shrinks Stage 2 source size (each occurrence becomes one identifier
    # instead of a 2-6-factor product) and gives the compiler an easier
    # time applying common-subexpression elimination.
    ket_tuple_counts = {}
    for g in reduced_groups.values():
        for ket_factors in g.values():
            for kt, coef in ket_factors.items():
                if coef == 0 or not any(kt):
                    continue
                ket_tuple_counts[kt] = ket_tuple_counts.get(kt, 0) + 1
    # Hoist every ket tuple of total degree >= 2. Degree-1 tuples just
    # copy a single atom, so leaving them inline saves a variable without
    # costing CSE (the compiler inlines a single identifier trivially).
    hoisted = sorted((kt for kt in ket_tuple_counts if sum(kt) >= 2),
                     key=lambda t: (sum(t), t))
    ket_mono_indices = {kt: i for i, kt in enumerate(hoisted)}

    lines = []
    W = lines.append

    W(f"// ({la}{lb}|{lc}{ld}) PH+MD kernel (cross-component CSE):")
    W(f"//   {neri} integrals, L_total={L_total}, "
      f"{len(acc_keys)} shared accumulators.")
    W(f"void {name}(")
    W(f"    const PrimPairD* bra_prims, int n_bra_prim,")
    W(f"    const PrimPairD* ket_prims, int n_ket_prim,")
    W(f"    const PhRotation& ph,")
    W(f"    double* __restrict__ result_rotated)")
    W("{")
    W(f"    for (int i = 0; i < {neri}; ++i) result_rotated[i] = 0.0;")
    W("")
    W("    const double rij = ph.rij;")
    W("    const double ikx = ph.xyzik[0];")
    W("    const double iky = ph.xyzik[1];")
    W("    const double ikz = ph.xyzik[2];")
    W("    const double klx = ph.xzkl[0];")
    W("    const double klz = ph.xzkl[1];")
    W("    const double PQy  = -iky;  // constant per quartet (QC_y = QD_y = 0)")
    W("    const double PQy2 = PQy * PQy;")
    W("")

    # ---- Outer loop: ket primitive pair (paper Fig. 2) -------------------
    W("    for (int iket = 0; iket < n_ket_prim; ++iket) {")
    W("      const auto& kp        = ket_prims[iket];")
    W("      const double eta      = kp.zeta;")
    W("      const double inv_eta  = kp.inv_zeta;")
    W("      const double sigma_k  = 0.5 * inv_eta;")
    W("      const double w        = kp.exj_over_zeta;  // exl / eta")
    W("      const double QCx      = w * klx;")
    W("      const double QCz      = w * klz;")
    W("      const double QDx      = QCx - klx;")
    W("      const double QDz      = QCz - klz;")
    W("      const double Qx       = ikx + QCx;")
    W("      const double Qz       = ikz + QCz;")
    W("      const double PQx      = -Qx;  // P_x = 0 in rotated frame")
    W("      const double PQxy2    = PQx * PQx + PQy2;  // ket-invariant")
    W("      const double ket_pf   = kTwoPi52 * kp.scale_norm_over_zeta;")
    W("")

    # Hoist every ket-only monomial that appears in Stage 2 into a named
    # variable. This turns a 2..6-factor inline product into one identifier.
    if hoisted:
        W(f"      // Ket monomials k{{0..{len(hoisted)-1}}} "
          f"(shared by all {neri} components).")
        for kt in hoisted:
            idx = ket_mono_indices[kt]
            expr = _ket_mono_build_expr(kt, ket_mono_indices)
            W(f"      const double k{idx} = {expr};  // {_ket_mono_cxx(kt)}")
        W("")

    # Zero-init all shared accumulators for this ket primitive.
    W(f"      // Bra accumulators h{{0..{len(acc_keys)-1}}}: one per unique")
    W(f"      // (Boys order m, PQz^j, bra_monomial) triple. The comment on")
    W(f"      // each line records the triple in (m, j, PAz^a*PBz^b*sigma_b^c) form.")
    for key in acc_keys:
        i = acc_index[key]
        m, j, bt = key
        if any(bt):
            mono = _bra_mono_cxx(bt)
        else:
            mono = "1"
        W(f"      double h{i} = 0.0;  // (m={m}, j={j}, {mono})")
    W("")

    # ---- Inner loop: bra primitive pair ----------------------------------
    W("      for (int ibra = 0; ibra < n_bra_prim; ++ibra) {")
    W("        const auto& bp        = bra_prims[ibra];")
    W("        const double zeta     = bp.zeta;")
    W("        const double inv_zeta = bp.inv_zeta;")
    W("        const double sigma_b  = 0.5 * inv_zeta;")
    W("        const double PAz      = bp.exj_over_zeta * rij;")
    W("        const double PBz      = PAz - rij;")
    W("        const double ze       = zeta + eta;")
    W("        const double inv_ze   = 1.0 / ze;")
    W("        const double rho      = zeta * eta * inv_ze;")
    W("        const double inv_sqrtze = std::sqrt(inv_ze);")
    W("        const double PQz      = PAz - Qz;")
    W("")
    W("        const double T = rho * (PQxy2 + PQz*PQz);")
    W(f"        double F[{L_total + 1}];")
    W(f"        boys_func_maybe_lr(T, rho, {L_total}, F);")
    W("")
    W("        const double pf = ket_pf * bp.scale_norm_over_zeta * inv_sqrtze;")
    W("")

    # rF[m] = F[m] * (-2*rho)^m (paper Eq. 17 seed verbatim). Absorbing
    # the full (-2 rho)^m into the accumulator keeps the Stage-2 ket
    # coefficients as small integers: without this the coefs carry an
    # extra factor of 2^m (for the m=6..8 accumulators of (dd|dd) this
    # would inflate every ket coefficient by 64..256).
    if max_m >= 1:
        W("        // rF[m] = F[m] * (-2*rho)^m (paper Eq. 17 seed).")
        W(f"        double rF[{max_m + 1}];")
        W("        rF[0] = F[0];")
        W("        { const double n2r = -2.0 * rho; double fac = n2r;")
        W("          rF[1] = fac * F[1];")
        for m in range(2, max_m + 1):
            W(f"          fac *= n2r; rF[{m}] = fac * F[{m}];")
        W("        }")
    W("")

    # PQz^j for j >= 2 (j=0 is 1.0, j=1 is PQz).
    if max_j >= 2:
        W(f"        double pqzp[{max_j + 1}];")
        W("        pqzp[0] = 1.0; pqzp[1] = PQz;")
        for j in range(2, max_j + 1):
            W(f"        pqzp[{j}] = pqzp[{j-1}] * PQz;")
    W("")

    # Bra monomials b{i} = PAz^a * PBz^b * sigma_b^c (cross-component shared).
    if nontriv_bra:
        W("        // Bra monomials b{i} = PAz^a * PBz^b * sigma_b^c.")
        for bt in nontriv_bra:
            i = bra_mono_index[bt]
            W(f"        const double b{i} = {_bra_mono_cxx(bt)};")
    W("")

    # Per-(m, j) scale s{m}{j} = pf * rF[m] * pqz^j; dropped factors are 1.
    mj_scale_name = {(m, j): f"s{m}{j}" for (m, j) in mj_pairs}
    W("        // Per-(m, j) scale s{m}{j} = pf * rF[m] * PQz^j.")
    for (m, j) in mj_pairs:
        parts = ["pf"]
        if m == 0:
            parts.append("F[0]")
        else:
            parts.append(f"rF[{m}]")
        if j == 1:
            parts.append("PQz")
        elif j >= 2:
            parts.append(f"pqzp[{j}]")
        W(f"        const double {mj_scale_name[(m, j)]} = {' * '.join(parts)};")
    W("")

    # Accumulator updates.
    for key in acc_keys:
        m, j, bt = key
        scale = mj_scale_name[(m, j)]
        h = f"h{acc_index[key]}"
        if not any(bt):
            W(f"        {h} += {scale};")
        else:
            W(f"        {h} += {scale} * b{bra_mono_index[bt]};")

    W("      }  // bra")
    W("")

    # ---- Stage 2: assemble each Cartesian component (ket loop tail) -------
    #
    # For every ERI component we build a single expression
    #     result[idx] += Σ hacc[key] * ket_factor(key, idx)
    # on one line where possible, falling back to multiple `+=` lines only
    # when the expression would otherwise exceed `MAX_LINE`. Each term's
    # ket_factor references the hoisted `km_*` variables, so a typical
    # term reads `hacc_XXX * km_YYY` or `hacc_XXX * (2.0*km_A - km_B)`.
    MAX_LINE = 1500  # keep source lines bounded (compilers cope fine < 4KB)
    W("      // Assemble each Cartesian component as a linear combination of")
    W("      // shared accumulators times ket-only polynomials. Accumulators")
    W("      // whose ket factors are scalar multiples of a common polynomial")
    W("      // are grouped so each distinct polynomial is emitted once per")
    W("      // component. (-2)^m has already been absorbed into rF[m].")

    from math import gcd as _gcd

    def _normalize(ket_factors):
        """Extract (scale, normalized_dict) with a canonical sign
        (leading monomial coef > 0) and unit-GCD coefs."""
        if not ket_factors:
            return 0, {}
        g = 0
        for c in ket_factors.values():
            g = _gcd(g, abs(c))
        if g == 0:
            return 0, {}
        normed = {k: c // g for k, c in ket_factors.items()}
        lead_key = min(normed.keys(), key=lambda t: (sum(t), t))
        if normed[lead_key] < 0:
            g = -g
            normed = {k: -c for k, c in normed.items()}
        return g, normed

    for idx in sorted(reduced_groups.keys()):
        if representative_of.get(idx) != idx:
            continue  # non-representative; filled after the ket loop
        g = reduced_groups[idx]
        if not g:
            continue

        # Bucket each (acc_key, ket_factors) by the normalized polynomial.
        # Buckets get a (scale, acc_key) list that becomes the h-coefficient
        # linear combination multiplying the shared polynomial.
        from collections import defaultdict as _dd
        buckets = _dd(list)
        for acc_key in sorted(g.keys()):
            scale, normed = _normalize(g[acc_key])
            if scale == 0:
                continue
            sig = tuple(sorted(normed.items()))
            buckets[sig].append((scale, acc_key))

        if not buckets:
            continue

        # Render each bucket as "(scale1*h_a + scale2*h_b - ...) * poly".
        terms = []
        for sig, items in sorted(buckets.items(), key=lambda kv: len(kv[0])):
            sum_parts = []
            for scale, acc_key in items:
                h = f"h{acc_index[acc_key]}"
                if scale == 1:
                    sum_parts.append(h)
                elif scale == -1:
                    sum_parts.append(f"-{h}")
                else:
                    sum_parts.append(f"{scale}.0 * {h}")
            h_expr = " + ".join(sum_parts).replace("+ -", "- ")
            multi = (len(sum_parts) > 1)
            poly_dict = dict(sig)
            poly_expr = _ket_factor_expr(poly_dict, ket_mono_indices)
            if poly_expr == "0.0":
                continue
            if poly_expr == "1.0":
                terms.append(h_expr)
                continue
            if poly_expr == "-1.0":
                if multi:
                    terms.append(f"-({h_expr})")
                else:
                    terms.append(f"-{h_expr}")
                continue
            poly_multi = (" + " in poly_expr) or (" - " in poly_expr)
            h_side = f"({h_expr})" if multi else h_expr
            p_side = f"({poly_expr})" if poly_multi else poly_expr
            terms.append(f"{h_side} * {p_side}")

        if not terms:
            continue

        # Pack terms into one `+=` line until we hit MAX_LINE.
        prefix = f"      result_rotated[{idx}] += "
        current = []
        current_len = len(prefix)
        for t in terms:
            add_len = len(t) + (3 if current else 0)
            if current and current_len + add_len > MAX_LINE:
                W((prefix + " + ".join(current) + ";").replace("+ -", "- "))
                current = [t]
                current_len = len(prefix) + len(t)
            else:
                current.append(t)
                current_len += add_len
        if current:
            W((prefix + " + ".join(current) + ";").replace("+ -", "- "))

    W("    }  // ket")

    # Cylindrical-symmetry copies: after the ket loop finishes, every
    # non-representative component receives the same accumulated value as
    # its representative. Doing the copy here (rather than inside the ket
    # loop) avoids redundant writes and lets the compiler keep the
    # representative in a register through the whole accumulation.
    copy_pairs = [(idx, rep) for idx, rep in sorted(representative_of.items())
                  if idx != rep]
    if copy_pairs:
        W("")
        W("    // Cylindrical symmetry: components equivalent to a")
        W("    // representative under the PH-rotated-frame x<->y bra swap")
        W("    // (e.g. (p_x^A p_y^B|ss) = (p_y^A p_x^B|ss)) share the same")
        W("    // expanded polynomial, so they pick up the representative's")
        W("    // final value directly.")
        for idx, rep in copy_pairs:
            W(f"    result_rotated[{idx}] = result_rotated[{rep}];")
    W("}")
    return _drop_unused_locals("\n".join(lines))


# ---- Batched (raised+lowered) kernel generator ---------------------------
#
# Generates a single PH+MD kernel that computes two canonical quartet
# types in one pass, sharing Boys evaluation, ket-side state (when both
# share the ket pair), bra-side scalars (PAz, PBz, sigma_b, ze, rho, T, F),
# and the rF/PQz powers. Each quartet has its OWN scale_norm_over_zeta
# (since the shifted shell's angular-momentum normalisation differs
# between raised and lowered), so each plan computes its own per-(m,j)
# scale.
#
# Constraints, enforced by the C++ dispatcher before calling:
#   (1) both quartets are canonical (la>=lb, lc>=ld, (la+lb)>=(lc+ld),
#       tie-break la>=lc),
#   (2) both quartets use the SAME canonical bra/ket pair structure
#       (same swap on each side, same swap_braket), so the supplied
#       prim arrays are aligned slot-for-slot,
#   (3) both quartets share the same PhRotation matrix,
#   (4) the side that is being shifted (bra in shift_on_bra=True case;
#       ket otherwise) provides separate prim arrays with the same
#       length and exponent ordering but different norm_ab_base /
#       scale_norm_over_zeta.

def gen_kernel_ph_pair_batched(la1, lb1, lc1, ld1, la2, lb2, lc2, ld2,
                               shift_on_bra=True):
    """Emit a single C++ kernel computing both canonical quartets."""
    name = (f"compute_eri_pair_{la1}{lb1}{lc1}{ld1}_"
            f"{la2}{lb2}{lc2}{ld2}_ph")
    if not shift_on_bra:
        name += "_ket"

    plan1 = _build_ph_cse_plan(la1, lb1, lc1, ld1)
    plan2 = _build_ph_cse_plan(la2, lb2, lc2, ld2)
    L_total_max = max(plan1['L_total'], plan2['L_total'])
    max_m = max(plan1['max_m'], plan2['max_m'])
    max_j = max(plan1['max_j'], plan2['max_j'])

    # Union the bra monomials across both plans so we emit each one
    # exactly once. Each plan has its own (m,j) scale set; we emit the
    # union so each scale is computed once and reused.
    union_bra_tuples = sorted(set(plan1['nontriv_bra']) | set(plan2['nontriv_bra']))
    union_bra_index = {bt: i for i, bt in enumerate(union_bra_tuples)}
    union_mj = sorted(set(plan1['mj_pairs']) | set(plan2['mj_pairs']))

    # Union of ket monomials: every plan can pick its own from the same
    # pool. Hoisted variables k0..kK-1.
    union_ket_tuples = sorted(set(plan1['hoisted']) | set(plan2['hoisted']),
                              key=lambda t: (sum(t), t))
    union_ket_index = {kt: i for i, kt in enumerate(union_ket_tuples)}

    lines = []
    W = lines.append

    W(f"// Batched ({la1}{lb1}|{lc1}{ld1}) + ({la2}{lb2}|{lc2}{ld2}) PH+MD kernel.")
    W(f"//   {plan1['neri']} + {plan2['neri']} integrals; shared Boys depth "
      f"L_total={L_total_max}.")
    W(f"//   {len(plan1['acc_keys'])} + {len(plan2['acc_keys'])} accumulators.")
    W(f"void {name}(")
    if shift_on_bra:
        W(f"    const PrimPairD* bra_prims_1, const PrimPairD* bra_prims_2, "
          f"int n_bra_prim,")
        W(f"    const PrimPairD* ket_prims, int n_ket_prim,")
    else:
        W(f"    const PrimPairD* bra_prims, int n_bra_prim,")
        W(f"    const PrimPairD* ket_prims_1, const PrimPairD* ket_prims_2, "
          f"int n_ket_prim,")
    W(f"    const PhRotation& ph,")
    W(f"    double* __restrict__ result_rotated_1,")
    W(f"    double* __restrict__ result_rotated_2)")
    W("{")
    W(f"    for (int i = 0; i < {plan1['neri']}; ++i) result_rotated_1[i] = 0.0;")
    W(f"    for (int i = 0; i < {plan2['neri']}; ++i) result_rotated_2[i] = 0.0;")
    W("")
    W("    const double rij = ph.rij;")
    W("    const double ikx = ph.xyzik[0];")
    W("    const double iky = ph.xyzik[1];")
    W("    const double ikz = ph.xyzik[2];")
    W("    const double klx = ph.xzkl[0];")
    W("    const double klz = ph.xzkl[1];")
    W("    const double PQy  = -iky;")
    W("    const double PQy2 = PQy * PQy;")
    W("")

    # Outer ket loop. When shifting on the ket side, each plan picks its
    # own ket primitive (different scale_norm_over_zeta), but exponent-
    # derived scalars (eta, sigma_k, QCx, QCz, ...) are identical between
    # the two plans because the exponents are the same.
    W("    for (int iket = 0; iket < n_ket_prim; ++iket) {")
    if shift_on_bra:
        W("      const auto& kp        = ket_prims[iket];")
    else:
        W("      const auto& kp        = ket_prims_1[iket];  "
          "// exponent-derived scalars are identical to ket_prims_2")
    W("      const double eta      = kp.zeta;")
    W("      const double inv_eta  = kp.inv_zeta;")
    W("      const double sigma_k  = 0.5 * inv_eta;")
    W("      const double w        = kp.exj_over_zeta;")
    W("      const double QCx      = w * klx;")
    W("      const double QCz      = w * klz;")
    W("      const double QDx      = QCx - klx;")
    W("      const double QDz      = QCz - klz;")
    W("      const double Qx       = ikx + QCx;")
    W("      const double Qz       = ikz + QCz;")
    W("      const double PQx      = -Qx;")
    W("      const double PQxy2    = PQx * PQx + PQy2;")
    if shift_on_bra:
        W("      const double ket_pf   = kTwoPi52 * kp.scale_norm_over_zeta;")
    else:
        W("      const double ket_pf_1 = kTwoPi52 * "
          "ket_prims_1[iket].scale_norm_over_zeta;")
        W("      const double ket_pf_2 = kTwoPi52 * "
          "ket_prims_2[iket].scale_norm_over_zeta;")
    W("")

    if union_ket_tuples:
        W(f"      // Shared ket monomials k{{0..{len(union_ket_tuples)-1}}}.")
        for kt in union_ket_tuples:
            idx = union_ket_index[kt]
            expr = _ket_mono_build_expr(kt, union_ket_index)
            W(f"      const double k{idx} = {expr};  // {_ket_mono_cxx(kt)}")
        W("")

    # Two sets of accumulators: h1_* for plan1, h2_* for plan2.
    W(f"      // Quartet-1 accumulators h1{{0..{len(plan1['acc_keys'])-1}}}.")
    for key in plan1['acc_keys']:
        i = plan1['acc_index'][key]
        m, j, bt = key
        mono = _bra_mono_cxx(bt) if any(bt) else "1"
        W(f"      double h1_{i} = 0.0;  // (m={m}, j={j}, {mono})")
    W(f"      // Quartet-2 accumulators h2{{0..{len(plan2['acc_keys'])-1}}}.")
    for key in plan2['acc_keys']:
        i = plan2['acc_index'][key]
        m, j, bt = key
        mono = _bra_mono_cxx(bt) if any(bt) else "1"
        W(f"      double h2_{i} = 0.0;  // (m={m}, j={j}, {mono})")
    W("")

    # Inner bra loop (shared scalars + Boys; per-plan pf and accumulator
    # updates). Exponent-derived scalars (zeta, inv_zeta, sigma_b, PAz,
    # PBz, ze, rho, T, F[m]) are identical between bra_prims_1 and
    # bra_prims_2 because the exponents are the same; only
    # scale_norm_over_zeta differs.
    W("      for (int ibra = 0; ibra < n_bra_prim; ++ibra) {")
    if shift_on_bra:
        W("        const auto& bp        = bra_prims_1[ibra];  "
          "// exponent-derived scalars are identical to bra_prims_2")
    else:
        W("        const auto& bp        = bra_prims[ibra];")
    W("        const double zeta     = bp.zeta;")
    W("        const double inv_zeta = bp.inv_zeta;")
    W("        const double sigma_b  = 0.5 * inv_zeta;")
    W("        const double PAz      = bp.exj_over_zeta * rij;")
    W("        const double PBz      = PAz - rij;")
    W("        const double ze       = zeta + eta;")
    W("        const double inv_ze   = 1.0 / ze;")
    W("        const double rho      = zeta * eta * inv_ze;")
    W("        const double inv_sqrtze = std::sqrt(inv_ze);")
    W("        const double PQz      = PAz - Qz;")
    W("")
    W("        const double T = rho * (PQxy2 + PQz*PQz);")
    W(f"        double F[{L_total_max + 1}];")
    W(f"        boys_func_maybe_lr(T, rho, {L_total_max}, F);")
    W("")
    if shift_on_bra:
        W("        const double pf_1 = ket_pf * "
          "bra_prims_1[ibra].scale_norm_over_zeta * inv_sqrtze;")
        W("        const double pf_2 = ket_pf * "
          "bra_prims_2[ibra].scale_norm_over_zeta * inv_sqrtze;")
    else:
        W("        const double pf_1 = ket_pf_1 * "
          "bp.scale_norm_over_zeta * inv_sqrtze;")
        W("        const double pf_2 = ket_pf_2 * "
          "bp.scale_norm_over_zeta * inv_sqrtze;")
    W("")

    if max_m >= 1:
        W("        // Shared rF[m] = F[m] * (-2*rho)^m.")
        W(f"        double rF[{max_m + 1}];")
        W("        rF[0] = F[0];")
        W("        { const double n2r = -2.0 * rho; double fac = n2r;")
        W("          rF[1] = fac * F[1];")
        for m in range(2, max_m + 1):
            W(f"          fac *= n2r; rF[{m}] = fac * F[{m}];")
        W("        }")
        W("")

    if max_j >= 2:
        W(f"        double pqzp[{max_j + 1}];")
        W("        pqzp[0] = 1.0; pqzp[1] = PQz;")
        for j in range(2, max_j + 1):
            W(f"        pqzp[{j}] = pqzp[{j-1}] * PQz;")
        W("")

    if union_bra_tuples:
        W("        // Shared bra monomials.")
        for bt in union_bra_tuples:
            i = union_bra_index[bt]
            W(f"        const double b{i} = {_bra_mono_cxx(bt)};")
        W("")

    # Per-plan (m, j) scales. The two plans have different pf so we keep
    # them separate; rF[m] / PQz^j are shared.
    mj_scale_name_1 = {(m, j): f"s1_{m}{j}" for (m, j) in plan1['mj_pairs']}
    mj_scale_name_2 = {(m, j): f"s2_{m}{j}" for (m, j) in plan2['mj_pairs']}

    W("        // Quartet-1 per-(m, j) scale = pf_1 * rF[m] * PQz^j.")
    for (m, j) in plan1['mj_pairs']:
        parts = ["pf_1"]
        if m == 0:
            parts.append("F[0]")
        else:
            parts.append(f"rF[{m}]")
        if j == 1:
            parts.append("PQz")
        elif j >= 2:
            parts.append(f"pqzp[{j}]")
        W(f"        const double {mj_scale_name_1[(m, j)]} = {' * '.join(parts)};")
    W("        // Quartet-2 per-(m, j) scale = pf_2 * rF[m] * PQz^j.")
    for (m, j) in plan2['mj_pairs']:
        parts = ["pf_2"]
        if m == 0:
            parts.append("F[0]")
        else:
            parts.append(f"rF[{m}]")
        if j == 1:
            parts.append("PQz")
        elif j >= 2:
            parts.append(f"pqzp[{j}]")
        W(f"        const double {mj_scale_name_2[(m, j)]} = {' * '.join(parts)};")
    W("")

    # Accumulator updates for plan1
    for key in plan1['acc_keys']:
        m, j, bt = key
        scale = mj_scale_name_1[(m, j)]
        h = f"h1_{plan1['acc_index'][key]}"
        if not any(bt):
            W(f"        {h} += {scale};")
        else:
            W(f"        {h} += {scale} * b{union_bra_index[bt]};")
    # Accumulator updates for plan2
    for key in plan2['acc_keys']:
        m, j, bt = key
        scale = mj_scale_name_2[(m, j)]
        h = f"h2_{plan2['acc_index'][key]}"
        if not any(bt):
            W(f"        {h} += {scale};")
        else:
            W(f"        {h} += {scale} * b{union_bra_index[bt]};")

    W("      }  // bra")
    W("")

    # Stage-2 result assembly. We render two passes through
    # _render_stage2_for_plan, one for each plan, writing into
    # result_rotated_1 and result_rotated_2 respectively.
    _render_pair_stage2(W, plan1, "result_rotated_1", "h1_", union_ket_index)
    _render_pair_stage2(W, plan2, "result_rotated_2", "h2_", union_ket_index)

    W("    }  // ket")
    W("")

    # Cylindrical-symmetry copies for plan1
    copy1 = [(idx, rep)
             for idx, rep in sorted(plan1['representative_of'].items())
             if idx != rep]
    if copy1:
        W("    // Cylindrical symmetry copies for quartet 1.")
        for idx, rep in copy1:
            W(f"    result_rotated_1[{idx}] = result_rotated_1[{rep}];")
    copy2 = [(idx, rep)
             for idx, rep in sorted(plan2['representative_of'].items())
             if idx != rep]
    if copy2:
        W("    // Cylindrical symmetry copies for quartet 2.")
        for idx, rep in copy2:
            W(f"    result_rotated_2[{idx}] = result_rotated_2[{rep}];")
    W("}")
    return _drop_unused_locals("\n".join(lines))


def _render_pair_stage2(W, plan, result_name, h_prefix, union_ket_index,
                        result_index_map=None):
    """Render Stage-2 result assembly for a single plan inside the ket loop,
    using h_prefix-prefixed accumulator names and the shared union_ket_index
    for ket monomial references."""
    from math import gcd as _gcd
    from collections import defaultdict as _dd
    MAX_LINE = 1500
    reduced_groups = plan['reduced_groups']
    representative_of = plan['representative_of']
    acc_index = plan['acc_index']

    def _normalize(ket_factors):
        if not ket_factors:
            return 0, {}
        g = 0
        for c in ket_factors.values():
            g = _gcd(g, abs(c))
        if g == 0:
            return 0, {}
        normed = {k: c // g for k, c in ket_factors.items()}
        lead_key = min(normed.keys(), key=lambda t: (sum(t), t))
        if normed[lead_key] < 0:
            g = -g
            normed = {k: -c for k, c in normed.items()}
        return g, normed

    for idx in sorted(reduced_groups.keys()):
        if representative_of.get(idx) != idx:
            continue
        g = reduced_groups[idx]
        if not g:
            continue
        buckets = _dd(list)
        for acc_key in sorted(g.keys()):
            scale, normed = _normalize(g[acc_key])
            if scale == 0:
                continue
            sig = tuple(sorted(normed.items()))
            buckets[sig].append((scale, acc_key))
        if not buckets:
            continue
        terms = []
        for sig, items in sorted(buckets.items(), key=lambda kv: len(kv[0])):
            sum_parts = []
            for scale, acc_key in items:
                h = f"{h_prefix}{acc_index[acc_key]}"
                if scale == 1:
                    sum_parts.append(h)
                elif scale == -1:
                    sum_parts.append(f"-{h}")
                else:
                    sum_parts.append(f"{scale}.0 * {h}")
            h_expr = " + ".join(sum_parts).replace("+ -", "- ")
            multi = (len(sum_parts) > 1)
            poly_dict = dict(sig)
            poly_expr = _ket_factor_expr(poly_dict, union_ket_index)
            if poly_expr == "0.0":
                continue
            if poly_expr == "1.0":
                terms.append(h_expr)
                continue
            if poly_expr == "-1.0":
                if multi:
                    terms.append(f"-({h_expr})")
                else:
                    terms.append(f"-{h_expr}")
                continue
            poly_multi = (" + " in poly_expr) or (" - " in poly_expr)
            h_side = f"({h_expr})" if multi else h_expr
            p_side = f"({poly_expr})" if poly_multi else poly_expr
            terms.append(f"{h_side} * {p_side}")
        if not terms:
            continue
        out_idx = result_index_map[idx] if result_index_map is not None else idx
        prefix = f"      {result_name}[{out_idx}] += "
        current = []
        current_len = len(prefix)
        for t in terms:
            add_len = len(t) + (3 if current else 0)
            if current and current_len + add_len > MAX_LINE:
                W((prefix + " + ".join(current) + ";").replace("+ -", "- "))
                current = [t]
                current_len = len(prefix) + len(t)
            else:
                current.append(t)
                current_len += add_len
        if current:
            W((prefix + " + ".join(current) + ";").replace("+ -", "- "))


def _render_split_stage2_lines(plan, idx_begin, idx_end, indent):
    """Render Stage-2 result assembly lines for representative components."""
    reduced_groups = plan['reduced_groups']
    representative_of = plan['representative_of']
    acc_index = plan['acc_index']
    ket_mono_indices = plan['ket_mono_indices']
    h_name = lambda i: f"h[{i}]"
    k_name = lambda i: f"k[{i}]"
    lines = []
    W = lines.append
    MAX_LINE = 1500

    for idx in sorted(reduced_groups.keys()):
        if idx < idx_begin or idx >= idx_end:
            continue
        if representative_of.get(idx) != idx:
            continue
        g = reduced_groups[idx]
        if not g:
            continue

        from collections import defaultdict as _dd
        buckets = _dd(list)
        for acc_key in sorted(g.keys()):
            scale, normed = _normalize_ket_factors(g[acc_key])
            if scale == 0:
                continue
            sig = tuple(sorted(normed.items()))
            buckets[sig].append((scale, acc_key))
        if not buckets:
            continue

        terms = []
        for sig, items in sorted(buckets.items(), key=lambda kv: len(kv[0])):
            sum_parts = []
            for scale, acc_key in items:
                h = h_name(acc_index[acc_key])
                if scale == 1:
                    sum_parts.append(h)
                elif scale == -1:
                    sum_parts.append(f"-{h}")
                else:
                    sum_parts.append(f"{scale}.0 * {h}")
            h_expr = " + ".join(sum_parts).replace("+ -", "- ")
            multi = (len(sum_parts) > 1)
            poly_dict = dict(sig)
            poly_expr = _ket_factor_expr_with(poly_dict, ket_mono_indices, k_name)
            if poly_expr == "0.0":
                continue
            if poly_expr == "1.0":
                terms.append(h_expr)
                continue
            if poly_expr == "-1.0":
                if multi:
                    terms.append(f"-({h_expr})")
                else:
                    terms.append(f"-{h_expr}")
                continue
            poly_multi = (" + " in poly_expr) or (" - " in poly_expr)
            h_side = f"({h_expr})" if multi else h_expr
            p_side = f"({poly_expr})" if poly_multi else poly_expr
            terms.append(f"{h_side} * {p_side}")

        if not terms:
            continue

        prefix = f"{indent}result_rotated[{idx}] += "
        current = []
        current_len = len(prefix)
        for t in terms:
            add_len = len(t) + (3 if current else 0)
            if current and current_len + add_len > MAX_LINE:
                W((prefix + " + ".join(current) + ";").replace("+ -", "- "))
                current = [t]
                current_len = len(prefix) + len(t)
            else:
                current.append(t)
                current_len += add_len
        if current:
            W((prefix + " + ".join(current) + ";").replace("+ -", "- "))
    return lines


def _split_block_name(la, lb, lc, ld, block):
    return f"compute_eri_{la}{lb}{lc}{ld}_ph_block_{block:03d}"


def _split_signature(name):
    return (
        f"void {name}(\n"
        f"    const double* __restrict__ h,\n"
        f"    const double* __restrict__ k,\n"
        f"    double* __restrict__ result_rotated)"
    )


def gen_kernel_ph_split_block(plan, block, block_size):
    la, lb, lc, ld = plan['la'], plan['lb'], plan['lc'], plan['ld']
    idx_begin = block * block_size
    idx_end = min(plan['neri'], idx_begin + block_size)
    name = _split_block_name(la, lb, lc, ld, block)
    lines = []
    W = lines.append
    W("// Auto-generated PH+MD split Stage-2 block.")
    W("// Generated by tools/gen_eri_kernels.py quartet_<la><lb><lc><ld>_split.")
    W(f"// ({la}{lb}|{lc}{ld}) components [{idx_begin}, {idx_end}).")
    W(_split_signature(name))
    W("{")
    body = _render_split_stage2_lines(plan, idx_begin, idx_end, "    ")
    if body:
        lines.extend(body)
    W("}")
    W("")
    return "\n".join(lines)


def gen_kernel_ph_split_driver(plan, block_size):
    la, lb, lc, ld = plan['la'], plan['lb'], plan['lc'], plan['ld']
    neri = plan['neri']
    L_total = plan['L_total']
    acc_keys = plan['acc_keys']
    mj_pairs = plan['mj_pairs']
    max_m = plan['max_m']
    max_j = plan['max_j']
    nontriv_bra = plan['nontriv_bra']
    bra_mono_index = plan['bra_mono_index']
    acc_index = plan['acc_index']
    representative_of = plan['representative_of']
    hoisted = plan['hoisted']
    ket_mono_indices = plan['ket_mono_indices']
    nblocks = (neri + block_size - 1) // block_size

    lines = []
    W = lines.append
    W(gen_ph_header())
    W(f"// Split driver for ({la}{lb}|{lc}{ld}) PH+MD kernel:")
    W(f"//   {neri} integrals, L_total={L_total}, "
      f"{len(acc_keys)} shared accumulators, {len(hoisted)} ket monomials,")
    W(f"//   Stage-2 assembly split into {nblocks} blocks of up to {block_size} components.")
    for block in range(nblocks):
        W(_split_signature(_split_block_name(la, lb, lc, ld, block)) + ";")
    W("")

    W(f"void compute_eri_{la}{lb}{lc}{ld}_ph(")
    W(f"    const PrimPairD* bra_prims, int n_bra_prim,")
    W(f"    const PrimPairD* ket_prims, int n_ket_prim,")
    W(f"    const PhRotation& ph,")
    W(f"    double* __restrict__ result_rotated)")
    W("{")
    W(f"    for (int i = 0; i < {neri}; ++i) result_rotated[i] = 0.0;")
    W("")
    W("    const double rij = ph.rij;")
    W("    const double ikx = ph.xyzik[0];")
    W("    const double iky = ph.xyzik[1];")
    W("    const double ikz = ph.xyzik[2];")
    W("    const double klx = ph.xzkl[0];")
    W("    const double klz = ph.xzkl[1];")
    W("    const double PQy  = -iky;  // constant per quartet (QC_y = QD_y = 0)")
    W("    const double PQy2 = PQy * PQy;")
    W("")
    W("    for (int iket = 0; iket < n_ket_prim; ++iket) {")
    W("      const auto& kp        = ket_prims[iket];")
    W("      const double eta      = kp.zeta;")
    W("      const double inv_eta  = kp.inv_zeta;")
    W("      const double sigma_k  = 0.5 * inv_eta;")
    W("      const double w        = kp.exj_over_zeta;  // exl / eta")
    W("      const double QCx      = w * klx;")
    W("      const double QCz      = w * klz;")
    W("      const double QDx      = QCx - klx;")
    W("      const double QDz      = QCz - klz;")
    W("      const double Qx       = ikx + QCx;")
    W("      const double Qz       = ikz + QCz;")
    W("      const double PQx      = -Qx;  // P_x = 0 in rotated frame")
    W("      const double PQxy2    = PQx * PQx + PQy2;  // ket-invariant")
    W("      const double ket_pf   = kTwoPi52 * kp.scale_norm_over_zeta;")
    W("")

    if hoisted:
        W(f"      double k[{len(hoisted)}];")
        W(f"      // Ket monomials k[0..{len(hoisted)-1}] "
          f"(shared by all split Stage-2 blocks).")
        for kt in hoisted:
            idx = ket_mono_indices[kt]
            expr = _ket_mono_build_expr_with(
                kt, ket_mono_indices, lambda i: f"k[{i}]")
            W(f"      k[{idx}] = {expr};  // {_ket_mono_cxx(kt)}")
        W("")
    else:
        W("      const double* k = nullptr;")
        W("")

    W(f"      double h[{len(acc_keys)}] = {{}};")
    W(f"      // h[0..{len(acc_keys)-1}]: one per unique")
    W(f"      // (Boys order m, PQz^j, bra_monomial) triple.")
    W("")
    W("      for (int ibra = 0; ibra < n_bra_prim; ++ibra) {")
    W("        const auto& bp        = bra_prims[ibra];")
    W("        const double zeta     = bp.zeta;")
    W("        const double inv_zeta = bp.inv_zeta;")
    W("        const double sigma_b  = 0.5 * inv_zeta;")
    W("        const double PAz      = bp.exj_over_zeta * rij;")
    W("        const double PBz      = PAz - rij;")
    W("        const double ze       = zeta + eta;")
    W("        const double inv_ze   = 1.0 / ze;")
    W("        const double rho      = zeta * eta * inv_ze;")
    W("        const double inv_sqrtze = std::sqrt(inv_ze);")
    W("        const double PQz      = PAz - Qz;")
    W("")
    W("        const double T = rho * (PQxy2 + PQz*PQz);")
    W(f"        double F[{L_total + 1}];")
    W(f"        boys_func_maybe_lr(T, rho, {L_total}, F);")
    W("")
    W("        const double pf = ket_pf * bp.scale_norm_over_zeta * inv_sqrtze;")
    W("")

    if max_m >= 1:
        W("        double rF[%d];" % (max_m + 1))
        W("        rF[0] = F[0];")
        W("        { const double n2r = -2.0 * rho; double fac = n2r;")
        W("          rF[1] = fac * F[1];")
        for m in range(2, max_m + 1):
            W(f"          fac *= n2r; rF[{m}] = fac * F[{m}];")
        W("        }")
    W("")

    if max_j >= 2:
        W(f"        double pqzp[{max_j + 1}];")
        W("        pqzp[0] = 1.0; pqzp[1] = PQz;")
        for j in range(2, max_j + 1):
            W(f"        pqzp[{j}] = pqzp[{j-1}] * PQz;")
    W("")

    if nontriv_bra:
        W("        // Bra monomials b{i} = PAz^a * PBz^b * sigma_b^c.")
        for bt in nontriv_bra:
            i = bra_mono_index[bt]
            W(f"        const double b{i} = {_bra_mono_cxx(bt)};")
    W("")

    mj_scale_name = {(m, j): f"s{m}{j}" for (m, j) in mj_pairs}
    W("        // Per-(m, j) scale s{m}{j} = pf * rF[m] * PQz^j.")
    for (m, j) in mj_pairs:
        parts = ["pf"]
        if m == 0:
            parts.append("F[0]")
        else:
            parts.append(f"rF[{m}]")
        if j == 1:
            parts.append("PQz")
        elif j >= 2:
            parts.append(f"pqzp[{j}]")
        W(f"        const double {mj_scale_name[(m, j)]} = {' * '.join(parts)};")
    W("")

    for key in acc_keys:
        m, j, bt = key
        scale = mj_scale_name[(m, j)]
        h = f"h[{acc_index[key]}]"
        if not any(bt):
            W(f"        {h} += {scale};")
        else:
            W(f"        {h} += {scale} * b{bra_mono_index[bt]};")
    W("      }  // bra")
    W("")
    W("      // Stage 2: split Cartesian component assembly.")
    for block in range(nblocks):
        W(f"      {_split_block_name(la, lb, lc, ld, block)}(h, k, result_rotated);")
    W("    }  // ket")

    copy_pairs = [(idx, rep) for idx, rep in sorted(representative_of.items())
                  if idx != rep]
    if copy_pairs:
        W("")
        W("    // Cylindrical symmetry copies, applied after all ket accumulation.")
        for idx, rep in copy_pairs:
            W(f"    result_rotated[{idx}] = result_rotated[{rep}];")
    W("}")
    W("")
    return _drop_unused_locals("\n".join(lines))


def gen_kernel_ph_split_files(la, lb, lc, ld, out_dir, block_size=128):
    """Write a split PH+MD kernel as one driver plus Stage-2 block TUs."""
    plan = _build_ph_cse_plan(la, lb, lc, ld)
    nblocks = (plan['neri'] + block_size - 1) // block_size
    stem = f"md_f_kern_ph_{la}{lb}{lc}{ld}_split"
    os.makedirs(out_dir, exist_ok=True)
    written = []

    driver_path = os.path.join(out_dir, f"{stem}_driver.cpp")
    with open(driver_path, "w", encoding="utf-8") as f:
        f.write(wrap_translation_unit(gen_kernel_ph_split_driver(plan, block_size)))
    written.append(driver_path)

    for block in range(nblocks):
        block_path = os.path.join(out_dir, f"{stem}_block_{block:03d}.cpp")
        with open(block_path, "w", encoding="utf-8") as f:
            f.write(wrap_translation_unit(gen_kernel_ph_split_block(plan, block, block_size)))
        written.append(block_path)
    return written


# 15 canonical d-containing types: la >= lb, lc >= ld, (la+lb) >= (lc+ld),
# tie-break la >= lc when L_bra == L_ket.
D_TYPES = [
    (2, 0, 0, 0), (2, 0, 1, 0), (2, 0, 1, 1), (2, 0, 2, 0),
    (2, 1, 0, 0), (2, 1, 1, 0), (2, 1, 1, 1), (2, 1, 2, 0), (2, 1, 2, 1),
    (2, 2, 0, 0), (2, 2, 1, 0), (2, 2, 1, 1), (2, 2, 2, 0), (2, 2, 2, 1), (2, 2, 2, 2),
]

# 6 canonical p/s-only types (experimental PH+MD path for p-shell quartets):
SP_TYPES = [
    (0, 0, 0, 0),
    (1, 0, 0, 0),
    (1, 0, 1, 0), (1, 1, 0, 0),
    (1, 1, 1, 0),
    (1, 1, 1, 1),
]

ALL_TYPES = SP_TYPES + D_TYPES


# Canonical f-containing types.  Canonicalization rules: la >= lb,
# lc >= ld, (la+lb) >= (lc+ld), tie-break la >= lc when L_bra == L_ket.
# When bra and ket shells from the table violate (la+lb) >= (lc+ld)
# (e.g. "fs x dd" has L_bra=3 < L_ket=4) the pair is swapped to put the
# heavier pair on bra; compute_quartet_phmd_d (src/engine/eri_quartet.cpp)
# applies the matching canonicalization at dispatch time.  The table lists
# every f-containing type the generator can emit; gtoint builds the subset
# with L_total <= 7 (f_kern_ph_L3..L7) plus the selected L_total = 8 types
# (F_L8_HOT_TYPES and (31|22)) and the split (32|22) kernel -- see tools/regenerate.py
# and phmd_has_kernel in src/engine/md_eri_simd.hpp.
F_TYPES = [
    (3, 0, 0, 0),                                                     # L=3  (fs|ss)
    (3, 0, 1, 0), (3, 1, 0, 0),                                       # L=4
    (3, 0, 1, 1), (3, 0, 2, 0), (3, 1, 1, 0), (3, 2, 0, 0),           # L=5
    (3, 0, 2, 1), (3, 0, 3, 0), (3, 1, 1, 1), (3, 1, 2, 0),           # L=6
    (3, 2, 1, 0), (3, 3, 0, 0),                                       # L=6
    (2, 2, 3, 0), (3, 1, 2, 1), (3, 1, 3, 0), (3, 2, 1, 1),           # L=7
    (3, 2, 2, 0), (3, 3, 1, 0),                                       # L=7
    (3, 1, 2, 2), (3, 1, 3, 1), (3, 2, 2, 1), (3, 2, 3, 0),           # L=8
    (3, 3, 1, 1), (3, 3, 2, 0),                                       # L=8
    (3, 2, 2, 2), (3, 2, 3, 1), (3, 3, 2, 1), (3, 3, 3, 0),           # L=9
    (3, 2, 3, 2), (3, 3, 2, 2), (3, 3, 3, 1),                         # L=10
    (3, 3, 3, 2),                                                     # L=11
]


F_L8_HOT_TYPES = [
    (3, 2, 2, 1),  # (32|21)
    (3, 2, 3, 0),  # (32|30)
    (3, 3, 1, 1),  # (33|11)
    (3, 3, 2, 0),  # (33|20)
]


# Original (la, lb, lc, ld) tuples whose shifted-bra raised+lowered pair
# both canonicalises trivially (no swap on either side, both bra and ket
# Lsum strictly favour bra by >= 1, with tie-break la-1 >= lc). For each
# of these, we generate a batched kernel that emits raised at
# (la+1, lb, lc, ld) and lowered at (la-1, lb, lc, ld) sharing Boys.
PAIR_BATCH_TYPES_BRA = [
    (1, 0, 0, 0),  # raised (2,0,0,0), lowered (0,0,0,0)
    (2, 0, 0, 0),  # raised (3,0,0,0), lowered (1,0,0,0)
    (2, 1, 0, 0),  # raised (3,1,0,0), lowered (1,1,0,0)
    (2, 1, 1, 0),  # raised (3,1,1,0), lowered (1,1,1,0)
    (2, 1, 1, 1),  # raised (3,1,1,1), lowered (1,1,1,1)
]


# Ket-side batched kernels. Each entry is (la1, lb1, lc1, ld1,
# la2, lb2, lc2, ld2): two canonical quartets that differ in exactly
# one ket-side index by 2 (lc1=lc2+2 for shifted-C, ld1=ld2+2 for
# shifted-D). Both must be canonical and the canonicalization of the
# original-quartet shift must keep swap configurations consistent.
#
# Selection criteria for shift center 2 (changes lc):
#   - original la >= lb, lc > ld, ld unchanged
#   - la+lb >= lc+1+ld (bra Lsum dominates raised's ket Lsum), with
#     tie-break la >= lc+1 when equal
# Selection criteria for shift center 3 (changes ld):
#   - original la >= lb, lc > ld, ld >= 1
#   - la+lb >= lc+ld+1, with tie-break la >= lc when equal
#
# The list is enumerated as (la1, lb1, lc1, ld1, la2, lb2, lc2, ld2)
# tuples. The codegen sets shift_on_bra=False for all of these, so the
# generated kernel takes ONE bra prim array and TWO ket prim arrays.
PAIR_BATCH_TYPES_KET = [
    # Shift center 2 (lc1 = lc2 + 2):
    (2, 0, 2, 0,  2, 0, 0, 0),   # original (2,0,1,0)
    (2, 1, 2, 0,  2, 1, 0, 0),   # original (2,1,1,0)
    (2, 2, 2, 0,  2, 2, 0, 0),   # original (2,2,1,0)
    (2, 2, 3, 0,  2, 2, 1, 0),   # original (2,2,2,0)
    # Shift center 3 (ld1 = ld2 + 2):
    (2, 2, 2, 2,  2, 2, 2, 0),   # original (2,2,2,1)
]


def _emit(mode):
    """Print the translation unit for `mode` (split mode writes files)."""
    if mode.startswith("d_kern_ph_L"):
        m = re.match(r"d_kern_ph_L(\d+)$", mode)
        if not m:
            print(f"Unknown mode: {mode}", file=sys.stderr)
            sys.exit(1)
        target_L = int(m.group(1))
        print(gen_ph_header())
        for t in ALL_TYPES:
            if sum(t) != target_L:
                continue
            print(gen_kernel_ph(*t))
            print("")

    elif mode == "f_kern_ph_L8_hot":
        print(gen_ph_header())
        for t in F_L8_HOT_TYPES:
            print(gen_kernel_ph(*t))
            print("")

    elif mode.startswith("f_kern_ph_L"):
        # Emit the selected f-containing PH+MD kernels (F_TYPES) with a given
        # L_total (src/engine/generated/md_f_kern_ph_L<N>.cpp).
        m = re.match(r"f_kern_ph_L(\d+)$", mode)
        if not m:
            print(f"Unknown mode: {mode}", file=sys.stderr)
            sys.exit(1)
        target_L = int(m.group(1))
        print(gen_ph_header())
        for t in F_TYPES:
            if sum(t) != target_L:
                continue
            print(gen_kernel_ph(*t))
            print("")

    elif mode.startswith("quartet_") and mode.endswith("_split"):
        # Split single-quartet mode:
        #   quartet_<la><lb><lc><ld>_split [out_dir] [block_size]
        # Writes one driver plus multiple Stage-2 block translation units.
        m = re.match(r"quartet_(\d)(\d)(\d)(\d)_split$", mode)
        if not m:
            print(f"Unknown mode: {mode}", file=sys.stderr)
            sys.exit(1)
        la, lb, lc, ld = (int(m.group(i)) for i in (1, 2, 3, 4))
        out_dir = sys.argv[2] if len(sys.argv) > 2 else "."
        block_size = int(sys.argv[3]) if len(sys.argv) > 3 else 128
        written = gen_kernel_ph_split_files(la, lb, lc, ld, out_dir, block_size)
        for path in written:
            print(path)

    elif mode.startswith("quartet_"):
        # Single-quartet mode: quartet_<la><lb><lc><ld>, e.g. quartet_3311
        # for (ff|pp). Used for experimental f+ kernels without touching the
        # canonical ALL_TYPES list.
        m = re.match(r"quartet_(\d)(\d)(\d)(\d)$", mode)
        if not m:
            print(f"Unknown mode: {mode}", file=sys.stderr)
            sys.exit(1)
        la, lb, lc, ld = (int(m.group(i)) for i in (1, 2, 3, 4))
        print(gen_ph_header())
        print(gen_kernel_ph(la, lb, lc, ld))
        print("")

    elif mode.startswith("pair_"):
        # Batched (raised+lowered) mode:
        #   pair_<la1><lb1><lc1><ld1>_<la2><lb2><lc2><ld2>[_ket]
        # Emits one kernel computing both canonical quartets with shared
        # Boys evaluation. The optional _ket suffix selects ket-side
        # shifting (separate ket prim arrays, shared bra).
        m = re.match(
            r"pair_(\d)(\d)(\d)(\d)_(\d)(\d)(\d)(\d)(_ket)?$", mode)
        if not m:
            print(f"Unknown mode: {mode}", file=sys.stderr)
            sys.exit(1)
        la1, lb1, lc1, ld1 = (int(m.group(i)) for i in (1, 2, 3, 4))
        la2, lb2, lc2, ld2 = (int(m.group(i)) for i in (5, 6, 7, 8))
        shift_on_bra = (m.group(9) is None)
        print(gen_ph_header())
        print(gen_kernel_ph_pair_batched(
            la1, lb1, lc1, ld1, la2, lb2, lc2, ld2,
            shift_on_bra=shift_on_bra))
        print("")

    elif mode == "d_kern_ph_pairs":
        # Emit all batched pair kernels for the canonical hot set:
        #   - PAIR_BATCH_TYPES_BRA: shifted-bra raised+lowered pairs
        #   - PAIR_BATCH_TYPES_KET: shifted-ket (center 2 or 3) pairs
        print(gen_ph_header())
        for (la, lb, lc, ld) in PAIR_BATCH_TYPES_BRA:
            la1, lb1, lc1, ld1 = la + 1, lb, lc, ld
            la2, lb2, lc2, ld2 = la - 1, lb, lc, ld
            print(gen_kernel_ph_pair_batched(
                la1, lb1, lc1, ld1, la2, lb2, lc2, ld2,
                shift_on_bra=True))
            print("")
        for (la1, lb1, lc1, ld1, la2, lb2, lc2, ld2) in PAIR_BATCH_TYPES_KET:
            print(gen_kernel_ph_pair_batched(
                la1, lb1, lc1, ld1, la2, lb2, lc2, ld2,
                shift_on_bra=False))
            print("")

    else:
        print(f"Unknown mode: {mode}", file=sys.stderr)
        print("Usage: gen_eri_kernels.py "
              "[d_kern_ph_L<N>|f_kern_ph_L<N>|f_kern_ph_L8_hot|d_kern_ph_pairs"
              "|pair_<la1><lb1><lc1><ld1>_<la2><lb2><lc2><ld2>[_ket]"
              "|quartet_<la><lb><lc><ld>|quartet_<la><lb><lc><ld>_split [out_dir] [block_size]]",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    import contextlib
    import io

    mode = sys.argv[1] if len(sys.argv) > 1 else "d_kern_ph_L2"
    if mode.startswith("quartet_") and mode.endswith("_split"):
        _emit(mode)  # writes wrapped files, prints their paths
    else:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _emit(mode)
        sys.stdout.write(wrap_translation_unit(buf.getvalue()))
