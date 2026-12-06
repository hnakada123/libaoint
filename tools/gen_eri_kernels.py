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
PRUNABLE_LOCALS = ('sigma_k', 'QDx', 'QDz', 'sigma_b', 'PBz', 'inv_eta', 'inv_zeta', 'PQy')
_DECL_RE = re.compile(r"\s*const (?:double|PhmdSimd) (\w+)\s*=")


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


def _collect_stage2_rep_terms(plan, ket_mono_indices, h_name, k_name):
    """Collect [(rep_idx, [term_expr, ...]), ...] for non-empty Stage-2 representatives."""
    from collections import defaultdict as _dd

    reduced_groups = plan['reduced_groups']
    representative_of = plan['representative_of']
    acc_index = plan['acc_index']
    rep_terms = []

    for idx in sorted(reduced_groups.keys()):
        if representative_of.get(idx) != idx:
            continue
        g = reduced_groups[idx]
        if not g:
            continue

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

        if terms:
            rep_terms.append((idx, terms))

    return rep_terms


def _emit_packed_accum_lines(W, prefix, terms, max_line=1500):
    current = []
    current_len = len(prefix)
    for t in terms:
        add_len = len(t) + (3 if current else 0)
        if current and current_len + add_len > max_line:
            W((prefix + " + ".join(current) + ";").replace("+ -", "- "))
            current = [t]
            current_len = len(prefix) + len(t)
        else:
            current.append(t)
            current_len += add_len
    if current:
        W((prefix + " + ".join(current) + ";").replace("+ -", "- "))


def _emit_bra_simd_body_single(W, plan, indent="    "):
    """Emit the 4-lane PhmdSimd Stage-1 accumulator update body for `bp`."""
    L_total = plan['L_total']
    max_m = plan['max_m']
    max_j = plan['max_j']
    nontriv_bra = plan['nontriv_bra']
    bra_mono_index = plan['bra_mono_index']
    mj_pairs = plan['mj_pairs']
    acc_keys = plan['acc_keys']
    acc_index = plan['acc_index']

    W(f"{indent}const PhmdSimd zeta       = bp.zeta;")
    W(f"{indent}const PhmdSimd inv_zeta   = bp.inv_zeta;")
    W(f"{indent}const PhmdSimd sigma_b    = 0.5 * inv_zeta;")
    W(f"{indent}const PhmdSimd PAz        = bp.exj_over_zeta * rij;")
    W(f"{indent}const PhmdSimd PBz        = PAz - rij;")
    W(f"{indent}const PhmdSimd ze         = zeta + eta;")
    W(f"{indent}const PhmdSimd inv_ze     = 1.0 / ze;")
    W(f"{indent}const PhmdSimd rho        = (zeta * eta) * inv_ze;")
    W(f"{indent}const PhmdSimd inv_sqrtze = phmd_sqrt(inv_ze);")
    W(f"{indent}const PhmdSimd PQz        = PAz - Qz;")
    W(f"{indent}const PhmdSimd T          = rho * (PQxy2 + PQz * PQz);")
    W(f"{indent}PhmdSimd F[{L_total + 1}];")
    W(f"{indent}boys_func_maybe_lr_phmd(T, rho, {L_total}, F);")
    W(f"{indent}const PhmdSimd pf         = (ket_pf * bp.scale_norm_over_zeta) * inv_sqrtze;")
    if max_m >= 1:
        W(f"{indent}PhmdSimd rF[{max_m + 1}];")
        W(f"{indent}rF[0] = F[0];")
        W(f"{indent}{{ const PhmdSimd n2r = -2.0 * rho; PhmdSimd fac = n2r;")
        W(f"{indent}  rF[1] = fac * F[1];")
        for m in range(2, max_m + 1):
            W(f"{indent}  fac *= n2r; rF[{m}] = fac * F[{m}];")
        W(f"{indent}}}")
    if max_j >= 2:
        W(f"{indent}PhmdSimd pqzp[{max_j + 1}];")
        W(f"{indent}pqzp[0] = phmd_broadcast(1.0); pqzp[1] = PQz;")
        for j in range(2, max_j + 1):
            W(f"{indent}pqzp[{j}] = pqzp[{j-1}] * PQz;")
    if nontriv_bra:
        for bt in nontriv_bra:
            i = bra_mono_index[bt]
            W(f"{indent}const PhmdSimd b{i} = {_bra_mono_cxx(bt)};")
    mj_scale_name = {(m, j): f"s{m}{j}" for (m, j) in mj_pairs}
    for (m, j) in mj_pairs:
        parts = ["pf"]
        parts.append("F[0]" if m == 0 else f"rF[{m}]")
        if j == 1:
            parts.append("PQz")
        elif j >= 2:
            parts.append(f"pqzp[{j}]")
        W(f"{indent}const PhmdSimd {mj_scale_name[(m, j)]} = {' * '.join(parts)};")
    for key in acc_keys:
        m, j, bt = key
        scale = mj_scale_name[(m, j)]
        hi = acc_index[key]
        if not any(bt):
            W(f"{indent}vh[{hi}] += {scale};")
        else:
            W(f"{indent}vh[{hi}] += {scale} * b{bra_mono_index[bt]};")


def gen_kernel_ph(la, lb, lc, ld):
    """Generate one AVX2-vectorized PH+MD kernel with cross-component CSE."""
    tag = f"{la}{lb}{lc}{ld}"
    name = f"compute_eri_{tag}_ph"
    plan = _build_ph_cse_plan(la, lb, lc, ld)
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
    n_acc = len(acc_keys)

    rep_terms = _collect_stage2_rep_terms(
        plan, ket_mono_indices, lambda i: f"h[{i}]", lambda i: f"k[{i}]")
    active_reps = [idx for idx, _ in rep_terms]
    n_reps = len(active_reps)
    # Use 4-lane outer iket-SIMD (Stage 1 + Stage 2) on compact kernels (<= 200
    # cyl-sym reps) to keep compiler SSA/register-allocation memory tiny (<300 MB).
    # Larger kernels vectorize Stage 1 across bra lanes (eval_bra_simd_step).
    use_ket_simd = (n_reps > 0 and n_reps <= 200)
    s2_qual = "static inline" if n_reps <= 128 else "static"
    bra_qual = "static inline" if n_acc <= 64 else "static"

    lines = []
    W = lines.append

    W(f"// ({la}{lb}|{lc}{ld}) PH+MD kernel (AVX2 SIMD + cross-component CSE):")
    W(f"//   {neri} integrals ({n_reps} cyl-sym reps), L_total={L_total}, "
      f"{n_acc} shared accumulators.")

    # Stage-2 helper (templated on <Real, CompactOut> when use_ket_simd is active).
    if use_ket_simd:
        W("template <typename Real, bool CompactOut>")
        W(f"{s2_qual} void stage2_eri_{tag}(")
        W("    const Real* __restrict__ h,")
        W("    const Real* __restrict__ k,")
        W("    Real* __restrict__ out)")
    else:
        W(f"{s2_qual} void stage2_eri_{tag}(")
        W("    const double* __restrict__ h,")
        W("    const double* __restrict__ k,")
        W("    double* __restrict__ out)")
    W("{")
    W("    (void)h; (void)k; (void)out;")
    for r_slot, (idx, terms) in enumerate(rep_terms):
        if use_ket_simd:
            prefix = f"    out[CompactOut ? {r_slot} : {idx}] += "
        else:
            prefix = f"    out[{idx}] += "
        _emit_packed_accum_lines(W, prefix, terms)
    W("}")
    W("")

    # 4-lane outer iket-SIMD chunk helper.
    if use_ket_simd:
        W(f"static inline void eval_ket_simd_{tag}(")
        W("    const PhmdSimdPairD& kp,")
        W("    const PrimPairD* __restrict__ bra_prims, int n_bra_prim,")
        W("    double rij, double ikx, double ikz, double klx, double klz,")
        W("    double PQy_s, double PQy2_s,")
        W("    PhmdSimd* __restrict__ out_rep)")
        W("{")
        W("    (void)PQy_s;")
        W("    const PhmdSimd eta      = kp.zeta;")
        W("    const PhmdSimd inv_eta  = kp.inv_zeta;")
        W("    const PhmdSimd sigma_k  = 0.5 * inv_eta;")
        W("    const PhmdSimd w        = kp.exj_over_zeta;")
        W("    const PhmdSimd QCx      = w * klx;")
        W("    const PhmdSimd QCz      = w * klz;")
        W("    const PhmdSimd QDx      = QCx - klx;")
        W("    const PhmdSimd QDz      = QCz - klz;")
        W("    const PhmdSimd Qx       = ikx + QCx;")
        W("    const PhmdSimd Qz       = ikz + QCz;")
        W("    const PhmdSimd PQx      = -Qx;")
        W("    const PhmdSimd PQy      = phmd_broadcast(PQy_s);")
        W("    const PhmdSimd PQxy2    = PQx * PQx + PQy2_s;")
        W("    const PhmdSimd ket_pf   = kTwoPi52 * kp.scale_norm_over_zeta;")
        if hoisted:
            W(f"    PhmdSimd k[{len(hoisted)}];")
            for kt in hoisted:
                idx = ket_mono_indices[kt]
                expr = _ket_mono_build_expr_with(
                    kt, ket_mono_indices, lambda i: f"k[{i}]")
                W(f"    k[{idx}] = {expr};")
            k_arg = "k"
        else:
            k_arg = "nullptr"
        W(f"    PhmdSimd h[{n_acc}] = {{}};")
        W("    for (int ibra = 0; ibra < n_bra_prim; ++ibra) {")
        W("      const auto& bp        = bra_prims[ibra];")
        W("      const double zeta     = bp.zeta;")
        W("      const double inv_zeta = bp.inv_zeta;")
        W("      const double sigma_b  = 0.5 * inv_zeta;")
        W("      const double PAz      = bp.exj_over_zeta * rij;")
        W("      const double PBz      = PAz - rij;")
        W("      const PhmdSimd ze         = zeta + eta;")
        W("      const PhmdSimd inv_ze     = 1.0 / ze;")
        W("      const PhmdSimd rho        = (zeta * eta) * inv_ze;")
        W("      const PhmdSimd inv_sqrtze = phmd_sqrt(inv_ze);")
        W("      const PhmdSimd PQz        = PAz - Qz;")
        W("      const PhmdSimd T          = rho * (PQxy2 + PQz * PQz);")
        W(f"      PhmdSimd F[{L_total + 1}];")
        W(f"      boys_func_maybe_lr_phmd(T, rho, {L_total}, F);")
        W("      const PhmdSimd pf         = (ket_pf * bp.scale_norm_over_zeta) * inv_sqrtze;")
        if max_m >= 1:
            W(f"      PhmdSimd rF[{max_m + 1}];")
            W("      rF[0] = F[0];")
            W("      { const PhmdSimd n2r = -2.0 * rho; PhmdSimd fac = n2r;")
            W("        rF[1] = fac * F[1];")
            for m in range(2, max_m + 1):
                W(f"        fac *= n2r; rF[{m}] = fac * F[{m}];")
            W("      }")
        if max_j >= 2:
            W(f"      PhmdSimd pqzp[{max_j + 1}];")
            W("      pqzp[0] = phmd_broadcast(1.0); pqzp[1] = PQz;")
            for j in range(2, max_j + 1):
                W(f"      pqzp[{j}] = pqzp[{j-1}] * PQz;")
        if nontriv_bra:
            for bt in nontriv_bra:
                i = bra_mono_index[bt]
                W(f"      const double b{i} = {_bra_mono_cxx(bt)};")
        mj_scale_name = {(m, j): f"s{m}{j}" for (m, j) in mj_pairs}
        for (m, j) in mj_pairs:
            parts = ["pf"]
            parts.append("F[0]" if m == 0 else f"rF[{m}]")
            if j == 1:
                parts.append("PQz")
            elif j >= 2:
                parts.append(f"pqzp[{j}]")
            W(f"      const PhmdSimd {mj_scale_name[(m, j)]} = {' * '.join(parts)};")
        for key in acc_keys:
            m, j, bt = key
            scale = mj_scale_name[(m, j)]
            hi = acc_index[key]
            if not any(bt):
                W(f"      h[{hi}] += {scale};")
            else:
                W(f"      h[{hi}] += {scale} * b{bra_mono_index[bt]};")
        W("    }")
        W(f"    stage2_eri_{tag}<PhmdSimd, true>(h, {k_arg}, out_rep);")
        W("}")
        W("")

    # 4-lane inner ibra-SIMD step helper (for n_ket_prim == 1 / scalar ket tail).
    W(f"{bra_qual} void eval_bra_simd_step_{tag}(")
    W("    const PhmdSimdPairD& bp,")
    W("    double eta, double Qz, double PQxy2, double ket_pf, double rij,")
    W("    PhmdSimd* __restrict__ vh)")
    W("{")
    _emit_bra_simd_body_single(W, plan, indent="    ")
    W("}")
    W("")

    W(f"void {name}(")
    W("    const PrimPairD* bra_prims, int n_bra_prim,")
    W("    const PrimPairD* ket_prims, int n_ket_prim,")
    W("    const PhRotation& ph,")
    W("    double* __restrict__ result_rotated)")
    W("{")
    W(f"    for (int i = 0; i < {neri}; ++i) result_rotated[i] = 0.0;")
    W("")
    W("    const double rij  = ph.rij;")
    W("    const double ikx  = ph.xyzik[0];")
    W("    const double iky  = ph.xyzik[1];")
    W("    const double ikz  = ph.xyzik[2];")
    W("    const double klx  = ph.xzkl[0];")
    W("    const double klz  = ph.xzkl[1];")
    W("    const double PQy  = -iky;")
    W("    const double PQy2 = PQy * PQy;")
    W("")
    W("    int iket = 0;")
    if use_ket_simd:
        W("    if (n_ket_prim >= 2) {")
        W(f"      PhmdSimd v_out[{n_reps}] = {{}};")
        W("      for (; iket + 2 <= n_ket_prim; iket += 4) {")
        W("        const int rem = n_ket_prim - iket;")
        W(f"        eval_ket_simd_{tag}(")
        W("            rem >= 4 ? load_prim_pair_d_phmd4(ket_prims + iket)")
        W("                     : load_prim_pair_d_phmd_tail(ket_prims + iket, rem),")
        W("            bra_prims, n_bra_prim, rij, ikx, ikz, klx, klz, PQy, PQy2, v_out);")
        W("      }")
        if active_reps == list(range(n_reps)):
            W(f"      hsum_phmd_to_scalar_add(v_out, {n_reps}, nullptr, result_rotated);")
        else:
            rep_csv = ", ".join(str(r) for r in active_reps)
            W(f"      static constexpr int kRepMap[{n_reps}] = {{{rep_csv}}};")
            W(f"      hsum_phmd_to_scalar_add(v_out, {n_reps}, kRepMap, result_rotated);")
        W("    }")

    W("    for (; iket < n_ket_prim; ++iket) {")
    W("      const auto& kp        = ket_prims[iket];")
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
    W("      const double ket_pf   = kTwoPi52 * kp.scale_norm_over_zeta;")
    if hoisted:
        W(f"      double k[{len(hoisted)}];")
        for kt in hoisted:
            idx = ket_mono_indices[kt]
            expr = _ket_mono_build_expr_with(
                kt, ket_mono_indices, lambda i: f"k[{i}]")
            W(f"      k[{idx}] = {expr};")
        k_arg = "k"
    else:
        k_arg = "nullptr"

    W(f"      double h[{n_acc}] = {{}};")
    W("      int ibra = 0;")
    W("      if (n_bra_prim >= 2) {")
    W(f"        PhmdSimd vh[{n_acc}] = {{}};")
    W("        for (; ibra + 2 <= n_bra_prim; ibra += 4) {")
    W("          const int rem = n_bra_prim - ibra;")
    W(f"          eval_bra_simd_step_{tag}(")
    W("              rem >= 4 ? load_prim_pair_d_phmd4(bra_prims + ibra)")
    W("                       : load_prim_pair_d_phmd_tail(bra_prims + ibra, rem),")
    W("              eta, Qz, PQxy2, ket_pf, rij, vh);")
    W("        }")
    W(f"        hsum_phmd_to_scalar_add(vh, {n_acc}, nullptr, h);")
    W("      }")

    W("      for (; ibra < n_bra_prim; ++ibra) {")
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
    W("        const double T        = rho * (PQxy2 + PQz*PQz);")
    W(f"        double F[{L_total + 1}];")
    W(f"        boys_func_maybe_lr(T, rho, {L_total}, F);")
    W("        const double pf = ket_pf * bp.scale_norm_over_zeta * inv_sqrtze;")
    if max_m >= 1:
        W(f"        double rF[{max_m + 1}];")
        W("        rF[0] = F[0];")
        W("        { const double n2r = -2.0 * rho; double fac = n2r;")
        W("          rF[1] = fac * F[1];")
        for m in range(2, max_m + 1):
            W(f"          fac *= n2r; rF[{m}] = fac * F[{m}];")
        W("        }")
    if max_j >= 2:
        W(f"        double pqzp[{max_j + 1}];")
        W("        pqzp[0] = 1.0; pqzp[1] = PQz;")
        for j in range(2, max_j + 1):
            W(f"        pqzp[{j}] = pqzp[{j-1}] * PQz;")
    if nontriv_bra:
        for bt in nontriv_bra:
            i = bra_mono_index[bt]
            W(f"        const double b{i} = {_bra_mono_cxx(bt)};")
    mj_scale_name = {(m, j): f"s{m}{j}" for (m, j) in mj_pairs}
    for (m, j) in mj_pairs:
        parts = ["pf"]
        parts.append("F[0]" if m == 0 else f"rF[{m}]")
        if j == 1:
            parts.append("PQz")
        elif j >= 2:
            parts.append(f"pqzp[{j}]")
        W(f"        const double {mj_scale_name[(m, j)]} = {' * '.join(parts)};")
    for key in acc_keys:
        m, j, bt = key
        scale = mj_scale_name[(m, j)]
        hi = acc_index[key]
        if not any(bt):
            W(f"        h[{hi}] += {scale};")
        else:
            W(f"        h[{hi}] += {scale} * b{bra_mono_index[bt]};")
    W("      }  // bra")
    if use_ket_simd:
        W(f"      stage2_eri_{tag}<double, false>(h, {k_arg}, result_rotated);")
    else:
        W(f"      stage2_eri_{tag}(h, {k_arg}, result_rotated);")
    W("    }  // ket")

    copy_pairs = [(idx, rep) for idx, rep in sorted(representative_of.items())
                  if idx != rep]
    if copy_pairs:
        W("")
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
                               shift_on_bra=True, slot=None):
    """Emit a single AVX2-vectorized C++ kernel computing both quartets."""
    if slot is not None:
        ptag = f"{la1}{lb1}{lc1}{ld1}_s{slot}"
        name = f"compute_eri_pair_{ptag}_ph"
    else:
        ptag = f"{la1}{lb1}{lc1}{ld1}_{la2}{lb2}{lc2}{ld2}" + ("" if shift_on_bra else "_ket")
        name = f"compute_eri_pair_{ptag[:9]}_ph" + ("" if shift_on_bra else "_ket")

    plan1 = _build_ph_cse_plan(la1, lb1, lc1, ld1)
    plan2 = _build_ph_cse_plan(la2, lb2, lc2, ld2)
    L_total_max = max(plan1['L_total'], plan2['L_total'])
    max_m = max(plan1['max_m'], plan2['max_m'])
    max_j = max(plan1['max_j'], plan2['max_j'])
    n_acc1 = len(plan1['acc_keys'])
    n_acc2 = len(plan2['acc_keys'])

    union_bra_tuples = sorted(set(plan1['nontriv_bra']) | set(plan2['nontriv_bra']))
    union_bra_index = {bt: i for i, bt in enumerate(union_bra_tuples)}

    union_ket_tuples = sorted(set(plan1['hoisted']) | set(plan2['hoisted']),
                              key=lambda t: (sum(t), t))
    union_ket_index = {kt: i for i, kt in enumerate(union_ket_tuples)}

    rep_terms_1 = _collect_stage2_rep_terms(
        plan1, union_ket_index, lambda i: f"h1[{i}]", lambda i: f"k[{i}]")
    rep_terms_2 = _collect_stage2_rep_terms(
        plan2, union_ket_index, lambda i: f"h2[{i}]", lambda i: f"k[{i}]")
    active_reps_1 = [idx for idx, _ in rep_terms_1]
    active_reps_2 = [idx for idx, _ in rep_terms_2]
    n_reps_1 = len(active_reps_1)
    n_reps_2 = len(active_reps_2)
    use_ket_simd = (n_reps_1 > 0 and n_reps_2 > 0 and (n_reps_1 + n_reps_2) <= 220)
    pair_s2_qual = "static inline" if (n_reps_1 + n_reps_2) <= 128 else "static"
    pair_bra_qual = "static inline" if (n_acc1 + n_acc2) <= 64 else "static"

    lines = []
    W = lines.append

    W(f"// Batched ({la1}{lb1}|{lc1}{ld1}) + ({la2}{lb2}|{lc2}{ld2}) PH+MD kernel (AVX2 SIMD).")
    W(f"//   {plan1['neri']} + {plan2['neri']} integrals; shared Boys depth "
      f"L_total={L_total_max}.")
    W(f"//   {n_acc1} + {n_acc2} accumulators.")

    if use_ket_simd:
        W("template <typename Real, bool CompactOut>")
        W(f"{pair_s2_qual} void stage2_pair_{ptag}(")
        W("    const Real* __restrict__ h1, const Real* __restrict__ h2,")
        W("    const Real* __restrict__ k,")
        W("    Real* __restrict__ out1, Real* __restrict__ out2)")
    else:
        W(f"{pair_s2_qual} void stage2_pair_{ptag}(")
        W("    const double* __restrict__ h1, const double* __restrict__ h2,")
        W("    const double* __restrict__ k,")
        W("    double* __restrict__ out1, double* __restrict__ out2)")
    W("{")
    W("    (void)h1; (void)h2; (void)k; (void)out1; (void)out2;")
    for r_slot, (idx, terms) in enumerate(rep_terms_1):
        prefix = f"    out1[CompactOut ? {r_slot} : {idx}] += " if use_ket_simd else f"    out1[{idx}] += "
        _emit_packed_accum_lines(W, prefix, terms)
    for r_slot, (idx, terms) in enumerate(rep_terms_2):
        prefix = f"    out2[CompactOut ? {r_slot} : {idx}] += " if use_ket_simd else f"    out2[{idx}] += "
        _emit_packed_accum_lines(W, prefix, terms)
    W("}")
    W("")

    mj_scale_name_1 = {(m, j): f"s1_{m}{j}" for (m, j) in plan1['mj_pairs']}
    mj_scale_name_2 = {(m, j): f"s2_{m}{j}" for (m, j) in plan2['mj_pairs']}

    if use_ket_simd:
        W(f"static inline void eval_ket_simd_pair_{ptag}(")
        if shift_on_bra:
            W("    const PhmdSimdPairD& kp,")
            W("    const PrimPairD* __restrict__ bra_prims_1,")
            W("    const PrimPairD* __restrict__ bra_prims_2, int n_bra_prim,")
        else:
            W("    const PhmdSimdPairD& kp, PhmdSimd ket_sn2,")
            W("    const PrimPairD* __restrict__ bra_prims, int n_bra_prim,")
        W("    double rij, double ikx, double ikz, double klx, double klz,")
        W("    double PQy_s, double PQy2_s,")
        W("    PhmdSimd* __restrict__ out1, PhmdSimd* __restrict__ out2)")
        W("{")
        W("    (void)PQy_s;")
        W("    const PhmdSimd eta     = kp.zeta;")
        W("    const PhmdSimd inv_eta = kp.inv_zeta;")
        W("    const PhmdSimd sigma_k = 0.5 * inv_eta;")
        W("    const PhmdSimd w       = kp.exj_over_zeta;")
        W("    const PhmdSimd QCx     = w * klx;")
        W("    const PhmdSimd QCz     = w * klz;")
        W("    const PhmdSimd QDx     = QCx - klx;")
        W("    const PhmdSimd QDz     = QCz - klz;")
        W("    const PhmdSimd Qx      = ikx + QCx;")
        W("    const PhmdSimd Qz      = ikz + QCz;")
        W("    const PhmdSimd PQx     = -Qx;")
        W("    const PhmdSimd PQy     = phmd_broadcast(PQy_s);")
        W("    const PhmdSimd PQxy2   = PQx * PQx + PQy2_s;")
        if shift_on_bra:
            W("    const PhmdSimd ket_pf   = kTwoPi52 * kp.scale_norm_over_zeta;")
        else:
            W("    const PhmdSimd ket_pf_1 = kTwoPi52 * kp.scale_norm_over_zeta;")
            W("    const PhmdSimd ket_pf_2 = kTwoPi52 * ket_sn2;")
        if union_ket_tuples:
            W(f"    PhmdSimd k[{len(union_ket_tuples)}];")
            for kt in union_ket_tuples:
                idx = union_ket_index[kt]
                expr = _ket_mono_build_expr_with(kt, union_ket_index, lambda i: f"k[{i}]")
                W(f"    k[{idx}] = {expr};")
            k_arg = "k"
        else:
            k_arg = "nullptr"
        W(f"    PhmdSimd h1[{n_acc1}] = {{}};")
        W(f"    PhmdSimd h2[{n_acc2}] = {{}};")
        W("    for (int ibra = 0; ibra < n_bra_prim; ++ibra) {")
        W("      const auto& bp        = " + ("bra_prims_1[ibra];" if shift_on_bra else "bra_prims[ibra];"))
        W("      const double zeta     = bp.zeta;")
        W("      const double inv_zeta = bp.inv_zeta;")
        W("      const double sigma_b  = 0.5 * inv_zeta;")
        W("      const double PAz      = bp.exj_over_zeta * rij;")
        W("      const double PBz      = PAz - rij;")
        W("      const PhmdSimd ze         = zeta + eta;")
        W("      const PhmdSimd inv_ze     = 1.0 / ze;")
        W("      const PhmdSimd rho        = (zeta * eta) * inv_ze;")
        W("      const PhmdSimd inv_sqrtze = phmd_sqrt(inv_ze);")
        W("      const PhmdSimd PQz        = PAz - Qz;")
        W("      const PhmdSimd T          = rho * (PQxy2 + PQz * PQz);")
        W(f"      PhmdSimd F[{L_total_max + 1}];")
        W(f"      boys_func_maybe_lr_phmd(T, rho, {L_total_max}, F);")
        if shift_on_bra:
            W("      const PhmdSimd pf_1 = (ket_pf * bra_prims_1[ibra].scale_norm_over_zeta) * inv_sqrtze;")
            W("      const PhmdSimd pf_2 = (ket_pf * bra_prims_2[ibra].scale_norm_over_zeta) * inv_sqrtze;")
        else:
            W("      const PhmdSimd pf_1 = (ket_pf_1 * bp.scale_norm_over_zeta) * inv_sqrtze;")
            W("      const PhmdSimd pf_2 = (ket_pf_2 * bp.scale_norm_over_zeta) * inv_sqrtze;")
        if max_m >= 1:
            W(f"      PhmdSimd rF[{max_m + 1}];")
            W("      rF[0] = F[0];")
            W("      { const PhmdSimd n2r = -2.0 * rho; PhmdSimd fac = n2r;")
            W("        rF[1] = fac * F[1];")
            for m in range(2, max_m + 1):
                W(f"        fac *= n2r; rF[{m}] = fac * F[{m}];")
            W("      }")
        if max_j >= 2:
            W(f"      PhmdSimd pqzp[{max_j + 1}];")
            W("      pqzp[0] = phmd_broadcast(1.0); pqzp[1] = PQz;")
            for j in range(2, max_j + 1):
                W(f"      pqzp[{j}] = pqzp[{j-1}] * PQz;")
        for bt in union_bra_tuples:
            i = union_bra_index[bt]
            W(f"      const double b{i} = {_bra_mono_cxx(bt)};")
        for (m, j) in plan1['mj_pairs']:
            parts = ["pf_1", "F[0]" if m == 0 else f"rF[{m}]"]
            if j == 1: parts.append("PQz")
            elif j >= 2: parts.append(f"pqzp[{j}]")
            W(f"      const PhmdSimd {mj_scale_name_1[(m, j)]} = {' * '.join(parts)};")
        for (m, j) in plan2['mj_pairs']:
            parts = ["pf_2", "F[0]" if m == 0 else f"rF[{m}]"]
            if j == 1: parts.append("PQz")
            elif j >= 2: parts.append(f"pqzp[{j}]")
            W(f"      const PhmdSimd {mj_scale_name_2[(m, j)]} = {' * '.join(parts)};")
        for key in plan1['acc_keys']:
            m, j, bt = key
            sc = mj_scale_name_1[(m, j)]
            hi = plan1['acc_index'][key]
            W(f"      h1[{hi}] += {sc};" if not any(bt) else f"      h1[{hi}] += {sc} * b{union_bra_index[bt]};")
        for key in plan2['acc_keys']:
            m, j, bt = key
            sc = mj_scale_name_2[(m, j)]
            hi = plan2['acc_index'][key]
            W(f"      h2[{hi}] += {sc};" if not any(bt) else f"      h2[{hi}] += {sc} * b{union_bra_index[bt]};")
        W("    }")
        W(f"    stage2_pair_{ptag}<PhmdSimd, true>(h1, h2, {k_arg}, out1, out2);")
        W("}")
        W("")

    # 4-lane inner ibra-SIMD step helper for pair kernels.
    W(f"{pair_bra_qual} void eval_bra_simd_pair_{ptag}(")
    if shift_on_bra:
        W("    const PhmdSimdPairD& bp, PhmdSimd bra_sn2,")
        W("    double eta, double Qz, double PQxy2, double ket_pf, double rij,")
    else:
        W("    const PhmdSimdPairD& bp,")
        W("    double eta, double Qz, double PQxy2, double ket_pf_1, double ket_pf_2, double rij,")
    W("    PhmdSimd* __restrict__ vh1, PhmdSimd* __restrict__ vh2)")
    W("{")
    W("    const PhmdSimd zeta       = bp.zeta;")
    W("    const PhmdSimd inv_zeta   = bp.inv_zeta;")
    W("    const PhmdSimd sigma_b    = 0.5 * inv_zeta;")
    W("    const PhmdSimd PAz        = bp.exj_over_zeta * rij;")
    W("    const PhmdSimd PBz        = PAz - rij;")
    W("    const PhmdSimd ze         = zeta + eta;")
    W("    const PhmdSimd inv_ze     = 1.0 / ze;")
    W("    const PhmdSimd rho        = (zeta * eta) * inv_ze;")
    W("    const PhmdSimd inv_sqrtze = phmd_sqrt(inv_ze);")
    W("    const PhmdSimd PQz        = PAz - Qz;")
    W("    const PhmdSimd T          = rho * (PQxy2 + PQz * PQz);")
    W(f"    PhmdSimd F[{L_total_max + 1}];")
    W(f"    boys_func_maybe_lr_phmd(T, rho, {L_total_max}, F);")
    if shift_on_bra:
        W("    const PhmdSimd pf_1 = (ket_pf * bp.scale_norm_over_zeta) * inv_sqrtze;")
        W("    const PhmdSimd pf_2 = (ket_pf * bra_sn2) * inv_sqrtze;")
    else:
        W("    const PhmdSimd pf_1 = (ket_pf_1 * bp.scale_norm_over_zeta) * inv_sqrtze;")
        W("    const PhmdSimd pf_2 = (ket_pf_2 * bp.scale_norm_over_zeta) * inv_sqrtze;")
    if max_m >= 1:
        W(f"    PhmdSimd rF[{max_m + 1}];")
        W("    rF[0] = F[0];")
        W("    { const PhmdSimd n2r = -2.0 * rho; PhmdSimd fac = n2r;")
        W("      rF[1] = fac * F[1];")
        for m in range(2, max_m + 1):
            W(f"      fac *= n2r; rF[{m}] = fac * F[{m}];")
        W("    }")
    if max_j >= 2:
        W(f"    PhmdSimd pqzp[{max_j + 1}];")
        W("    pqzp[0] = phmd_broadcast(1.0); pqzp[1] = PQz;")
        for j in range(2, max_j + 1):
            W(f"    pqzp[{j}] = pqzp[{j-1}] * PQz;")
    for bt in union_bra_tuples:
        i = union_bra_index[bt]
        W(f"    const PhmdSimd b{i} = {_bra_mono_cxx(bt)};")
    for (m, j) in plan1['mj_pairs']:
        parts = ["pf_1", "F[0]" if m == 0 else f"rF[{m}]"]
        if j == 1: parts.append("PQz")
        elif j >= 2: parts.append(f"pqzp[{j}]")
        W(f"    const PhmdSimd {mj_scale_name_1[(m, j)]} = {' * '.join(parts)};")
    for (m, j) in plan2['mj_pairs']:
        parts = ["pf_2", "F[0]" if m == 0 else f"rF[{m}]"]
        if j == 1: parts.append("PQz")
        elif j >= 2: parts.append(f"pqzp[{j}]")
        W(f"    const PhmdSimd {mj_scale_name_2[(m, j)]} = {' * '.join(parts)};")
    for key in plan1['acc_keys']:
        m, j, bt = key
        sc = mj_scale_name_1[(m, j)]
        hi = plan1['acc_index'][key]
        W(f"    vh1[{hi}] += {sc};" if not any(bt) else f"    vh1[{hi}] += {sc} * b{union_bra_index[bt]};")
    for key in plan2['acc_keys']:
        m, j, bt = key
        sc = mj_scale_name_2[(m, j)]
        hi = plan2['acc_index'][key]
        W(f"    vh2[{hi}] += {sc};" if not any(bt) else f"    vh2[{hi}] += {sc} * b{union_bra_index[bt]};")
    W("}")
    W("")

    W(f"void {name}(")
    if shift_on_bra:
        W("    const PrimPairD* bra_prims_1, const PrimPairD* bra_prims_2, int n_bra_prim,")
        W("    const PrimPairD* ket_prims, int n_ket_prim,")
    else:
        W("    const PrimPairD* bra_prims, int n_bra_prim,")
        W("    const PrimPairD* ket_prims_1, const PrimPairD* ket_prims_2, int n_ket_prim,")
    W("    const PhRotation& ph,")
    W("    double* __restrict__ result_rotated_1,")
    W("    double* __restrict__ result_rotated_2)")
    W("{")
    W(f"    for (int i = 0; i < {plan1['neri']}; ++i) result_rotated_1[i] = 0.0;")
    W(f"    for (int i = 0; i < {plan2['neri']}; ++i) result_rotated_2[i] = 0.0;")
    W("")
    W("    const double rij  = ph.rij;")
    W("    const double ikx  = ph.xyzik[0];")
    W("    const double iky  = ph.xyzik[1];")
    W("    const double ikz  = ph.xyzik[2];")
    W("    const double klx  = ph.xzkl[0];")
    W("    const double klz  = ph.xzkl[1];")
    W("    const double PQy  = -iky;")
    W("    const double PQy2 = PQy * PQy;")
    W("")

    W("    int iket = 0;")
    if use_ket_simd:
        W("    if (n_ket_prim >= 2) {")
        W(f"      PhmdSimd v_out1[{n_reps_1}] = {{}};")
        W(f"      PhmdSimd v_out2[{n_reps_2}] = {{}};")
        W("      for (; iket + 2 <= n_ket_prim; iket += 4) {")
        W("        const int rem = n_ket_prim - iket;")
        if shift_on_bra:
            W(f"        eval_ket_simd_pair_{ptag}(")
            W("            rem >= 4 ? load_prim_pair_d_phmd4(ket_prims + iket)")
            W("                     : load_prim_pair_d_phmd_tail(ket_prims + iket, rem),")
            W("            bra_prims_1, bra_prims_2, n_bra_prim, rij, ikx, ikz, klx, klz, PQy, PQy2, v_out1, v_out2);")
        else:
            W(f"        eval_ket_simd_pair_{ptag}(")
            W("            rem >= 4 ? load_prim_pair_d_phmd4(ket_prims_1 + iket)")
            W("                     : load_prim_pair_d_phmd_tail(ket_prims_1 + iket, rem),")
            W("            rem >= 4 ? load_scale_norm_phmd4(ket_prims_2 + iket)")
            W("                     : load_scale_norm_phmd_tail(ket_prims_2 + iket, rem),")
            W("            bra_prims, n_bra_prim, rij, ikx, ikz, klx, klz, PQy, PQy2, v_out1, v_out2);")
        W("      }")
        if active_reps_1 == list(range(n_reps_1)):
            W(f"      hsum_phmd_to_scalar_add(v_out1, {n_reps_1}, nullptr, result_rotated_1);")
        else:
            csv1 = ", ".join(str(r) for r in active_reps_1)
            W(f"      static constexpr int kRepMap1[{n_reps_1}] = {{{csv1}}};")
            W(f"      hsum_phmd_to_scalar_add(v_out1, {n_reps_1}, kRepMap1, result_rotated_1);")
        if active_reps_2 == list(range(n_reps_2)):
            W(f"      hsum_phmd_to_scalar_add(v_out2, {n_reps_2}, nullptr, result_rotated_2);")
        else:
            csv2 = ", ".join(str(r) for r in active_reps_2)
            W(f"      static constexpr int kRepMap2[{n_reps_2}] = {{{csv2}}};")
            W(f"      hsum_phmd_to_scalar_add(v_out2, {n_reps_2}, kRepMap2, result_rotated_2);")
        W("    }")

    W("    for (; iket < n_ket_prim; ++iket) {")
    W("      const auto& kp        = " + ("ket_prims[iket];" if shift_on_bra else "ket_prims_1[iket];"))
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
        W("      const double ket_pf_1 = kTwoPi52 * ket_prims_1[iket].scale_norm_over_zeta;")
        W("      const double ket_pf_2 = kTwoPi52 * ket_prims_2[iket].scale_norm_over_zeta;")

    if union_ket_tuples:
        W(f"      double k[{len(union_ket_tuples)}];")
        for kt in union_ket_tuples:
            idx = union_ket_index[kt]
            expr = _ket_mono_build_expr_with(kt, union_ket_index, lambda i: f"k[{i}]")
            W(f"      k[{idx}] = {expr};")
        k_arg = "k"
    else:
        k_arg = "nullptr"

    W(f"      double h1[{n_acc1}] = {{}};")
    W(f"      double h2[{n_acc2}] = {{}};")
    W("      int ibra = 0;")
    W("      if (n_bra_prim >= 2) {")
    W(f"        PhmdSimd vh1[{n_acc1}] = {{}};")
    W(f"        PhmdSimd vh2[{n_acc2}] = {{}};")
    W("        for (; ibra + 2 <= n_bra_prim; ibra += 4) {")
    W("          const int rem = n_bra_prim - ibra;")
    if shift_on_bra:
        W(f"          eval_bra_simd_pair_{ptag}(")
        W("              rem >= 4 ? load_prim_pair_d_phmd4(bra_prims_1 + ibra)")
        W("                       : load_prim_pair_d_phmd_tail(bra_prims_1 + ibra, rem),")
        W("              rem >= 4 ? load_scale_norm_phmd4(bra_prims_2 + ibra)")
        W("                       : load_scale_norm_phmd_tail(bra_prims_2 + ibra, rem),")
        W("              eta, Qz, PQxy2, ket_pf, rij, vh1, vh2);")
    else:
        W(f"          eval_bra_simd_pair_{ptag}(")
        W("              rem >= 4 ? load_prim_pair_d_phmd4(bra_prims + ibra)")
        W("                       : load_prim_pair_d_phmd_tail(bra_prims + ibra, rem),")
        W("              eta, Qz, PQxy2, ket_pf_1, ket_pf_2, rij, vh1, vh2);")
    W("        }")
    W(f"        hsum_phmd_to_scalar_add(vh1, {n_acc1}, nullptr, h1);")
    W(f"        hsum_phmd_to_scalar_add(vh2, {n_acc2}, nullptr, h2);")
    W("      }")

    W("      for (; ibra < n_bra_prim; ++ibra) {")
    W("        const auto& bp        = " + ("bra_prims_1[ibra];" if shift_on_bra else "bra_prims[ibra];"))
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
    W("        const double T        = rho * (PQxy2 + PQz*PQz);")
    W(f"        double F[{L_total_max + 1}];")
    W(f"        boys_func_maybe_lr(T, rho, {L_total_max}, F);")
    if shift_on_bra:
        W("        const double pf_1 = ket_pf * bra_prims_1[ibra].scale_norm_over_zeta * inv_sqrtze;")
        W("        const double pf_2 = ket_pf * bra_prims_2[ibra].scale_norm_over_zeta * inv_sqrtze;")
    else:
        W("        const double pf_1 = ket_pf_1 * bp.scale_norm_over_zeta * inv_sqrtze;")
        W("        const double pf_2 = ket_pf_2 * bp.scale_norm_over_zeta * inv_sqrtze;")
    if max_m >= 1:
        W(f"        double rF[{max_m + 1}];")
        W("        rF[0] = F[0];")
        W("        { const double n2r = -2.0 * rho; double fac = n2r;")
        W("          rF[1] = fac * F[1];")
        for m in range(2, max_m + 1):
            W(f"          fac *= n2r; rF[{m}] = fac * F[{m}];")
        W("        }")
    if max_j >= 2:
        W(f"        double pqzp[{max_j + 1}];")
        W("        pqzp[0] = 1.0; pqzp[1] = PQz;")
        for j in range(2, max_j + 1):
            W(f"        pqzp[{j}] = pqzp[{j-1}] * PQz;")
    for bt in union_bra_tuples:
        i = union_bra_index[bt]
        W(f"        const double b{i} = {_bra_mono_cxx(bt)};")
    for (m, j) in plan1['mj_pairs']:
        parts = ["pf_1", "F[0]" if m == 0 else f"rF[{m}]"]
        if j == 1: parts.append("PQz")
        elif j >= 2: parts.append(f"pqzp[{j}]")
        W(f"        const double {mj_scale_name_1[(m, j)]} = {' * '.join(parts)};")
    for (m, j) in plan2['mj_pairs']:
        parts = ["pf_2", "F[0]" if m == 0 else f"rF[{m}]"]
        if j == 1: parts.append("PQz")
        elif j >= 2: parts.append(f"pqzp[{j}]")
        W(f"        const double {mj_scale_name_2[(m, j)]} = {' * '.join(parts)};")
    for key in plan1['acc_keys']:
        m, j, bt = key
        sc = mj_scale_name_1[(m, j)]
        hi = plan1['acc_index'][key]
        W(f"        h1[{hi}] += {sc};" if not any(bt) else f"        h1[{hi}] += {sc} * b{union_bra_index[bt]};")
    for key in plan2['acc_keys']:
        m, j, bt = key
        sc = mj_scale_name_2[(m, j)]
        hi = plan2['acc_index'][key]
        W(f"        h2[{hi}] += {sc};" if not any(bt) else f"        h2[{hi}] += {sc} * b{union_bra_index[bt]};")
    W("      }  // bra")

    if use_ket_simd:
        W(f"      stage2_pair_{ptag}<double, false>(h1, h2, {k_arg}, result_rotated_1, result_rotated_2);")
    else:
        W(f"      stage2_pair_{ptag}(h1, h2, {k_arg}, result_rotated_1, result_rotated_2);")
    W("    }  // ket")

    copy1 = [(idx, rep) for idx, rep in sorted(plan1['representative_of'].items()) if idx != rep]
    if copy1:
        W("")
        for idx, rep in copy1:
            W(f"    result_rotated_1[{idx}] = result_rotated_1[{rep}];")
    copy2 = [(idx, rep) for idx, rep in sorted(plan2['representative_of'].items()) if idx != rep]
    if copy2:
        W("")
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

    tag = f"{la}{lb}{lc}{ld}"
    n_acc = len(acc_keys)
    W(f"static void eval_bra_simd_step_{tag}_split(")
    W("    const PhmdSimdPairD& bp,")
    W("    double eta, double Qz, double PQxy2, double ket_pf, double rij,")
    W("    PhmdSimd* __restrict__ vh)")
    W("{")
    _emit_bra_simd_body_single(W, plan, indent="    ")
    W("}")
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
    W("      int ibra = 0;")
    W("      if (n_bra_prim >= 2) {")
    W(f"        PhmdSimd vh[{n_acc}] = {{}};")
    W("        for (; ibra + 2 <= n_bra_prim; ibra += 4) {")
    W("          const int rem = n_bra_prim - ibra;")
    W(f"          eval_bra_simd_step_{tag}_split(")
    W("              rem >= 4 ? load_prim_pair_d_phmd4(bra_prims + ibra)")
    W("                       : load_prim_pair_d_phmd_tail(bra_prims + ibra, rem),")
    W("              eta, Qz, PQxy2, ket_pf, rij, vh);")
    W("        }")
    W(f"        hsum_phmd_to_scalar_add(vh, {n_acc}, nullptr, h);")
    W("      }")
    W("")
    W("      for (; ibra < n_bra_prim; ++ibra) {")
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


def build_pair_dedup_list():
    """Return all symmetry-deduplicated (t1, slot, t2) PH+MD derivative pairs
    for canonical t1 with L_total <= 8.

    Matches the symmetry deduplication in compute_phmd_raised_lowered:
      * slot >= 2 with (la == lc and lb == ld): mapped to slot - 2 by bra<->ket swap
      * slot == 1 with la == lb: mapped to slot 0 by A<->B swap
      * slot == 3 with lc == ld: mapped to slot 2 by C<->D swap
    """
    can_types = sorted([t for t in (ALL_TYPES + F_TYPES) if sum(t) <= 8],
                       key=lambda x: (sum(x), x))
    out = []
    for t1 in can_types:
        la, lb, lc, ld = t1
        for slot in range(4):
            if t1[slot] < 2:
                continue
            if slot >= 2 and la == lc and lb == ld:
                continue
            if slot == 1 and la == lb:
                continue
            if slot == 3 and lc == ld:
                continue
            t2 = list(t1)
            t2[slot] -= 2
            out.append((t1, slot, tuple(t2)))
    return out


def gen_pair_dispatch_header():
    """Emit src/engine/generated/phmd_pair_dispatch.inc (included inside
    namespace gtoint::engine of md_eri_simd.hpp)."""
    pairs = build_pair_dedup_list()
    lines = []
    W = lines.append
    W("// SPDX-License-Identifier: Apache-2.0")
    W("")
    W("// Auto-generated PH+MD batched (raised+lowered) pair declarations and")
    W("// unified dispatcher (generated by tools/gen_eri_kernels.py).")
    W("")
    for t1, slot, _ in pairs:
        tag = f"{t1[0]}{t1[1]}{t1[2]}{t1[3]}_s{slot}"
        if slot < 2:
            W(f"void compute_eri_pair_{tag}_ph("
              "const PrimPairD*, const PrimPairD*, int, "
              "const PrimPairD*, int, const PhRotation&, double*, double*);")
        else:
            W(f"void compute_eri_pair_{tag}_ph("
              "const PrimPairD*, int, "
              "const PrimPairD*, const PrimPairD*, int, const PhRotation&, double*, double*);")
    W("")
    W("inline constexpr int phmd_pair_key(int la1, int lb1, int lc1, int ld1, int slot) noexcept")
    W("{")
    W("    return ((((la1 * 4 + lb1) * 4 + lc1) * 4 + ld1) * 4) + slot;")
    W("}")
    W("")
    W("inline bool phmd_has_pair_kernel(int la1, int lb1, int lc1, int ld1, int slot) noexcept")
    W("{")
    W("    if ((la1 | lb1 | lc1 | ld1 | slot) < 0 ||")
    W("        la1 > 3 || lb1 > 3 || lc1 > 3 || ld1 > 3 || slot > 3) {")
    W("        return false;")
    W("    }")
    W("    switch (phmd_pair_key(la1, lb1, lc1, ld1, slot)) {")
    keys = [((((t1[0] * 4 + t1[1]) * 4 + t1[2]) * 4 + t1[3]) * 4 + slot)
            for t1, slot, _ in pairs]
    for i in range(0, len(keys), 8):
        chunk = " ".join(f"case {k}:" for k in keys[i:i + 8])
        W(f"      {chunk}")
    W("        return true;")
    W("      default:")
    W("        return false;")
    W("    }")
    W("}")
    W("")
    W("inline void dispatch_kernel_d_ph_pair(")
    W("    const PrimPairD* shifted1, const PrimPairD* shifted2, int n_shifted,")
    W("    const PrimPairD* other, int n_other,")
    W("    int la1, int lb1, int lc1, int ld1, int slot,")
    W("    const PhRotation& ph,")
    W("    double* out_raised, double* out_lowered)")
    W("{")
    W("    switch (phmd_pair_key(la1, lb1, lc1, ld1, slot)) {")
    for t1, slot, _ in pairs:
        k = ((((t1[0] * 4 + t1[1]) * 4 + t1[2]) * 4 + t1[3]) * 4 + slot)
        fn = f"compute_eri_pair_{t1[0]}{t1[1]}{t1[2]}{t1[3]}_s{slot}_ph"
        if slot < 2:
            W(f"      case {k}: {fn}(shifted1, shifted2, n_shifted, other, n_other, ph, out_raised, out_lowered); break;")
        else:
            W(f"      case {k}: {fn}(other, n_other, shifted1, shifted2, n_shifted, ph, out_raised, out_lowered); break;")
    W("      default: break;")
    W("    }")
    W("}")
    W("")
    return "\n".join(lines)


def gen_pair_shard_files(out_dir, n_shards=16):
    """Write phmd_pair_dispatch.inc and n_shards balanced translation units
    md_d_kern_ph_pairs_00.cpp .. md_d_kern_ph_pairs_<N-1>.cpp."""
    os.makedirs(out_dir, exist_ok=True)
    written = []

    inc_path = os.path.join(out_dir, "phmd_pair_dispatch.inc")
    with open(inc_path, "w", encoding="utf-8") as f:
        f.write(gen_pair_dispatch_header())
    written.append(inc_path)

    pairs = build_pair_dedup_list()
    rendered = []
    for t1, slot, t2 in pairs:
        code = gen_kernel_ph_pair_batched(*t1, *t2, shift_on_bra=(slot < 2), slot=slot)
        rendered.append((code.count("\n") + 1, code))

    rem_lines = sum(nl for nl, _ in rendered)
    idx = 0
    n_items = len(rendered)
    for shard in range(n_shards):
        rem_shards = n_shards - shard
        target = rem_lines / rem_shards if rem_shards > 0 else rem_lines
        max_take = n_items - (rem_shards - 1)
        body = [gen_ph_header()]
        cur_lines = 0
        while idx < max_take:
            nl, code = rendered[idx]
            if cur_lines > 0 and rem_shards > 1 and (cur_lines + nl > target * 1.15):
                break
            body.append(code)
            body.append("")
            cur_lines += nl
            rem_lines -= nl
            idx += 1
        shard_path = os.path.join(out_dir, f"md_d_kern_ph_pairs_{shard:02d}.cpp")
        with open(shard_path, "w", encoding="utf-8") as f:
            f.write(wrap_translation_unit("\n".join(body)))
        written.append(shard_path)
    return written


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

    elif mode == "pair_dispatch_header":
        sys.stdout.write(gen_pair_dispatch_header())

    elif mode == "d_kern_ph_pairs_split":
        out_dir = sys.argv[2] if len(sys.argv) > 2 else "."
        n_shards = int(sys.argv[3]) if len(sys.argv) > 3 else 16
        for path in gen_pair_shard_files(out_dir, n_shards):
            print(path)

    elif mode == "d_kern_ph_pairs":
        # Emit all deduplicated batched pair kernels into stdout.
        print(gen_ph_header())
        for t1, slot, t2 in build_pair_dedup_list():
            print(gen_kernel_ph_pair_batched(
                *t1, *t2, shift_on_bra=(slot < 2), slot=slot))
            print("")

    else:
        print(f"Unknown mode: {mode}", file=sys.stderr)
        print("Usage: gen_eri_kernels.py "
              "[d_kern_ph_L<N>|f_kern_ph_L<N>|f_kern_ph_L8_hot|d_kern_ph_pairs"
              "|d_kern_ph_pairs_split [out_dir] [n_shards]|pair_dispatch_header"
              "|pair_<la1><lb1><lc1><ld1>_<la2><lb2><lc2><ld2>[_ket]"
              "|quartet_<la><lb><lc><ld>|quartet_<la><lb><lc><ld>_split [out_dir] [block_size]]",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    import contextlib
    import io

    mode = sys.argv[1] if len(sys.argv) > 1 else "d_kern_ph_L2"
    if (mode.startswith("quartet_") and mode.endswith("_split")) or mode in (
        "d_kern_ph_pairs_split", "pair_dispatch_header"
    ):
        _emit(mode)
    else:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _emit(mode)
        sys.stdout.write(wrap_translation_unit(buf.getvalue()))
