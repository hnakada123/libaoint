# SPDX-License-Identifier: Apache-2.0
"""Unified, sign-aware C++ emitter for PH+MD ERI kernels.

Consolidates all Stage-1 (bra/ket geometry, Boys, accumulators) and Stage-2
(plain, BM-CSE, Estrin, TN-UV-Hybrid, pair-batched, and split-driver) emitters
into shared typed builders:
  * Sign-aware linear and Estrin binary-tree rendering (zero `+ -`, `* -`, or
    `+= -` anywhere in generated C++).
  * Exact liveness-driven Stage-1 emission (zero regex local pruning or dead
    `(void)` hacks).
  * Consistent `<= 512`-statement automatic chunking for BM prep, TN-UV `U`/`V`,
    large ket-monomial DAGs, and Stage-2 blocks.
"""

from __future__ import annotations

import concurrent.futures
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from codegen_common import wrap_translation_unit

from .algebra import BRA_ATOM_NAMES, KET_ATOM_NAMES, build_cse_plan
from .ir import (
    AssignDef,
    BmStage2PairPlan,
    BmStage2SinglePlan,
    KetDagOp,
    LinComb,
    OutputAccum,
    ProdTerm,
    TnUvPlan,
)
from .manifest import (
    build_pair_dedup_list,
    gen_coplanar_dispatch_header,
    gen_pair_dispatch_header,
)
from .optimize import (
    build_ket_monomial_dag,
    build_stage2_pair_plan,
    build_stage2_single_plan,
    build_tn_uv_hybrid_plan,
    extract_ir_var_masks,
    maybe_reorder_tsp,
    partition_tour_dp_affinity,
    solve_tsp_greedy_2opt,
)


# ---- Sign-Aware Expression Formatting --------------------------------------

def _strip_outer_parens(expr: str) -> str:
    if not (expr.startswith("(") and expr.endswith(")")):
        return expr
    depth = 0
    for idx, ch in enumerate(expr):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and idx + 1 < len(expr):
                return expr
    return expr[1:-1]


def _estrin_reduce(signed_terms: list[tuple[int, str]]) -> tuple[int, str]:
    """Reduce `[(sign, mag_expr), ...]` into a balanced binary tree `(root_sign, mag_expr)`."""
    if not signed_terms:
        return 1, "0.0"
    lvl = list(signed_terms)
    while len(lvl) > 1:
        nxt: list[tuple[int, str]] = []
        for i in range(0, len(lvl), 2):
            if i + 1 < len(lvl):
                (s1, e1), (s2, e2) = lvl[i], lvl[i + 1]
                if s1 > 0 and s2 > 0:
                    nxt.append((1, f"({e1} + {e2})"))
                elif s1 > 0 and s2 < 0:
                    nxt.append((1, f"({e1} - {e2})"))
                elif s1 < 0 and s2 > 0:
                    nxt.append((1, f"({e2} - {e1})"))
                else:
                    nxt.append((-1, f"({e1} + {e2})"))
            else:
                nxt.append(lvl[i])
        lvl = nxt
    return lvl[0]


def fmt_signed_sum(signed_terms: list[tuple[int, str]], use_estrin: bool) -> str:
    """Render `[(sign, mag_expr), ...]` with clean `+`/`-` operators (zero `+ -`)."""
    if not signed_terms:
        return "0.0"
    if use_estrin:
        s_root, e_root = _estrin_reduce(signed_terms)
        if s_root > 0:
            return _strip_outer_parens(e_root)
        return f"-{e_root}"
    s0, e0 = signed_terms[0]
    parts = [e0 if s0 > 0 else f"-{e0}"]
    for s, e in signed_terms[1:]:
        parts.append(f" + {e}" if s > 0 else f" - {e}")
    return "".join(parts)


def fmt_lincomb(lc: LinComb, use_estrin: bool = False) -> str:
    """Render a typed `LinComb` as a clean C++ expression."""
    if lc.is_zero():
        return "0.0"
    signed_terms: list[tuple[int, str]] = []
    for var, c in lc.terms:
        sign = 1 if c > 0 else -1
        mag = abs(c)
        if var.is_const:
            mag_expr = f"{float(mag):.1f}"
        elif mag == 1:
            mag_expr = var.format()
        else:
            mag_expr = f"{float(mag):.1f} * {var.format()}"
        signed_terms.append((sign, mag_expr))
    return fmt_signed_sum(signed_terms, use_estrin=use_estrin)


def fmt_prod_term(pt: ProdTerm, use_estrin: bool = False) -> tuple[int, str]:
    """Render a normalized `ProdTerm` into `(sign, unsigned_mag_expr)`."""
    sign = 1 if pt.coeff > 0 else -1
    mag = abs(pt.coeff)
    b_str = fmt_lincomb(pt.bra, use_estrin=use_estrin)
    b_multi = pt.bra.is_multi()
    bs = f"({b_str})" if b_multi else b_str

    if pt.ket is None:
        if mag == 1:
            return sign, bs
        return sign, f"{float(mag):.1f} * {bs}"

    k_str = fmt_lincomb(pt.ket, use_estrin=use_estrin)
    ks = f"({k_str})" if pt.ket.is_multi() else k_str
    if mag == 1:
        return sign, f"{bs} * {ks}"
    return sign, f"{float(mag):.1f} * ({bs} * {ks})"


def emit_packed_accum(
    W,
    indent: str,
    lhs: str,
    signed_terms: list[tuple[int, str]],
    max_line: int = 1500,
):
    """Emit `lhs += ...` / `lhs -= ...` packed to `<= max_line` characters per line."""
    if not signed_terms:
        return

    def _flush(chunk: list[tuple[int, str]]):
        if chunk[0][0] > 0:
            W(f"{indent}{lhs} += {fmt_signed_sum(chunk, use_estrin=False)};")
        else:
            flipped = [(-s, e) for s, e in chunk]
            W(f"{indent}{lhs} -= {fmt_signed_sum(flipped, use_estrin=False)};")

    base_len = len(indent) + len(lhs) + 5
    current: list[tuple[int, str]] = []
    cur_len = base_len
    for item in signed_terms:
        add_len = len(item[1]) + (3 if current else 0)
        if current and cur_len + add_len > max_line:
            _flush(current)
            current = [item]
            cur_len = base_len + len(item[1])
        else:
            current.append(item)
            cur_len += add_len
    if current:
        _flush(current)


def emit_estrin_accum(
    W,
    indent: str,
    lhs: str,
    signed_terms: list[tuple[int, str]],
    real_type: str,
    chunk_size: int = 32,
):
    """Emit `lhs += sum(signed_terms)` as a balanced binary tree without line blowup."""
    if not signed_terms:
        return
    if len(signed_terms) <= chunk_size:
        s_root, e_root = _estrin_reduce(signed_terms)
        body = _strip_outer_parens(e_root)
        if s_root > 0:
            W(f"{indent}{lhs} += {body};")
        else:
            W(f"{indent}{lhs} -= {body};")
        return
    W(f"{indent}{{")
    sub_vars: list[tuple[int, str]] = []
    for ci, off in enumerate(range(0, len(signed_terms), chunk_size)):
        vname = f"_et{ci}"
        sub_vars.append((1, vname))
        expr = fmt_signed_sum(signed_terms[off:off + chunk_size], use_estrin=True)
        W(f"{indent}  const {real_type} {vname} = {expr};")
    W(f"{indent}  {lhs} += {fmt_signed_sum(sub_vars, use_estrin=True)};")
    W(f"{indent}}}")


def emit_output_accum(
    W,
    indent: str,
    lhs: str,
    acc: OutputAccum,
    use_estrin: bool,
    estrin_real_type: str | None = None,
):
    """Emit one `OutputAccum` using Estrin trees (if enabled) or packed lines."""
    signed_terms = [fmt_prod_term(pt, use_estrin=use_estrin) for pt in acc.terms]
    if estrin_real_type is not None and use_estrin:
        emit_estrin_accum(W, indent, lhs, signed_terms, estrin_real_type, chunk_size=32)
    else:
        emit_packed_accum(W, indent, lhs, signed_terms)


# ---- File Header & Common Stage-1 Builders ---------------------------------

def gen_ph_header(coplanar: bool = False) -> str:
    lines = [
        "// Auto-generated C_s mirror-plane coplanar (PQy == 0) PH+MD ERI kernels."
        if coplanar else
        "// Auto-generated PH+MD ERI kernels (BM-Cube-CSE + TSP + TN-UV-Hybrid).",
        "//",
        "// Algorithm: Pople-Hehre axis rotation + McMurchie-Davidson Hermite",
        "// expansion, per K. Ishimura & S. Nagase, Theor Chem Account (2008) 120:185-189.",
        "// Generated by tools/phmd_codegen.",
        '#include "md_eri_simd.hpp"',
        "#include <cmath>",
        "#include <cstdint>",
        "",
    ]
    return "\n".join(lines)


def _bra_mono_cxx(bra_tuple: tuple[int, int, int]) -> str:
    atoms = [BRA_ATOM_NAMES[i] for i, p in enumerate(bra_tuple) for _ in range(p)]
    return "*".join(atoms)


def _fmt_ket_dag_rhs(op: KetDagOp, arr_name: str, offset: int = 0) -> str:
    parts = [
        val if kind == 'atom' else f"{arr_name}[{val + offset}]"
        for kind, val in op.factors
    ]
    return " * ".join(parts)


def emit_ket_setup(
    W,
    indent: str,
    real_type: str,
    coplanar: bool,
    live_ket_atoms: frozenset[str],
    is_pair: bool = False,
    shift_on_bra: bool = True,
    kp_is_simd: bool = False,
    kp_var: str = "kp",
):
    """Emit exact liveness-filtered ket primitive setup (shared across all 6 sites)."""
    W(f"{indent}const {real_type} eta      = {kp_var}.zeta;")
    if 'sigma_k' in live_ket_atoms:
        W(f"{indent}const {real_type} inv_eta  = {kp_var}.inv_zeta;")
        W(f"{indent}const {real_type} sigma_k  = 0.5 * inv_eta;")
    W(f"{indent}const {real_type} w        = {kp_var}.exj_over_zeta;")
    W(f"{indent}const {real_type} QCx      = w * klx;")
    W(f"{indent}const {real_type} QCz      = w * klz;")
    if 'QDx' in live_ket_atoms:
        W(f"{indent}const {real_type} QDx      = QCx - klx;")
    if 'QDz' in live_ket_atoms:
        W(f"{indent}const {real_type} QDz      = QCz - klz;")
    W(f"{indent}const {real_type} Qx       = ikx + QCx;")
    W(f"{indent}const {real_type} Qz       = ikz + QCz;")
    W(f"{indent}const {real_type} PQx      = -Qx;")
    if coplanar:
        W(f"{indent}const {real_type} PQxy2    = PQx * PQx;")
    else:
        if kp_is_simd and 'PQy' in live_ket_atoms:
            W(f"{indent}const PhmdSimd PQy      = phmd_broadcast(PQy_s);")
        pqy2_name = "PQy2_s" if kp_is_simd else "PQy2"
        W(f"{indent}const {real_type} PQxy2    = PQx * PQx + {pqy2_name};")

    if not is_pair or shift_on_bra:
        W(f"{indent}const {real_type} ket_pf   = kTwoPi52 * {kp_var}.scale_norm_over_zeta;")
    elif kp_is_simd:
        W(f"{indent}const PhmdSimd ket_pf_1 = kTwoPi52 * {kp_var}.scale_norm_over_zeta;")
        W(f"{indent}const PhmdSimd ket_pf_2 = kTwoPi52 * ket_sn2;")
    else:
        W(f"{indent}const double ket_pf_1 = kTwoPi52 * ket_prims_1[iket].scale_norm_over_zeta;")
        W(f"{indent}const double ket_pf_2 = kTwoPi52 * ket_prims_2[iket].scale_norm_over_zeta;")


def emit_chunked_ket_mono_helpers(
    W,
    fn_prefix: str,
    ops: list[KetDagOp],
    live_ket_atoms: frozenset[str],
    chunk: int = 512,
) -> list[str]:
    """Emit templated chunked ket-monomial helpers when `len(ops) > chunk`.

    Returns the ordered list of live ket-atom parameter names expected by the
    helper, or an empty list if inline emission is sufficient (`len(ops) <= chunk`).
    """
    if len(ops) <= chunk:
        return []
    atom_params = [a for a in KET_ATOM_NAMES if a in live_ket_atoms]
    sig_atoms = ", ".join(f"const Real& {a}" for a in atom_params)
    call_atoms = ", ".join(atom_params)
    n_blks = (len(ops) + chunk - 1) // chunk

    for b in range(n_blks):
        W("template <typename Real>")
        W(f"PHMD_NOINLINE static void {fn_prefix}_b{b}("
          f"{sig_atoms}{', ' if sig_atoms else ''}Real* __restrict__ k)")
        W("{")
        for a in atom_params:
            W(f"    (void){a};")
        for op in ops[b * chunk:(b + 1) * chunk]:
            W(f"    k[{op.dst_idx}] = {_fmt_ket_dag_rhs(op, 'k', 0)};")
        W("}")
        W("")

    W("template <typename Real>")
    W(f"static inline void {fn_prefix}("
      f"{sig_atoms}{', ' if sig_atoms else ''}Real* __restrict__ k)")
    W("{")
    for b in range(n_blks):
        W(f"    {fn_prefix}_b{b}({call_atoms}{', ' if call_atoms else ''}k);")
    W("}")
    W("")
    return atom_params


def emit_ket_mono_invocation(
    W,
    indent: str,
    real_type: str,
    arr_name: str,
    ops: list[KetDagOp],
    helper_prefix: str | None,
    helper_atoms: list[str],
    offset: int = 0,
):
    """Emit either inline ket monomial assignments or a call to the chunked helper."""
    if helper_prefix and helper_atoms is not None and len(ops) > 512:
        call_atoms = ", ".join(helper_atoms)
        dst = f"{arr_name} + {offset}" if offset else arr_name
        W(f"{indent}{helper_prefix}<{real_type}>({call_atoms}{', ' if call_atoms else ''}{dst});")
        return
    for op in ops:
        W(f"{indent}{arr_name}[{op.dst_idx + offset}] = {_fmt_ket_dag_rhs(op, arr_name, offset)};")


def _emit_estrin_powers(
    W, indent: str, arr_name: str, base_var: str, max_p: int, real_type: str, one_expr: str
):
    W(f"{indent}{real_type} {arr_name}[{max_p + 1}];")
    W(f"{indent}{arr_name}[0] = {one_expr}; {arr_name}[1] = {base_var};")
    for p in range(2, max_p + 1):
        if (p & (p - 1)) == 0:
            half = p >> 1
            W(f"{indent}{arr_name}[{p}] = {arr_name}[{half}] * {arr_name}[{half}];")
        else:
            hi = 1 << (p.bit_length() - 1)
            lo = p - hi
            W(f"{indent}{arr_name}[{p}] = {arr_name}[{hi}] * {arr_name}[{lo}];")


def _emit_estrin_rf(W, indent: str, max_m: int, real_type: str):
    if max_m < 1:
        return
    W(f"{indent}{real_type} rF[{max_m + 1}];")
    W(f"{indent}rF[0] = F[0];")
    W(f"{indent}{{ const {real_type} n2r = -2.0 * rho;")
    if max_m == 1:
        W(f"{indent}  rF[1] = n2r * F[1];")
    else:
        W(f"{indent}  {real_type} npw[{max_m + 1}];")
        W(f"{indent}  npw[1] = n2r;")
        for m in range(2, max_m + 1):
            if (m & (m - 1)) == 0:
                h = m >> 1
                W(f"{indent}  npw[{m}] = npw[{h}] * npw[{h}];")
            else:
                hi = 1 << (m.bit_length() - 1)
                lo = m - hi
                W(f"{indent}  npw[{m}] = npw[{hi}] * npw[{lo}];")
        for m in range(1, max_m + 1):
            W(f"{indent}  rF[{m}] = npw[{m}] * F[{m}];")
    W(f"{indent}}}")


def emit_bra_stage1_body(
    W,
    indent: str,
    real_type: str,
    bra_is_simd: bool,
    L_total: int,
    max_m: int,
    max_j: int,
    bra_tuples: list[tuple[int, int, int]],
    bra_index: dict[tuple[int, int, int], int],
    live_bra_atoms: frozenset[str],
    core_expr: str,
    use_estrin: bool,
    pf_stmts: list[str],
    acc_specs: list[tuple[str, str, str, dict]],
):
    """Unified Stage-1 bra primitive evaluation body (replaces 8 duplicated blocks).

    Parameters:
      * `real_type`: `"PhmdSimd"` or `"double"` for the combined (bra, ket) quantities.
      * `bra_is_simd`: True when `bp` is `PhmdSimdPairD` (bra-SIMD), False when
        `bp` is a scalar `PrimPairD` (ket-SIMD or scalar tail).
      * `pf_stmts`: list of prefactor declaration statements (e.g. `pf`, or `pf_1` & `pf_2`).
      * `acc_specs`: list of `(pf_var, scale_prefix, dst_h_arr, sub_plan)` entries
        (1 entry for single kernels, 2 entries for pair kernels).
    """
    bra_type = "PhmdSimd" if bra_is_simd else "double"
    is_vec = (real_type == "PhmdSimd")
    sqrt_fn = "phmd_sqrt" if is_vec else "std::sqrt"
    boys_fn = "boys_func_maybe_lr_phmd" if is_vec else "boys_func_maybe_lr"
    one_expr = "phmd_broadcast(1.0)" if is_vec else "1.0"

    W(f"{indent}const {bra_type} zeta     = bp.zeta;")
    if 'sigma_b' in live_bra_atoms:
        W(f"{indent}const {bra_type} inv_zeta = bp.inv_zeta;")
        W(f"{indent}const {bra_type} sigma_b  = 0.5 * inv_zeta;")
    W(f"{indent}const {bra_type} PAz      = bp.exj_over_zeta * rij;")
    if 'PBz' in live_bra_atoms:
        W(f"{indent}const {bra_type} PBz      = PAz - rij;")

    W(f"{indent}const {real_type} ze         = zeta + eta;")
    W(f"{indent}const {real_type} inv_ze     = 1.0 / ze;")
    W(f"{indent}const {real_type} rho        = (zeta * eta) * inv_ze;")
    W(f"{indent}const {real_type} inv_sqrtze = {sqrt_fn}(inv_ze);")
    W(f"{indent}const {real_type} PQz        = PAz - Qz;")
    W(f"{indent}const {real_type} T          = rho * (PQxy2 + PQz * PQz);")
    W(f"{indent}{real_type} F[{L_total + 1}];")
    W(f"{indent}{boys_fn}(T, rho, {L_total}, F, {core_expr});")
    for stmt in pf_stmts:
        W(f"{indent}{stmt}")

    if use_estrin:
        _emit_estrin_rf(W, indent, max_m, real_type)
        if max_j >= 2:
            _emit_estrin_powers(W, indent, "pqzp", "PQz", max_j, real_type, one_expr)
    else:
        if max_m >= 1:
            W(f"{indent}{real_type} rF[{max_m + 1}];")
            W(f"{indent}rF[0] = F[0];")
            W(f"{indent}{{ const {real_type} n2r = -2.0 * rho; {real_type} fac = n2r;")
            W(f"{indent}  rF[1] = fac * F[1];")
            for m in range(2, max_m + 1):
                W(f"{indent}  fac *= n2r; rF[{m}] = fac * F[{m}];")
            W(f"{indent}}}")
        if max_j >= 2:
            W(f"{indent}{real_type} pqzp[{max_j + 1}];")
            W(f"{indent}pqzp[0] = {one_expr}; pqzp[1] = PQz;")
            for j in range(2, max_j + 1):
                W(f"{indent}pqzp[{j}] = pqzp[{j - 1}] * PQz;")

    for bt in bra_tuples:
        W(f"{indent}const {bra_type} b{bra_index[bt]} = {_bra_mono_cxx(bt)};")

    for pf_var, sc_prefix, dst_h, sub_plan in acc_specs:
        for (m, j) in sub_plan['mj_pairs']:
            parts = [pf_var, "F[0]" if m == 0 else f"rF[{m}]"]
            if j == 1:
                parts.append("PQz")
            elif j >= 2:
                parts.append(f"pqzp[{j}]")
            W(f"{indent}const {real_type} {sc_prefix}{m}{j} = {' * '.join(parts)};")

    for _pf_var, sc_prefix, dst_h, sub_plan in acc_specs:
        acc_index = sub_plan['acc_index']
        for key in sub_plan['acc_keys']:
            m, j, bt = key
            sc = f"{sc_prefix}{m}{j}"
            hi = acc_index[key]
            if not any(bt):
                W(f"{indent}{dst_h}[{hi}] += {sc};")
            else:
                W(f"{indent}{dst_h}[{hi}] += {sc} * b{bra_index[bt]};")


# ---- Unified Chunked Cube+Hoist Prep Emitter -------------------------------

def _emit_chunked_bm_prep(
    W,
    fn_prefix: str,
    in_name: str,
    cube_name: str,
    hoist_name: str,
    cubes: list[AssignDef],
    hoists: list[AssignDef],
    use_estrin: bool,
    real_type: str = "double",
    chunk: int = 512,
):
    """Emit BM-CSE prep helper(s) chunked to `<= chunk` total statements."""
    if len(cubes) + len(hoists) <= chunk:
        W(f"PHMD_NOINLINE static void {fn_prefix}("
          f"const {real_type}* __restrict__ {in_name}, "
          f"{real_type}* __restrict__ {cube_name}, "
          f"{real_type}* __restrict__ {hoist_name})")
        W("{")
        W(f"    (void){in_name}; (void){cube_name}; (void){hoist_name};")
        for c in cubes:
            W(f"    {cube_name}[{c.dst_idx}] = {fmt_lincomb(c.expr, use_estrin=False)};")
        for h in hoists:
            W(f"    {hoist_name}[{h.dst_idx}] = {fmt_lincomb(h.expr, use_estrin=use_estrin)};")
        W("}")
        W("")
        return

    n_c = (len(cubes) + chunk - 1) // chunk
    for b in range(n_c):
        W(f"PHMD_NOINLINE static void {fn_prefix}_c{b}("
          f"const {real_type}* __restrict__ {in_name}, {real_type}* __restrict__ {cube_name})")
        W("{")
        W(f"    (void){in_name}; (void){cube_name};")
        for c in cubes[b * chunk:(b + 1) * chunk]:
            W(f"    {cube_name}[{c.dst_idx}] = {fmt_lincomb(c.expr, use_estrin=False)};")
        W("}")
        W("")

    n_h = (len(hoists) + chunk - 1) // chunk
    for b in range(n_h):
        W(f"PHMD_NOINLINE static void {fn_prefix}_h{b}("
          f"const {real_type}* __restrict__ {in_name}, "
          f"const {real_type}* __restrict__ {cube_name}, "
          f"{real_type}* __restrict__ {hoist_name})")
        W("{")
        W(f"    (void){in_name}; (void){cube_name}; (void){hoist_name};")
        for h in hoists[b * chunk:(b + 1) * chunk]:
            W(f"    {hoist_name}[{h.dst_idx}] = {fmt_lincomb(h.expr, use_estrin=use_estrin)};")
        W("}")
        W("")

    W(f"static inline void {fn_prefix}("
      f"const {real_type}* __restrict__ {in_name}, "
      f"{real_type}* __restrict__ {cube_name}, "
      f"{real_type}* __restrict__ {hoist_name})")
    W("{")
    W(f"    (void){in_name}; (void){cube_name}; (void){hoist_name};")
    for b in range(n_c):
        W(f"    {fn_prefix}_c{b}({in_name}, {cube_name});")
    for b in range(n_h):
        W(f"    {fn_prefix}_h{b}({in_name}, {cube_name}, {hoist_name});")
    W("}")
    W("")


def _emit_uv_stage_eval(
    W,
    fn_name: str,
    cube_fn_prefix: str,
    in_name: str,
    cube_name: str,
    out_name: str,
    cubes: list[AssignDef],
    stmts: list[AssignDef],
    chunk: int = 512,
):
    """Emit chunked `PhmdSimd` `eval_U_simd_*` or `eval_V_simd_*` (`<= chunk` total stmts)."""
    if len(cubes) + len(stmts) <= chunk:
        W(f"PHMD_NOINLINE static void {fn_name}("
          f"const PhmdSimd* __restrict__ {in_name}, PhmdSimd* __restrict__ {out_name})")
        W("{")
        W(f"    (void){in_name}; (void){out_name};")
        if cubes:
            if len(cubes) > 128:
                W(f"    PhmdSimd* __restrict__ {cube_name} = "
                  f"phmd_tn_scratch().uv_cube_buf({len(cubes)});")
            else:
                W(f"    PhmdSimd {cube_name}[{len(cubes)}];")
            for c in cubes:
                W(f"    {cube_name}[{c.dst_idx}] = {fmt_lincomb(c.expr, use_estrin=False)};")
        for s in stmts:
            W(f"    {out_name}[{s.dst_idx}] = {fmt_lincomb(s.expr, use_estrin=False)};")
        W("}")
        W("")
        return

    n_c = (len(cubes) + chunk - 1) // chunk if cubes else 0
    for cb in range(n_c):
        W(f"PHMD_NOINLINE static void {cube_fn_prefix}_b{cb}("
          f"const PhmdSimd* __restrict__ {in_name}, PhmdSimd* __restrict__ {cube_name})")
        W("{")
        W(f"    (void){in_name}; (void){cube_name};")
        for c in cubes[cb * chunk:(cb + 1) * chunk]:
            W(f"    {cube_name}[{c.dst_idx}] = {fmt_lincomb(c.expr, use_estrin=False)};")
        W("}")
        W("")

    n_s = (len(stmts) + chunk - 1) // chunk
    for sb in range(n_s):
        c_param = f", const PhmdSimd* __restrict__ {cube_name}" if cubes else ""
        W(f"PHMD_NOINLINE static void {fn_name}_b{sb}("
          f"const PhmdSimd* __restrict__ {in_name}{c_param}, PhmdSimd* __restrict__ {out_name})")
        W("{")
        W(f"    (void){in_name}; (void){out_name};")
        if cubes:
            W(f"    (void){cube_name};")
        for s in stmts[sb * chunk:(sb + 1) * chunk]:
            W(f"    {out_name}[{s.dst_idx}] = {fmt_lincomb(s.expr, use_estrin=False)};")
        W("}")
        W("")

    W(f"static inline void {fn_name}("
      f"const PhmdSimd* __restrict__ {in_name}, PhmdSimd* __restrict__ {out_name})")
    W("{")
    if cubes:
        W(f"    PhmdSimd* __restrict__ {cube_name} = phmd_tn_scratch().uv_cube_buf({len(cubes)});")
        for cb in range(n_c):
            W(f"    {cube_fn_prefix}_b{cb}({in_name}, {cube_name});")
        for sb in range(n_s):
            W(f"    {fn_name}_b{sb}({in_name}, {cube_name}, {out_name});")
    else:
        for sb in range(n_s):
            W(f"    {fn_name}_b{sb}({in_name}, {out_name});")
    W("}")
    W("")


# ---- TN-UV-Hybrid Helpers Emitter ------------------------------------------

def _emit_tn_uv_hybrid_helpers(
    W,
    sfx: str,
    plan: dict,
    uv_plan: TnUvPlan,
    ket_ops: list[KetDagOp],
    ket_helper_prefix: str | None,
    ket_helper_atoms: list[str],
    use_estrin: bool,
):
    coplanar = plan['coplanar']
    live_ket = plan['live_ket_atoms']
    live_bra = plan['live_bra_atoms']
    pass_pqy = (not coplanar) and ('PQy' in live_ket)
    n_acc = len(plan['acc_keys'])
    n_k1 = 1 + len(plan['hoisted'])
    n_u = uv_plan.n_u
    n_v = uv_plan.n_v
    n_e = uv_plan.n_e

    W(f"alignas(64) static constexpr uint16_t kHybEdgeU_{sfx}[{n_e}] = {{")
    for off in range(0, n_e, 24):
        W("    " + ", ".join(str(u) for u, _ in uv_plan.uv_edges[off:off + 24]) + ",")
    W("};")
    W(f"alignas(64) static constexpr uint16_t kHybEdgeV_{sfx}[{n_e}] = {{")
    for off in range(0, n_e, 24):
        W("    " + ", ".join(str(v) for _, v in uv_plan.uv_edges[off:off + 24]) + ",")
    W("};")
    W("")

    _emit_uv_stage_eval(
        W, f"eval_U_simd_{sfx}", f"prep_uc_simd_{sfx}",
        "h", "uc", "u", uv_plan.u_cubes, uv_plan.u_stmts, chunk=512,
    )
    _emit_uv_stage_eval(
        W, f"eval_V_simd_{sfx}", f"prep_vc_simd_{sfx}",
        "k1", "vc", "v", uv_plan.v_cubes, uv_plan.v_stmts, chunk=512,
    )

    W(f"PHMD_NOINLINE static void eval_ket4_uv_{sfx}(")
    W("    const PhmdSimdPairD& kp,")
    W("    const PrimPairD* __restrict__ bra_prims, int n_bra_prim,")
    W("    double rij, double ikx, double ikz, double klx, double klz,")
    if not coplanar:
        if pass_pqy:
            W("    double PQy_s, double PQy2_s,")
        else:
            W("    double PQy2_s,")
    W("    const PhmdCoreParams& core,")
    W("    PhmdSimd* __restrict__ vw)")
    W("{")
    emit_ket_setup(
        W, "    ", "PhmdSimd", coplanar=coplanar, live_ket_atoms=live_ket,
        is_pair=False, kp_is_simd=True,
    )
    W(f"    PhmdSimd k1[{n_k1}];")
    W("    k1[0] = phmd_broadcast(1.0);")
    emit_ket_mono_invocation(
        W, "    ", "PhmdSimd", "k1", ket_ops, ket_helper_prefix, ket_helper_atoms, offset=1,
    )
    W(f"    PhmdSimd h[{n_acc}] = {{}};")
    W("    for (int ibra = 0; ibra < n_bra_prim; ++ibra) {")
    W("      const auto& bp = bra_prims[ibra];")
    emit_bra_stage1_body(
        W, "      ", "PhmdSimd", bra_is_simd=False,
        L_total=plan['L_total'], max_m=plan['max_m'], max_j=plan['max_j'],
        bra_tuples=plan['nontriv_bra'], bra_index=plan['bra_mono_index'],
        live_bra_atoms=live_bra, core_expr="core", use_estrin=use_estrin,
        pf_stmts=["const PhmdSimd pf = (ket_pf * bp.scale_norm_over_zeta) * inv_sqrtze;"],
        acc_specs=[("pf", "s", "h", plan)],
    )
    W("    }")
    W("    auto& scr = phmd_tn_scratch();")
    W(f"    PhmdSimd* __restrict__ u = scr.u_buf({n_u});")
    W(f"    PhmdSimd* __restrict__ v = scr.v_buf({n_v});")
    W(f"    eval_U_simd_{sfx}(h, u);")
    W(f"    eval_V_simd_{sfx}(k1, v);")
    W(f"    for (int e = 0; e < {n_e}; ++e) {{")
    W(f"      vw[e] += u[kHybEdgeU_{sfx}[e]] * v[kHybEdgeV_{sfx}[e]];")
    W("    }")
    W("}")
    W("")

    # 1-pass scalar output assembly (called once per quartet after hsum).
    out_accums = uv_plan.out_accums
    w_cubes = uv_plan.w_cubes
    if len(out_accums) <= 192 and len(w_cubes) <= 512:
        W(f"PHMD_NOINLINE static void assemble_uv_out_{sfx}("
          "const double* __restrict__ w, double* __restrict__ out)")
        W("{")
        W("    (void)w; (void)out;")
        if w_cubes:
            if len(w_cubes) > 256:
                W(f"    double* __restrict__ wc = phmd_tn_scratch().wc_buf({len(w_cubes)});")
            else:
                W(f"    double wc[{len(w_cubes)}];")
            for c in w_cubes:
                W(f"    wc[{c.dst_idx}] = {fmt_lincomb(c.expr, use_estrin=False)};")
        for acc in out_accums:
            emit_output_accum(W, "    ", f"out[{acc.out_idx}]", acc, use_estrin=False)
        W("}")
        W("")
    else:
        n_wc_blks = 0
        if w_cubes:
            wc_chunk = 512
            n_wc_blks = (len(w_cubes) + wc_chunk - 1) // wc_chunk
            for wb in range(n_wc_blks):
                W(f"PHMD_NOINLINE static void prep_wc_{sfx}_b{wb}("
                  "const double* __restrict__ w, double* __restrict__ wc)")
                W("{")
                W("    (void)w; (void)wc;")
                for c in w_cubes[wb * wc_chunk:(wb + 1) * wc_chunk]:
                    W(f"    wc[{c.dst_idx}] = {fmt_lincomb(c.expr, use_estrin=False)};")
                W("}")
                W("")
        out_chunk = 128
        n_out_blks = (len(out_accums) + out_chunk - 1) // out_chunk
        for ob in range(n_out_blks):
            wc_param = ", const double* __restrict__ wc" if w_cubes else ""
            W(f"PHMD_NOINLINE static void assemble_uv_out_{sfx}_b{ob}("
              f"const double* __restrict__ w{wc_param}, double* __restrict__ out)")
            W("{")
            W("    (void)w; (void)out;")
            if w_cubes:
                W("    (void)wc;")
            for acc in out_accums[ob * out_chunk:(ob + 1) * out_chunk]:
                emit_output_accum(W, "    ", f"out[{acc.out_idx}]", acc, use_estrin=False)
            W("}")
            W("")
        W(f"PHMD_NOINLINE static void assemble_uv_out_{sfx}("
          "const double* __restrict__ w, double* __restrict__ out)")
        W("{")
        if w_cubes:
            W(f"    double* __restrict__ wc = phmd_tn_scratch().wc_buf({len(w_cubes)});")
            for wb in range(n_wc_blks):
                W(f"    prep_wc_{sfx}_b{wb}(w, wc);")
            for ob in range(n_out_blks):
                W(f"    assemble_uv_out_{sfx}_b{ob}(w, wc, out);")
        else:
            for ob in range(n_out_blks):
                W(f"    assemble_uv_out_{sfx}_b{ob}(w, out);")
        W("}")
        W("")


# ---- Split Block Helpers ---------------------------------------------------

def _split_block_name(la: int, lb: int, lc: int, ld: int, block: int) -> str:
    return f"compute_eri_{la}{lb}{lc}{ld}_ph_block_{block:03d}"


def _split_signature(name: str) -> str:
    return (
        f"void {name}(\n"
        f"    const double* __restrict__ h,\n"
        f"    const double* __restrict__ k,\n"
        f"    const double* __restrict__ hc,\n"
        f"    const double* __restrict__ hb,\n"
        f"    const double* __restrict__ kc,\n"
        f"    const double* __restrict__ kh,\n"
        f"    double* __restrict__ result_rotated)"
    )


def gen_kernel_ph_split_block(
    la: int, lb: int, lc: int, ld: int, block: int, block_accums: list[OutputAccum]
) -> str:
    name = _split_block_name(la, lb, lc, ld, block)
    lines = [
        "// Auto-generated BM-Cube-CSE + TSP + DP-Affinity PH+MD split Stage-2 block.",
        f"// ({la}{lb}|{lc}{ld}) affinity block {block:03d} ({len(block_accums)} active reps).",
        _split_signature(name),
        "{",
        "    (void)h; (void)k; (void)hc; (void)hb; (void)kc; (void)kh; (void)result_rotated;",
    ]
    W = lines.append
    for acc in block_accums:
        emit_output_accum(W, "    ", f"result_rotated[{acc.out_idx}]", acc, use_estrin=False)
    W("}")
    W("")
    return "\n".join(lines)


# ---- Unified Single & Split-Driver Kernel Emitter --------------------------

def _emit_single_or_split_kernel(
    plan: dict,
    s2: BmStage2SinglePlan,
    rep_accums: list[OutputAccum],
    uv_plan: TnUvPlan | None,
    use_ket_simd: bool,
    split_nblocks: int | None = None,
) -> str:
    la, lb, lc, ld = plan['la'], plan['lb'], plan['lc'], plan['ld']
    coplanar = plan['coplanar']
    is_split = split_nblocks is not None
    tag = f"{la}{lb}{lc}{ld}"
    sfx = f"{tag}_split" if is_split else (f"{tag}_coplanar" if coplanar else tag)
    name = f"compute_eri_{tag}_ph_coplanar" if coplanar else f"compute_eri_{tag}_ph"

    neri = plan['neri']
    L_total = plan['L_total']
    hoisted = plan['hoisted']
    ket_mono_indices = plan['ket_mono_indices']
    live_ket = plan['live_ket_atoms']
    live_bra = plan['live_bra_atoms']
    pass_pqy = (not coplanar) and ('PQy' in live_ket)
    n_acc = len(plan['acc_keys'])
    active_reps = [acc.out_idx for acc in rep_accums]
    n_reps = len(active_reps)

    use_bm_cse = s2.use_bm_cse
    use_estrin = s2.use_estrin
    ket_ops = build_ket_monomial_dag(hoisted, ket_mono_indices, min_depth=use_estrin)

    s2_qual = "static inline" if n_reps <= 128 else "PHMD_NOINLINE static"
    bra_qual = "static inline" if n_acc <= 64 else "PHMD_NOINLINE static"

    lines: list[str] = []
    W = lines.append

    if is_split:
        lines.append(gen_ph_header(coplanar=False))
        W(f"// Split driver for ({la}{lb}|{lc}{ld}) PH+MD kernel:")
        W(f"//   {neri} integrals, L_total={L_total}, {n_acc} accumulators, "
          f"{len(hoisted)} ket monomials,")
        W(f"//   TN-UV-Hybrid 4-ket SIMD fast-path (n_ket_prim >= 4) +")
        W(f"//   BM-Cube-CSE + TSP + Exact DP {split_nblocks}-block Stage-2 assembly.")
        for blk in range(split_nblocks):
            W(_split_signature(_split_block_name(la, lb, lc, ld, blk)) + ";")
        W("")
    else:
        mode_lbl = "Coplanar (PQy==0)" if coplanar else "General 3D"
        W(f"// ({la}{lb}|{lc}{ld}) {mode_lbl} PH+MD kernel:")
        W(f"//   {neri} integrals ({n_reps} reps), L_total={L_total}, {n_acc} accumulators.")

    # Optional chunked ket-monomial helper (shared between TN-UV and scalar ket loop).
    ket_helper_prefix = f"build_ket_monos_{sfx}"
    ket_helper_atoms = emit_chunked_ket_mono_helpers(W, ket_helper_prefix, ket_ops, live_ket)

    if uv_plan is not None:
        _emit_tn_uv_hybrid_helpers(
            W, sfx, plan, uv_plan, ket_ops, ket_helper_prefix, ket_helper_atoms, use_estrin,
        )

    # Emit Stage-2 helpers (monolithic compact, chunked scalar, or split-driver BM prep).
    n_stage2_blocks = 0
    if is_split:
        _emit_chunked_bm_prep(
            W, f"prep_bm_bra_{sfx}", "h", "hc", "hb",
            s2.bra_cubes, s2.bra_hoist, use_estrin=False,
        )
        _emit_chunked_bm_prep(
            W, f"prep_bm_ket_{sfx}", "k", "kc", "kh",
            s2.ket_cubes, s2.ket_hoist, use_estrin=False,
        )
    elif use_ket_simd:
        W("template <typename Real, bool CompactOut>")
        W(f"{s2_qual} void stage2_eri_{sfx}(")
        W("    const Real* __restrict__ h,")
        W("    const Real* __restrict__ k,")
        W("    Real* __restrict__ out)")
        W("{")
        W("    (void)h; (void)k; (void)out;")
        if use_bm_cse:
            for arr, defs, est in (
                ("hc", s2.bra_cubes, False),
                ("hb", s2.bra_hoist, use_estrin),
                ("kc", s2.ket_cubes, False),
                ("kh", s2.ket_hoist, use_estrin),
            ):
                if defs:
                    W(f"    Real {arr}[{len(defs)}];")
                    for d in defs:
                        W(f"    {arr}[{d.dst_idx}] = {fmt_lincomb(d.expr, use_estrin=est)};")
        for r_slot, acc in enumerate(rep_accums):
            emit_output_accum(
                W, "    ", f"out[CompactOut ? {r_slot} : {acc.out_idx}]",
                acc, use_estrin=False,
            )
        W("}")
        W("")
    else:
        block_reps = 192
        n_stage2_blocks = max(1, (n_reps + block_reps - 1) // block_reps)
        if use_bm_cse:
            _emit_chunked_bm_prep(
                W, f"prep_bm_bra_{sfx}", "h", "hc", "hb",
                s2.bra_cubes, s2.bra_hoist, use_estrin=use_estrin,
            )
            _emit_chunked_bm_prep(
                W, f"prep_bm_ket_{sfx}", "k", "kc", "kh",
                s2.ket_cubes, s2.ket_hoist, use_estrin=use_estrin,
            )
        for blk in range(n_stage2_blocks):
            sub_reps = rep_accums[blk * block_reps:(blk + 1) * block_reps]
            W(f"PHMD_NOINLINE static void stage2_eri_{sfx}_b{blk}(")
            W("    const double* __restrict__ h,")
            W("    const double* __restrict__ k,")
            if use_bm_cse:
                W("    const double* __restrict__ hc,")
                W("    const double* __restrict__ hb,")
                W("    const double* __restrict__ kc,")
                W("    const double* __restrict__ kh,")
            W("    double* __restrict__ out)")
            W("{")
            W("    (void)h; (void)k; (void)out;")
            if use_bm_cse:
                W("    (void)hc; (void)hb; (void)kc; (void)kh;")
            for acc in sub_reps:
                emit_output_accum(
                    W, "    ", f"out[{acc.out_idx}]", acc,
                    use_estrin=use_estrin, estrin_real_type="double",
                )
            W("}")
            W("")

    # 4-lane outer iket-SIMD helper (compact kernels <= 200 reps).
    if use_ket_simd:
        W(f"static inline void eval_ket_simd_{sfx}(")
        W("    const PhmdSimdPairD& kp,")
        W("    const PrimPairD* __restrict__ bra_prims, int n_bra_prim,")
        W("    double rij, double ikx, double ikz, double klx, double klz,")
        if not coplanar:
            if pass_pqy:
                W("    double PQy_s, double PQy2_s,")
            else:
                W("    double PQy2_s,")
        W("    const PhmdCoreParams& core,")
        W("    PhmdSimd* __restrict__ out_rep)")
        W("{")
        emit_ket_setup(
            W, "    ", "PhmdSimd", coplanar=coplanar, live_ket_atoms=live_ket,
            is_pair=False, kp_is_simd=True,
        )
        if hoisted:
            W(f"    PhmdSimd k[{len(hoisted)}];")
            emit_ket_mono_invocation(
                W, "    ", "PhmdSimd", "k", ket_ops, ket_helper_prefix, ket_helper_atoms,
            )
            k_arg = "k"
        else:
            k_arg = "nullptr"
        W(f"    PhmdSimd h[{n_acc}] = {{}};")
        W("    for (int ibra = 0; ibra < n_bra_prim; ++ibra) {")
        W("      const auto& bp = bra_prims[ibra];")
        emit_bra_stage1_body(
            W, "      ", "PhmdSimd", bra_is_simd=False,
            L_total=L_total, max_m=plan['max_m'], max_j=plan['max_j'],
            bra_tuples=plan['nontriv_bra'], bra_index=plan['bra_mono_index'],
            live_bra_atoms=live_bra, core_expr="core", use_estrin=False,
            pf_stmts=["const PhmdSimd pf = (ket_pf * bp.scale_norm_over_zeta) * inv_sqrtze;"],
            acc_specs=[("pf", "s", "h", plan)],
        )
        W("    }")
        W(f"    stage2_eri_{sfx}<PhmdSimd, true>(h, {k_arg}, out_rep);")
        W("}")
        W("")

    # 4-lane inner ibra-SIMD step helper.
    W(f"{bra_qual} void eval_bra_simd_step_{sfx}(")
    W("    const PhmdSimdPairD& bp,")
    W("    double eta, double Qz, double PQxy2, double ket_pf, double rij,")
    W("    const PhmdCoreParams& core,")
    W("    PhmdSimd* __restrict__ vh)")
    W("{")
    emit_bra_stage1_body(
        W, "    ", "PhmdSimd", bra_is_simd=True,
        L_total=L_total, max_m=plan['max_m'], max_j=plan['max_j'],
        bra_tuples=plan['nontriv_bra'], bra_index=plan['bra_mono_index'],
        live_bra_atoms=live_bra, core_expr="core", use_estrin=use_estrin,
        pf_stmts=["const PhmdSimd pf = (ket_pf * bp.scale_norm_over_zeta) * inv_sqrtze;"],
        acc_specs=[("pf", "s", "vh", plan)],
    )
    W("}")
    W("")

    # Top-level kernel entry point.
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
    if not coplanar:
        W("    const double iky  = ph.xyzik[1];")
    W("    const double ikz  = ph.xyzik[2];")
    W("    const double klx  = ph.xzkl[0];")
    W("    const double klz  = ph.xzkl[1];")
    if not coplanar:
        W("    const double PQy  = -iky;")
        W("    const double PQy2 = PQy * PQy;")
    W("")
    W("    int iket = 0;")
    pqy_call = "" if coplanar else ("PQy, PQy2, " if pass_pqy else "PQy2, ")

    if use_ket_simd:
        W("    if (n_ket_prim >= 2) {")
        W(f"      PhmdSimd v_out[{n_reps}] = {{}};")
        W("      for (; iket + 2 <= n_ket_prim; iket += 4) {")
        W("        const int rem = n_ket_prim - iket;")
        W(f"        eval_ket_simd_{sfx}(")
        W("            rem >= 4 ? load_prim_pair_d_phmd4(ket_prims + iket)")
        W("                     : load_prim_pair_d_phmd_tail(ket_prims + iket, rem),")
        W(f"            bra_prims, n_bra_prim, rij, ikx, ikz, klx, klz, {pqy_call}ph.core, v_out);")
        W("      }")
        if active_reps == list(range(n_reps)):
            W(f"      hsum_phmd_to_scalar_add(v_out, {n_reps}, nullptr, result_rotated);")
        else:
            rep_csv = ", ".join(str(r) for r in active_reps)
            W(f"      static constexpr int kRepMap[{n_reps}] = {{{rep_csv}}};")
            W(f"      hsum_phmd_to_scalar_add(v_out, {n_reps}, kRepMap, result_rotated);")
        W("    }")
    elif uv_plan is not None:
        n_e = uv_plan.n_e
        W("    if (n_ket_prim >= 4) {")
        W("      auto& tn_scr = phmd_tn_scratch();")
        W(f"      PhmdSimd* __restrict__ vw = tn_scr.vw_zero({n_e});")
        W("      for (; iket + 2 <= n_ket_prim; iket += 4) {")
        W("        const int rem = n_ket_prim - iket;")
        W(f"        eval_ket4_uv_{sfx}(")
        W("            rem >= 4 ? load_prim_pair_d_phmd4(ket_prims + iket)")
        W("                     : load_prim_pair_d_phmd_tail(ket_prims + iket, rem),")
        W(f"            bra_prims, n_bra_prim, rij, ikx, ikz, klx, klz, {pqy_call}ph.core, vw);")
        W("      }")
        W(f"      double* __restrict__ w_tot = tn_scr.w_tot_zero({n_e});")
        W(f"      hsum_phmd_to_scalar_add(vw, {n_e}, nullptr, w_tot);")
        W(f"      assemble_uv_out_{sfx}(w_tot, result_rotated);")
        W("    }")

    # Scalar ket loop (plus 4-lane bra-SIMD inner path).
    W("    for (; iket < n_ket_prim; ++iket) {")
    W("      const auto& kp = ket_prims[iket];")
    emit_ket_setup(
        W, "      ", "double", coplanar=coplanar, live_ket_atoms=live_ket,
        is_pair=False, kp_is_simd=False,
    )
    if hoisted:
        W(f"      double k[{len(hoisted)}];")
        emit_ket_mono_invocation(
            W, "      ", "double", "k", ket_ops, ket_helper_prefix, ket_helper_atoms,
        )
        k_arg = "k"
    else:
        k_arg = "nullptr"

    W(f"      double h[{n_acc}] = {{}};")
    W("      int ibra = 0;")
    W("      if (n_bra_prim >= 2) {")
    W(f"        PhmdSimd vh[{n_acc}] = {{}};")
    W("        for (; ibra + 2 <= n_bra_prim; ibra += 4) {")
    W("          const int rem = n_bra_prim - ibra;")
    W(f"          eval_bra_simd_step_{sfx}(")
    W("              rem >= 4 ? load_prim_pair_d_phmd4(bra_prims + ibra)")
    W("                       : load_prim_pair_d_phmd_tail(bra_prims + ibra, rem),")
    W("              eta, Qz, PQxy2, ket_pf, rij, ph.core, vh);")
    W("        }")
    W(f"        hsum_phmd_to_scalar_add(vh, {n_acc}, nullptr, h);")
    W("      }")

    W("      for (; ibra < n_bra_prim; ++ibra) {")
    W("        const auto& bp = bra_prims[ibra];")
    emit_bra_stage1_body(
        W, "        ", "double", bra_is_simd=False,
        L_total=L_total, max_m=plan['max_m'], max_j=plan['max_j'],
        bra_tuples=plan['nontriv_bra'], bra_index=plan['bra_mono_index'],
        live_bra_atoms=live_bra, core_expr="ph.core", use_estrin=use_estrin,
        pf_stmts=["const double pf = ket_pf * bp.scale_norm_over_zeta * inv_sqrtze;"],
        acc_specs=[("pf", "s", "h", plan)],
    )
    W("      }  // bra")

    if use_ket_simd:
        W(f"      stage2_eri_{sfx}<double, false>(h, {k_arg}, result_rotated);")
    else:
        if use_bm_cse:
            n_hc = max(len(s2.bra_cubes), 1)
            n_hb = max(len(s2.bra_hoist), 1)
            n_kc = max(len(s2.ket_cubes), 1)
            n_kh = max(len(s2.ket_hoist), 1)
            n_bm_tot = n_hc + n_hb + n_kc + n_kh
            if n_bm_tot > 512:
                W(f"      double* bm_scr = phmd_tn_scratch().bm_buf({n_bm_tot});")
                W("      double* hc = bm_scr;")
                W(f"      double* hb = hc + {n_hc};")
                W(f"      double* kc = hb + {n_hb};")
                W(f"      double* kh = kc + {n_kc};")
            else:
                W(f"      double hc[{n_hc}], hb[{n_hb}], kc[{n_kc}], kh[{n_kh}];")
            W(f"      prep_bm_bra_{sfx}(h, hc, hb);")
            W(f"      prep_bm_ket_{sfx}({k_arg}, kc, kh);")
            if is_split:
                for blk in range(split_nblocks):
                    W(f"      {_split_block_name(la, lb, lc, ld, blk)}("
                      f"h, {k_arg}, hc, hb, kc, kh, result_rotated);")
            else:
                for blk in range(n_stage2_blocks):
                    W(f"      stage2_eri_{sfx}_b{blk}(h, {k_arg}, hc, hb, kc, kh, result_rotated);")
        else:
            for blk in range(n_stage2_blocks):
                W(f"      stage2_eri_{sfx}_b{blk}(h, {k_arg}, result_rotated);")
    W("    }  // ket")

    copy_pairs = [
        (idx, rep) for idx, rep in sorted(plan['representative_of'].items())
        if idx != rep and plan['reduced_groups'].get(rep)
    ]
    if copy_pairs:
        W("")
        for idx, rep in copy_pairs:
            W(f"    result_rotated[{idx}] = result_rotated[{rep}];")
    W("}")
    if is_split:
        W("")
    return "\n".join(lines)


def gen_kernel_ph(la: int, lb: int, lc: int, ld: int, coplanar: bool = False) -> str:
    """Generate one SIMD-vectorized PH+MD kernel (general 3D or coplanar PQy==0)."""
    plan = build_cse_plan(la, lb, lc, ld, coplanar=coplanar)
    n_reps_raw = sum(
        1 for idx in plan['reduced_groups']
        if plan['representative_of'].get(idx) == idx and plan['reduced_groups'][idx]
    )
    use_ket_simd = (0 < n_reps_raw <= 200)
    use_bm_cse = (n_reps_raw >= 16)
    use_estrin = (not use_ket_simd) and (200 < n_reps_raw <= 1080)
    use_tn_uv = (not use_ket_simd) and (n_reps_raw > 200)

    s2 = build_stage2_single_plan(plan, use_bm_cse=use_bm_cse, use_estrin=use_estrin)
    rep_accums = maybe_reorder_tsp(s2.rep_accums, la, lb, lc, ld, coplanar)
    uv_plan = build_tn_uv_hybrid_plan(plan) if use_tn_uv else None
    return _emit_single_or_split_kernel(
        plan, s2, rep_accums, uv_plan, use_ket_simd=use_ket_simd, split_nblocks=None,
    )


def gen_kernel_ph_split_files(
    la: int, lb: int, lc: int, ld: int, out_dir: str, block_size: int = 128
) -> list[str]:
    """Write a split PH+MD kernel as one driver plus Exact-DP affinity Stage-2 block TUs."""
    plan = build_cse_plan(la, lb, lc, ld, coplanar=False)
    nblocks = (plan['neri'] + block_size - 1) // block_size
    s2 = build_stage2_single_plan(plan, use_bm_cse=True, use_estrin=False)
    masks = extract_ir_var_masks(s2.rep_accums)
    tsp_tour = solve_tsp_greedy_2opt(masks)
    dp_blocks = partition_tour_dp_affinity(tsp_tour, masks, nblocks)
    uv_plan = build_tn_uv_hybrid_plan(plan)

    stem = f"md_f_kern_ph_{la}{lb}{lc}{ld}_split"
    os.makedirs(out_dir, exist_ok=True)
    written: list[str] = []

    driver_src = _emit_single_or_split_kernel(
        plan, s2, s2.rep_accums, uv_plan, use_ket_simd=False, split_nblocks=nblocks,
    )
    driver_path = os.path.join(out_dir, f"{stem}_driver.cpp")
    with open(driver_path, "w", encoding="utf-8") as f:
        f.write(wrap_translation_unit(driver_src))
    written.append(driver_path)

    for block in range(nblocks):
        block_accums = [s2.rep_accums[pos] for pos in dp_blocks[block]]
        block_path = os.path.join(out_dir, f"{stem}_block_{block:03d}.cpp")
        with open(block_path, "w", encoding="utf-8") as f:
            f.write(wrap_translation_unit(
                gen_kernel_ph_split_block(la, lb, lc, ld, block, block_accums)))
        written.append(block_path)
    return written


# ---- Batched (Raised+Lowered) Pair Kernel Emitter --------------------------

def gen_kernel_ph_pair_batched(
    la1: int, lb1: int, lc1: int, ld1: int,
    la2: int, lb2: int, lc2: int, ld2: int,
    shift_on_bra: bool = True,
    slot: int | None = None,
    coplanar: bool = False,
) -> str:
    """Emit a batched C++ kernel computing raised + lowered quartets in one pass."""
    cop_sfx = "_coplanar" if coplanar else ""
    if slot is not None:
        ptag = f"{la1}{lb1}{lc1}{ld1}_s{slot}"
        name = f"compute_eri_pair_{ptag}_ph{cop_sfx}"
    else:
        ptag = f"{la1}{lb1}{lc1}{ld1}_{la2}{lb2}{lc2}{ld2}" + ("" if shift_on_bra else "_ket")
        name = f"compute_eri_pair_{ptag[:9]}_ph" + ("" if shift_on_bra else "_ket") + cop_sfx
    psfx = f"{ptag}{cop_sfx}"

    plan1 = build_cse_plan(la1, lb1, lc1, ld1, coplanar=coplanar)
    plan2 = build_cse_plan(la2, lb2, lc2, ld2, coplanar=coplanar)
    L_total_max = max(plan1['L_total'], plan2['L_total'])
    max_m = max(plan1['max_m'], plan2['max_m'])
    max_j = max(plan1['max_j'], plan2['max_j'])
    n_acc1 = len(plan1['acc_keys'])
    n_acc2 = len(plan2['acc_keys'])

    union_bra_tuples = sorted(set(plan1['nontriv_bra']) | set(plan2['nontriv_bra']))
    union_bra_index = {bt: i for i, bt in enumerate(union_bra_tuples)}
    union_ket_tuples = sorted(
        set(plan1['hoisted']) | set(plan2['hoisted']), key=lambda t: (sum(t), t)
    )
    union_ket_index = {kt: i for i, kt in enumerate(union_ket_tuples)}

    live_bra = plan1['live_bra_atoms'] | plan2['live_bra_atoms']
    live_ket = plan1['live_ket_atoms'] | plan2['live_ket_atoms']
    pass_pqy = (not coplanar) and ('PQy' in live_ket)

    n_reps_1_raw = sum(
        1 for idx in plan1['reduced_groups']
        if plan1['representative_of'].get(idx) == idx and plan1['reduced_groups'][idx]
    )
    n_reps_2_raw = sum(
        1 for idx in plan2['reduced_groups']
        if plan2['representative_of'].get(idx) == idx and plan2['reduced_groups'][idx]
    )
    n_reps_tot = n_reps_1_raw + n_reps_2_raw
    use_ket_simd = (n_reps_1_raw > 0 and n_reps_2_raw > 0 and n_reps_tot <= 220)
    use_bm_cse = (n_reps_tot >= 16)
    use_estrin = (not use_ket_simd) and (220 < n_reps_tot <= 1200)

    s2p: BmStage2PairPlan = build_stage2_pair_plan(
        plan1, plan2, union_ket_index, len(union_ket_tuples),
        use_bm_cse=use_bm_cse, use_estrin=use_estrin,
    )
    rep_accums_1 = maybe_reorder_tsp(s2p.rep_accums_1, la1, lb1, lc1, ld1, coplanar)
    rep_accums_2 = maybe_reorder_tsp(s2p.rep_accums_2, la2, lb2, lc2, ld2, coplanar)
    active_reps_1 = [a.out_idx for a in rep_accums_1]
    active_reps_2 = [a.out_idx for a in rep_accums_2]
    n_reps_1 = len(active_reps_1)
    n_reps_2 = len(active_reps_2)

    ket_ops = build_ket_monomial_dag(union_ket_tuples, union_ket_index, min_depth=use_estrin)
    pair_s2_qual = "static inline" if (n_reps_1 + n_reps_2) <= 128 else "PHMD_NOINLINE static"
    pair_bra_qual = "static inline" if (n_acc1 + n_acc2) <= 64 else "PHMD_NOINLINE static"

    lines: list[str] = []
    W = lines.append
    W(f"// Batched ({la1}{lb1}|{lc1}{ld1}) + ({la2}{lb2}|{lc2}{ld2})"
      f" {'coplanar ' if coplanar else ''}PH+MD pair kernel.")

    ket_helper_prefix = f"build_ket_monos_pair_{psfx}"
    ket_helper_atoms = emit_chunked_ket_mono_helpers(W, ket_helper_prefix, ket_ops, live_ket)

    if use_ket_simd:
        W("template <typename Real, bool CompactOut>")
        W(f"{pair_s2_qual} void stage2_pair_{psfx}(")
        W("    const Real* __restrict__ h1, const Real* __restrict__ h2,")
        W("    const Real* __restrict__ k,")
        W("    Real* __restrict__ out1, Real* __restrict__ out2)")
        W("{")
        W("    (void)h1; (void)h2; (void)k; (void)out1; (void)out2;")
        if use_bm_cse:
            for arr, defs, est in (
                ("hc1", s2p.bra_cubes_1, False),
                ("hb1", s2p.bra_hoist_1, use_estrin),
                ("hc2", s2p.bra_cubes_2, False),
                ("hb2", s2p.bra_hoist_2, use_estrin),
                ("kc",  s2p.ket_cubes, False),
                ("kh",  s2p.ket_hoist, use_estrin),
            ):
                if defs:
                    W(f"    Real {arr}[{len(defs)}];")
                    for d in defs:
                        W(f"    {arr}[{d.dst_idx}] = {fmt_lincomb(d.expr, use_estrin=est)};")
        for r_slot, acc in enumerate(rep_accums_1):
            emit_output_accum(
                W, "    ", f"out1[CompactOut ? {r_slot} : {acc.out_idx}]",
                acc, use_estrin=False,
            )
        for r_slot, acc in enumerate(rep_accums_2):
            emit_output_accum(
                W, "    ", f"out2[CompactOut ? {r_slot} : {acc.out_idx}]",
                acc, use_estrin=False,
            )
        W("}")
        W("")
    else:
        if use_bm_cse:
            n_pair_prep = (len(s2p.bra_cubes_1) + len(s2p.bra_hoist_1) +
                           len(s2p.bra_cubes_2) + len(s2p.bra_hoist_2) +
                           len(s2p.ket_cubes) + len(s2p.ket_hoist))
            if n_pair_prep <= 512:
                W(f"PHMD_NOINLINE static void prep_bm_pair_{psfx}(")
                W("    const double* __restrict__ h1, const double* __restrict__ h2,")
                W("    const double* __restrict__ k,")
                W("    double* __restrict__ hc1, double* __restrict__ hb1,")
                W("    double* __restrict__ hc2, double* __restrict__ hb2,")
                W("    double* __restrict__ kc, double* __restrict__ kh)")
                W("{")
                W("    (void)h1; (void)h2; (void)k; (void)hc1; (void)hb1; "
                  "(void)hc2; (void)hb2; (void)kc; (void)kh;")
                for arr, defs, est in (
                    ("hc1", s2p.bra_cubes_1, False),
                    ("hb1", s2p.bra_hoist_1, use_estrin),
                    ("hc2", s2p.bra_cubes_2, False),
                    ("hb2", s2p.bra_hoist_2, use_estrin),
                    ("kc",  s2p.ket_cubes, False),
                    ("kh",  s2p.ket_hoist, use_estrin),
                ):
                    for d in defs:
                        W(f"    {arr}[{d.dst_idx}] = {fmt_lincomb(d.expr, use_estrin=est)};")
                W("}")
                W("")
            else:
                _emit_chunked_bm_prep(
                    W, f"prep_bm_pair_b1_{psfx}", "h1", "hc1", "hb1",
                    s2p.bra_cubes_1, s2p.bra_hoist_1, use_estrin=use_estrin,
                )
                _emit_chunked_bm_prep(
                    W, f"prep_bm_pair_b2_{psfx}", "h2", "hc2", "hb2",
                    s2p.bra_cubes_2, s2p.bra_hoist_2, use_estrin=use_estrin,
                )
                _emit_chunked_bm_prep(
                    W, f"prep_bm_pair_k_{psfx}", "k", "kc", "kh",
                    s2p.ket_cubes, s2p.ket_hoist, use_estrin=use_estrin,
                )
                W(f"static inline void prep_bm_pair_{psfx}(")
                W("    const double* __restrict__ h1, const double* __restrict__ h2,")
                W("    const double* __restrict__ k,")
                W("    double* __restrict__ hc1, double* __restrict__ hb1,")
                W("    double* __restrict__ hc2, double* __restrict__ hb2,")
                W("    double* __restrict__ kc, double* __restrict__ kh)")
                W("{")
                W(f"    prep_bm_pair_b1_{psfx}(h1, hc1, hb1);")
                W(f"    prep_bm_pair_b2_{psfx}(h2, hc2, hb2);")
                W(f"    prep_bm_pair_k_{psfx}(k, kc, kh);")
                W("}")
                W("")

        blk_sz = 192
        n_b1 = max(1, (n_reps_1 + blk_sz - 1) // blk_sz)
        n_b2 = max(1, (n_reps_2 + blk_sz - 1) // blk_sz)
        for side, rep_list, n_blks in ((1, rep_accums_1, n_b1), (2, rep_accums_2, n_b2)):
            for b in range(n_blks):
                sub = rep_list[b * blk_sz:(b + 1) * blk_sz]
                W(f"PHMD_NOINLINE static void stage2_pair{side}_{psfx}_b{b}(")
                W(f"    const double* __restrict__ h{side}, const double* __restrict__ k,")
                if use_bm_cse:
                    W(f"    const double* __restrict__ hc{side}, const double* __restrict__ hb{side},")
                    W("    const double* __restrict__ kc, const double* __restrict__ kh,")
                W(f"    double* __restrict__ out{side})")
                W("{")
                W(f"    (void)h{side}; (void)k; (void)out{side};")
                if use_bm_cse:
                    W(f"    (void)hc{side}; (void)hb{side}; (void)kc; (void)kh;")
                for acc in sub:
                    emit_output_accum(
                        W, "    ", f"out{side}[{acc.out_idx}]", acc,
                        use_estrin=use_estrin, estrin_real_type="double",
                    )
                W("}")
                W("")

    # 4-lane outer iket-SIMD pair helper.
    if use_ket_simd:
        W(f"static inline void eval_ket_simd_pair_{psfx}(")
        if shift_on_bra:
            W("    const PhmdSimdPairD& kp,")
            W("    const PrimPairD* __restrict__ bra_prims_1,")
            W("    const PrimPairD* __restrict__ bra_prims_2, int n_bra_prim,")
        else:
            W("    const PhmdSimdPairD& kp, PhmdSimd ket_sn2,")
            W("    const PrimPairD* __restrict__ bra_prims, int n_bra_prim,")
        W("    double rij, double ikx, double ikz, double klx, double klz,")
        if not coplanar:
            if pass_pqy:
                W("    double PQy_s, double PQy2_s,")
            else:
                W("    double PQy2_s,")
        W("    const PhmdCoreParams& core,")
        W("    PhmdSimd* __restrict__ out1, PhmdSimd* __restrict__ out2)")
        W("{")
        emit_ket_setup(
            W, "    ", "PhmdSimd", coplanar=coplanar, live_ket_atoms=live_ket,
            is_pair=True, shift_on_bra=shift_on_bra, kp_is_simd=True,
        )
        if union_ket_tuples:
            W(f"    PhmdSimd k[{len(union_ket_tuples)}];")
            emit_ket_mono_invocation(
                W, "    ", "PhmdSimd", "k", ket_ops, ket_helper_prefix, ket_helper_atoms,
            )
            k_arg = "k"
        else:
            k_arg = "nullptr"
        W(f"    PhmdSimd h1[{n_acc1}] = {{}};")
        W(f"    PhmdSimd h2[{n_acc2}] = {{}};")
        W("    for (int ibra = 0; ibra < n_bra_prim; ++ibra) {")
        W("      const auto& bp = " + ("bra_prims_1[ibra];" if shift_on_bra else "bra_prims[ibra];"))
        pf_stmts = (
            [
                "const PhmdSimd pf_1 = (ket_pf * bp.scale_norm_over_zeta) * inv_sqrtze;",
                "const PhmdSimd pf_2 = (ket_pf * bra_prims_2[ibra].scale_norm_over_zeta) * inv_sqrtze;",
            ]
            if shift_on_bra else
            [
                "const PhmdSimd pf_1 = (ket_pf_1 * bp.scale_norm_over_zeta) * inv_sqrtze;",
                "const PhmdSimd pf_2 = (ket_pf_2 * bp.scale_norm_over_zeta) * inv_sqrtze;",
            ]
        )
        emit_bra_stage1_body(
            W, "      ", "PhmdSimd", bra_is_simd=False,
            L_total=L_total_max, max_m=max_m, max_j=max_j,
            bra_tuples=union_bra_tuples, bra_index=union_bra_index,
            live_bra_atoms=live_bra, core_expr="core", use_estrin=False,
            pf_stmts=pf_stmts,
            acc_specs=[("pf_1", "s1_", "h1", plan1), ("pf_2", "s2_", "h2", plan2)],
        )
        W("    }")
        W(f"    stage2_pair_{psfx}<PhmdSimd, true>(h1, h2, {k_arg}, out1, out2);")
        W("}")
        W("")

    # 4-lane inner ibra-SIMD pair helper.
    W(f"{pair_bra_qual} void eval_bra_simd_pair_{psfx}(")
    if shift_on_bra:
        W("    const PhmdSimdPairD& bp, PhmdSimd bra_sn2,")
        W("    double eta, double Qz, double PQxy2, double ket_pf, double rij,")
    else:
        W("    const PhmdSimdPairD& bp,")
        W("    double eta, double Qz, double PQxy2, double ket_pf_1, double ket_pf_2, double rij,")
    W("    const PhmdCoreParams& core,")
    W("    PhmdSimd* __restrict__ vh1, PhmdSimd* __restrict__ vh2)")
    W("{")
    bra_pf_stmts = (
        [
            "const PhmdSimd pf_1 = (ket_pf * bp.scale_norm_over_zeta) * inv_sqrtze;",
            "const PhmdSimd pf_2 = (ket_pf * bra_sn2) * inv_sqrtze;",
        ]
        if shift_on_bra else
        [
            "const PhmdSimd pf_1 = (ket_pf_1 * bp.scale_norm_over_zeta) * inv_sqrtze;",
            "const PhmdSimd pf_2 = (ket_pf_2 * bp.scale_norm_over_zeta) * inv_sqrtze;",
        ]
    )
    emit_bra_stage1_body(
        W, "    ", "PhmdSimd", bra_is_simd=True,
        L_total=L_total_max, max_m=max_m, max_j=max_j,
        bra_tuples=union_bra_tuples, bra_index=union_bra_index,
        live_bra_atoms=live_bra, core_expr="core", use_estrin=use_estrin,
        pf_stmts=bra_pf_stmts,
        acc_specs=[("pf_1", "s1_", "vh1", plan1), ("pf_2", "s2_", "vh2", plan2)],
    )
    W("}")
    W("")

    # Top-level pair kernel entry point.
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
    if not coplanar:
        W("    const double iky  = ph.xyzik[1];")
    W("    const double ikz  = ph.xyzik[2];")
    W("    const double klx  = ph.xzkl[0];")
    W("    const double klz  = ph.xzkl[1];")
    if not coplanar:
        W("    const double PQy  = -iky;")
        W("    const double PQy2 = PQy * PQy;")
    W("")
    W("    int iket = 0;")
    pqy_call = "" if coplanar else ("PQy, PQy2, " if pass_pqy else "PQy2, ")

    if use_ket_simd:
        W("    if (n_ket_prim >= 2) {")
        W(f"      PhmdSimd v_out1[{n_reps_1}] = {{}};")
        W(f"      PhmdSimd v_out2[{n_reps_2}] = {{}};")
        W("      for (; iket + 2 <= n_ket_prim; iket += 4) {")
        W("        const int rem = n_ket_prim - iket;")
        if shift_on_bra:
            W(f"        eval_ket_simd_pair_{psfx}(")
            W("            rem >= 4 ? load_prim_pair_d_phmd4(ket_prims + iket)")
            W("                     : load_prim_pair_d_phmd_tail(ket_prims + iket, rem),")
            W(f"            bra_prims_1, bra_prims_2, n_bra_prim, rij, ikx, ikz, klx, klz, {pqy_call}ph.core, v_out1, v_out2);")
        else:
            W(f"        eval_ket_simd_pair_{psfx}(")
            W("            rem >= 4 ? load_prim_pair_d_phmd4(ket_prims_1 + iket)")
            W("                     : load_prim_pair_d_phmd_tail(ket_prims_1 + iket, rem),")
            W("            rem >= 4 ? load_scale_norm_phmd4(ket_prims_2 + iket)")
            W("                     : load_scale_norm_phmd_tail(ket_prims_2 + iket, rem),")
            W(f"            bra_prims, n_bra_prim, rij, ikx, ikz, klx, klz, {pqy_call}ph.core, v_out1, v_out2);")
        W("      }")
        for side, n_r, reps in ((1, n_reps_1, active_reps_1), (2, n_reps_2, active_reps_2)):
            if reps == list(range(n_r)):
                W(f"      hsum_phmd_to_scalar_add(v_out{side}, {n_r}, nullptr, result_rotated_{side});")
            else:
                csv = ", ".join(str(r) for r in reps)
                W(f"      static constexpr int kRepMap{side}[{n_r}] = {{{csv}}};")
                W(f"      hsum_phmd_to_scalar_add(v_out{side}, {n_r}, kRepMap{side}, result_rotated_{side});")
        W("    }")

    W("    for (; iket < n_ket_prim; ++iket) {")
    W("      const auto& kp = " + ("ket_prims[iket];" if shift_on_bra else "ket_prims_1[iket];"))
    emit_ket_setup(
        W, "      ", "double", coplanar=coplanar, live_ket_atoms=live_ket,
        is_pair=True, shift_on_bra=shift_on_bra, kp_is_simd=False,
    )
    if union_ket_tuples:
        W(f"      double k[{len(union_ket_tuples)}];")
        emit_ket_mono_invocation(
            W, "      ", "double", "k", ket_ops, ket_helper_prefix, ket_helper_atoms,
        )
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
        W(f"          eval_bra_simd_pair_{psfx}(")
        W("              rem >= 4 ? load_prim_pair_d_phmd4(bra_prims_1 + ibra)")
        W("                       : load_prim_pair_d_phmd_tail(bra_prims_1 + ibra, rem),")
        W("              rem >= 4 ? load_scale_norm_phmd4(bra_prims_2 + ibra)")
        W("                       : load_scale_norm_phmd_tail(bra_prims_2 + ibra, rem),")
        W("              eta, Qz, PQxy2, ket_pf, rij, ph.core, vh1, vh2);")
    else:
        W(f"          eval_bra_simd_pair_{psfx}(")
        W("              rem >= 4 ? load_prim_pair_d_phmd4(bra_prims + ibra)")
        W("                       : load_prim_pair_d_phmd_tail(bra_prims + ibra, rem),")
        W("              eta, Qz, PQxy2, ket_pf_1, ket_pf_2, rij, ph.core, vh1, vh2);")
    W("        }")
    W(f"        hsum_phmd_to_scalar_add(vh1, {n_acc1}, nullptr, h1);")
    W(f"        hsum_phmd_to_scalar_add(vh2, {n_acc2}, nullptr, h2);")
    W("      }")

    W("      for (; ibra < n_bra_prim; ++ibra) {")
    W("        const auto& bp = " + ("bra_prims_1[ibra];" if shift_on_bra else "bra_prims[ibra];"))
    scalar_pf_stmts = (
        [
            "const double pf_1 = ket_pf * bp.scale_norm_over_zeta * inv_sqrtze;",
            "const double pf_2 = ket_pf * bra_prims_2[ibra].scale_norm_over_zeta * inv_sqrtze;",
        ]
        if shift_on_bra else
        [
            "const double pf_1 = ket_pf_1 * bp.scale_norm_over_zeta * inv_sqrtze;",
            "const double pf_2 = ket_pf_2 * bp.scale_norm_over_zeta * inv_sqrtze;",
        ]
    )
    emit_bra_stage1_body(
        W, "        ", "double", bra_is_simd=False,
        L_total=L_total_max, max_m=max_m, max_j=max_j,
        bra_tuples=union_bra_tuples, bra_index=union_bra_index,
        live_bra_atoms=live_bra, core_expr="ph.core", use_estrin=use_estrin,
        pf_stmts=scalar_pf_stmts,
        acc_specs=[("pf_1", "s1_", "h1", plan1), ("pf_2", "s2_", "h2", plan2)],
    )
    W("      }  // bra")

    if use_ket_simd:
        W(f"      stage2_pair_{psfx}<double, false>(h1, h2, {k_arg}, result_rotated_1, result_rotated_2);")
    else:
        blk_sz = 192
        n_b1 = max(1, (n_reps_1 + blk_sz - 1) // blk_sz)
        n_b2 = max(1, (n_reps_2 + blk_sz - 1) // blk_sz)
        if use_bm_cse:
            n_hc1 = max(len(s2p.bra_cubes_1), 1)
            n_hb1 = max(len(s2p.bra_hoist_1), 1)
            n_hc2 = max(len(s2p.bra_cubes_2), 1)
            n_hb2 = max(len(s2p.bra_hoist_2), 1)
            n_kc = max(len(s2p.ket_cubes), 1)
            n_kh = max(len(s2p.ket_hoist), 1)
            n_bm_tot = n_hc1 + n_hb1 + n_hc2 + n_hb2 + n_kc + n_kh
            if n_bm_tot > 512:
                W(f"      double* bm_scr = phmd_tn_scratch().bm_buf({n_bm_tot});")
                W("      double* hc1 = bm_scr;")
                W(f"      double* hb1 = hc1 + {n_hc1};")
                W(f"      double* hc2 = hb1 + {n_hb1};")
                W(f"      double* hb2 = hc2 + {n_hc2};")
                W(f"      double* kc  = hb2 + {n_hb2};")
                W(f"      double* kh  = kc  + {n_kc};")
            else:
                W(f"      double hc1[{n_hc1}], hb1[{n_hb1}], hc2[{n_hc2}], "
                  f"hb2[{n_hb2}], kc[{n_kc}], kh[{n_kh}];")
            W(f"      prep_bm_pair_{psfx}(h1, h2, {k_arg}, hc1, hb1, hc2, hb2, kc, kh);")
            for b in range(n_b1):
                W(f"      stage2_pair1_{psfx}_b{b}(h1, {k_arg}, hc1, hb1, kc, kh, result_rotated_1);")
            for b in range(n_b2):
                W(f"      stage2_pair2_{psfx}_b{b}(h2, {k_arg}, hc2, hb2, kc, kh, result_rotated_2);")
        else:
            for b in range(n_b1):
                W(f"      stage2_pair1_{psfx}_b{b}(h1, {k_arg}, result_rotated_1);")
            for b in range(n_b2):
                W(f"      stage2_pair2_{psfx}_b{b}(h2, {k_arg}, result_rotated_2);")
    W("    }  // ket")

    for side, pl in ((1, plan1), (2, plan2)):
        copies = [
            (idx, rep) for idx, rep in sorted(pl['representative_of'].items())
            if idx != rep and pl['reduced_groups'].get(rep)
        ]
        if copies:
            W("")
            for idx, rep in copies:
                W(f"    result_rotated_{side}[{idx}] = result_rotated_{side}[{rep}];")
    W("}")
    return "\n".join(lines)


# ---- Parallel Pair Sharding ------------------------------------------------

def _pair_worker(args):
    t1, slot, t2, coplanar = args
    code = gen_kernel_ph_pair_batched(
        *t1, *t2, shift_on_bra=(slot < 2), slot=slot, coplanar=coplanar)
    return code.count("\n") + 1, code


def gen_pair_shard_files(out_dir: str, n_shards: int = 16, coplanar: bool = False) -> list[str]:
    """Write dispatch `.inc` and `n_shards` line-balanced pair kernel TUs."""
    os.makedirs(out_dir, exist_ok=True)
    written: list[str] = []

    if coplanar:
        inc_path = os.path.join(out_dir, "phmd_coplanar_dispatch.inc")
        with open(inc_path, "w", encoding="utf-8") as f:
            f.write(gen_coplanar_dispatch_header())
        written.append(inc_path)
    else:
        inc_path = os.path.join(out_dir, "phmd_pair_dispatch.inc")
        with open(inc_path, "w", encoding="utf-8") as f:
            f.write(gen_pair_dispatch_header())
        written.append(inc_path)

    pairs = build_pair_dedup_list()
    tasks = [(t1, slot, t2, coplanar) for t1, slot, t2 in pairs]
    n_workers = min(8, os.cpu_count() or 1)
    if n_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            rendered = list(ex.map(_pair_worker, tasks))
    else:
        rendered = [_pair_worker(t) for t in tasks]

    rem_lines = sum(nl for nl, _ in rendered)
    idx = 0
    n_items = len(rendered)
    stem = "md_d_kern_ph_pairs_coplanar" if coplanar else "md_d_kern_ph_pairs"
    for shard in range(n_shards):
        rem_shards = n_shards - shard
        target = rem_lines / rem_shards if rem_shards > 0 else rem_lines
        max_take = n_items - (rem_shards - 1)
        body = [gen_ph_header(coplanar=coplanar)]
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
        shard_path = os.path.join(out_dir, f"{stem}_{shard:02d}.cpp")
        with open(shard_path, "w", encoding="utf-8") as f:
            f.write(wrap_translation_unit("\n".join(body)))
        written.append(shard_path)
    return written
