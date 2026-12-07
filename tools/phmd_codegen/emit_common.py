# SPDX-License-Identifier: Apache-2.0
"""Sign-aware C++ expression formatting and shared Stage-1/BM/TN-UV emitters.

Pure string builders with no filesystem or multiprocessing side effects:
  * Sign-aware linear and Estrin binary-tree rendering (zero `+ -`, `* -`, or
    `+= -` anywhere in generated C++).
  * Exact liveness-driven Stage-1 emission (zero regex local pruning or dead
    `(void)` hacks).
  * Consistent `<= 512`-statement automatic chunking for BM prep, TN-UV `U`/`V`,
    and large ket-monomial DAGs.
"""

from __future__ import annotations

from .algebra import BRA_ATOM_NAMES, KET_ATOM_NAMES
from .ir import AssignDef, KetDagOp, LinComb, OutputAccum, ProdTerm, TnUvPlan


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

def emit_chunked_bm_prep(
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


def emit_uv_stage_eval(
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

def emit_tn_uv_hybrid_helpers(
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

    emit_uv_stage_eval(
        W, f"eval_U_simd_{sfx}", f"prep_uc_simd_{sfx}",
        "h", "uc", "u", uv_plan.u_cubes, uv_plan.u_stmts, chunk=512,
    )
    emit_uv_stage_eval(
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
