# SPDX-License-Identifier: Apache-2.0
"""Pure C++ kernel emitters for single and split-block PH+MD ERI kernels."""

from __future__ import annotations

from .algebra import build_cse_plan
from .emit_common import (
    emit_bra_stage1_body,
    emit_chunked_bm_prep,
    emit_chunked_ket_mono_helpers,
    emit_ket_mono_invocation,
    emit_ket_setup,
    emit_output_accum,
    emit_tn_uv_hybrid_helpers,
    fmt_lincomb,
    gen_ph_header,
)
from .ir import BmStage2SinglePlan, OutputAccum, TnUvPlan
from .optimize import (
    build_ket_monomial_dag,
    build_stage2_single_plan,
    build_tn_uv_hybrid_plan,
    maybe_reorder_tsp,
)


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

def emit_single_or_split_kernel(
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
        emit_tn_uv_hybrid_helpers(
            W, sfx, plan, uv_plan, ket_ops, ket_helper_prefix, ket_helper_atoms, use_estrin,
        )

    # Emit Stage-2 helpers (monolithic compact, chunked scalar, or split-driver BM prep).
    n_stage2_blocks = 0
    if is_split:
        emit_chunked_bm_prep(
            W, f"prep_bm_bra_{sfx}", "h", "hc", "hb",
            s2.bra_cubes, s2.bra_hoist, use_estrin=False,
        )
        emit_chunked_bm_prep(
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
            emit_chunked_bm_prep(
                W, f"prep_bm_bra_{sfx}", "h", "hc", "hb",
                s2.bra_cubes, s2.bra_hoist, use_estrin=use_estrin,
            )
            emit_chunked_bm_prep(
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
    return emit_single_or_split_kernel(
        plan, s2, rep_accums, uv_plan, use_ket_simd=use_ket_simd, split_nblocks=None,
    )
