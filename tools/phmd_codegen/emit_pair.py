# SPDX-License-Identifier: Apache-2.0
"""Pure C++ kernel emitter for batched (raised + lowered) PH+MD pair kernels."""

from __future__ import annotations

from .algebra import build_cse_plan
from .emit_common import (
    emit_bra_stage1_body,
    emit_chunked_bm_prep,
    emit_chunked_ket_mono_helpers,
    emit_ket_mono_invocation,
    emit_ket_setup,
    emit_output_accum,
    fmt_lincomb,
)
from .ir import BmStage2PairPlan
from .optimize import (
    build_ket_monomial_dag,
    build_stage2_pair_plan,
    maybe_reorder_tsp,
)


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
                emit_chunked_bm_prep(
                    W, f"prep_bm_pair_b1_{psfx}", "h1", "hc1", "hb1",
                    s2p.bra_cubes_1, s2p.bra_hoist_1, use_estrin=use_estrin,
                )
                emit_chunked_bm_prep(
                    W, f"prep_bm_pair_b2_{psfx}", "h2", "hc2", "hb2",
                    s2p.bra_cubes_2, s2p.bra_hoist_2, use_estrin=use_estrin,
                )
                emit_chunked_bm_prep(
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
