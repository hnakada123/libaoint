# SPDX-License-Identifier: Apache-2.0
"""Unified pure C++ kernel emitter for single and batched-pair PH+MD ERI kernels.

Unifies single-quartet (`N = 1`) and raised+lowered derivative-pair (`N = 2`)
PH+MD emission into one code path:
  * Single templated Stage-1 bra primitive helper (`stage1_bra_step_*`) per
    kernel instead of 3 duplicated Stage-1 expansions.
  * Unified contiguous accumulator vector `h[0 .. sum(n_acc) - 1]` and shared
    BM-CSE (`hc`, `hb`, `kc`, `kh`) across targets for compact (`<= 200 / 220`
    rep) kernels.
  * Exclusive `TN-UV-Hybrid` Stage-2 (`eval_U<Real>` + `eval_V<Real>` + 1-pass
    `assemble_uv_out`) for all large single and derivative-pair kernels across
    all `n_ket_prim >= 1`, eliminating the redundant second scalar BM-CSE
    Stage-2 copy (~150k+ lines of duplicate generated C++) while giving
    `n_ket_prim in {2, 3}` outer 4-ket SIMD acceleration as well.
"""

from __future__ import annotations

from .algebra import build_cse_plan
from .emit_common import (
    emit_chunked_ket_mono_helpers,
    emit_ket_mono_invocation,
    emit_ket_setup,
    emit_output_accum,
    emit_stage1_bra_template,
    emit_tn_uv_hybrid_helpers,
    fmt_lincomb,
)
from .ir import BmStage2Plan, TnUvPlan
from .optimize import (
    build_ket_monomial_dag,
    build_stage2_multi_plan,
    build_tn_uv_hybrid_plan,
)


def emit_phmd_kernel(
    plans: list[dict],
    fn_name: str,
    sfx: str,
    banner: list[str],
    shift_on_bra: bool = True,
) -> str:
    """Emit a 1-target (single) or 2-target (batched raised+lowered pair) PH+MD kernel."""
    n_targets = len(plans)
    assert n_targets in (1, 2)
    is_pair = (n_targets == 2)
    coplanar = plans[0]['coplanar']

    h_offsets: list[int] = []
    n_acc_tot = 0
    for p in plans:
        h_offsets.append(n_acc_tot)
        n_acc_tot += len(p['acc_keys'])

    L_total_max = max(p['L_total'] for p in plans)
    max_m = max(p['max_m'] for p in plans)
    max_j = max(p['max_j'] for p in plans)

    if n_targets == 1:
        p0 = plans[0]
        union_bra_tuples = p0['nontriv_bra']
        union_bra_index = p0['bra_mono_index']
        union_ket_tuples = p0['hoisted']
        union_ket_index = p0['ket_mono_indices']
        live_bra = p0['live_bra_atoms']
        live_ket = p0['live_ket_atoms']
    else:
        union_bra_tuples = sorted(set(plans[0]['nontriv_bra']) | set(plans[1]['nontriv_bra']))
        union_bra_index = {bt: i for i, bt in enumerate(union_bra_tuples)}
        union_ket_tuples = sorted(
            set(plans[0]['hoisted']) | set(plans[1]['hoisted']),
            key=lambda t: (sum(t), t),
        )
        union_ket_index = {kt: i for i, kt in enumerate(union_ket_tuples)}
        live_bra = plans[0]['live_bra_atoms'] | plans[1]['live_bra_atoms']
        live_ket = plans[0]['live_ket_atoms'] | plans[1]['live_ket_atoms']

    pass_pqy = (not coplanar) and ('PQy' in live_ket)

    raw_rep_counts = [
        sum(
            1 for idx in p['reduced_groups']
            if p['representative_of'].get(idx) == idx and p['reduced_groups'][idx]
        )
        for p in plans
    ]
    n_reps_tot = sum(raw_rep_counts)
    ket_simd_lim = 200 if n_targets == 1 else 220

    use_ket_simd = all(r > 0 for r in raw_rep_counts) and (n_reps_tot <= ket_simd_lim)
    use_bm_cse = (n_reps_tot >= 16)
    use_estrin = not use_ket_simd

    s2: BmStage2Plan | None = None
    uv_plan: TnUvPlan | None = None
    if use_ket_simd:
        s2 = build_stage2_multi_plan(
            plans, union_ket_index, len(union_ket_tuples),
            use_bm_cse=use_bm_cse, use_estrin=False,
        )
        active_reps_by_t = [[acc.out_idx for acc in accs] for accs in s2.target_accums]
    else:
        uv_plan = build_tn_uv_hybrid_plan(plans, union_ket_index, len(union_ket_tuples))
        active_reps_by_t = [[acc.out_idx for acc in accs] for accs in uv_plan.target_accums]

    n_reps_by_t = [len(r) for r in active_reps_by_t]
    ket_ops = build_ket_monomial_dag(union_ket_tuples, union_ket_index, min_depth=use_estrin)

    s2_qual = "static inline" if sum(n_reps_by_t) <= 128 else "PHMD_NOINLINE static"
    bra_qual = "static inline" if n_acc_tot <= 64 else "PHMD_NOINLINE static"
    stage1_fn = f"stage1_bra_step_{sfx}"

    lines: list[str] = list(banner)
    W = lines.append

    # Optional chunked ket-monomial helper.
    ket_helper_prefix = f"build_ket_monos_{sfx}"
    ket_helper_atoms = emit_chunked_ket_mono_helpers(W, ket_helper_prefix, ket_ops, live_ket)

    # Single templated Stage-1 bra primitive helper shared across all execution paths.
    emit_stage1_bra_template(
        W, stage1_fn, bra_qual, plans, h_offsets,
        is_pair=is_pair, shift_on_bra=shift_on_bra,
        L_total=L_total_max, max_m=max_m, max_j=max_j,
        bra_tuples=union_bra_tuples, bra_index=union_bra_index,
        live_bra_atoms=live_bra, use_estrin=use_estrin,
    )

    if uv_plan is not None:
        emit_tn_uv_hybrid_helpers(
            W, sfx, stage1_fn,
            coplanar=coplanar, live_ket=live_ket,
            n_acc_tot=n_acc_tot, n_k1=1 + len(union_ket_tuples),
            is_pair=is_pair, shift_on_bra=shift_on_bra,
            uv_plan=uv_plan, ket_ops=ket_ops,
            ket_helper_prefix=ket_helper_prefix, ket_helper_atoms=ket_helper_atoms,
        )
    else:
        assert s2 is not None
        out_params = ", ".join(f"Real* __restrict__ out_{t}" for t in range(n_targets))
        out_voids = " ".join(f"(void)out_{t};" for t in range(n_targets))
        W("template <typename Real, bool CompactOut>")
        W(f"{s2_qual} void stage2_eri_{sfx}(")
        W("    const Real* __restrict__ h,")
        W("    const Real* __restrict__ k,")
        W(f"    {out_params})")
        W("{")
        W(f"    (void)h; (void)k; {out_voids}")
        if use_bm_cse:
            for arr, defs in (
                ("hc", s2.bra_cubes),
                ("hb", s2.bra_hoist),
                ("kc", s2.ket_cubes),
                ("kh", s2.ket_hoist),
            ):
                if defs:
                    W(f"    Real {arr}[{len(defs)}];")
                    for d in defs:
                        W(f"    {arr}[{d.dst_idx}] = {fmt_lincomb(d.expr, use_estrin=False)};")
        for t, rep_accums in enumerate(s2.target_accums):
            for r_slot, acc in enumerate(rep_accums):
                emit_output_accum(
                    W, "    ", f"out_{t}[CompactOut ? {r_slot} : {acc.out_idx}]",
                    acc, use_estrin=False,
                )
        W("}")
        W("")

        # 4-lane outer iket-SIMD helper for compact kernels.
        out_simd_params = ", ".join(f"PhmdSimd* __restrict__ out_{t}" for t in range(n_targets))
        out_args = ", ".join(f"out_{t}" for t in range(n_targets))
        W(f"static inline void eval_ket_simd_{sfx}(")
        if is_pair and shift_on_bra:
            W("    const PhmdSimdPairD& kp,")
            W("    const PrimPairD* __restrict__ bra_prims_0,")
            W("    const PrimPairD* __restrict__ bra_prims_1, int n_bra_prim,")
        elif is_pair:
            W("    const PhmdSimdPairD& kp, PhmdSimd ket_sn1,")
            W("    const PrimPairD* __restrict__ bra_prims_0, int n_bra_prim,")
        else:
            W("    const PhmdSimdPairD& kp,")
            W("    const PrimPairD* __restrict__ bra_prims_0, int n_bra_prim,")
        W("    double rij, double ikx, double ikz, double klx, double klz,")
        if not coplanar:
            if pass_pqy:
                W("    double PQy_s, double PQy2_s,")
            else:
                W("    double PQy2_s,")
        W("    const PhmdCoreParams& core,")
        W(f"    {out_simd_params})")
        W("{")
        emit_ket_setup(
            W, "    ", "PhmdSimd", coplanar=coplanar, live_ket_atoms=live_ket,
            is_pair=is_pair, shift_on_bra=shift_on_bra, kp_is_simd=True,
        )
        if union_ket_tuples:
            W(f"    PhmdSimd k[{len(union_ket_tuples)}];")
            emit_ket_mono_invocation(
                W, "    ", "PhmdSimd", "k", ket_ops, ket_helper_prefix, ket_helper_atoms,
            )
            k_arg = "k"
        else:
            k_arg = "nullptr"
        W(f"    PhmdSimd h[{n_acc_tot}] = {{}};")
        W("    for (int ibra = 0; ibra < n_bra_prim; ++ibra) {")
        if is_pair and shift_on_bra:
            W(f"      {stage1_fn}<double, PhmdSimd>("
              "bra_prims_0[ibra], bra_prims_1[ibra].scale_norm_over_zeta, "
              "eta, Qz, PQxy2, ket_pf_0, rij, core, h);")
        elif is_pair:
            W(f"      {stage1_fn}<double, PhmdSimd>("
              "bra_prims_0[ibra], eta, Qz, PQxy2, ket_pf_0, ket_pf_1, rij, core, h);")
        else:
            W(f"      {stage1_fn}<double, PhmdSimd>("
              "bra_prims_0[ibra], eta, Qz, PQxy2, ket_pf_0, rij, core, h);")
        W("    }")
        W(f"    stage2_eri_{sfx}<PhmdSimd, true>(h, {k_arg}, {out_args});")
        W("}")
        W("")

    # Top-level kernel entry point.
    W(f"void {fn_name}(")
    if is_pair and shift_on_bra:
        W("    const PrimPairD* bra_prims_0, const PrimPairD* bra_prims_1, int n_bra_prim,")
        W("    const PrimPairD* ket_prims_0, int n_ket_prim,")
    elif is_pair:
        W("    const PrimPairD* bra_prims_0, int n_bra_prim,")
        W("    const PrimPairD* ket_prims_0, const PrimPairD* ket_prims_1, int n_ket_prim,")
    else:
        W("    const PrimPairD* bra_prims_0, int n_bra_prim,")
        W("    const PrimPairD* ket_prims_0, int n_ket_prim,")
    W("    const PhRotation& ph,")
    for t in range(n_targets):
        comma = "," if t + 1 < n_targets else ")"
        W(f"    double* __restrict__ out_{t}{comma}")
    W("{")
    for t, p in enumerate(plans):
        W(f"    for (int i = 0; i < {p['neri']}; ++i) out_{t}[i] = 0.0;")
    W("    if (n_bra_prim <= 0 || n_ket_prim <= 0) return;")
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

    def _emit_ket4_call(fn_callee: str, trailing_args: str):
        W(f"        {fn_callee}(")
        W("            rem >= 4 ? load_prim_pair_d_phmd4(ket_prims_0 + iket)")
        W("                     : load_prim_pair_d_phmd_tail(ket_prims_0 + iket, rem),")
        if is_pair and shift_on_bra:
            W(f"            bra_prims_0, bra_prims_1, n_bra_prim, rij, ikx, ikz, klx, klz, {pqy_call}ph.core, {trailing_args});")
        elif is_pair:
            W("            rem >= 4 ? load_scale_norm_phmd4(ket_prims_1 + iket)")
            W("                     : load_scale_norm_phmd_tail(ket_prims_1 + iket, rem),")
            W(f"            bra_prims_0, n_bra_prim, rij, ikx, ikz, klx, klz, {pqy_call}ph.core, {trailing_args});")
        else:
            W(f"            bra_prims_0, n_bra_prim, rij, ikx, ikz, klx, klz, {pqy_call}ph.core, {trailing_args});")

    if uv_plan is not None:
        n_e = uv_plan.n_e
        out_args = ", ".join(f"out_{t}" for t in range(n_targets))
        W("    auto& tn_scr = phmd_tn_scratch();")
        W(f"    double* __restrict__ w_tot = tn_scr.w_tot_zero({n_e});")
        W("    if (n_ket_prim >= 2) {")
        W(f"      PhmdSimd* __restrict__ vw = tn_scr.vw_zero({n_e});")
        W("      for (; iket + 2 <= n_ket_prim; iket += 4) {")
        W("        const int rem = n_ket_prim - iket;")
        _emit_ket4_call(f"eval_ket4_uv_{sfx}", "vw")
        W("      }")
        W(f"      hsum_phmd_to_scalar_add(vw, {n_e}, nullptr, w_tot);")
        W("    }")
        W("    for (; iket < n_ket_prim; ++iket) {")
        if is_pair and shift_on_bra:
            W(f"      eval_ket1_uv_{sfx}("
              f"ket_prims_0, iket, bra_prims_0, bra_prims_1, n_bra_prim, "
              f"rij, ikx, ikz, klx, klz, {pqy_call}ph.core, w_tot);")
        elif is_pair:
            W(f"      eval_ket1_uv_{sfx}("
              f"ket_prims_0, ket_prims_1, iket, bra_prims_0, n_bra_prim, "
              f"rij, ikx, ikz, klx, klz, {pqy_call}ph.core, w_tot);")
        else:
            W(f"      eval_ket1_uv_{sfx}("
              f"ket_prims_0, iket, bra_prims_0, n_bra_prim, "
              f"rij, ikx, ikz, klx, klz, {pqy_call}ph.core, w_tot);")
        W("    }")
        W(f"    assemble_uv_out_{sfx}(w_tot, {out_args});")
    else:
        W("    if (n_ket_prim >= 2) {")
        for t, n_r in enumerate(n_reps_by_t):
            W(f"      PhmdSimd v_out_{t}[{max(n_r, 1)}] = {{}};")
        W("      for (; iket + 2 <= n_ket_prim; iket += 4) {")
        W("        const int rem = n_ket_prim - iket;")
        v_args = ", ".join(f"v_out_{t}" for t in range(n_targets))
        _emit_ket4_call(f"eval_ket_simd_{sfx}", v_args)
        W("      }")
        for t, (n_r, reps) in enumerate(zip(n_reps_by_t, active_reps_by_t)):
            if n_r == 0:
                continue
            if reps == list(range(n_r)):
                W(f"      hsum_phmd_to_scalar_add(v_out_{t}, {n_r}, nullptr, out_{t});")
            else:
                csv = ", ".join(str(r) for r in reps)
                W(f"      static constexpr int kRepMap_{t}[{n_r}] = {{{csv}}};")
                W(f"      hsum_phmd_to_scalar_add(v_out_{t}, {n_r}, kRepMap_{t}, out_{t});")
        W("    }")

        W("    for (; iket < n_ket_prim; ++iket) {")
        W("      const auto& kp = ket_prims_0[iket];")
        emit_ket_setup(
            W, "      ", "double", coplanar=coplanar, live_ket_atoms=live_ket,
            is_pair=is_pair, shift_on_bra=shift_on_bra, kp_is_simd=False,
        )
        if union_ket_tuples:
            W(f"      double k[{len(union_ket_tuples)}];")
            emit_ket_mono_invocation(
                W, "      ", "double", "k", ket_ops, ket_helper_prefix, ket_helper_atoms,
            )
            k_arg = "k"
        else:
            k_arg = "nullptr"

        W(f"      double h[{n_acc_tot}] = {{}};")
        W("      int ibra = 0;")
        W("      if (n_bra_prim >= 2) {")
        W(f"        PhmdSimd vh[{n_acc_tot}] = {{}};")
        W("        for (; ibra + 2 <= n_bra_prim; ibra += 4) {")
        W("          const int rem = n_bra_prim - ibra;")
        W(f"          {stage1_fn}<PhmdSimd, PhmdSimd>(")
        W("              rem >= 4 ? load_prim_pair_d_phmd4(bra_prims_0 + ibra)")
        W("                       : load_prim_pair_d_phmd_tail(bra_prims_0 + ibra, rem),")
        if is_pair and shift_on_bra:
            W("              rem >= 4 ? load_scale_norm_phmd4(bra_prims_1 + ibra)")
            W("                       : load_scale_norm_phmd_tail(bra_prims_1 + ibra, rem),")
            W("              eta, Qz, PQxy2, ket_pf_0, rij, ph.core, vh);")
        elif is_pair:
            W("              eta, Qz, PQxy2, ket_pf_0, ket_pf_1, rij, ph.core, vh);")
        else:
            W("              eta, Qz, PQxy2, ket_pf_0, rij, ph.core, vh);")
        W("        }")
        W(f"        hsum_phmd_to_scalar_add(vh, {n_acc_tot}, nullptr, h);")
        W("      }")

        W("      for (; ibra < n_bra_prim; ++ibra) {")
        if is_pair and shift_on_bra:
            W(f"        {stage1_fn}<double, double>("
              "bra_prims_0[ibra], bra_prims_1[ibra].scale_norm_over_zeta, "
              "eta, Qz, PQxy2, ket_pf_0, rij, ph.core, h);")
        elif is_pair:
            W(f"        {stage1_fn}<double, double>("
              "bra_prims_0[ibra], eta, Qz, PQxy2, ket_pf_0, ket_pf_1, rij, ph.core, h);")
        else:
            W(f"        {stage1_fn}<double, double>("
              "bra_prims_0[ibra], eta, Qz, PQxy2, ket_pf_0, rij, ph.core, h);")
        W("      }  // bra")

        out_args = ", ".join(f"out_{t}" for t in range(n_targets))
        W(f"      stage2_eri_{sfx}<double, false>(h, {k_arg}, {out_args});")
        W("    }  // ket")

    for t, pl in enumerate(plans):
        copies = [
            (idx, rep) for idx, rep in sorted(pl['representative_of'].items())
            if idx != rep and pl['reduced_groups'].get(rep)
        ]
        if copies:
            W("")
            for idx, rep in copies:
                W(f"    out_{t}[{idx}] = out_{t}[{rep}];")
    W("}")
    return "\n".join(lines)


def gen_kernel_ph(la: int, lb: int, lc: int, ld: int, coplanar: bool = False) -> str:
    """Generate one SIMD-vectorized PH+MD kernel (general 3D or coplanar PQy==0)."""
    plan = build_cse_plan(la, lb, lc, ld, coplanar=coplanar)
    tag = f"{la}{lb}{lc}{ld}"
    sfx = f"{tag}_coplanar" if coplanar else tag
    name = f"compute_eri_{tag}_ph_coplanar" if coplanar else f"compute_eri_{tag}_ph"
    mode_lbl = "Coplanar (PQy==0)" if coplanar else "General 3D"
    banner = [
        f"// ({la}{lb}|{lc}{ld}) {mode_lbl} PH+MD kernel: "
        f"{plan['neri']} integrals, L_total={plan['L_total']}, {len(plan['acc_keys'])} accumulators.",
    ]
    return emit_phmd_kernel([plan], fn_name=name, sfx=sfx, banner=banner)


def gen_kernel_ph_pair_batched(
    la1: int, lb1: int, lc1: int, ld1: int,
    la2: int, lb2: int, lc2: int, ld2: int,
    shift_on_bra: bool = True,
    slot: int | None = None,
    coplanar: bool = False,
) -> str:
    """Generate a batched raised+lowered PH+MD pair kernel via the unified emitter."""
    cop_sfx = "_coplanar" if coplanar else ""
    if slot is not None:
        ptag = f"{la1}{lb1}{lc1}{ld1}_s{slot}"
        name = f"compute_eri_pair_{ptag}_ph{cop_sfx}"
    else:
        ptag = f"{la1}{lb1}{lc1}{ld1}_{la2}{lb2}{lc2}{ld2}" + ("" if shift_on_bra else "_ket")
        name = f"compute_eri_pair_{ptag[:9]}_ph" + ("" if shift_on_bra else "_ket") + cop_sfx
    psfx = f"pair_{ptag}{cop_sfx}"

    plan1 = build_cse_plan(la1, lb1, lc1, ld1, coplanar=coplanar)
    plan2 = build_cse_plan(la2, lb2, lc2, ld2, coplanar=coplanar)
    banner = [
        f"// Batched ({la1}{lb1}|{lc1}{ld1}) + ({la2}{lb2}|{lc2}{ld2})"
        f" {'coplanar ' if coplanar else ''}PH+MD pair kernel.",
    ]
    return emit_phmd_kernel(
        [plan1, plan2], fn_name=name, sfx=psfx, banner=banner, shift_on_bra=shift_on_bra,
    )
