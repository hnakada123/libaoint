# SPDX-License-Identifier: Apache-2.0
"""Typed Intermediate Representation (IR) for PH+MD ERI kernels.

All optimization passes (Brayton-McMullen cube extraction, alias folding,
TSP/2-opt ordering, and multi-target TN-UV bipartite planning) operate
exclusively on these typed structures rather than C++ strings or identifier
names, keeping C++ syntax strictly confined to `emit_common.py` / `emit_cxx.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterator


class VarSpace(Enum):
    """Typed storage space for Stage-2 and TN-UV intermediate variables."""

    CONST = "const"
    H = "h"          # Stage-1 bra accumulators
    HC = "hc"        # Stage-2 bra 2-literal cubes
    HB = "hb"        # Stage-2 hoisted bra linear forms
    K = "k"          # Stage-2 ket monomials
    KC = "kc"        # Stage-2 ket 2-literal cubes
    KH = "kh"        # Stage-2 hoisted ket linear forms
    K1 = "k1"        # TN-UV unit-prefixed ket monomials (k1[0] == 1)
    UC = "uc"        # TN-UV bra-side 2-literal cubes
    VC = "vc"        # TN-UV ket-side 2-literal cubes
    W = "w"          # TN-UV bipartite (U, V) edge products
    WC = "wc"        # TN-UV output-side edge 2-literal cubes

    @property
    def is_bra_or_edge(self) -> bool:
        """True for bra-side spaces and reduced bipartite edge spaces (TSP grouping)."""
        return self in (
            VarSpace.H,
            VarSpace.HC,
            VarSpace.HB,
            VarSpace.UC,
            VarSpace.W,
            VarSpace.WC,
        )


@dataclass(frozen=True, slots=True)
class VarRef:
    """Typed reference to element `idx` in `space` (or constant 1 when `VarSpace.CONST`)."""

    space: VarSpace
    idx: int

    @property
    def is_const(self) -> bool:
        return self.space is VarSpace.CONST


CONST_ONE = VarRef(VarSpace.CONST, 0)


@dataclass(frozen=True, slots=True)
class LinComb:
    """Exact integer linear combination `sum_i coeff_i * var_i` (all coeff_i != 0)."""

    terms: tuple[tuple[VarRef, int], ...]

    @staticmethod
    def from_dict(
        d: dict[int, int],
        var_fn,
        const_slot: int | None = None,
    ) -> LinComb:
        """Build a canonical LinComb placing `const_slot` last so `Real` leads."""
        keys = sorted(
            (v for v, c in d.items() if c != 0),
            key=(lambda v: (v == const_slot, v)) if const_slot is not None else None,
        )
        return LinComb(tuple((var_fn(v), int(d[v])) for v in keys))

    @staticmethod
    def single(var: VarRef, coeff: int = 1) -> LinComb:
        if coeff == 0:
            return LinComb(())
        return LinComb(((var, coeff),))

    def is_zero(self) -> bool:
        return not self.terms

    def is_multi(self) -> bool:
        return len(self.terms) > 1

    def normalize_sign(self) -> tuple[int, LinComb]:
        """Return `(sign, normalized)` where the leading term has positive coeff."""
        if not self.terms:
            return 1, self
        if self.terms[0][1] < 0:
            return -1, LinComb(tuple((v, -c) for v, c in self.terms))
        return 1, self

    def used_vars(self) -> Iterator[VarRef]:
        for v, _ in self.terms:
            if not v.is_const:
                yield v


@dataclass(frozen=True, slots=True)
class ProdTerm:
    """Normalized product `coeff * bra * ket` (or `coeff * bra` when `ket is None`).

    Invariants enforced by `make_prod_term`:
      * `coeff != 0`
      * `bra` is non-empty and its leading term has a positive coefficient.
      * If `ket` is not None, `ket` is non-empty, not purely constant, and its
        leading term has a positive coefficient.
      * Any single-term non-const factor has unit coefficient (+1), with its
        scalar multiplier folded into `coeff`.
    """

    coeff: int
    bra: LinComb
    ket: LinComb | None = None

    def used_vars(self) -> Iterator[VarRef]:
        yield from self.bra.used_vars()
        if self.ket is not None:
            yield from self.ket.used_vars()


def make_prod_term(coeff: int, bra: LinComb, ket: LinComb | None = None) -> ProdTerm | None:
    """Construct a sign- and scale-normalized `ProdTerm`, or None if identically zero."""
    if coeff == 0 or bra.is_zero():
        return None

    # Normalize bra sign and single-term scale.
    if len(bra.terms) == 1:
        bv, bc = bra.terms[0]
        coeff *= bc
        bra = LinComb(((bv, 1),))
    else:
        bsign, bra = bra.normalize_sign()
        coeff *= bsign

    # Normalize ket constant, sign, and single-term scale.
    if ket is not None:
        if ket.is_zero():
            return None
        if len(ket.terms) == 1:
            kv, kc = ket.terms[0]
            coeff *= kc
            if kv.is_const:
                ket = None
            else:
                ket = LinComb(((kv, 1),))
        else:
            ksign, ket = ket.normalize_sign()
            coeff *= ksign

    if coeff == 0:
        return None
    return ProdTerm(coeff=coeff, bra=bra, ket=ket)


@dataclass(frozen=True, slots=True)
class OutputAccum:
    """One Stage-2 output representative accumulation `out[out_idx] += sum(terms)`."""

    out_idx: int
    terms: tuple[ProdTerm, ...]

    def used_vars(self) -> Iterator[VarRef]:
        for t in self.terms:
            yield from t.used_vars()


@dataclass(frozen=True, slots=True)
class AssignDef:
    """One temporary array assignment `arr[dst_idx] = expr`."""

    dst_idx: int
    expr: LinComb


@dataclass(frozen=True, slots=True)
class BmStage2Plan:
    """Unified single- and multi-target Stage-2 BM-CSE plan over contiguous `h`."""

    use_bm_cse: bool
    use_estrin: bool
    bra_cubes: list[AssignDef]
    bra_hoist: list[AssignDef]
    ket_cubes: list[AssignDef]
    ket_hoist: list[AssignDef]
    target_accums: tuple[list[OutputAccum], ...]


@dataclass(frozen=True, slots=True)
class TnUvPlan:
    """Unified single- and multi-target bipartite `(U, V)` 4-ket SIMD plan."""

    n_u: int
    n_v: int
    n_e: int
    uv_edges: list[tuple[int, int]]
    u_cubes: list[AssignDef]
    u_stmts: list[AssignDef]
    v_cubes: list[AssignDef]
    v_stmts: list[AssignDef]
    w_cubes: list[AssignDef]
    target_accums: tuple[list[OutputAccum], ...]


@dataclass(frozen=True, slots=True)
class KetDagOp:
    """One step computing a hoisted ket monomial `dst_idx` from atoms / prior slots."""

    dst_idx: int
    factors: tuple[tuple[str, int | str], ...]  # ('atom', name) or ('slot', idx)


@dataclass(frozen=True, slots=True)
class KernelExecPlan:
    """Complete target-independent optimization and execution strategy for a PH+MD kernel."""

    coplanar: bool
    h_offsets: list[int]
    n_acc_tot: int
    L_total_max: int
    max_m: int
    max_j: int
    union_bra_tuples: list[tuple[int, int, int]]
    union_bra_index: dict[tuple[int, int, int], int]
    union_ket_tuples: list[tuple[int, ...]]
    union_ket_index: dict[tuple[int, ...], int]
    live_bra: frozenset[str]
    live_ket: frozenset[str]
    pass_pqy: bool
    use_ket_simd: bool
    use_bm_cse: bool
    use_estrin: bool
    s2: BmStage2Plan | None
    uv_plan: TnUvPlan | None
    active_reps_by_t: list[list[int]]
    n_reps_by_t: list[int]
    ket_ops: list[KetDagOp]
