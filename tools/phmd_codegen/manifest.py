# SPDX-License-Identifier: Apache-2.0
"""Single source of truth for PH+MD quartet manifests, dispatch headers, and CMake lists.

Centralizes all canonical quartet lists, pair deduplication, shard counts,
split-kernel parameters, generated file names, C++ dispatch `.inc` headers,
and `src/engine/generated/generated_sources.cmake` so `regenerate.py`,
`CMakeLists.txt`, `md_eri_simd.hpp`, and `gen_eri_kernels.py` never drift.
"""

from __future__ import annotations

from .algebra import CART

# ---- Canonical Quartet Lists -----------------------------------------------

SP_TYPES: list[tuple[int, int, int, int]] = [
    (0, 0, 0, 0),
    (1, 0, 0, 0),
    (1, 0, 1, 0), (1, 1, 0, 0),
    (1, 1, 1, 0),
    (1, 1, 1, 1),
]

D_TYPES: list[tuple[int, int, int, int]] = [
    (2, 0, 0, 0), (2, 0, 1, 0), (2, 0, 1, 1), (2, 0, 2, 0),
    (2, 1, 0, 0), (2, 1, 1, 0), (2, 1, 1, 1), (2, 1, 2, 0), (2, 1, 2, 1),
    (2, 2, 0, 0), (2, 2, 1, 0), (2, 2, 1, 1), (2, 2, 2, 0), (2, 2, 2, 1), (2, 2, 2, 2),
]

ALL_TYPES: list[tuple[int, int, int, int]] = SP_TYPES + D_TYPES

F_TYPES: list[tuple[int, int, int, int]] = [
    (3, 0, 0, 0),                                                     # L=3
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

F_L8_HOT_TYPES: list[tuple[int, int, int, int]] = [
    (3, 2, 2, 1),
    (3, 2, 3, 0),
    (3, 3, 1, 1),
    (3, 3, 2, 0),
]

ALL_SINGLE_PHMD_TYPES: list[tuple[int, int, int, int]] = (
    ALL_TYPES
    + [t for t in F_TYPES if sum(t) <= 7]
    + F_L8_HOT_TYPES
    + [(3, 1, 2, 2), (3, 1, 3, 1), (3, 2, 2, 2)]
)

PAIR_SHARDS = 16
SPLIT_QUARTET = "3222"
SPLIT_QUARTET_TUPLE = (3, 2, 2, 2)
SPLIT_BLOCK = 128

SINGLE_KERNEL_MODES: list[tuple[str, str]] = (
    [(f"d_kern_ph_L{n}", f"md_d_kern_ph_L{n}.cpp") for n in range(0, 9)]
    + [(f"f_kern_ph_L{n}", f"md_f_kern_ph_L{n}.cpp") for n in range(3, 8)]
    + [
        ("f_kern_ph_L8_hot", "md_f_kern_ph_L8_hot.cpp"),
        ("quartet_3122", "md_f_kern_ph_3122.cpp"),
        ("quartet_3131", "md_f_kern_ph_3131.cpp"),
    ]
    + [(f"d_kern_ph_coplanar_L{n}", f"md_d_kern_ph_coplanar_L{n}.cpp") for n in range(0, 9)]
    + [(f"f_kern_ph_coplanar_L{n}", f"md_f_kern_ph_coplanar_L{n}.cpp") for n in range(3, 8)]
    + [
        ("f_kern_ph_coplanar_L8_hot", "md_f_kern_ph_coplanar_L8_hot.cpp"),
        ("quartet_3122_coplanar", "md_f_kern_ph_coplanar_3122.cpp"),
        ("quartet_3131_coplanar", "md_f_kern_ph_coplanar_3131.cpp"),
        ("quartet_3222_coplanar", "md_f_kern_ph_coplanar_3222.cpp"),
    ]
)


def split_quartet_block_count(
    quartet: tuple[int, int, int, int] = SPLIT_QUARTET_TUPLE,
    block_size: int = SPLIT_BLOCK,
) -> int:
    la, lb, lc, ld = quartet
    neri = len(CART[la]) * len(CART[lb]) * len(CART[lc]) * len(CART[ld])
    return (neri + block_size - 1) // block_size


def build_pair_dedup_list() -> list[tuple[tuple[int, int, int, int], int, tuple[int, int, int, int]]]:
    """Return all 60 symmetry-deduplicated `(t1, slot, t2)` PH+MD derivative pairs."""
    can_types = sorted(
        [t for t in (ALL_TYPES + F_TYPES) if sum(t) <= 8],
        key=lambda x: (sum(x), x),
    )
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


def all_generated_cpp_sources() -> list[str]:
    """Return the canonical ordered list of generated engine `.cpp` files."""
    nblocks = split_quartet_block_count()
    out: list[str] = []
    for n in range(0, 9):
        out.append(f"src/engine/generated/md_d_kern_ph_L{n}.cpp")
    for s in range(PAIR_SHARDS):
        out.append(f"src/engine/generated/md_d_kern_ph_pairs_{s:02d}.cpp")
    for n in range(3, 8):
        out.append(f"src/engine/generated/md_f_kern_ph_L{n}.cpp")
    out.extend([
        "src/engine/generated/md_f_kern_ph_L8_hot.cpp",
        "src/engine/generated/md_f_kern_ph_3122.cpp",
        "src/engine/generated/md_f_kern_ph_3131.cpp",
        f"src/engine/generated/md_f_kern_ph_{SPLIT_QUARTET}_split_driver.cpp",
    ])
    for b in range(nblocks):
        out.append(f"src/engine/generated/md_f_kern_ph_{SPLIT_QUARTET}_split_block_{b:03d}.cpp")
    for n in range(0, 9):
        out.append(f"src/engine/generated/md_d_kern_ph_coplanar_L{n}.cpp")
    for n in range(3, 8):
        out.append(f"src/engine/generated/md_f_kern_ph_coplanar_L{n}.cpp")
    out.extend([
        "src/engine/generated/md_f_kern_ph_coplanar_L8_hot.cpp",
        "src/engine/generated/md_f_kern_ph_coplanar_3122.cpp",
        "src/engine/generated/md_f_kern_ph_coplanar_3131.cpp",
        "src/engine/generated/md_f_kern_ph_coplanar_3222.cpp",
    ])
    for s in range(PAIR_SHARDS):
        out.append(f"src/engine/generated/md_d_kern_ph_pairs_coplanar_{s:02d}.cpp")
    out.extend([
        "src/engine/generated/boys_grid_cheb_data.cpp",
        "src/engine/generated/rys_cheb_coeffs.cpp",
    ])
    return out


# ---- Dispatch Header & CMake Manifest Generators ---------------------------

def gen_single_dispatch_header() -> str:
    """Emit `src/engine/generated/phmd_single_dispatch.inc`."""
    lines = [
        "// SPDX-License-Identifier: Apache-2.0",
        "",
        "// Auto-generated PH+MD single-quartet declarations, availability query,",
        "// and unified dispatcher (generated from tools/phmd_codegen/manifest.py).",
        "",
    ]
    W = lines.append
    for la, lb, lc, ld in ALL_SINGLE_PHMD_TYPES:
        tag = f"{la}{lb}{lc}{ld}"
        W(f"void compute_eri_{tag}_ph("
          "const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);")
    W("")
    W("inline bool phmd_has_kernel(int la, int lb, int lc, int ld) noexcept")
    W("{")
    W("    if ((la | lb | lc | ld) < 0 || la > 3 || lb > 3 || lc > 3 || ld > 3) {")
    W("        return false;")
    W("    }")
    W("    const int type = ((la * 4 + lb) * 4 + lc) * 4 + ld;")
    W("    switch (type) {")
    keys = [((la * 4 + lb) * 4 + lc) * 4 + ld for la, lb, lc, ld in ALL_SINGLE_PHMD_TYPES]
    for i in range(0, len(keys), 8):
        W("      " + " ".join(f"case {k}:" for k in keys[i:i + 8]))
    W("        return true;")
    W("      default:")
    W("        return false;")
    W("    }")
    W("}")
    W("")
    W("inline void dispatch_kernel_d_ph(")
    W("    const PrimPairD* bra, int n_bra,")
    W("    const PrimPairD* ket, int n_ket,")
    W("    int la, int lb, int lc, int ld,")
    W("    const PhRotation& ph,")
    W("    double* result_rotated)")
    W("{")
    W("    if (ph_is_coplanar(ph)) {")
    W("        dispatch_kernel_d_ph_coplanar(")
    W("            bra, n_bra, ket, n_ket, la, lb, lc, ld, ph, result_rotated);")
    W("        return;")
    W("    }")
    W("    if ((la | lb | lc | ld) < 0 || la > 3 || lb > 3 || lc > 3 || ld > 3) {")
    W("        throw std::invalid_argument(\"phmd: invalid angular momentum quartet\");")
    W("    }")
    W("    const int type = ((la * 4 + lb) * 4 + lc) * 4 + ld;")
    W("    switch (type) {")
    for la, lb, lc, ld in ALL_SINGLE_PHMD_TYPES:
        tp = ((la * 4 + lb) * 4 + lc) * 4 + ld
        tag = f"{la}{lb}{lc}{ld}"
        W(f"      case {tp}: compute_eri_{tag}_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;")
    W("      default:")
    W("        throw std::logic_error(\"phmd: unsupported angular momentum quartet\");")
    W("    }")
    W("}")
    W("")
    return "\n".join(lines)


def gen_coplanar_dispatch_header() -> str:
    """Emit `src/engine/generated/phmd_coplanar_dispatch.inc`."""
    lines = [
        "// SPDX-License-Identifier: Apache-2.0",
        "",
        "// Auto-generated C_s mirror-plane coplanar (PQy == 0) PH+MD declarations",
        "// and unified dispatcher (generated from tools/phmd_codegen/manifest.py).",
        "",
    ]
    W = lines.append
    for la, lb, lc, ld in ALL_SINGLE_PHMD_TYPES:
        tag = f"{la}{lb}{lc}{ld}"
        W(f"void compute_eri_{tag}_ph_coplanar("
          "const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);")
    W("")
    W("inline void dispatch_kernel_d_ph_coplanar(")
    W("    const PrimPairD* bra, int n_bra,")
    W("    const PrimPairD* ket, int n_ket,")
    W("    int la, int lb, int lc, int ld,")
    W("    const PhRotation& ph,")
    W("    double* result_rotated)")
    W("{")
    W("    if ((la | lb | lc | ld) < 0 || la > 3 || lb > 3 || lc > 3 || ld > 3) {")
    W("        throw std::invalid_argument(\"phmd: invalid angular momentum quartet\");")
    W("    }")
    W("    const int type = ((la * 4 + lb) * 4 + lc) * 4 + ld;")
    W("    switch (type) {")
    for la, lb, lc, ld in ALL_SINGLE_PHMD_TYPES:
        tp = ((la * 4 + lb) * 4 + lc) * 4 + ld
        tag = f"{la}{lb}{lc}{ld}"
        W(f"      case {tp}: compute_eri_{tag}_ph_coplanar(bra, n_bra, ket, n_ket, ph, result_rotated); break;")
    W("      default:")
    W("        throw std::logic_error(\"phmd: unsupported coplanar angular momentum quartet\");")
    W("    }")
    W("}")
    W("")
    return "\n".join(lines)


def gen_pair_dispatch_header() -> str:
    """Emit `src/engine/generated/phmd_pair_dispatch.inc` (general + coplanar dispatch)."""
    pairs = build_pair_dedup_list()
    lines = [
        "// SPDX-License-Identifier: Apache-2.0",
        "",
        "// Auto-generated PH+MD batched (raised+lowered) pair declarations and",
        "// unified dispatcher (generated from tools/phmd_codegen/manifest.py).",
        "",
    ]
    W = lines.append
    for suffix in ("", "_coplanar"):
        for t1, slot, _ in pairs:
            tag = f"{t1[0]}{t1[1]}{t1[2]}{t1[3]}_s{slot}"
            if slot < 2:
                W(f"void compute_eri_pair_{tag}_ph{suffix}("
                  "const PrimPairD*, const PrimPairD*, int, "
                  "const PrimPairD*, int, const PhRotation&, double*, double*);")
            else:
                W(f"void compute_eri_pair_{tag}_ph{suffix}("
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
    keys = [
        ((((t1[0] * 4 + t1[1]) * 4 + t1[2]) * 4 + t1[3]) * 4 + slot)
        for t1, slot, _ in pairs
    ]
    for i in range(0, len(keys), 8):
        W("      " + " ".join(f"case {k}:" for k in keys[i:i + 8]))
    W("        return true;")
    W("      default:")
    W("        return false;")
    W("    }")
    W("}")
    W("")
    W("inline void dispatch_kernel_d_ph_pair_coplanar(")
    W("    const PrimPairD* shifted1, const PrimPairD* shifted2, int n_shifted,")
    W("    const PrimPairD* other, int n_other,")
    W("    int la1, int lb1, int lc1, int ld1, int slot,")
    W("    const PhRotation& ph,")
    W("    double* out_raised, double* out_lowered)")
    W("{")
    W("    if ((la1 | lb1 | lc1 | ld1 | slot) < 0 ||")
    W("        la1 > 3 || lb1 > 3 || lc1 > 3 || ld1 > 3 || slot > 3) {")
    W("        throw std::invalid_argument(\"phmd: invalid pair angular momentum quartet\");")
    W("    }")
    W("    switch (phmd_pair_key(la1, lb1, lc1, ld1, slot)) {")
    for t1, slot, _ in pairs:
        k = ((((t1[0] * 4 + t1[1]) * 4 + t1[2]) * 4 + t1[3]) * 4 + slot)
        fn = f"compute_eri_pair_{t1[0]}{t1[1]}{t1[2]}{t1[3]}_s{slot}_ph_coplanar"
        if slot < 2:
            W(f"      case {k}: {fn}(shifted1, shifted2, n_shifted, other, n_other, ph, out_raised, out_lowered); break;")
        else:
            W(f"      case {k}: {fn}(other, n_other, shifted1, shifted2, n_shifted, ph, out_raised, out_lowered); break;")
    W("      default:")
    W("        throw std::logic_error(\"phmd: unsupported coplanar pair angular momentum quartet\");")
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
    W("    if (ph_is_coplanar(ph)) {")
    W("        dispatch_kernel_d_ph_pair_coplanar(")
    W("            shifted1, shifted2, n_shifted, other, n_other,")
    W("            la1, lb1, lc1, ld1, slot, ph, out_raised, out_lowered);")
    W("        return;")
    W("    }")
    W("    if ((la1 | lb1 | lc1 | ld1 | slot) < 0 ||")
    W("        la1 > 3 || lb1 > 3 || lc1 > 3 || ld1 > 3 || slot > 3) {")
    W("        throw std::invalid_argument(\"phmd: invalid pair angular momentum quartet\");")
    W("    }")
    W("    switch (phmd_pair_key(la1, lb1, lc1, ld1, slot)) {")
    for t1, slot, _ in pairs:
        k = ((((t1[0] * 4 + t1[1]) * 4 + t1[2]) * 4 + t1[3]) * 4 + slot)
        fn = f"compute_eri_pair_{t1[0]}{t1[1]}{t1[2]}{t1[3]}_s{slot}_ph"
        if slot < 2:
            W(f"      case {k}: {fn}(shifted1, shifted2, n_shifted, other, n_other, ph, out_raised, out_lowered); break;")
        else:
            W(f"      case {k}: {fn}(other, n_other, shifted1, shifted2, n_shifted, ph, out_raised, out_lowered); break;")
    W("      default:")
    W("        throw std::logic_error(\"phmd: unsupported pair angular momentum quartet\");")
    W("    }")
    W("}")
    W("")
    return "\n".join(lines)


def gen_cmake_manifest() -> str:
    """Emit `src/engine/generated/generated_sources.cmake`."""
    lines = [
        "# SPDX-License-Identifier: Apache-2.0",
        "# Auto-generated by tools/phmd_codegen/manifest.py; do not edit by hand.",
        "set(LIBAOINT_ENGINE_GENERATED",
    ]
    for path in all_generated_cpp_sources():
        lines.append(f"  {path}")
    lines.append(")")
    lines.append("")
    return "\n".join(lines)
