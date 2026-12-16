# src/engine — integral engines

English | [日本語](README.ja.md)

This directory holds the internal engines of libaoint. They compute two-electron integrals
over four shells (Coulomb-type integrals and general kernels such as geminals, Slater, Yukawa,
δ, and r₁₂), one-electron integrals over two shells (overlap, kinetic energy, Cartesian and
spherical multipoles, the potential of point charges, and opVop), and their first and second
derivatives with respect to the nuclear coordinates. The kernels compute in the internal
convention (per-component normalized Cartesian functions), and the engine layer itself
completes the back-rotation, normalization, transformation to real spherical harmonics,
prescaling, and the recovery of one center by translational invariance. The callers
(`src/engine.cpp`, `src/engine_params.{hpp,cpp}`, `src/engine_bridge.{hpp,cpp}`, and
`src/shell_screening_cache.{hpp,cpp}`) only convert to and from the public API, screen, and
assemble the arrays of result pointers. All symbols are in the `libaoint::engine` namespace,
and nothing here depends on the public headers above it (`include/libaoint/`).

## Files

| File | Contents |
|---|---|
| `engine_types.hpp` | Lightweight leaf types shared by the engines (`kEngineMaxL`, `kGeneralMaxL`, `ShellAxisMode`, `QuartetConfig`, and dimension helpers) |
| `math_tables.hpp` | Shared `constexpr` combinatorics, constants, hashing, the rotation identity check, and declarations of the solid-harmonic matrices (`kPi`, `kTwoPi52`, `ncart`, `tri_index`, `odd_double_factorial(_d)`, `standard_to_gaussian_row`, `double_bits`, `hash_mix`, `rotation_is_identity`, `cartesian_component_corrections`, `cart2pure_standard`) |
| `simd.hpp`, `generated/simd_exp_poly.inc` | The unified 4-lane SIMD type `Vec4d` (x86 AVX/FMA, ARM64 NEON, and an automatic scalar fallback), `hsum` / `hsum4` / horizontal-add helpers, and the IEEE double-precision Chebyshev `fast_exp_scalar` / `vec4_exp` sharing a single generated polynomial table with `gen_fast_yukawa_tables.py` |
| `simd512.hpp` | The pure 8-lane SIMD type `Vec8d` (AVX-512F, or a `2 x Vec4d` fallback), `vec8_exp`, and arithmetic overloads shared by scalar, `Vec4d`, and `Vec8d` |
| `boys_eval.hpp`, `boys_exact_simd.hpp` | Scalar, exact mid-range recurrence (40 ≤ T < 72), 4-lane (`boys_func_vec4` / `boys_func_exact_vec4`), and 8-lane (`boys_func_vec8` / `boys_func_exact_vec8`) SIMD evaluation of the Boys function, and `eval_rsh_boys_scaled(_vec4)`, which builds the attenuated Coulomb seeds for RSH |
| `engine_scratch.{hpp,cpp}` | `EngineScratch`, which centralizes all engine scratch slots (PH+MD TN-UV, axis transformation, 1e, opVop, 2c/3c DF, and general two-body core) together with the primitive-pair caches, and `ScratchScope`, which binds them to a `Workspace` (fully released when the `Workspace` is destroyed and by `finalize()`) |
| `two_body_core.{hpp,cpp}`, `generated/fast_yukawa_tables.inc` | The general two-body kernel type `TwoBodyKernel` and the core integrals G_n(ρ, T) (Boys, erf, Gaussian geminal, δ, r₁₂, Yukawa, Slater). Scalar and 4-lane `Vec4d` implementations, with a projective BVP solver (T ≤ 30) and Thomas tridiagonal BVP elimination (large T or high orders) |
| `hermite.hpp` | 3D tetrahedral Hermite recurrence tables, `R_tuv` evaluation shared by scalar and SIMD code, the E-coefficient expansion of primitive pairs, and three-stage ket sum-factorization (shared by `md_1e`, `df_2center`, `df_3center`, and `md_general`) |
| `md_eri.hpp`, `md_eri_helpers.cpp` | Shell types (including `is_unit_shell` and the prehashed UID metadata), Cartesian component tables, the component normalization factors `cartesian_component_corrections`, and the real spherical harmonic transformation matrices `cart2pure_standard` |
| `md_eri_simd.hpp` | Common types of the generated kernels, explicit core-integral parameters passed through `PhRotation::core`, TN-UV scratch backed by `EngineScratch`, and inclusion of the generated single, coplanar, and pair dispatch `.inc` files |
| `ph_frame.hpp` | Pople–Hehre (PH) coordinate rotation (including alignment of the azimuth in degenerate cases), the coplanarity test, canonical ordering, and tensor reordering |
| `pair_cache.{hpp,cpp}` | Primitive-pair caches with prehashed `Shell` UIDs and 8-way AVX2 GDSF lookup (one for PH+MD and one for Rys, shared `conservative_pair_rank`, and safe generation reset when the arena is full) |
| `axis_transform.{hpp,cpp}` | Fused 4-axis / 2-axis back-rotation, normalization, and Cartesian↔spherical harmonic transformation (including the sparse projection `project_axis_sparse_cart2pure`, with scratch buffers managed in `EngineScratch`) |
| `wigner_so3.{hpp,cpp}` | Pinchon–Hoggan real $SO(3)$ Wigner-$D$ rotation (a pure representation-theory layer independent of Direct Rys) |
| `rys_direct.{hpp,cpp}`, `rys_direct_internal.hpp` | Four-center Direct Rys backend without derivatives (Global Direct / PH-CYL Direct), a lazily initialized 2D plan cache, and the sparse azimuthal CYL→spherical harmonic expansion (the final rotation is delegated to `wigner_so3`) |
| `rys_df_3center.{hpp,cpp}` | Batched 4-lane SIMD Direct Rys evaluator for 2..4 single-primitive auxiliary shells in three-center DF integrals (`BraKet::xs_xx` / `xx_xs`, deriv_order = 0) |
| `rys_direct_deriv.cpp` | One-pass SIMD evaluator of first and second derivatives for Direct Rys |
| `df_hermite_internal.hpp`, `df_hermite_common.cpp` | Sparse single-center Hermite tables, primitive extraction, and `EngineScratch` fallback management shared by two-center and three-center DF evaluators |
| `df_2center.{hpp,cpp}` | Dedicated McMurchie–Davidson Hermite evaluator for two-center DF integrals (`BraKet::xs_xs`, deriv_order = 0..2) |
| `df_3center.{hpp,cpp}` | Dedicated McMurchie–Davidson Hermite evaluator for three-center DF integrals (`BraKet::xs_xx` / `xx_xs`, deriv_order = 0), dispatching eligible batches to `rys_df_3center` |
| `md_general.{hpp,cpp}` | The general path: McMurchie–Davidson quartets for an arbitrary two-body kernel g(r₁₂) (l ≤ 8), and the 1D-factorized path for the δ kernel |
| `eri_dispatch.{hpp,cpp}` | Path-selection heuristics for ERIs and the cost envelope model (PH+MD vs. Global Direct Rys vs. PH-CYL Direct Rys, the thresholds for one-pass Direct Rys derivatives, and `choose_derivative_dropped_center`, which chooses the center to omit by translational invariance) |
| `eri_quartet.{hpp,cpp}`, `eri_quartet_internal.hpp` | `compute_quartet`, the entry point for quartet ERIs, the PH+MD single-quartet and raised+lowered pair drivers, the Rys drivers, and the definition of `phmd_tn_scratch()` |
| `eri_deriv.cpp`, `eri_hermite_ss_deriv.{hpp,cpp}` | Orchestrator of first and second derivatives of quartets (`compute_quartet_deriv{1,2}`): omission and recovery of a center by translational invariance, two-center DF, one-pass AVX2 Hermite `(a,b\|s,s)` / `(s,s\|c,d)` derivatives, one-pass Direct Rys, and shift-and-fold |
| `schwarz_diag.{hpp,cpp}` | Evaluator of the exact maxima of the diagonal self-quartets used for Cauchy–Schwarz bounds (no derivatives, first derivatives, and second derivatives on the same shell or on different shells), reusing pre-attached shifted shells and cached `ShellAxisMode` derivative basis tables |
| `contraction_kernels.{hpp,cpp}` | Low-level SIMD contiguous dot products (`dot_contiguous_simd`), eightfold Fock `J`/`K` quartet scatter and folded symmetrization, and translational-invariance recovery kernels used by `src/contraction.cpp` |
| `rys_quad.{hpp,cpp}`, `rys_cheb_coeffs.hpp`, `generated/rys_cheb_coeffs.cpp` | Roots and weights of the Rys polynomials (Chebyshev interpolation tables specialized by template for N = 1..13, the Hermite asymptotic formula, and the `roots_weights_builtin` link-time override hook), and the Rys primitive-pair type |
| `derivative_shift.{hpp,cpp}` | Construction of the shells shifted for derivatives (with the $x^l$ normalization convention), and their component maps and coefficients |
| `md_1e.hpp`, `md_1e_internal.hpp`, `md_1e.cpp` | 1D-factorized kernels for one-electron integrals (analytical one-pass d0–d2 evaluation for overlap, kinetic energy, and Cartesian multipoles) and lightweight shared 1e helpers |
| `md_1e_coulomb_internal.hpp` | 8-lane `Vec8d` charge-batched Hermite $R_{tuv}$ recurrence and three-stage sum-factorization contraction templates shared by `md_1e_nuclear`, `md_1e_opvop`, and `grid_potential_1e` |
| `md_1e_nuclear.cpp` | Attraction potential of point charges and per-atom Gaussian nuclei (optionally erf-attenuated), and one-pass first- and second-derivative kernels with three-stage Hermite sum-factorization |
| `md_1e_opvop.cpp` | Dedicated analytical one-pass evaluator for the relativistic nuclear potential term `opVop` (d0–d2, including coincident-charge merging) |
| `one_electron.{hpp,cpp}` | Shell-pair driver for one-electron integrals (`compute_one_body_pair`): overlap, kinetic energy, Cartesian and spherical multipoles (Perez–Jordá–Yang), point charges and Gaussian nuclei, and opVop (derivative orders 0–2), with the `ShellAxisMode` basis transformation and prescaling |
| `grid_potential_1e.{hpp,cpp}` | Engine for the electrostatic potential at arbitrary grid points (`compute_grid_potential_pair`, d0–d2, batched 8-lane `Vec8d` Hermite contraction, `ShellAxisMode` basis transformation and prescaling) |
| `overlap_3c.{hpp,cpp}` | Engine for three-center one-electron overlap integrals (`compute_overlap_3c`, d0–d2, the three-center 1D Obara–Saika recurrence with one-pass translational invariance, `l ≤ 7/6/5`, `ShellAxisMode` basis transformation and prescaling) |
| `generated/boys_grid_cheb_data.cpp` | Interpolation tables of the Boys function (a single translation unit, generated by `tools/gen_chebyshev_boys_grid.py`) |
| `generated/md_d_kern_ph_*.cpp`, `md_f_kern_ph_*.cpp`, `phmd_{single,coplanar}_dispatch.inc`, `generated_sources.cmake` | Generated PH+MD kernels (all s, p, and d types with L ≤ 8 and f shells with L ≤ 7, plus versions specialized by coplanar mirror parity for `PQy == 0`), the generated dispatch, and the CMake manifest |
| `generated/md_d_kern_ph_pairs_*.cpp`, `md_d_kern_ph_pairs_coplanar_*.cpp`, `phmd_pair_dispatch.inc` | 60 kernels that compute the raised and lowered quartets together (general geometry plus the coplanar `PQy == 0` specialization, each split into 16 parts) |

All the files in `generated/` were produced by the generators in `tools/`, and
`python3 tools/regenerate.py` regenerates them (see [`tools/README.md`](../../tools/README.md)).

## Design notes

* **No environment variables are read**: All the dispatch heuristics are fixed at compile time.
* **Unified scratch management** (`engine_scratch.{hpp,cpp}`): No engine translation unit owns ad-hoc `thread_local` buffers; all per-kernel work buffers and primitive-pair caches live in `EngineScratch` slots. Calls passing a `Workspace` bind an isolated `EngineScratch` via `ScratchScope`, releasing all memory deterministically on `Workspace` destruction or `finalize()`.
* **Screening of primitive pairs**: A fixed threshold that ignores the coefficients (such as
  μ|AB|² > 30) produces absolute errors of up to about 1e-10 for tight primitives with high
  angular momentum. Instead, as in libint2, a pair is dropped by the test
  |c_a c_b| exp(−μ|AB|²) < precision, based on the `precision` of the Engine.
  The test that drops a whole quartet (the result is null when the sum of the estimates for the
  bra pair and the ket pair does not reach ln precision) is done in the API layer
  (`src/engine.cpp` and `src/shell_screening_cache.{hpp,cpp}`), following libint2's definition.
* **Unit shells** (s functions with exponent 0, used for three- and two-center integrals) are
  supported by setting the normalization constant of a primitive with exponent 0 to 1.
* **Choosing between PH+MD and Rys** (`eri_dispatch.{hpp,cpp}`): The path with the comparative advantage is chosen not only by the angular momenta but also by a linear cost envelope (fixed cost of the rotation vs. marginal cost per primitive pair) over the effective numbers of primitive pairs after screening, `(K_bra, K_ket)`, and over coplanarity (for details, see [`docs/en/phmd.html`](../../docs/en/phmd.html), [`docs/en/cylindrical-symmetry.html`](../../docs/en/cylindrical-symmetry.html), [`docs/en/gauss-rys.html`](../../docs/en/gauss-rys.html), and [`docs/en/eri/jk.html`](../../docs/en/eri/jk.html#algorithm)). For shells with high angular momentum (f–i) and spherical harmonic output, PH-direct CYL, which combines the Pinchon–Hoggan $SO(3)$ Wigner-$D$ rotation with sparse azimuthal projection, is also used.
* **Derivatives** (`eri_deriv.cpp` and `rys_direct_deriv.cpp`): The first- and second-derivative drivers compute all centers and all axes of a quartet at once. Because the shifted shells do not
  depend on the axis, each shifted ordinary ERI is computed only once and folded into x, y, and z. For second derivatives on the same center,
  the raised→lowered and lowered→raised quartets are shared. The component maps and coefficients of the fold depend only on (l, axis),
  so they are built once and cached, and pre-attached shifted shells from `BasisContext` are reused when present.
* **Cache of primitive-pair data** (`pair_cache.{hpp,cpp}`): Because a libint2-style `Engine` does not receive shell indices,
  `shell_screening_cache` assigns each `Shell` a unique prehashed UID computed from all its fields (which also detects in-place modification), and the data is
  looked up quickly in `EngineScratch`'s primitive-pair caches (one for PH+MD and one for Rys) with an 8-way set-associative AVX2 tag search and
  GDSF (Greedy-Dual-Size-Frequency) replacement with slab reuse.
* **Kernels that compute raised and lowered quartets together**: When the raised and lowered quartets of the same center share the same canonical order and PH frame,
  and a symmetry-deduplicated generated kernel with `L_raised ≤ 8` exists (60 for general geometry plus 60 specialized for the coplanar case `PQy == 0`),
  the two are computed in one pass (sharing the Boys function and the work on the other pair). This is used both for first derivatives and for
  the second shift of second derivatives (X ≠ Y and the same center). Because the kernels require the two lists of primitive pairs to be identical,
  only in this case is screening decided by the maximum of the raised and lowered magnitudes.
* **Translational invariance** (`eri_deriv.cpp` and `eri_dispatch.cpp`): When all the non-unit centers are requested,
  `choose_derivative_dropped_center` automatically omits the center with the largest opportunity cost, estimated from the angular momentum, the number of contracted primitives,
  the extended-axis size of Direct Rys, and whether a pair kernel exists, and recovers it as the negated sum of the other centers.

## One-electron integrals

* **Kernels** (`md_1e.cpp`, `md_1e_nuclear.cpp`, and `md_1e_opvop.cpp`): For each primitive pair, the overlap, kinetic energy, and Cartesian multipoles are computed from the shared one-dimensional
  overlap recurrence `compute_overlap_1d` (s[i][j] = E^{ij}_0), and point-charge attraction and `opVop` from the Hermite expansion coefficients E^{ij}_t and
  the Hermite Coulomb integrals R_tuv (a recurrence from the Boys function). No screening is done.
* **Eight point charges per `Vec8d` SIMD batch** (`md_1e_coulomb_internal.hpp`): Because the form of the R_tuv recurrence does not depend on the charge,
  eight charges are processed in parallel by one `Vec8d` recurrence. For the integrals themselves (derivative order 0), R_tuv is summed over all charges
  before the contraction with the basis functions, so a single contraction suffices regardless of the number of charges. First and second derivatives are
  computed analytically in one pass by `compute_nuclear_deriv{1,2}_1pass` and `compute_opvop_1pass`, sharing a single Boys + Hermite $R$ evaluation.
* **The Boys function** uses the same interpolation tables as the two-electron integrals. The asymptotic formula used outside the tables (T ≥ 40) drops
  the terms proportional to e^{−T}, and at the orders needed for one-electron integrals (m ≤ 12) these terms matter in double precision up to T ≈ 66
  (a relative 10⁻⁷ at T = 40, m = 12), so the upward recurrence including e^{−T} is used for 40 ≤ T < 72.
* **Drivers and derivatives** (`one_electron.cpp`): Overlap, kinetic energy, and Cartesian / spherical multipoles call the analytical one-pass derivative kernels of `md_1e.cpp` (for overlap and kinetic energy, translational invariance differentiates only the center with the smaller l); nuclear attraction calls `md_1e_nuclear.cpp`, and `opVop` calls `md_1e_opvop.cpp`, after which the driver completes the spherical multipole projection (Perez–Jordá–Yang) and the output `ShellAxisMode` and `prescale` transformations.
  * Attraction of point charges and `opVop`: one-pass Hermite derivatives compute the derivatives with respect to the shell centers and all point charges together.
    Second derivatives with respect to two different charges are identically zero, so they are not stored; the API layer maps them to a shared zero block.
* The order of the output shell sets (`one_electron.hpp`) is the same as in libint2 up to first derivatives
  (three components each, in the order A, B, charge 0, charge 1, …). For second derivatives, the 21 shell sets for (A, B) are followed by 24 per charge,
  and the API layer maps them to libint2's upper-triangular order.

Out of scope: matrix operations for RI/DF, general contraction and combined SP shells, and high-level quartet traversal scheduling (handled above in `src/contraction.cpp`, while low-level SIMD dot products and scatter kernels live in `contraction_kernels.{hpp,cpp}`).
