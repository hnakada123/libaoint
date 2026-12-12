# Regenerating the Rys coefficient tables with 154 subintervals

Date checked: 2026-09-10. Scope: `N=1..13`.

The previous setting of 185 subintervals was changed to 154, and the
coefficient tables were regenerated for the roots and weights of all 91 pairs.
Rather than relying only on the recorded degrees of the first subinterval,
the degrees were reselected in all 14,014 subintervals, and the runtime
accuracy was also checked.

## Why 154 subintervals were chosen

`M=154` was adopted to reduce the number of subintervals while keeping the maximum required degree at `P=10` or less.
The existing [analysis record](chebyshev_table.txt) examines, for the integers `M=10..200`,
the minimum degree of the roots and weights in the first subinterval `i=1`.
For `N=13`, the last root needs `P=11` at `M=153`, whereas
at `M=154` all 13 pairs are at `P=10` or less.
Within this range, 154 was the smallest subdivision count at which the maximum required degree first becomes 10.
The maximum required degree is the maximum of the minimum degrees required by each root and weight;
it does not mean that every root needs degree 10.

154 was chosen on the basis of this first-subinterval record, and after all 14,014 subintervals were regenerated,
it was confirmed that `P<=10` in every subinterval and that the maximum adopted degree for `N=13` is 10.
The reduction in storage and the runtime numerical accuracy were also checked, and the change was applied to the current implementation.
This does not conclude that 154 is optimal among all subdivision counts in terms of storage or execution speed.

## Generation conditions

```sh
make -C tools/rys rys_chebyshev
tools/rys/rys_chebyshev --codegen=cpp --Nmax=13 --Msub=154 --K=200 \
    > src/engine/generated/rys_cheb_coeffs.cpp
# or: python3 tools/regenerate.py --rys
```

- Arithmetic: `__float128`. The coefficients are rounded to `double` when they are written out.
- Relative-error criterion: `DBL_EPSILON = 2^-52`.
- Check points: 201 points in each subinterval, endpoints included. Both u and W are checked.
- Degree search: P=1–60. In each subinterval, the first common degree that passes is adopted.
- All 14,014 subintervals succeeded. There were no missing coefficient sequences, no non-finite values, and no failures of the reference grid.
- The Hermite constants and thresholds match those of the 185-subinterval version.
- The degrees of the first subinterval for all 91 pairs match the M=154 record in the existing `chebyshev_table.txt`.

The generation tool outputs code in the `libaoint::engine::rys::cheb` namespace.
It was changed to exit with a nonzero status when the reference values or the degree selection fail, and a
`static_assert` that checks N_MAX and M_SUB was added to the generated file.

## Storage

| Item | M=185 | M=154 |
|---|---:|---:|
| Total number of subintervals | 16,835 | 14,014 |
| Coefficients in DAT_U | 123,231 | 106,364 |
| Coefficients in DAT_W | 123,231 | 106,364 |
| Bytes in the two coefficient arrays | 1,971,696 | 1,701,824 |
| Total bytes of coefficients, offsets, and fixed constants | 2,246,152 | 1,931,144 |
| Bytes of the generated C++ source | 6,893,441 | 5,935,872 |

The total of the array elements was **reduced by 315,008 bytes (14.02%)**.
The calculation assumes double=8 bytes and int=4 bytes. It does not include scalar length information,
alignment, or executable code. No speed comparison or exhaustive search over M was carried out, and
it is not concluded that 154 is the optimal value for storage or speed.

## Adopted degrees by N

| N | Min P | Max P | Coefficients for u or W |
|---:|---:|---:|---:|
| 1 | 5 | 8 | 1,095 |
| 2 | 5 | 8 | 2,198 |
| 3 | 5 | 9 | 3,325 |
| 4 | 5 | 9 | 4,479 |
| 5 | 5 | 9 | 5,651 |
| 6 | 5 | 9 | 6,845 |
| 7 | 5 | 10 | 8,060 |
| 8 | 5 | 10 | 9,298 |
| 9 | 5 | 10 | 10,546 |
| 10 | 5 | 10 | 11,809 |
| 11 | 5 | 10 | 13,075 |
| 12 | 5 | 10 | 14,352 |
| 13 | 5 | 10 | 15,631 |

The maximum degree stayed at 10, including for N=13. In all 91 pairs, the degree of the first subinterval
equaled the maximum over all subintervals of that root, but at generation time every subinterval was judged individually.

## Numerical checks

### Moment reproduction

`sum(W_alpha * (t_alpha^2)^m)` was compared with the Boys function F_m(T),
for m = 0–2N-1. The checked points were all boundaries of each subinterval, the double-precision numbers just before and after them, each midpoint,
and additional points at T=0 and 10^-16–10^6. Duplicate values of T were removed, and the smallest
subnormal number just after the boundary 0 was excluded.

| Version | (N,T) points checked | Max relative moment error |
|---|---:|---:|
| M=185 | 38,389 | 7.482578e-15 |
| M=154 | 31,996 | 7.138760e-15 |

These values use the quadruple-precision Boys function as the reference, with the check sums
evaluated in quadruple precision from the returned double-precision roots and weights. Because M differs, the sets of checked points differ.
At every point, it was confirmed that the squared roots lie in (0,1) in ascending order and that the weights are positive.
This is a check at a finite number of points and does not prove an error bound for all inputs.

The permanent `rys_quadrature_moments` test uses as its reference a long double Boys function
independent of the generation tool. Its relative-error tolerance is 5e-14, which is kept distinct from
the DBL_EPSILON used at generation time.

### Two-electron integrals

For the same primitive Gaussian shells, all 871,140 components from (ss|ss) to (ii|ii)
were compared with the 185-subinterval version.
The maximum difference, normalized by the largest absolute value of each block, was
1.405754e-15.
For the 614,656 components of (ii|ii), the maximum absolute difference was 7.993606e-15, and
the relative difference with respect to the block maximum was 6.161304e-16.
Translational invariance and bra–ket exchange symmetry were also confirmed for both versions.

The primitive shells have centers A=(0,0,0), B=(0.5,0.1,0.2), C=(0,0.4,0.3), D=(0.2,0.1,0.7)
and exponents 1.2, 0.9, 1.1, 0.8, in that order. All four shells were given the same angular momentum, l=0..6.
For the translation check, all centers were shifted by (0.3,0.6,0.9).
This is a comparison on this set of inputs, not a comparison of SCF calculations on whole molecules.

### Reproducible regression test

```sh
cmake -S . -B build
cmake --build build --target test_rys_quadrature -j4
ctest --test-dir build -R '^rys_quadrature_moments$' --output-on-failure
```

[Computing the roots and weights of Rys polynomials](../../docs/en/rys-quadrature.html) contains the full table of degrees for the 154 subintervals
([Table 6](../../docs/en/rys-quadrature.html#table-6)) and describes the moment check of the `rys_quadrature_moments` test
([Section 08](../../docs/en/rys-quadrature.html#validation)). It does not include the program used for the quadruple-precision
moment check above.
