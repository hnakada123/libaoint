# Rys Quadrature T_MAX Table

> Official explanation (including derivations): [Computing the roots and weights of Rys polynomials](../../docs/en/rys-quadrature.html#hermite)

Results of computing, for N=1..13, the smallest natural number T = T_MAX at
which the roots and weights of Rys quadrature can be computed to machine epsilon
by the Hermite approximation.

## Algorithm overview

- **Hermite approximation:** When T is large enough, the Rys polynomial R_N(t, T)
  asymptotically approaches the Hermite polynomial H_{2N}(r) of degree 2N. From the positive roots r_α:

  ```
  u_α     = r_α² / (T − r_α²)
  t_α²    = u_α / (1 + u_α)
  W_α     = w_α / √T
  w_α⁻¹  = Σ_{i=0}^{N−1} [2 / (√π·2^{2i}·(2i)!)]·H_{2i}(r_α)²
  ```

- **Direct Newton method (reference values):** From the Boys function F_m(T) = ∫₀¹ t^{2m}·exp(−T·t²)·dt,
  the (N+1)×(N+1) moment matrix F_{kl} = F_{k+l}(T) is built, and the Cholesky
  decomposition F = K†K, C = K⁻¹ gives the coefficients C_{kn} of the orthonormal Rys polynomials.
  These are converted to the u-polynomial, whose roots are found by Newton's method, and W_α is
  computed in Horner form.

- **Definition of T_MAX:** The smallest natural number T for which the relative errors in u_α, t_α² and W_α
  between the Hermite approximation and the direct Newton method are all at most machine epsilon
  (DBL_EPSILON = 2^−52 ≈ 2.220446×10⁻¹⁶).

Both methods are computed in IEEE 128-bit quadruple precision (`__float128`, ~34 digits),
so the measured residual is the truncation error of the asymptotic expansion itself.

## Implementation notes

The sum of squares of the values of the orthonormal Rys polynomials, Σ R_k(t_α)² (Christoffel–Darboux kernel),
equals 1/W_α. The implementation computes the kernel in Horner form and takes its reciprocal as W_α.

## T_MAX table (machine epsilon: DBL_EPSILON = 2.220446×10⁻¹⁶)

T_MAX for all (N, α) with N=1..13.

| N \\ α | 1   | 2   | 3   | 4   | 5   | 6   | 7   | 8   | 9   | 10  | 11  | 12  | 13  |
|-------:|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|
|   1    |  38 |     |     |     |     |     |     |     |     |     |     |     |     |
|   2    |  45 |  46 |     |     |     |     |     |     |     |     |     |     |     |
|   3    |  51 |  51 |  53 |     |     |     |     |     |     |     |     |     |     |
|   4    |  57 |  57 |  58 |  59 |     |     |     |     |     |     |     |     |     |
|   5    |  62 |  62 |  63 |  64 |  65 |     |     |     |     |     |     |     |     |
|   6    |  68 |  68 |  68 |  70 |  70 |  71 |     |     |     |     |     |     |     |
|   7    |  73 |  73 |  73 |  75 |  75 |  76 |  77 |     |     |     |     |     |     |
|   8    |  78 |  78 |  78 |  80 |  80 |  81 |  82 |  82 |     |     |     |     |     |
|   9    |  83 |  83 |  83 |  84 |  85 |  86 |  86 |  87 |  88 |     |     |     |     |
|  10    |  88 |  88 |  88 |  89 |  90 |  91 |  91 |  92 |  92 |  93 |     |     |     |
|  11    |  93 |  93 |  93 |  94 |  95 |  96 |  96 |  97 |  97 |  98 |  98 |     |     |
|  12    |  98 |  98 |  98 |  99 | 100 | 100 | 101 | 101 | 102 | 102 | 103 | 103 |     |
|  13    | 103 | 103 | 103 | 104 | 104 | 105 | 106 | 106 | 107 | 107 | 107 | 108 | 108 |

## For reference: threshold 10⁻¹⁵

The same computation with the threshold changed to 10⁻¹⁵.

| N \\ α | 1   | 2   | 3   | 4   | 5   | 6   | 7   | 8   | 9   | 10  | 11  | 12  | 13  |
|-------:|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|
|   1    |  37 |     |     |     |     |     |     |     |     |     |     |     |     |
|   2    |  43 |  44 |     |     |     |     |     |     |     |     |     |     |     |
|   3    |  49 |  50 |  51 |     |     |     |     |     |     |     |     |     |     |
|   4    |  55 |  55 |  56 |  58 |     |     |     |     |     |     |     |     |     |
|   5    |  60 |  60 |  62 |  63 |  64 |     |     |     |     |     |     |     |     |
|   6    |  66 |  66 |  67 |  68 |  69 |  69 |     |     |     |     |     |     |     |
|   7    |  71 |  71 |  72 |  73 |  73 |  74 |  75 |     |     |     |     |     |     |
|   8    |  76 |  76 |  77 |  78 |  78 |  79 |  80 |  80 |     |     |     |     |     |
|   9    |  81 |  81 |  81 |  83 |  83 |  84 |  85 |  85 |  86 |     |     |     |     |
|  10    |  86 |  86 |  86 |  87 |  88 |  89 |  89 |  90 |  90 |  91 |     |     |     |
|  11    |  91 |  91 |  91 |  92 |  93 |  94 |  94 |  95 |  95 |  96 |  96 |     |     |
|  12    |  96 |  96 |  96 |  97 |  98 |  98 |  99 |  99 | 100 | 100 | 101 | 101 |     |
|  13    | 101 | 101 | 101 | 102 | 102 | 103 | 104 | 104 | 105 | 105 | 105 | 106 | 106 |

Because the threshold is tighter (10⁻¹⁵ → 2.22×10⁻¹⁶), T_MAX increases by 1–2 across the board.

## How to reproduce

```sh
cd rys
make            # build (g++ + libquadmath)
./rys_tmax      # T_MAX table, machine-epsilon version (N=1..13)
./rys_tmax --both    # machine-epsilon version + threshold 10^-15 version
./rys_tmax --verbose # also print the Hermite roots and weights (r_α², w_α) for checking
./rys_tmax --dump=N,alpha,Tlo,Thi  # dump err_u, err_t2, err_W for each T
```
