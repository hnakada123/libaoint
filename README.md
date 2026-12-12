# libaoint

![libaoint — An integral library for Gaussian-type orbitals](docs/banner-en.png)

[![CI](https://github.com/hnakada123/libaoint/actions/workflows/ci.yml/badge.svg)](https://github.com/hnakada123/libaoint/actions/workflows/ci.yml)

English | [日本語](#日本語)

**An integral library for Gaussian-type orbitals**

libaoint is a library that computes one- and two-electron integrals for quantum chemistry, such as overlap and electron repulsion integrals, together with their first and second derivatives with respect to nuclear coordinates. It has no external dependencies and can be used from C++ and C.

## Features

- **No external dependencies**: Builds with just a C++20 compiler and CMake. No Eigen, Boost, BLAS, or similar libraries are needed.
- **C++ and C interfaces**: A C++20 interface and a C99-compatible C ABI. The public headers also work with C++17, and through the C ABI the library can be called from Fortran and Python as well.
- **Geometric derivatives of order 0–2**: First and second derivatives with respect to nuclear coordinates are available for every integral.
- **Maximum angular momentum ℓ ≤ 6**: Up to i functions without derivatives, up to h functions for first derivatives, and up to g functions for second derivatives.
- **The same API as libint2**: The argument and output conventions of `Shell` / `BasisSet` / `Engine` are the same as in [libint2](https://github.com/evaleev/libint). Code written for libint2 builds unchanged through the compatibility shim.
- **Threads and SIMD**: A configured `Evaluator` can be shared by multiple threads to compute in parallel. The integral kernels use AVX2 / AVX-512 on x86-64 and NEON on ARM64.

## Example

Load a basis set, choose an operator to create an `Engine`, and call `compute` for a combination of shells.

```cpp
#include <libaoint.hpp>

libaoint::initialize();
libaoint::BasisSet obs("cc-pvdz", atoms);  // reads the same g94 library as libint2
libaoint::Engine eri(libaoint::Operator::coulomb,
                     obs.max_nprim(), obs.max_l(), /*deriv_order=*/1);
const auto& buf = eri.compute(obs[s1], obs[s2], obs[s3], obs[s4]);
// buf[0..11] : (s1 s2|s3 s4) shell sets for d/dA_x, d/dA_y, ..., d/dD_z

libaoint::Engine nuc(libaoint::Operator::nuclear, obs.max_nprim(), obs.max_l());
nuc.set_params(libaoint::make_point_charges(atoms));  // pass point charges (the nuclei) for nuclear attraction
const auto& vbuf = nuc.compute(obs[s1], obs[s2]);  // vbuf[0] : (s1|V|s2)
libaoint::finalize();
```

`atoms` is an array of `libaoint::Atom`, which `read_dotxyz` reads from an .xyz file. `s1`–`s4` are shell indices.

Code written for libint2 works with `#include <libint2.hpp>` left unchanged: just add `include/libaoint/compat` to the include path. The supported scope is summarized under [libint2 compatibility shim](#libint2-compatibility-shim).

[Computing overlap integrals](docs/en/overlap.html) walks through the steps, and the [API reference](docs/en/api.html) gives the specifications of every class and function.

## Supported integrals

Below, a, b, c, and d are real Gaussian basis functions, and atomic units are used. First and second derivatives with respect to nuclear coordinates are available for every integral.

### One-electron integrals

| Type | Bracket notation | `Operator` / class |
|---|---|---|
| Overlap | ⟨a \| b⟩ | `Operator::overlap` |
| Three-center overlap | ⟨ab \| c⟩ = ∫ a(r) b(r) c(r) d³r | `ThreeCenterOverlapEngine` |
| Kinetic energy | ⟨a \| −½∇² \| b⟩ | `Operator::kinetic` |
| Nuclear attraction (point charges and finite Gaussian nuclei) | ⟨a \| V \| b⟩ | `Operator::nuclear`, `erf_nuclear`, `erfc_nuclear`, `erfx_nuclear` |
| Electrostatic potential at grid point G | ⟨a \| K(\|r − R<sub>G</sub>\|) \| b⟩ | `GridPotentialEngine` |
| Cartesian electric multipoles | ⟨a \| x<sup>i</sup>y<sup>j</sup>z<sup>k</sup> \| b⟩ (i + j + k ≤ 3) | `Operator::emultipole1`–`emultipole3` |
| Spherical electric multipoles | ⟨a \| R<sub>ℓm</sub>(r) \| b⟩ (0 ≤ ℓ ≤ 4) | `Operator::sphemultipole` |
| Relativistic nuclear potential term (opVop) | ⟨a \| (σ·p) V (σ·p) \| b⟩ | `Operator::opVop` |

For point charges, the nuclear attraction is V(r) = −Σ<sub>A</sub> Z<sub>A</sub> K(|r − R<sub>A</sub>|). For the nuclear attraction and grid-point integrals, besides the Coulomb kernel K(s) = 1/s, you can use the long-range kernel erf(ωs)/s, the short-range kernel erfc(ωs)/s, and a linear combination of the two.

Multipole coordinates are measured from a specified origin, and R<sub>ℓm</sub> are the real regular solid harmonics. In opVop, σ denotes the Pauli matrices and p the momentum operator.

### Two-electron integrals

| Type | Bracket notation (chemists' notation) | `Operator::` |
|---|---|---|
| Electron repulsion (Coulomb) | (ab \| 1/r₁₂ \| cd) = (ab \| cd) | `coulomb` |
| Range-separated Coulomb (long-range, short-range, mixed) | (ab \| K(r₁₂) \| cd) | `erf_coulomb`, `erfc_coulomb`, `erfx_coulomb` |
| Gaussian-type geminal | (ab \| g(r₁₂) \| cd) | `cgtg` |
| Gaussian-type geminal times the Coulomb kernel | (ab \| g(r₁₂)/r₁₂ \| cd) | `cgtg_x_coulomb` |
| Squared gradient of a Gaussian-type geminal | (ab \| ‖∇₁g(r₁₂)‖² \| cd) | `delcgtg2` |
| Slater-type geminal | (ab \| exp(−ζr₁₂) \| cd) | `stg` |
| Yukawa potential | (ab \| exp(−ζr₁₂)/r₁₂ \| cd) | `stg_x_coulomb` (alias `yukawa`) |
| Contact (delta function) | (ab \| δ<sup>(3)</sup>(r₁ − r₂) \| cd) | `delta` |
| Interelectronic distance | (ab \| r₁₂ \| cd) | `r12` |

The product ab is evaluated at the coordinates of electron 1, and the product cd at those of electron 2. r₁₂ = |r₁ − r₂| is the interelectronic distance, and g(s) = Σ<sub>i</sub> c<sub>i</sub> exp(−α<sub>i</sub>s²) is a contracted Gaussian-type geminal.

In addition to the four-center integrals (ab | W | cd) in the table, three-center integrals (P | W | cd) and (ab | W | Q) and two-center integrals (P | W | Q) with auxiliary basis functions P and Q are also available. W stands for each two-electron operator in the table.

### Derivatives

Pass derivative order 1 or 2 to an engine, and it returns the shell sets for all the differentiated coordinates together.

| Derivative order | Maximum angular momentum | Number of shell sets (overlap, kinetic energy) | Number of shell sets (four-center two-electron integrals) |
|---|---|---|---|
| 0 (integral values) | ℓ ≤ 6 (i) | 1 | 1 |
| 1 | ℓ ≤ 5 (h) | 6 | 12 |
| 2 | ℓ ≤ 4 (g) | 21 | 78 |

The maximum angular momentum is one higher for the auxiliary-basis shells of three- and two-center two-electron integrals and for the three-center overlap (ℓ ≤ 7, 6, 5), and one lower for opVop (ℓ ≤ 5, 4, 3). [Supported derivatives](docs/en/derivatives.html) gives the number and order of the shell sets for each integral, and [Uses of integrals and derivatives](docs/en/uses.html) summarizes what the integrals and their derivatives are used for.

Examples for each integral (integral values, first derivatives, and second derivatives) are in the [Guides by integral](docs/en/integral-guides.html).

## Interfaces

There are five interfaces for different uses.

| Interface | Main classes and headers | Use |
|---|---|---|
| Index-driven C++ API (recommended) | `BasisContext`, `Evaluator`, `Workspace`, `SchwarzBounds` | Computing whole matrices and tensors, and thread-parallel SCF, gradients, and Hessians. Screening with Schwarz bounds is available. |
| Shell-driven C++ API | `Shell`, `BasisSet`, `Engine` | Computing one combination of shells at a time, with the same argument and output conventions as libint2. |
| Extended one-electron engines | `GridPotentialEngine`, `ThreeCenterOverlapEngine` | Electrostatic potential at grid points and three-center overlap. |
| C ABI | `<libaoint/c_api.h>` | Calling from C99, Fortran (`iso_c_binding`), Python, and other languages. |
| libint2 compatibility shim | `<libint2.hpp>` | Headers for building C++ code written for libint2 unchanged. |

Including `<libaoint.hpp>` makes the main C++ interfaces available at once.

## Building and installing

You need a C++20 compiler (GCC or Clang) and CMake 3.20 or later. Ninja is recommended for building (if you do not have it, remove `-G Ninja`).

```bash
# Configure (defaults: Release, static library libaoint.a, -march=native)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
# Build (including the tests and examples)
cmake --build build -j
# Test (excluding the long-running reference_full)
ctest --test-dir build --output-on-failure -LE long
# Install
cmake --install build
```

Specify the install location with `CMAKE_INSTALL_PREFIX` when you configure. This path is written into `libaoint.pc` for pkg-config. `LICENSE` and `NOTICE` are installed into `CMAKE_INSTALL_DOCDIR` (usually `<prefix>/share/doc/libaoint`).

Because the generated integral kernels are large, a full build takes about 4–7 minutes with 16 parallel jobs. To build only the library itself, run `cmake --build build --target libaoint -j`.

The main CMake options are listed below. The defaults apply when libaoint is built on its own; when it is brought in with `add_subdirectory` or `FetchContent`, `LIBAOINT_NATIVE`, `LIBAOINT_BUILD_TESTS`, and `LIBAOINT_BUILD_EXAMPLES` default to `OFF`.

| Option | Default | Description |
|---|---|---|
| `BUILD_SHARED_LIBS` | `OFF` | `ON` builds the shared library `libaoint.so`. `OFF` builds the static library `libaoint.a` (with `-fPIC`). |
| `LIBAOINT_NATIVE` | `ON` | Adds `-march=native`. Set it to `OFF` to build binaries that run on a different CPU generation. |
| `LIBAOINT_BUILD_TESTS` | `ON` | Builds the tests. |
| `LIBAOINT_BUILD_EXAMPLES` | `ON` | Builds the examples. |
| `LIBAOINT_BUILD_BENCHMARKS` | `OFF` | Builds the accuracy verification against quadruple-precision reference values (requires libquadmath). |
| `LIBAOINT_DATADIR` | Auto-detected | The default directory searched for basis set files (.g94). |

All options and example configurations for different uses are in [Building libaoint and linking it to your program](docs/en/build.html).

### Checking that it works

The following program runs without any basis set file. It computes the overlap matrix of two 1s Gaussians (exponent 1.0 bohr⁻²) 1.4 bohr apart.

```cpp
#include <libaoint.hpp>
#include <cstdio>
#include <vector>

int main()
{
    libaoint::initialize();

    const std::vector<libaoint::Shell> shells = {
        libaoint::Shell{{1.0}, {{0, false, {1.0}}}, {0.0, 0.0, 0.0}},
        libaoint::Shell{{1.0}, {{0, false, {1.0}}}, {0.0, 0.0, 1.4}},
    };
    const libaoint::BasisContext ctx(shells);
    const libaoint::Evaluator ovlp(ctx, libaoint::Operator::overlap);

    libaoint::Workspace ws;
    std::vector<double> S(ctx.nbf() * ctx.nbf(), 0.0);
    ovlp.compute_matrix(S.data(), ws);

    std::printf("S(0,0) = %.10f\n", S[0]);
    std::printf("S(0,1) = %.10f\n", S[1]);

    libaoint::finalize();
    return 0;
}
```

Compiled and run from the top of the repository, it prints values that agree with the analytic result exp(−0.98) ≈ 0.3753110989.

```console
$ c++ -std=c++17 -O2 -Iinclude hello_aoint.cpp build/libaoint.a -pthread -o hello_aoint
$ ./hello_aoint
S(0,0) = 1.0000000000
S(0,1) = 0.3753110989
```

## Linking to your program

In a program that uses CMake, link `libaoint::libaoint`. The include path and `-pthread` are set automatically.

```cmake
find_package(libaoint CONFIG REQUIRED)
add_executable(my_scf src/main.cpp)
target_link_libraries(my_scf PRIVATE libaoint::libaoint)
```

You can also bring in the sources without installing the library.

```cmake
include(FetchContent)
FetchContent_Declare(
  libaoint
  GIT_REPOSITORY https://github.com/hnakada123/libaoint.git
  GIT_TAG        main
)
FetchContent_MakeAvailable(libaoint)
target_link_libraries(my_scf PRIVATE libaoint::libaoint)
```

Without CMake, give the flags through pkg-config or on the command line. `PREFIX` below is the install location. Put the library after your own source files.

```bash
# pkg-config (add --static for the static library)
export PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig:$PKG_CONFIG_PATH"
c++ -std=c++20 -O3 $(pkg-config --cflags libaoint) main.cpp $(pkg-config --libs --static libaoint) -o main
# Flags given directly
c++ -std=c++20 -O3 -I"$PREFIX/include" main.cpp -L"$PREFIX/lib" -laoint -pthread -o main
# To link the static library from C or Fortran, add the C++ standard library
cc -std=c99 -O3 -I"$PREFIX/include" app.c -L"$PREFIX/lib" -laoint -lstdc++ -lm -pthread -o app
```

Examples for `add_subdirectory`, Makefiles, Fortran, Python, and more, together with fixes for common link errors, are in [Building libaoint and linking it to your program](docs/en/build.html).

## Basis set data

If you build `Shell` or `BasisContext` objects from arrays of exponents and coefficients, you need no basis set file.

When you give the name of a basis set, as in `BasisSet("cc-pvdz", atoms)`, libaoint looks for a file in Gaussian94 format (`<name>.g94`) in the following order.

1. The environment variable `LIBAOINT_DATA_PATH`
2. The environment variable `LIBINT_DATA_PATH`
3. The directory set at build time by `LIBAOINT_DATADIR` (`/usr/share/libint` if libint2's basis set data is there, otherwise `<prefix>/share/libaoint`)

The library installation does not include basis set files. [Basis set files for hydrogen](docs/h2-basis/) come with the examples for the hydrogen molecule. If you need other elements or basis sets, download them from the [Basis Set Exchange](https://www.basissetexchange.org) with `tools/fetch_basis.py`.

```bash
python3 -m pip install basis_set_exchange
python3 tools/fetch_basis.py --preset standard -o "$HOME/.local/share/libaoint/basis"
export LIBAOINT_DATA_PATH="$HOME/.local/share/libaoint"
```

The file format and how to pass the data as arrays are covered in [Preparing basis set data and passing it to libaoint](docs/en/guide/basis-data.html).

## libint2 compatibility shim

C++ code written with `#include <libint2.hpp>` and `namespace libint2` builds with libaoint without changes to the source. With CMake, link `libaoint::libint2_compat` instead of `libaoint::libaoint`.

```cmake
target_link_libraries(legacy_scf PRIVATE libaoint::libint2_compat)
```

On the command line, put the directory of the compatibility shim first.

```bash
c++ -std=c++20 -O3 -Iinclude/libaoint/compat -Iinclude legacy.cpp build/libaoint.a -pthread -o legacy
```

The compatibility shim follows the C++ interface of libint2 2.13.1. The interface was made to match libint2 (LGPL-3.0) by referring to its headers and documentation, and the implementation was written independently for libaoint (see [License](#license) for details). An example is in [`examples/libint2_dropin.cpp`](examples/libint2_dropin.cpp).

### What is supported

- **Headers**: `<libint2.hpp>`, and `<libint2/engine.h>`, `shell.h`, `basis.h`, `atom.h`, `braket.h`, `initialize.h`, `config.h`, `cxxapi.h`, `solidharmonics.h`, `cgshellinfo.h`, `cgshell_ordering.h`, `shgshell_ordering.h`, `deriv_map.h`, `tensor.h`, `numeric.h`, `chemistry/elements.h`, `util/any.h`, `util/configuration.h`, and `util/small_vector.h`.
- **Classes and functions**: `libint2::Engine`, `Shell`, `BasisSet`, `Atom`, `Operator`, `BraKet`, `initialize` / `finalize`, and others. Every `Operator` in the tables under [Supported integrals](#supported-integrals) is available, as are the four-, three-, and two-center `BraKet` values.
- **Macros**: `LIBINT_VERSION` (`"2.13.1"`), `LIBINT2_MAX_AM_*` such as `LIBINT2_MAX_AM_eri`, and derivative orders such as `LIBINT2_DERIV_ERI_ORDER`. Their values describe what libaoint can compute. Loop macros such as `FOR_CART` and `FOR_SOLIDHARM` are also available.
- **Output conventions**: The order of the shell sets, the order of Cartesian components (CCA order), the order of real spherical harmonics (m = −ℓ, …, +ℓ), and the normalization are the same as in the default build of libint2.

The macro `LIBAOINT_LIBINT2_COMPAT` tells you that the compatibility shim is in use.

### What is not supported

- **Utilities other than integral computation**: `diis.h`, `soad_fock.h`, `dfbs_generator.h`, `lcao/molden.h`, `lcao/1body.h`, `pivoted_cholesky.h`, `chemistry/sto3g_atomic_density.h`, `util/timer.h`, the standalone `boys.h`, and the fitting of Slater functions.
- **The C interface of `<libint2.h>`**: `Libint_t`, `libint2_build_*`, and the Fortran and Python interfaces that use them. From C, use `<libaoint/c_api.h>`.
- **Low-level G12 classes**: geminal integrals and their commutators. Macros such as `LIBINT_INCLUDE_G12` are not defined. The geminal operators of `Engine` (`cgtg` and others) are available.
- **Generally contracted shells**: Split shells with `contr.size() > 1` into shells with one contraction each before passing them. `BasisSet` splits them when it reads a file, as libint2 does.
- **Forward declarations inside `namespace libint2`**: The classes are defined in `::libaoint` and brought into `namespace libint2`, so a forward declaration such as `namespace libint2 { class Engine; }` does not work. Include the corresponding header instead.

### Differences from libint2

The values of `Operator::r12` differ from those of libint2. libaoint returns (ab | r₁₂ | cd) itself, whereas libint2 2.13.1 returns values multiplied by ρ = pq/(p + q) for each primitive quartet.

The supported scope is checked by `tests/test_libint2_api.cpp`. It builds and runs a single source written only with the libint2 API against both the compatibility shim and, if it is installed, the real libint2. The detailed specification is in Section 12 of the [API reference](docs/en/api.html).

## Methods

Two-electron integrals are computed with kernels generated by the PH+MD method (a combination of the Pople–Hehre coordinate rotation and the McMurchie–Davidson method) and with Gauss–Rys quadrature; for each combination of shells, the computational path is chosen from the angular momenta and the numbers of primitives. One-electron integrals are computed by the McMurchie–Davidson method, and the three-center overlap by the Obara–Saika recurrence relations. Cauchy–Schwarz bounds are available for screening integrals and derivatives.

The PH+MD kernels are an independent implementation based on the formulas of K. Ishimura, S. Nagase, *Theor. Chem. Acc.* **120**, 185–189 (2008) ([DOI: 10.1007/s00214-007-0295-5](https://doi.org/10.1007/s00214-007-0295-5)). The theory and implementation of each method are explained in the [Theory and implementation notes](docs/en/theory.html).

## Documentation

The documentation is a set of HTML pages, in English under `docs/en/` and in Japanese under `docs/`. Clone the repository and open [`docs/en/index.html`](docs/en/index.html) in a browser; the navigation bar of every page switches between English and Japanese. If you are new to libaoint, start with "Computing overlap integrals".

| Page | Contents |
|---|---|
| [Computing overlap integrals](docs/en/overlap.html) | The guide to read first: building, choosing an API, five examples, and the algorithm. |
| [Building libaoint and linking it to your program](docs/en/build.html) | CMake options, `find_package` / `add_subdirectory` / `FetchContent`, pkg-config, linking from C99 and Fortran and with the libint2 compatibility shim, and troubleshooting. |
| [Preparing basis set data and passing it to libaoint](docs/en/guide/basis-data.html) | Getting .g94 files and their format, and passing the data as C++ arrays. |
| [Creating a BasisContext from host-side data](docs/en/guide/basis-context.html) | Creating it from the coordinates and basis set data held by an SCF program, and calling from C and Fortran. |
| [Computing integrals as whole matrices and tensors](docs/en/guide/matrices.html) | The overlap matrix and core Hamiltonian, computing part of a matrix and parallelization, and two- and three-center integrals for density fitting. |
| [Accumulating derivatives into gradients and Hessians](docs/en/guide/gradient-hessian.html) | Contracting derivative shell sets with the density matrix to build gradients and Hessians. |
| [Parallelization and multithreading](docs/en/parallelization.html) | The design of threading and SIMD, the thread safety of each class, and implementation examples with OpenMP, `std::thread`, and the C ABI. |
| [API reference](docs/en/api.html) | Specifications of the public headers, all classes and functions, the C ABI, and the libint2 compatibility shim. |
| [Guides by integral](docs/en/integral-guides.html) | 34 guides with examples of integral values, first derivatives, and second derivatives for each type of integral. |
| [Theory and implementation notes](docs/en/theory.html) | Nine notes on the McMurchie–Davidson method, the PH+MD method, Gauss–Rys quadrature, derivatives of two-electron integrals, Cauchy–Schwarz screening, and more. |
| [Supported derivatives](docs/en/derivatives.html) | The number and order of the shell sets and the maximum angular momentum for each derivative order. |
| [Uses of integrals and derivatives](docs/en/uses.html) | How each type of integral is used. |
| [Accuracy verification](docs/en/accuracy.html) | Errors of the integrals and their first and second derivatives, compared with reference values computed independently in quadruple precision. |

## Tests

`ctest --test-dir build --output-on-failure -LE long` runs the tests. Without `-LE long`, it also runs `reference_full`, an exhaustive comparison with quadruple-precision reference values, which takes a long time.

The tests check the behavior of the API, the agreement of analytic derivatives with finite differences, translational invariance, agreement with reference values from an independently implemented quadruple-precision McMurchie–Davidson method (when libquadmath is available), the C ABI, and the libint2 compatibility shim. If libint2 is installed, an element-by-element comparison with the real libint2 is also built.

## Directory layout

```
include/libaoint.hpp        Header that brings together the main C++ interfaces
include/libaoint/           Public headers (the C ABI is c_api.h)
include/libaoint/compat/    libint2 compatibility shim
src/                        Implementation of the public API
src/engine/                 Integral engines
src/engine/generated/       Generated kernels and tables (regenerated with tools/)
examples/                   Examples
tests/                      Tests
benchmarks/                 Accuracy verification against quadruple-precision reference values
tools/                      Code generators and the script that downloads basis set files
docs/                       Documentation (HTML; English in docs/en/)
```

The files in `src/engine/generated/` are generator output. Do not edit them by hand; regenerate them as described in [`tools/README.md`](tools/README.md).

## Acknowledgments

We are grateful to the researchers who have built the theory and algorithms of molecular integrals.

### Theory and algorithms

The papers and books on which the methods for integrals and derivatives are based are listed in the [acknowledgments of the Theory and implementation notes](docs/en/theory.html#acknowledgments). The same page also lists the [references for Libint, PySCF, and Libxc](docs/en/theory.html#verification) used in the examples of the guides.

## License

The libaoint software, and the explanatory text, figures, and sample code created by this project, are released under the [Apache License 2.0](LICENSE) unless otherwise noted. You may use, modify, and redistribute them for commercial or non-commercial purposes, provided you comply with the terms of the license. You do not need to contact the author to use or modify them.

The conditions for redistribution are in Section 4 of the [LICENSE](LICENSE), and the copyright notice and the description of third-party material are in [NOTICE](NOTICE). When you distribute the documentation set on its own, also distribute the bundled [LICENSE.txt](docs/LICENSE.txt) and [NOTICE.txt](docs/NOTICE.txt) with it.

This software is provided without warranty. To the extent provided by the Apache License 2.0, the author is not liable for damages arising from the use of this software.

libaoint is a project independent of the Libint project, and it is not affiliated with, endorsed by, or sponsored by the Libint project or its authors. The name “libint2” and the `LIBINT` prefix are used in the names of headers, namespaces, and macros for compatibility. The interface (names, signatures, and result conventions) was made to match libint2 by referring to its headers and documentation; the implementation was written independently for libaoint.

The exponents and contraction coefficients of the H and O basis sets shown in the examples and the documentation come from the [Basis Set Exchange](https://www.basissetexchange.org/). This project does not grant a license of its own to third-party data. Where the data appear, the versions of the data, and the original papers are listed in [NOTICE](NOTICE).

---

# 日本語

![libaoint — ガウス型軌道の積分ライブラリ](docs/banner-ja.png)

[English](#libaoint) | 日本語

**ガウス型軌道の積分ライブラリ**

libaoint は、量子化学計算で使う重なり積分や電子反発積分などの一電子・二電子積分と、原子核座標に関する 1 次・2 次微分を計算するライブラリです。外部ライブラリへの依存はなく、C++ と C から利用できます。

## 特徴

- **外部ライブラリへの依存なし**：C++20 コンパイラと CMake だけでビルドできます。Eigen、Boost、BLAS などは要りません。
- **C++ と C のインターフェース**：C++20 のインターフェースと C99 互換の C ABI があります。公開ヘッダーは C++17 でも使え、C ABI を通して Fortran や Python からも呼び出せます。
- **0〜2 次の幾何微分**：どの積分も、原子核座標についての 1 次微分と 2 次微分を計算できます。
- **最大角運動量 ℓ ≤ 6**：微分なしで i 型まで、1 次微分で h 型まで、2 次微分で g 型まで使えます。
- **libint2 と同じ API**：`Shell` / `BasisSet` / `Engine` の引数と出力の規約は [libint2](https://github.com/evaleev/libint) と同じです。libint2 用に書かれたコードは、互換シムを通してそのままビルドできます。
- **スレッド並列と SIMD**：設定を終えた `Evaluator` を複数のスレッドで共有して、並列に計算できます。積分カーネルは x86-64 の AVX2 / AVX-512 と ARM64 の NEON を使います。

## 使用例

基底関数を読み込み、演算子を選んで `Engine` を作り、シェルの組で `compute` を呼びます。

```cpp
#include <libaoint.hpp>

libaoint::initialize();
libaoint::BasisSet obs("cc-pvdz", atoms);  // libint2 と同じ g94 ライブラリを読む
libaoint::Engine eri(libaoint::Operator::coulomb,
                     obs.max_nprim(), obs.max_l(), /*deriv_order=*/1);
const auto& buf = eri.compute(obs[s1], obs[s2], obs[s3], obs[s4]);
// buf[0..11] : d/dA_x, d/dA_y, ..., d/dD_z の (s1 s2|s3 s4) シェルセット

libaoint::Engine nuc(libaoint::Operator::nuclear, obs.max_nprim(), obs.max_l());
nuc.set_params(libaoint::make_point_charges(atoms));  // 核引力には点電荷（原子核）を渡す
const auto& vbuf = nuc.compute(obs[s1], obs[s2]);  // vbuf[0] : (s1|V|s2)
libaoint::finalize();
```

`atoms` は `libaoint::Atom` の配列で、`read_dotxyz` を使うと .xyz ファイルから読み込めます。`s1`〜`s4` はシェルの番号です。

libint2 用に書かれたコードは、`include/libaoint/compat` をインクルードパスに加えるだけで、`#include <libint2.hpp>` のまま動きます。対応範囲は「[libint2 互換シム](#libint2-互換シム)」にまとめています。

手順を追った説明は [重なり積分の計算](docs/overlap.html) に、全クラス・関数の仕様は [API リファレンス](docs/api.html) にあります。

## 計算できる積分

以下では a、b、c、d を実数のガウス型基底関数とし、原子単位系で表します。どの積分も、原子核座標についての 1 次・2 次微分を計算できます。

### 一電子積分

| 種類 | ブラケット表記 | `Operator` / クラス |
|---|---|---|
| 重なり | ⟨a \| b⟩ | `Operator::overlap` |
| 3 中心重なり | ⟨ab \| c⟩ = ∫ a(r) b(r) c(r) d³r | `ThreeCenterOverlapEngine` |
| 運動エネルギー | ⟨a \| −½∇² \| b⟩ | `Operator::kinetic` |
| 核引力（点電荷・有限ガウス核） | ⟨a \| V \| b⟩ | `Operator::nuclear`、`erf_nuclear`、`erfc_nuclear`、`erfx_nuclear` |
| グリッド点 G での静電ポテンシャル | ⟨a \| K(\|r − R<sub>G</sub>\|) \| b⟩ | `GridPotentialEngine` |
| 直交座標の電気多極子 | ⟨a \| x<sup>i</sup>y<sup>j</sup>z<sup>k</sup> \| b⟩　(i + j + k ≤ 3) | `Operator::emultipole1`〜`emultipole3` |
| 球面電気多極子 | ⟨a \| R<sub>ℓm</sub>(r) \| b⟩　(0 ≤ ℓ ≤ 4) | `Operator::sphemultipole` |
| 相対論的な核ポテンシャル項（opVop） | ⟨a \| (σ·p) V (σ·p) \| b⟩ | `Operator::opVop` |

点電荷の核引力は V(r) = −Σ<sub>A</sub> Z<sub>A</sub> K(|r − R<sub>A</sub>|) です。核引力とグリッド点の積分には、クーロン核 K(s) = 1/s のほか、長距離核 erf(ωs)/s、短距離核 erfc(ωs)/s、両者の線形結合を使えます。

多極子の座標は指定した原点を基準とし、R<sub>ℓm</sub> は実正則固体調和関数です。opVop の σ はパウリ行列、p は運動量演算子を表します。

### 二電子積分

| 種類 | ブラケット表記（化学者表記） | `Operator::` |
|---|---|---|
| 電子反発（クーロン） | (ab \| 1/r₁₂ \| cd) = (ab \| cd) | `coulomb` |
| 距離分離クーロン（長距離・短距離・混合） | (ab \| K(r₁₂) \| cd) | `erf_coulomb`、`erfc_coulomb`、`erfx_coulomb` |
| ガウス型ジェミナル | (ab \| g(r₁₂) \| cd) | `cgtg` |
| ガウス型ジェミナルとクーロン核の積 | (ab \| g(r₁₂)/r₁₂ \| cd) | `cgtg_x_coulomb` |
| ガウス型ジェミナルの勾配の二乗 | (ab \| ‖∇₁g(r₁₂)‖² \| cd) | `delcgtg2` |
| スレーター型ジェミナル | (ab \| exp(−ζr₁₂) \| cd) | `stg` |
| 湯川ポテンシャル | (ab \| exp(−ζr₁₂)/r₁₂ \| cd) | `stg_x_coulomb`（別名 `yukawa`） |
| 接触（デルタ関数） | (ab \| δ<sup>(3)</sup>(r₁ − r₂) \| cd) | `delta` |
| 電子間距離 | (ab \| r₁₂ \| cd) | `r12` |

積 ab は電子 1、積 cd は電子 2 の座標で評価します。r₁₂ = |r₁ − r₂| は電子間距離、g(s) = Σ<sub>i</sub> c<sub>i</sub> exp(−α<sub>i</sub>s²) は縮約ガウス型ジェミナルです。

表の 4 中心積分 (ab | W | cd) に加え、補助基底関数 P、Q を使った 3 中心積分 (P | W | cd)、(ab | W | Q) と 2 中心積分 (P | W | Q) も計算できます。W は表の各二電子演算子を表します。

### 微分

エンジンに微分次数 1 または 2 を渡すと、微分する座標ごとのシェルセットがまとめて返ります。

| 微分次数 | 最大角運動量 | シェルセットの数（重なり・運動エネルギー） | シェルセットの数（4 中心の二電子積分） |
|---|---|---|---|
| 0（積分値） | ℓ ≤ 6（i 型） | 1 | 1 |
| 1 | ℓ ≤ 5（h 型） | 6 | 12 |
| 2 | ℓ ≤ 4（g 型） | 21 | 78 |

3 中心・2 中心の二電子積分の補助基底のシェルと 3 中心重なりは、最大角運動量が 1 つ大きくなります（ℓ ≤ 7、6、5）。opVop は 1 つ小さくなります（ℓ ≤ 5、4、3）。積分ごとのシェルセットの数と並び順は [計算できる微分](docs/derivatives.html) に、積分と微分がそれぞれ何に使われるかは [積分と微分の用途](docs/uses.html) にまとめています。

積分ごとの計算例（積分値・1 次微分・2 次微分）は [積分ごとのガイド](docs/integral-guides.html) にあります。

## インターフェース

用途に応じて 5 つのインターフェースがあります。

| インターフェース | 主なクラス・ヘッダー | 用途 |
|---|---|---|
| 添字駆動の C++ API（推奨） | `BasisContext`、`Evaluator`、`Workspace`、`SchwarzBounds` | 行列・テンソルの一括計算と、スレッド並列の SCF・勾配・ヘシアン。Schwarz 上界によるスクリーニングを使えます。 |
| シェル駆動の C++ API | `Shell`、`BasisSet`、`Engine` | libint2 と同じ引数と出力の規約による、シェルの組ごとの計算。 |
| 拡張一電子エンジン | `GridPotentialEngine`、`ThreeCenterOverlapEngine` | グリッド点での静電ポテンシャルと 3 中心重なり。 |
| C ABI | `<libaoint/c_api.h>` | C99、Fortran（`iso_c_binding`）、Python などからの呼び出し。 |
| libint2 互換シム | `<libint2.hpp>` | libint2 用に書かれた C++ コードをそのままビルドするためのヘッダー。 |

`<libaoint.hpp>` をインクルードすると、C++ の主なインターフェースがまとめて使えます。

## ビルドとインストール

必要なものは C++20 コンパイラ（GCC または Clang）と CMake 3.20 以降です。ビルドには Ninja を勧めます（なければ `-G Ninja` を外してください）。

```bash
# 設定（既定で Release、静的ライブラリ libaoint.a、-march=native）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
# ビルド（テストと使用例を含む）
cmake --build build -j
# テスト（時間のかかる reference_full を除く）
ctest --test-dir build --output-on-failure -LE long
# インストール
cmake --install build
```

インストール先は、設定のときに `CMAKE_INSTALL_PREFIX` で指定します。pkg-config 用の `libaoint.pc` には、このときのパスが書き込まれます。`LICENSE` と `NOTICE` は `CMAKE_INSTALL_DOCDIR`（通常は `<prefix>/share/doc/libaoint`）にインストールされます。

生成済みの積分カーネルが大きいため、すべてをビルドすると 16 並列で 4〜7 分ほどかかります。ライブラリ本体だけなら `cmake --build build --target libaoint -j` でビルドできます。

主な CMake オプションは次のとおりです。既定値は libaoint を単独でビルドするときのもので、`add_subdirectory` や `FetchContent` で取り込むときは `LIBAOINT_NATIVE`、`LIBAOINT_BUILD_TESTS`、`LIBAOINT_BUILD_EXAMPLES` が `OFF` になります。

| オプション | 既定 | 内容 |
|---|---|---|
| `BUILD_SHARED_LIBS` | `OFF` | `ON` で共有ライブラリ `libaoint.so` を作ります。`OFF` では静的ライブラリ `libaoint.a`（`-fPIC` 付き）を作ります。 |
| `LIBAOINT_NATIVE` | `ON` | `-march=native` を付けます。別の世代の CPU で実行するバイナリを作るときは `OFF` にします。 |
| `LIBAOINT_BUILD_TESTS` | `ON` | テストをビルドします。 |
| `LIBAOINT_BUILD_EXAMPLES` | `ON` | 使用例をビルドします。 |
| `LIBAOINT_BUILD_BENCHMARKS` | `OFF` | 4 倍精度の参照値による精度検証をビルドします（libquadmath が必要です）。 |
| `LIBAOINT_DATADIR` | 自動検出 | 基底関数ファイル（.g94）を探す既定のディレクトリです。 |

すべてのオプションと用途別の設定例は [ビルド方法とプログラムへのリンク](docs/build.html) にあります。

### 動作確認

次のプログラムは基底関数ファイルを使わずに動きます。1.4 bohr 離れた 2 つの 1s ガウス関数（指数 1.0 bohr⁻²）の重なり行列を計算します。

```cpp
#include <libaoint.hpp>
#include <cstdio>
#include <vector>

int main()
{
    libaoint::initialize();

    const std::vector<libaoint::Shell> shells = {
        libaoint::Shell{{1.0}, {{0, false, {1.0}}}, {0.0, 0.0, 0.0}},
        libaoint::Shell{{1.0}, {{0, false, {1.0}}}, {0.0, 0.0, 1.4}},
    };
    const libaoint::BasisContext ctx(shells);
    const libaoint::Evaluator ovlp(ctx, libaoint::Operator::overlap);

    libaoint::Workspace ws;
    std::vector<double> S(ctx.nbf() * ctx.nbf(), 0.0);
    ovlp.compute_matrix(S.data(), ws);

    std::printf("S(0,0) = %.10f\n", S[0]);
    std::printf("S(0,1) = %.10f\n", S[1]);

    libaoint::finalize();
    return 0;
}
```

リポジトリの直下でコンパイルして実行すると、解析解 exp(−0.98) ≈ 0.3753110989 と一致する値が出力されます。

```console
$ c++ -std=c++17 -O2 -Iinclude hello_aoint.cpp build/libaoint.a -pthread -o hello_aoint
$ ./hello_aoint
S(0,0) = 1.0000000000
S(0,1) = 0.3753110989
```

## プログラムへのリンク

CMake を使うプログラムでは、`libaoint::libaoint` をリンクします。インクルードパスと `-pthread` は自動で設定されます。

```cmake
find_package(libaoint CONFIG REQUIRED)
add_executable(my_scf src/main.cpp)
target_link_libraries(my_scf PRIVATE libaoint::libaoint)
```

インストールせずに、ソースごと取り込むこともできます。

```cmake
include(FetchContent)
FetchContent_Declare(
  libaoint
  GIT_REPOSITORY https://github.com/hnakada123/libaoint.git
  GIT_TAG        main
)
FetchContent_MakeAvailable(libaoint)
target_link_libraries(my_scf PRIVATE libaoint::libaoint)
```

CMake を使わないときは、pkg-config かコマンドラインでフラグを指定します。以下の `PREFIX` はインストール先です。ライブラリは自分のソースファイルより後ろに書いてください。

```bash
# pkg-config（静的ライブラリには --static を付ける）
export PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig:$PKG_CONFIG_PATH"
c++ -std=c++20 -O3 $(pkg-config --cflags libaoint) main.cpp $(pkg-config --libs --static libaoint) -o main
# 直接指定
c++ -std=c++20 -O3 -I"$PREFIX/include" main.cpp -L"$PREFIX/lib" -laoint -pthread -o main
# C や Fortran から静的ライブラリをリンクするときは C++ 標準ライブラリを加える
cc -std=c99 -O3 -I"$PREFIX/include" app.c -L"$PREFIX/lib" -laoint -lstdc++ -lm -pthread -o app
```

`add_subdirectory`、Makefile、Fortran、Python などの例と、よくあるリンクエラーの対処法は [ビルド方法とプログラムへのリンク](docs/build.html) にあります。

## 基底関数データ

指数と係数の配列から `Shell` や `BasisContext` を作る場合、基底関数ファイルは要りません。

`BasisSet("cc-pvdz", atoms)` のように基底関数の名前を指定すると、Gaussian94 形式のファイル（`<名前>.g94`）を次の順に探します。

1. 環境変数 `LIBAOINT_DATA_PATH`
2. 環境変数 `LIBINT_DATA_PATH`
3. ビルド時に `LIBAOINT_DATADIR` で決まるディレクトリ（libint2 の基底データが `/usr/share/libint` にあればそれを使い、なければ `<prefix>/share/libaoint`）

ライブラリのインストールには基底関数ファイルを含めていません。水素分子の計算例には [水素用の基底ファイル](docs/h2-basis/) が付属します。ほかの元素や基底が必要な場合は、`tools/fetch_basis.py` を使って [Basis Set Exchange](https://www.basissetexchange.org) から取得できます。

```bash
python3 -m pip install basis_set_exchange
python3 tools/fetch_basis.py --preset standard -o "$HOME/.local/share/libaoint/basis"
export LIBAOINT_DATA_PATH="$HOME/.local/share/libaoint"
```

ファイルの書式と、配列で渡す方法は [基底関数データの作成と渡し方](docs/guide/basis-data.html) にあります。

## libint2 互換シム

`#include <libint2.hpp>` と `namespace libint2` を使って書かれた C++ コードは、ソースを変えずに libaoint でビルドできます。CMake では `libaoint::libaoint` の代わりに `libaoint::libint2_compat` をリンクします。

```cmake
target_link_libraries(legacy_scf PRIVATE libaoint::libint2_compat)
```

コマンドラインでは、互換シムのディレクトリを先に指定します。

```bash
c++ -std=c++20 -O3 -Iinclude/libaoint/compat -Iinclude legacy.cpp build/libaoint.a -pthread -o legacy
```

互換シムは libint2 2.13.1 の C++ インターフェースに従っています。インターフェースは libint2（LGPL-3.0）のヘッダーとドキュメントを参照して合わせたもので、実装は libaoint が独自に書いています（詳しくは「[ライセンス](#ライセンス)」）。使用例は [`examples/libint2_dropin.cpp`](examples/libint2_dropin.cpp) にあります。

### 対応しているもの

- **ヘッダー**：`<libint2.hpp>` と、`<libint2/engine.h>`、`shell.h`、`basis.h`、`atom.h`、`braket.h`、`initialize.h`、`config.h`、`cxxapi.h`、`solidharmonics.h`、`cgshellinfo.h`、`cgshell_ordering.h`、`shgshell_ordering.h`、`deriv_map.h`、`tensor.h`、`numeric.h`、`chemistry/elements.h`、`util/any.h`、`util/configuration.h`、`util/small_vector.h`。
- **クラスと関数**：`libint2::Engine`、`Shell`、`BasisSet`、`Atom`、`Operator`、`BraKet`、`initialize` / `finalize` など。「[計算できる積分](#計算できる積分)」の表のすべての `Operator` と、4 中心・3 中心・2 中心の `BraKet` を使えます。
- **マクロ**：`LIBINT_VERSION`（`"2.13.1"`）、`LIBINT2_MAX_AM_eri` などの `LIBINT2_MAX_AM_*`、`LIBINT2_DERIV_ERI_ORDER` などの微分次数。値は libaoint が計算できる範囲を表します。`FOR_CART` や `FOR_SOLIDHARM` などのループマクロも使えます。
- **出力の規約**：シェルセットの並び、直交座標成分の順序（CCA 順）、実球面調和関数の順序（m = −ℓ, …, +ℓ）、規格化は libint2 の既定のビルドと同じです。

互換シムを使っていることは、マクロ `LIBAOINT_LIBINT2_COMPAT` で判別できます。

### 対応していないもの

- **積分計算以外のユーティリティ**：`diis.h`、`soad_fock.h`、`dfbs_generator.h`、`lcao/molden.h`、`lcao/1body.h`、`pivoted_cholesky.h`、`chemistry/sto3g_atomic_density.h`、`util/timer.h`、単独の `boys.h` とスレーター関数のフィッティング。
- **`<libint2.h>` の C インターフェース**：`Libint_t`、`libint2_build_*` と、それを使う Fortran・Python のインターフェース。C から使うときは `<libaoint/c_api.h>` を使ってください。
- **低水準の G12 クラス**：ジェミナル積分とその交換子。`LIBINT_INCLUDE_G12` などのマクロは定義していません。`Engine` のジェミナル演算子（`cgtg` など）は使えます。
- **一般縮約のシェル**：`contr.size() > 1` のシェルは、1 縮約ずつのシェルに分けて渡してください。`BasisSet` は libint2 と同じく、分けて読み込みます。
- **`namespace libint2` の中での前方宣言**：クラスは `::libaoint` で定義して `namespace libint2` に取り込んでいるため、`namespace libint2 { class Engine; }` のような前方宣言はできません。対応するヘッダーをインクルードしてください。

### libint2 との違い

`Operator::r12` の値は libint2 と異なります。libaoint は (ab | r₁₂ | cd) そのものを返し、libint2 2.13.1 は原始関数の四重項ごとに ρ = pq/(p + q) を掛けた値を返します。

対応範囲は `tests/test_libint2_api.cpp` で確かめています。libint2 の API だけで書いた 1 つのソースを、互換シムと、インストールされていれば実物の libint2 の両方に対してビルドして実行します。詳しい仕様は [API リファレンス](docs/api.html) の 12 節にあります。

## 計算方法

二電子積分は、PH+MD 法（Pople–Hehre の座標回転と McMurchie–Davidson 法の組み合わせ）で生成したカーネルと Gauss–Rys 求積法を使い、シェルの組ごとに角運動量と原始関数の数から計算の経路を選びます。一電子積分は McMurchie–Davidson 法で、3 中心重なりは Obara–Saika の漸化式で計算します。積分と微分のスクリーニングには Cauchy–Schwarz 上界を使えます。

PH+MD 法のカーネルは、K. Ishimura, S. Nagase, *Theor. Chem. Acc.* **120**, 185–189 (2008)（[DOI: 10.1007/s00214-007-0295-5](https://doi.org/10.1007/s00214-007-0295-5)）の式に基づく独自の実装です。それぞれの方法の理論と実装は [理論と実装の解説](docs/theory.html) で説明しています。

## ドキュメント

ドキュメントは `docs/` にある HTML です。リポジトリを取得して [`docs/index.html`](docs/index.html) をブラウザで開いてください。英語版は `docs/en/` にあり、各ページのナビゲーションで日本語と英語を切り替えられます。初めての方は「重なり積分の計算」から読んでください。

| ページ | 内容 |
|---|---|
| [重なり積分の計算](docs/overlap.html) | はじめに読むガイド。ビルド、API の選び方、5 つの計算例、アルゴリズム。 |
| [ビルド方法とプログラムへのリンク](docs/build.html) | CMake オプション、`find_package`・`add_subdirectory`・`FetchContent`、pkg-config、C99・Fortran・libint2 互換シムでのリンク、トラブルシューティング。 |
| [基底関数データの作成と渡し方](docs/guide/basis-data.html) | .g94 ファイルの入手と書式、C++ の配列で渡す方法。 |
| [ホスト側のデータから BasisContext を作る](docs/guide/basis-context.html) | SCF プログラムが持つ座標と基底データから作る方法。C・Fortran からの呼び出し。 |
| [積分を行列・テンソルで一括計算する](docs/guide/matrices.html) | 重なり行列とコアハミルトニアン、行列の一部の計算と並列化、密度フィッティングの 2・3 中心積分。 |
| [微分を勾配・ヘシアンに足し込む](docs/guide/gradient-hessian.html) | 微分のシェルセットを密度行列と縮約して、勾配とヘシアンを作る方法。 |
| [並列化・マルチスレッド対応](docs/parallelization.html) | スレッド並列と SIMD の設計、クラスごとのスレッド安全性、OpenMP・`std::thread`・C ABI での実装例。 |
| [API リファレンス](docs/api.html) | 公開ヘッダー、すべてのクラス・関数、C ABI、libint2 互換シムの仕様。 |
| [積分ごとのガイド](docs/integral-guides.html) | 積分の種類ごとに、積分値・1 次微分・2 次微分の計算例をまとめた 34 本のガイド。 |
| [理論と実装の解説](docs/theory.html) | McMurchie–Davidson 法、PH+MD 法、Gauss–Rys 求積法、二電子積分の微分、Cauchy–Schwarz スクリーニングなどを説明する 9 本の解説。 |
| [計算できる微分](docs/derivatives.html) | 微分次数ごとのシェルセットの数と並び順、最大角運動量。 |
| [積分と微分の用途](docs/uses.html) | 積分の種類ごとの使われ方。 |
| [計算精度の検証](docs/accuracy.html) | 4 倍精度で独立に計算した参照値と比べた、積分と 1 次・2 次微分の誤差。 |

## テスト

`ctest --test-dir build --output-on-failure -LE long` でテストを実行します。`-LE long` を外すと、4 倍精度の参照値と網羅的に比べる `reference_full` も実行します（時間がかかります）。

テストでは、API の振る舞い、解析微分と有限差分の一致、並進不変性、独立に実装した 4 倍精度の McMurchie–Davidson 法による参照値との一致（libquadmath があるとき）、C ABI、libint2 互換シムを確かめます。libint2 がインストールされていれば、実物の libint2 との全要素の比較もビルドされます。

## ディレクトリ構成

```
include/libaoint.hpp        C++ の主なインターフェースをまとめたヘッダー
include/libaoint/           公開ヘッダー（C ABI は c_api.h）
include/libaoint/compat/    libint2 互換シム
src/                        公開 API の実装
src/engine/                 積分エンジン
src/engine/generated/       生成済みのカーネルと数表（tools/ で再生成）
examples/                   使用例
tests/                      テスト
benchmarks/                 4 倍精度の参照値による精度検証
tools/                      コード生成器、基底関数ファイルの取得スクリプト
docs/                       ドキュメント（HTML、英語版は docs/en/）
```

`src/engine/generated/` のファイルは生成器の出力です。手で編集せず、[`tools/README.md`](tools/README.md) の手順で再生成してください。

## 謝辞

分子積分の理論とアルゴリズムを築いてきた研究者の方々に感謝いたします。

### 理論とアルゴリズム

積分と微分の計算方法のもとになった論文・書籍は、[理論と実装の解説の謝辞](docs/theory.html#acknowledgments) にまとめています。各ガイドの計算例で用いた [Libint、PySCF、Libxc の文献](docs/theory.html#verification) も掲載しています。

## ライセンス

libaoint のソフトウェアと、本プロジェクトが作成した解説文・図・サンプルコードは、別記のない限り [Apache License 2.0](LICENSE) で公開しています。ライセンスの条件に従えば、商用・非商用を問わず利用・改変・再配布できます。利用や改変にあたって作者への連絡は不要です。

再配布の条件は [LICENSE](LICENSE) の第 4 条に、著作権表示と第三者に由来する部分の説明は [NOTICE](NOTICE) にあります。ドキュメント一式を単独で配布するときは、同梱の [LICENSE.txt](docs/LICENSE.txt) と [NOTICE.txt](docs/NOTICE.txt) も一緒に配布してください。

本ソフトウェアは無保証で提供されます。Apache License 2.0 の定める範囲で、作者は本ソフトウェアの使用によって生じた損害について責任を負いません。

libaoint は Libint プロジェクトとは独立したプロジェクトで、Libint プロジェクトやその作者との提携・承認・後援の関係はありません。「libint2」の名前と `LIBINT` の接頭辞は、互換性のために、ヘッダー・名前空間・マクロの名前に使っています。インターフェース（名前、シグネチャ、結果の規約）は libint2 のヘッダーとドキュメントを参照して合わせたもので、実装は libaoint が独自に書いています。

使用例とドキュメントに掲載した H と O の基底関数の指数・縮約係数は [Basis Set Exchange](https://www.basissetexchange.org/) に由来します。本プロジェクトは第三者のデータに独自のライセンスを付与していません。掲載箇所とデータの版、原論文は [NOTICE](NOTICE) にまとめています。
