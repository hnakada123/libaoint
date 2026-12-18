# libaoint

![libaoint — An integral library for Gaussian-type orbitals](docs/banner-en.png)

[![CI](https://github.com/hnakada123/libaoint/actions/workflows/ci.yml/badge.svg)](https://github.com/hnakada123/libaoint/actions/workflows/ci.yml)

English | [日本語](README.ja.md)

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

There are six interfaces for different uses.

| Interface | Main classes and headers | Use |
|---|---|---|
| Index-driven C++ API (recommended) | `BasisContext`, `Evaluator`, `Workspace`, `SchwarzBounds`, `contract_*` | Computing whole matrices and tensors, direct density-matrix contractions (`contract_fock` / `contract_2body_deriv{1,2}`), and thread-parallel SCF, gradients, and Hessians. Screening with Schwarz bounds is available. |
| Shell-driven C++ API | `Shell`, `BasisSet`, `Engine` | Computing one combination of shells at a time, with the same argument and output conventions as libint2. |
| Extended one-electron engines | `GridPotentialEngine`, `ThreeCenterOverlapEngine` | Electrostatic potential at grid points and three-center overlap. |
| C ABI | `<libaoint/c_api.h>` | Calling from C99, Fortran (`iso_c_binding`), Python, and other languages. |
| libint2 compatibility shim | `<libint2.hpp>` | Headers for building C++ code written for libint2 unchanged. |
| CUDA GPU backend (optional) | `<libaoint/gpu.hpp>`, `<libaoint/gpu/device_api.h>`, `<libaoint/gpu/c_api.h>` | GPU-accelerated evaluation, contractions, AO→MO transforms, and zero-copy device-pointer drivers (`libaoint::gpu`, enabled with `-DLIBAOINT_ENABLE_CUDA=ON`). |

Including `<libaoint.hpp>` makes the main C++ interfaces available at once.

## Building and installing

You need a C++20 compiler (GCC, Clang, Apple Clang, or MSVC) and CMake 3.20 or later. Ninja is recommended for building (if you do not have it, remove `-G Ninja`).

For complete platform-specific walkthroughs—including tool setup, Release build and install, a self-contained minimal sample, CMake / command-line linking, and OS-specific troubleshooting—see:

- **[Building and using libaoint on Linux (GCC / Clang)](docs/en/build-linux.html)** (also applies to Windows WSL2)
- **[Building and using libaoint on macOS (Apple Clang)](docs/en/build-macos.html)** (Apple Silicon / Intel)
- **[Building and using libaoint on Windows (MSVC)](docs/en/build-msvc.html)** (Visual Studio x64)
- **[Building libaoint and linking it to your program (shared reference)](docs/en/build.html)** (CMake options, `FetchContent`, C99 / Fortran / Python linking)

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
| `BUILD_SHARED_LIBS` | `OFF` | `ON` builds a shared library (`libaoint.so` on Linux, `libaoint.dylib` on macOS). `OFF` builds a static library (`libaoint.a` with `-fPIC` on Unix, `aoint.lib` on MSVC; keep `OFF` on MSVC). |
| `LIBAOINT_NATIVE` | `ON` | Adds `-march=native` on GCC/Clang and `/arch:AVX2` on x64 MSVC. Set it to `OFF` to build binaries that run on a different CPU generation. |
| `LIBAOINT_BUILD_TESTS` | `ON` | Builds the tests. |
| `LIBAOINT_BUILD_EXAMPLES` | `ON` | Builds the examples. |
| `LIBAOINT_BUILD_BENCHMARKS` | `OFF` | Builds the accuracy verification against quadruple-precision reference values (requires libquadmath). |
| `LIBAOINT_ENABLE_CUDA` | `OFF` | `ON` builds the optional CUDA GPU backend (`libaoint_gpu` / CMake target `libaoint::gpu` / pkg-config `libaoint_gpu.pc`), requiring only the CUDA Toolkit runtime (`CUDA::cudart`). |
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
# To link the static library from C or Fortran, use pkg-config --static (or list the C++ standard library explicitly)
cc -std=c99 -O3 $(pkg-config --cflags libaoint) app.c $(pkg-config --libs --static libaoint) -o app
cc -std=c99 -O3 -I"$PREFIX/include" app.c -L"$PREFIX/lib" -laoint -lstdc++ -lm -pthread -o app
```

Examples for `add_subdirectory`, Makefiles, Fortran, Python, and more, together with fixes for common link errors, are in [Building libaoint and linking it to your program](docs/en/build.html).

## CUDA GPU backend (optional)

Passing `-DLIBAOINT_ENABLE_CUDA=ON` at configure time builds the optional companion library `libaoint_gpu` (CMake target `libaoint::gpu`, pkg-config `libaoint_gpu`). The default CPU library `libaoint::libaoint` remains completely unchanged and free of CUDA dependencies. `libaoint_gpu` links only against `libaoint` and the CUDA runtime (`CUDA::cudart`, without cuBLAS or cuSOLVER), and all public headers under `<libaoint/gpu/...>` are strict ISO C++17 (and pure ISO C99 for `<libaoint/gpu/c_api.h>`) without exposing `<cuda_runtime.h>` to callers.

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DLIBAOINT_ENABLE_CUDA=ON
cmake --build build-cuda -j
```

When `CMAKE_CUDA_ARCHITECTURES` is not specified, CMake detects installed GPUs via `nvidia-smi` and otherwise defaults to `"75;80;86;89;90"` (all kernels stay within the 48 KB static shared-memory budget of Pascal `sm_61+`).

- **Full 22-operator native GPU coverage (`deriv_order` 0–2)**: Natively accelerates all 11 one-electron `Operator`s (`overlap`, `kinetic`, `nuclear`, `erf_nuclear`, `erfc_nuclear`, `erfx_nuclear`, `emultipole1`–`emultipole3`, `sphemultipole`, `opVop`), `GridPotentialEngine`, `ThreeCenterOverlapEngine`, and all 11 two-electron `Operator`s (`coulomb`, `erf_coulomb`, `erfc_coulomb`, `erfx_coulomb`, F12/geminal `cgtg`, `cgtg_x_coulomb`, `delcgtg2`, `stg`, Yukawa `stg_x_coulomb` / `yukawa`, `delta`, and `r12`) across 2-center (`xs_xs`), 3-center (`xs_xx`, `xx_xs`), and 4-center (`xx_xx`) integrals.
- **Matrix/block evaluation, direct contractions, and AO→MO transforms**: Provides whole-matrix and shell-slice block evaluators (`compute_matrix*`, `compute1e_block`, `compute1e_compact_block`, `compute2c_block`, `compute3c_block`, `compute4c_block`), single- and multi-density 4-center Fock, RHF/UHF nuclear gradient & Hessian, and CPHF/CPKS skeleton derivative builders (`contract_fock*`, `contract_2body_deriv{1,2}*`, `contract_fock_deriv1*`), 2c/3c density-fitting RI-J, RI-K, and MO-space derivative drivers (`contract_2c_*`, `contract_3c_*`), bounded-VRAM $O(N^5)$ 4-center 2-index and 4-index AO→MO transforms (`contract_4c_half_transform*`, `contract_4c_mo_transform*`), and GPU Cauchy–Schwarz bound builders (`compute_pair_schwarz_norms`, `compute_aux_schwarz_norms`).
- **Zero-copy device-pointer API & C99 ABI**: `<libaoint/gpu/device_api.h>` (included by `<libaoint/gpu.hpp>`) provides `*_device` entry points that read and write caller-owned device buffers directly on `ws.cuda_stream()` for zero-copy interoperability with cuBLAS, cuSOLVER, Thrust, CuPy, and PyTorch. `<libaoint/gpu/c_api.h>` exposes the entire GPU backend (121 functions, including all `*_device` routines) as a pure ISO C99 ABI.

```cpp
#include <libaoint.hpp>
#include <libaoint/gpu.hpp>

if (libaoint::gpu::is_available()) {
    libaoint::gpu::Workspace gpu_ws(/*device_id=*/0);
    libaoint::Evaluator ev(obs_ctx, libaoint::Operator::coulomb);
    libaoint::gpu::contract_fock(ev, D.data(), J.data(), K.data(), gpu_ws);
}
```

[GPU (CUDA) backend](docs/en/gpu.html) covers building and linking, working with `gpu::Workspace`, and sample code; [Section 13 of the API reference](docs/en/api.html#gpu) gives the specifications of all functions.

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
- **Non-standard Cartesian Gaussian ordering builds (`LIBINT2_CARTGAUSS_ORDERING`)**: Cartesian Gaussian output is fixed to CCA standard order; build-time switching to intv3 / GAMESS / ORCA / BAGEL order is not supported (use `CGShellInfo` from `<libint2/cgshellinfo.h>` to reorder into other conventions; real spherical harmonics can be switched at run time to Gaussian / MOLDEN order with `set_solid_harmonics_ordering()`). Because the high-level APIs accept shells in any order, no `LIBINT2_SHELL_SET`-style angular-momentum ordering restriction applies to callers.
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
| [Building libaoint and linking it to your program](docs/en/build.html) | Platform guide entry point and comparison, `find_package` / `add_subdirectory` / `FetchContent`, CMake option table, Makefiles and pkg-config, C99 / Fortran / Python and libint2 compatibility shim linking, and .g94 search rules. |
| ├ [Linux (GCC / Clang) build and example](docs/en/build-linux.html) | Step-by-step Linux (and WSL2) tool setup, Release build and install, minimal sample, CMake / `g++` / `pkg-config` linking, and troubleshooting. |
| ├ [macOS (Apple Clang) build and example](docs/en/build-macos.html) | Step-by-step macOS (Apple Silicon / Intel) Xcode CLT & Homebrew setup, Release build and install, minimal sample, CMake / `clang++` linking, and troubleshooting. |
| └ [Windows (MSVC) build and example](docs/en/build-msvc.html) | Step-by-step Windows (Visual Studio x64) Ninja / MSBuild setup, linking `aoint.lib` with CMake or `cl.exe`, CRT (`/MD`) / `/utf-8` notes, and WSL2 guidance. |
| [Preparing basis set data and passing it to libaoint](docs/en/guide/basis-data.html) | Getting .g94 files and their format, and passing the data as C++ arrays. |
| [Creating a BasisContext from host-side data](docs/en/guide/basis-context.html) | Creating it from the coordinates and basis set data held by an SCF program, and calling from C and Fortran. |
| [Computing integrals as whole matrices and tensors](docs/en/guide/matrices.html) | The overlap matrix and core Hamiltonian, computing part of a matrix and parallelization, and two- and three-center integrals for density fitting. |
| [Accumulating derivatives into gradients and Hessians](docs/en/guide/gradient-hessian.html) | Contracting derivative shell sets with the density matrix to build gradients and Hessians. |
| [Parallelization and multithreading](docs/en/parallelization.html) | The design of threading and SIMD, the thread safety of each class, and implementation examples with OpenMP, `std::thread`, and the C ABI. |
| [GPU (CUDA) backend](docs/en/gpu.html) | Building and linking the optional `libaoint_gpu`, working with `gpu::Workspace`, matrix and block evaluation and direct contraction, the API that reads and writes device arrays directly, splitting work across several GPUs, and the C ABI. |
| [API reference](docs/en/api.html) | Specifications of the public headers, all classes and functions, the C ABI, the libint2 compatibility shim, and the GPU backend. |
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
include/libaoint/gpu/       Public C++17 & C99 headers for the optional CUDA GPU backend
src/                        Implementation of the public API
src/engine/                 Integral engines
src/engine/generated/       Generated kernels and tables (regenerated with tools/)
src/gpu/                    CUDA kernels and drivers for libaoint_gpu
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
