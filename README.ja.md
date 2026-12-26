# libaoint

![libaoint — ガウス型軌道の積分ライブラリ](docs/banner-ja.png)

[![CI](https://github.com/hnakada123/libaoint/actions/workflows/ci.yml/badge.svg)](https://github.com/hnakada123/libaoint/actions/workflows/ci.yml)

[English](README.md) | 日本語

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

用途に応じて 6 つのインターフェースがあります。

| インターフェース | 主なクラス・ヘッダー | 用途 |
|---|---|---|
| 添字駆動の C++ API（推奨） | `BasisContext`、`Evaluator`、`Workspace`、`SchwarzBounds`、`contract_*` | 行列・テンソルの一括計算、密度行列との直接縮約（`contract_fock` / `contract_2body_deriv{1,2}`）、およびスレッド並列の SCF・勾配・ヘシアン。Schwarz 上界によるスクリーニングを使えます。 |
| シェル駆動の C++ API | `Shell`、`BasisSet`、`Engine` | libint2 と同じ引数と出力の規約による、シェルの組ごとの計算。 |
| 拡張一電子エンジン | `GridPotentialEngine`、`ThreeCenterOverlapEngine` | グリッド点での静電ポテンシャルと 3 中心重なり。 |
| C ABI | `<libaoint/c_api.h>` | C99、Fortran（`iso_c_binding`）、Python などからの呼び出し。 |
| libint2 互換シム | `<libint2.hpp>` | libint2 用に書かれた C++ コードをそのままビルドするためのヘッダー。 |
| CUDA GPU バックエンド（オプション） | `<libaoint/gpu.hpp>`、`<libaoint/gpu/device_api.h>`、`<libaoint/gpu/c_api.h>` | GPU による積分評価・直接縮約・AO→MO 変換・ゼロコピー Device ポインタ API（`libaoint::gpu`、`-DLIBAOINT_ENABLE_CUDA=ON` で有効化）。 |

`<libaoint.hpp>` をインクルードすると、C++ の主なインターフェースがまとめて使えます。

## ビルドとインストール

必要なものは C++20 コンパイラ（GCC・Clang・Apple Clang・MSVC）と CMake 3.20 以降です。ビルドには Ninja を勧めます（なければ `-G Ninja` を外してください）。

環境別の詳しいビルド・インストール手順と最小サンプル（CMake・コマンドライン直接リンク・OS 固有のトラブルシューティング）は、以下のガイドを参照してください。

- **[Linux（GCC / Clang）でのビルドと使用例](docs/build-linux.html)**（Windows の WSL2 環境もこちら）
- **[macOS（Apple Clang）でのビルドと使用例](docs/build-macos.html)**（Apple Silicon / Intel）
- **[Windows（MSVC）でのビルドと使用例](docs/build-msvc.html)**（Visual Studio x64）
- **[ビルド方法とプログラムへのリンク（共通リファレンス）](docs/build.html)**（CMake オプション一覧、`FetchContent`、C99・Fortran・Python 連携）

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
| `BUILD_SHARED_LIBS` | `OFF` | `ON` で共有ライブラリ（Linux: `libaoint.so`、macOS: `libaoint.dylib`）を作ります。`OFF` では静的ライブラリ（Unix: `-fPIC` 付き `libaoint.a`、Windows MSVC: `aoint.lib`）を作ります（MSVC は既定の `OFF` を推奨）。 |
| `LIBAOINT_NATIVE` | `ON` | GCC/Clang では `-march=native`、x64 MSVC では `/arch:AVX2` を付けます。別の世代の CPU で実行するバイナリを作るときは `OFF` にします。 |
| `LIBAOINT_BUILD_TESTS` | `ON` | テストをビルドします。 |
| `LIBAOINT_BUILD_EXAMPLES` | `ON` | 使用例をビルドします。 |
| `LIBAOINT_BUILD_BENCHMARKS` | `OFF` | 4 倍精度の参照値による精度検証をビルドします（libquadmath が必要です）。 |
| `LIBAOINT_ENABLE_CUDA` | `OFF` | `ON` でオプションの CUDA GPU バックエンド（`libaoint_gpu` / CMake ターゲット `libaoint::gpu` / pkg-config `libaoint_gpu.pc`）をビルドします（依存は `CUDA::cudart` のみ）。 |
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
# C や Fortran から静的ライブラリをリンクするときは pkg-config --static（または C++ 標準ライブラリを明示）
cc -std=c99 -O3 $(pkg-config --cflags libaoint) app.c $(pkg-config --libs --static libaoint) -o app
cc -std=c99 -O3 -I"$PREFIX/include" app.c -L"$PREFIX/lib" -laoint -lstdc++ -lm -pthread -o app
```

`add_subdirectory`、Makefile、Fortran、Python などの例と、よくあるリンクエラーの対処法は [ビルド方法とプログラムへのリンク](docs/build.html) にあります。

## CUDA GPU バックエンド（オプション）

CMake 設定時に `-DLIBAOINT_ENABLE_CUDA=ON` を指定すると、オプションの GPU バックエンドライブラリ `libaoint_gpu`（CMake ターゲット `libaoint::gpu`、pkg-config `libaoint_gpu`）がビルドされます。既定の CPU ライブラリ `libaoint::libaoint` は一切変更されず、CUDA 非依存のまま保たれます。`libaoint_gpu` の外部依存は `libaoint` と CUDA ランタイム（`CUDA::cudart` のみ、cuBLAS・cuSOLVER 不要）だけであり、公開ヘッダー `<libaoint/gpu/...>` は `<cuda_runtime.h>` を一切露出しない純粋な ISO C++17（`<libaoint/gpu/c_api.h>` は純粋な ISO C99）です。

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DLIBAOINT_ENABLE_CUDA=ON
cmake --build build-cuda -j
```

`CMAKE_CUDA_ARCHITECTURES` 未指定時は `nvidia-smi` から搭載 GPU の Compute Capability を自動検出し、非搭載環境でのクロスビルド時は `"75;80;86;89;90"` を既定値とします（全カーネルの静的共有メモリは Pascal `sm_61` 以降の 48 KB 上限内に収められています）。

- **全 22 演算子のネイティブ GPU 加速（微分次数 0〜2）**：全 11 種の一電子 `Operator`（`overlap`、`kinetic`、`nuclear`、`erf_nuclear`、`erfc_nuclear`、`erfx_nuclear`、`emultipole1`〜`emultipole3`、`sphemultipole`、`opVop`）、`GridPotentialEngine`、`ThreeCenterOverlapEngine`、および全 11 種の二電子 `Operator`（`coulomb`、`erf_coulomb`、`erfc_coulomb`、`erfx_coulomb`、F12・ジェミナル系 `cgtg`、`cgtg_x_coulomb`、`delcgtg2`、`stg`、湯川ポテンシャル `stg_x_coulomb` / `yukawa`、`delta`、`r12`）の 2 中心（`xs_xs`）・3 中心（`xs_xx`、`xx_xs`）・4 中心（`xx_xx`）積分すべてをネイティブ CUDA カーネルで評価します。
- **行列・ブロック評価、直接縮約、省 VRAM AO→MO 変換**：全行列および 1e/2c/3c/4c シェルスライスブロック評価（`compute_matrix*`、`compute1e_block`、`compute1e_compact_block`、`compute2c_block`、`compute3c_block`、`compute4c_block`）、単一・複数密度 4 中心 Fock・RHF/UHF 核勾配・ヘシアン・CPHF/CPKS 骨格微分行列構築（`contract_fock*`、`contract_2body_deriv{1,2}*`、`contract_fock_deriv1*`）、2c/3c 密度フィッティング RI-J・RI-K・MO 空間微分縮約（`contract_2c_*`、`contract_3c_*`）、有界 VRAM $O(N^5)$ 4 中心 2 添字・4 添字 AO→MO 変換（`contract_4c_half_transform*`、`contract_4c_mo_transform*`）、および GPU Cauchy–Schwarz 上界構築（`compute_pair_schwarz_norms`、`compute_aux_schwarz_norms`）を提供します。
- **ゼロコピー Device ポインタ API と Pure ISO C99 ABI**：`<libaoint/gpu/device_api.h>`（`<libaoint/gpu.hpp>` から自動インクルード）は、`ws.cuda_stream()` 上の呼び出し側デバイスメモリをホスト往復なしで直接入出力する `*_device` 関数群（cuBLAS・cuSOLVER・Thrust・CuPy・PyTorch 連携用）を提供します。`<libaoint/gpu/c_api.h>` は全 `*_device` ルーチンを含む全 135 関数を純粋な ISO C99 ABI として公開します。

```cpp
#include <libaoint.hpp>
#include <libaoint/gpu.hpp>

if (libaoint::gpu::is_available()) {
    libaoint::gpu::Workspace gpu_ws(/*device_id=*/0);
    libaoint::Evaluator ev(obs_ctx, libaoint::Operator::coulomb);
    libaoint::gpu::contract_fock(ev, D.data(), J.data(), K.data(), gpu_ws);
}
```

ビルドとリンクの手順、`gpu::Workspace` の扱い方、サンプルコードは [GPU（CUDA）バックエンド](docs/gpu.html) に、全関数の仕様は [API リファレンスの 13 節](docs/api.html#gpu) にまとめています。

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
- **非標準の直交座標成分順ビルド（`LIBINT2_CARTGAUSS_ORDERING`）**：直交座標ガウス関数の出力は CCA 標準順固定で、intv3 / GAMESS / ORCA / BAGEL 順へのビルド時切り替えには対応していません（他規約への並べ替えには `<libint2/cgshellinfo.h>` の `CGShellInfo` を使えます。実球面調和関数は実行時に `set_solid_harmonics_ordering()` で Gaussian / MOLDEN 順へ切り替え可能です）。なお、高水準 API は任意のシェル順を受け付けるため、`LIBINT2_SHELL_SET` のような角運動量の順序制約は呼び出し側にはありません。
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
| [ビルド方法とプログラムへのリンク](docs/build.html) | 環境別ガイドの入口と比較、`find_package`・`add_subdirectory`・`FetchContent`、CMake オプション一覧、Makefile・pkg-config、C99・Fortran・Python・libint2 互換シムでのリンク、.g94 配置仕様。 |
| ├ [Linux（GCC / Clang）でのビルドと使用例](docs/build-linux.html) | Linux（および WSL2）でのツール導入、Release ビルド・インストール、最小サンプルと CMake・`g++`・`pkg-config` リンク手順、トラブルシューティング。 |
| ├ [macOS（Apple Clang）でのビルドと使用例](docs/build-macos.html) | macOS（Apple Silicon / Intel）での Xcode CLT・Homebrew 導入、Release ビルド・インストール、最小サンプルと CMake・`clang++` リンク手順、トラブルシューティング。 |
| └ [Windows（MSVC）でのビルドと使用例](docs/build-msvc.html) | Windows（Visual Studio x64）での Ninja / MSBuild ビルド、`aoint.lib` の CMake・`cl.exe` リンク手順、CRT（`/MD`）・`/utf-8` の注意点と WSL2 案内。 |
| [基底関数データの作成と渡し方](docs/guide/basis-data.html) | .g94 ファイルの入手と書式、C++ の配列で渡す方法。 |
| [ホスト側のデータから BasisContext を作る](docs/guide/basis-context.html) | SCF プログラムが持つ座標と基底データから作る方法。C・Fortran からの呼び出し。 |
| [積分を行列・テンソルで一括計算する](docs/guide/matrices.html) | 重なり行列とコアハミルトニアン、行列の一部の計算と並列化、密度フィッティングの 2・3 中心積分。 |
| [微分を勾配・ヘシアンに足し込む](docs/guide/gradient-hessian.html) | 微分のシェルセットを密度行列と縮約して、勾配とヘシアンを作る方法。 |
| [並列化・マルチスレッド対応](docs/parallelization.html) | スレッド並列と SIMD の設計、クラスごとのスレッド安全性、OpenMP・`std::thread`・C ABI での実装例。 |
| [GPU（CUDA）バックエンド](docs/gpu.html) | オプションの `libaoint_gpu` のビルドとリンク、`gpu::Workspace` の扱い方、行列・ブロックの評価と直接縮約、デバイス上の配列を直接受け渡す API、複数 GPU での分割、C ABI。 |
| [API リファレンス](docs/api.html) | 公開ヘッダー、すべてのクラス・関数、C ABI、libint2 互換シム、GPU バックエンドの仕様。 |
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
include/libaoint/gpu/       オプションの CUDA GPU バックエンド用 C++17・C99 公開ヘッダー
src/                        公開 API の実装
src/engine/                 積分エンジン
src/engine/generated/       生成済みのカーネルと数表（tools/ で再生成）
src/gpu/                    libaoint_gpu の CUDA カーネルとドライバ実装
examples/                   使用例
tests/                      テスト
benchmarks/                 4 倍精度の参照値による精度検証
tools/                      コード生成器、基底関数ファイルの取得スクリプト
docs/                       ドキュメント（HTML、英語版は docs/en/）
```

`src/engine/generated/` のファイルは生成器の出力です。手で編集せず、[`tools/README.ja.md`](tools/README.ja.md) の手順で再生成してください。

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
