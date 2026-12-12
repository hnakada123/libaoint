# libaoint

![libaoint — ガウス型軌道の積分ライブラリ](docs/banner-ja.png)

[![CI](https://github.com/hnakada123/libaoint/actions/workflows/ci.yml/badge.svg)](https://github.com/hnakada123/libaoint/actions/workflows/ci.yml)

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

インストール先は、設定のときに `CMAKE_INSTALL_PREFIX` で指定します。pkg-config 用の `libaoint.pc` には、このときのパスが書き込まれます。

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

libaoint は基底関数ファイルを同梱していません。libint2 が入っていない環境では、`tools/fetch_basis.py` を使って [Basis Set Exchange](https://www.basissetexchange.org) から取得できます。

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

互換シムは libint2 2.13.1 の C++ インターフェースに従っています。libint2（LGPL-3.0）の公開ヘッダーとドキュメントを参照して書いた独自の実装で、libint2 の実装コードは写していません（詳しくは「[ライセンス](#ライセンス)」）。使用例は [`examples/libint2_dropin.cpp`](examples/libint2_dropin.cpp) にあります。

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

ドキュメントは `docs/` にある HTML です。リポジトリを取得して [`docs/index.html`](docs/index.html) をブラウザで開いてください。初めての方は「重なり積分の計算」から読んでください。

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
docs/                       ドキュメント（HTML）
```

`src/engine/generated/` のファイルは生成器の出力です。手で編集せず、[`tools/README.md`](tools/README.md) の手順で再生成してください。

## 謝辞

libaoint は、分子積分の理論とアルゴリズムを築いてきた研究者の方々と、Libint プロジェクトの成果に多くを負っています。ここに記して感謝いたします。

### 理論とアルゴリズム

積分と微分の計算方法は、次の論文と書籍に発表された理論とアルゴリズムに基づいています。著者の方々に深く感謝いたします。それぞれの方法の説明と文献の題名は、[理論と実装の解説](docs/theory.html) の各ページにあります。

| 理論・アルゴリズム | 著者と文献 |
|---|---|
| [McMurchie–Davidson 法](docs/mcmurchie-davidson.html) | L. E. McMurchie, E. R. Davidson, [*J. Comput. Phys.* **26**, 218–231 (1978)](https://doi.org/10.1016/0021-9991(78)90092-X) |
| [Pople–Hehre の座標回転](docs/cylindrical-symmetry.html) | J. A. Pople, W. J. Hehre, [*J. Comput. Phys.* **27**, 161–168 (1978)](https://doi.org/10.1016/0021-9991(78)90001-3) |
| [PH+MD 法](docs/phmd.html) | K. Ishimura, S. Nagase, [*Theor. Chem. Acc.* **120**, 185–189 (2008)](https://doi.org/10.1007/s00214-007-0295-5) |
| [Rys 求積法](docs/gauss-rys.html) | M. Dupuis, J. Rys, H. F. King, [*J. Chem. Phys.* **65**, 111–116 (1976)](https://doi.org/10.1063/1.432807)<br>H. F. King, M. Dupuis, [*J. Comput. Phys.* **21**, 144–165 (1976)](https://doi.org/10.1016/0021-9991(76)90008-5)<br>J. Rys, M. Dupuis, H. F. King, [*J. Comput. Chem.* **4**, 154–157 (1983)](https://doi.org/10.1002/jcc.540040206) |
| Obara–Saika の漸化式 | S. Obara, A. Saika, [*J. Chem. Phys.* **84**, 3963–3974 (1986)](https://doi.org/10.1063/1.450106) |
| 実球面調和関数の回転行列 | D. Pinchon, P. E. Hoggan, [*J. Phys. A: Math. Theor.* **40**, 1597–1610 (2007)](https://doi.org/10.1088/1751-8113/40/7/011) |
| 実正則固体調和関数の漸化式 | J. M. Pérez-Jordá, W. Yang, [*J. Chem. Phys.* **104**, 8003–8006 (1996)](https://doi.org/10.1063/1.471517) |
| スレーター型ジェミナルと湯川ポテンシャルの積分 | S. Ten-no, [*Chem. Phys. Lett.* **398**, 56–61 (2004)](https://doi.org/10.1016/j.cplett.2004.09.041) |
| [積分の解析微分](docs/eri-derivatives.html) | P. Pulay, [*Mol. Phys.* **17**, 197–204 (1969)](https://doi.org/10.1080/00268976900100941)<br>M. Dupuis, H. F. King, [*J. Chem. Phys.* **68**, 3998–4004 (1978)](https://doi.org/10.1063/1.436313)<br>J. A. Pople, R. Krishnan, H. B. Schlegel, J. S. Binkley, [*Int. J. Quantum Chem.* **16**(S13), 225–241 (1979)](https://doi.org/10.1002/qua.560160825) |
| [二電子積分のスクリーニング](docs/schwarz-screening.html) | J. L. Whitten, [*J. Chem. Phys.* **58**, 4496–4501 (1973)](https://doi.org/10.1063/1.1679012)<br>M. Häser, R. Ahlrichs, [*J. Comput. Chem.* **10**, 104–111 (1989)](https://doi.org/10.1002/jcc.540100111)<br>H. Horn, H. Weiß, M. Häser, M. Ehrig, R. Ahlrichs, [*J. Comput. Chem.* **12**, 1058–1064 (1991)](https://doi.org/10.1002/jcc.540120903)<br>D. S. Lambrecht, C. Ochsenfeld, [*J. Chem. Phys.* **123**, 184101 (2005)](https://doi.org/10.1063/1.2079967) |
| [共通部分式の抽出によるコード生成](docs/phmd-codegen.html) | R. K. Brayton, C. McMullen, *Proc. IEEE Int. Symp. Circuits Syst. (ISCAS)*, 49–54 (1982) |
| 分子積分の理論全般 | T. Helgaker, P. Jørgensen, J. Olsen, *Molecular Electronic-Structure Theory*, John Wiley & Sons (2000) |

### Libint プロジェクト

`Shell` / `BasisSet` / `Engine` の API と出力の規約は、[Libint](https://github.com/evaleev/libint)（libint2）のインターフェースにならっています。互換インターフェースは libint2 の公開ヘッダーとドキュメントを参照して書きました。libint2 がインストールされている環境では、テストで libint2 の計算結果と要素ごとに比べ、値が一致することを確かめています。Libint を長年にわたって開発し、オープンソースとして公開している開発者・貢献者の方々に感謝いたします。

この謝辞は、Libint プロジェクトによる公認や支援を意味するものではありません。libaoint と Libint の関係は「[ライセンス](#ライセンス)」に記載しています。

## ライセンス

libaoint は [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) で公開しています（Copyright 2026 Hiroshi Nakada）。ライセンスの条件に従えば、商用・非商用を問わず、ソフトウェアの利用・改変・再配布は自由です。改変・利用にあたって作者への連絡は不要です。再配布の条件を含む条文は [LICENSE](LICENSE) に、著作権表示と第三者に由来する部分の説明は [NOTICE](NOTICE) にあります。

本ソフトウェアは無保証で提供されます。いかなる場合においても、作者は本ソフトウェアの使用によって生じた損害について一切の責任を負いません。

libint2（LGPL-3.0）と互換のインターフェースは、libint2 の公開ヘッダーとドキュメントを参照して書いています。クラス・関数・列挙子・マクロなど公開インターフェースの名前とシグネチャ、および出力の規約は、互換性のために libint2 と同じです。実装は libaoint 独自のもので、libint2 の実装コードは写していません。libint2 はテストで結果を比べるときにだけ、任意で使います。

libaoint は独立したプロジェクトです。Libint プロジェクトおよびその作者との提携関係はなく、公認や支援も受けていません。ヘッダー・名前空間・マクロの名前に「libint2」や `LIBINT` を使っているのは、互換性を提供するためです。

使用例（`examples/`）に埋め込んだ H と O の 6-31G\* 基底は [Basis Set Exchange](https://www.basissetexchange.org) のデータで、CC-BY-4.0 で提供されています。
