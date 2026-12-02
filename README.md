# liberi

**liberi** は、[KAGAMI](https://github.com/hnakada123/KAGAMI) の二電子積分（ERI）計算コード —
PH+MD（Pople–Hehre 回転 + McMurchie–Davidson）生成カーネルと Rys 求積法、および
shift-and-fold による原子核座標での一次・二次微分 — を抜き出し、
[libint2](https://github.com/evaleev/libint) と同じ C++ インターフェース
（`Shell` / `BasisSet` / `Engine` / `Operator` / `BraKet`）で使えるようにしたライブラリです。

```cpp
#include <liberi.hpp>

liberi::initialize();
liberi::BasisSet obs("cc-pvdz", atoms);                     // libint2 と同じ g94 ライブラリを読む
liberi::Engine eri(liberi::Operator::coulomb, obs.max_nprim(), obs.max_l(), /*deriv_order=*/1);
const auto& buf = eri.compute(obs[s1], obs[s2], obs[s3], obs[s4]);
// buf[0..11] : d/dA_x, d/dA_y, ..., d/dD_z の (s1 s2|s3 s4) シェルセット
liberi::finalize();
```

libint2 用に書かれたコードは、`include/liberi/compat` をインクルードパスに加えるだけで
`#include <libint2.hpp>` / `libint2::...` のまま liberi で動きます（`examples/libint2_dropin.cpp`）。

## できること

| 項目 | 対応 |
|---|---|
| 演算子 | `Operator::coulomb`（1/r₁₂）、`erf_coulomb`、`erfc_coulomb`（ω はパラメータで指定） |
| ブラケット | `xx_xx`（4 中心）、`xs_xx`・`xx_xs`（3 中心）、`xs_xs`（2 中心） |
| 微分次数 | 0、1、2（原子核座標＝シェル中心での幾何微分） |
| 最大角運動量 | 微分 0: l ≤ 6（i）、微分 1: l ≤ 5（h）、微分 2: l ≤ 4（g） |
| 基底関数 | Cartesian / 実球面調和関数（シェルごとに `pure` を指定） |

出力の規約はすべて libint2（既定ビルド）と同じです。

* シェルセットは (bra1, bra2, ket1, ket2) の関数添字についての行優先配列。単位シェルの次元は 1。
* Cartesian 成分は CCA 順（xx, xy, xz, yy, yz, zz, …）で、全成分が xˡ 成分の規格化を共有。
  球面調和関数は m = −l, …, +l 順（p も `pure=true` なら y, z, x）。
* `deriv_order=1` は 3N 個（N = 単位シェル以外の中心数: 4, 3, 2）のシェルセットを
  (中心, 軸) 順に、`deriv_order=2` は 3N(3N+1)/2 個を同じ 3N 座標についての
  ヘッセ行列の上三角（対角含む、行優先）の順に返す（4 中心で 12 / 78 個）。
* `Shell` のコンストラクタは libint2 と同様に原始関数の規格化を係数に取り込み、縮約を単位規格化する。
* `BasisSet(name, atoms)` は libint2 と同じ Gaussian94 形式の基底ライブラリ（`<name>.g94`）を読み、
  SP シェルの分割、`aug-cc-pVXZ` の合成、Pople 系基底の Cartesian d の規約も libint2 と同じ。

### libint2 との違い

* 一電子演算子と、coulomb / erf_coulomb / erfc_coulomb 以外の二電子演算子は未実装
  （名前は宣言してあり、`Engine` の構築時に `std::invalid_argument`）。
* 一般縮約シェル（`contr.size() > 1`）は不可（`BasisSet` は libint2 と同じく 1 縮約ずつに分割する）。
* Cartesian / 球面の並び順は "standard" のみ。
* `max_nprim` による上限はなく、値は互換性のためだけに保持する。
* `precision` は原始関数対のスクリーニング（|c_a c_b| e^{−μ|AB|²} < precision の対を省く）に使う。
  `compute2` に渡した `ShellPair` は、原始関数対が全部スクリーニングされた場合に
  `results()[0] == nullptr` を返すためだけに使う。それ以外で `nullptr` は返さない。
* 独自拡張：`Engine::set_rys_mode(liberi::RysMode::hrr)` — Rys で計算する四重項
  （g 以上と、PH+MD カーネルのない f）を KAGAMI の汎用 Rys+HRR で計算する（照合・切り分け用）。
  既定（`RysMode::automatic`）は KAGAMI 本体と同じ振り分けで、高角運動量ではこちらの方が精度が良い。

## 計算方法（KAGAMI から抜き出したもの）

* **通常 ERI** — KAGAMI の型別ディスパッチをそのまま使う。
  s/p/d の全型と選抜 f 型は PH+MD 生成カーネル（PH 回転フレームで MD、回転戻し）、
  それ以外は Rys 求積（f のみの基底では PH-direct、g 以上は global-frame full-direct、残りは Rys+HRR）。
  Rys の根と重みは N = 1..13 の Chebyshev 補間表（N ≤ 13 で (ii|ii) まで）。
  原始関数対データ（PH+MD 用・Rys 用）は、KAGAMI の SCF のシェル番号キーのキャッシュに代えて、
  スレッドごとにシェルの内容をキーとするキャッシュで再利用する（ヒット時は内容を全照合）。
* **一次微分** — shift-and-fold：Gaussian の中心微分 ∂g/∂A = 2α g(l+1) − l g(l−1) により、
  微分 ERI を l±1 にずらしたシェルの通常 ERI の線形結合として求める。ずらしたシェルは軸に依存しないので、
  1 中心あたり raised / lowered の通常 ERI を 1 回ずつ計算して x, y, z に fold する。
  KAGAMI が生成した raised/lowered 同時計算カーネル（p・d シェルの微分の 10 型）が使える場合は、
  2 つを 1 パスで計算する（二次微分の 2 回目のずらしでも使う）。
* **二次微分** — shift-and-fold を 2 回適用する。中心対 (X, Y) ごとに (raised|lowered)×(raised|lowered)
  の四重項を 1 回ずつ計算し 9（同一中心は 6）成分に fold。同一中心の raised→lowered と
  lowered→raised は同じシェルになるので共有する。
* 一次・二次微分とも、libint2 と同様に並進不変性（∂/∂D = −∂/∂A − ∂/∂B − ∂/∂C）を使い、
  最も l の大きい中心（l+1, l+2 の四重項が最も高価な中心）の分は計算せずに他の中心から求める。

抜き出したファイルと変更点の詳細は [`src/kagami/README.md`](src/kagami/README.md) を参照。
KAGAMI からの主な変更は、`RHF_*` 環境変数つまみの固定、SCF 用キャッシュ・SP 専用経路・
デバッグ計測の削除、そして **原始関数対スクリーニングの変更**（KAGAMI の固定閾値 μ|AB|² > 30 は
高角運動量の締まった原始関数で最大 ~1e-10 の誤差を生むため、libint2 と同じく `precision` 基準にした）。

## ビルド

必要なもの：C++20 コンパイラ（GCC 16.2 と Clang 23.1 で確認）、CMake 3.20 以降。外部ライブラリは不要です。
x86-64（AVX2）で検証しています。`LIBERI_NATIVE=OFF`（AVX を使わない経路）はコンパイルのみ確認しています。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build -LE long       # 長いテスト(reference_full)を除いて実行
cmake --install build --prefix /path/to/prefix
```

生成カーネルが大きいため、ライブラリのビルドには数分かかります（16 並列で約 7 分）。

| CMake オプション | 既定 | 内容 |
|---|---|---|
| `LIBERI_NATIVE` | ON | `-march=native` で最適化（配布用バイナリでは OFF に） |
| `LIBERI_BUILD_TESTS` | ON | テストをビルド |
| `LIBERI_BUILD_EXAMPLES` | ON | 例をビルド |
| `LIBERI_BUILD_BENCHMARKS` | OFF | libint2 との速度比較（libint2 が必要） |
| `LIBERI_DATADIR` | 自動 | 基底ライブラリ（.g94）の既定ディレクトリ。空ならインストール済み libint2 のものを探す |
| `BUILD_SHARED_LIBS` | OFF | 共有ライブラリとしてビルド |

基底ライブラリの場所は実行時に `LIBERI_DATA_PATH`、次に `LIBINT_DATA_PATH` 環境変数で上書きできます
（`<dir>/basis/<name>.g94` または `<dir>/<name>.g94` を探す）。

他の CMake プロジェクトからは：

```cmake
find_package(liberi REQUIRED)
target_link_libraries(myapp PRIVATE liberi::liberi)
```

## テストと精度

| テスト | 内容 |
|---|---|
| `test_api` | API の振る舞い（シェルセット数、例外、prescale、erf/erfc、単位シェル、g94 読み込み、マルチスレッド、対データキャッシュの安全性等） |
| `test_derivatives` | 一次・二次微分と有限差分の一致、並進不変性、置換対称性、`xs_xx`↔`xx_xs` |
| `test_reference` | 独立に実装した 4 倍精度（`__float128`）McMurchie–Davidson 参照値との比較（i 殻、h の一次微分、g の二次微分を含む） |
| `test_vs_libint2` | 実物の libint2 と全要素比較（libint2 が見つかったときのみ） |

### libint2 2.13.1 との比較（`test_vs_libint2`）

ランダムな縮約シェル（Cartesian と球面調和関数を混在、一般位置・中心の一致・共線などの配置）について、
全シェルセットの全要素を比較した結果（GCC 16.2, x86-64）：

| 比較 | 要素数 | 最大絶対差 |
|---|---:|---:|
| ERI（l ≤ 4、7 種の配置） | 5.7×10⁶ | 1.2×10⁻¹¹ |
| ERI（h 殻を含む、l ≤ 5） | 4.4×10⁶ | 4.6×10⁻¹⁰ |
| ERI 一次微分（l ≤ 4、3 種の配置） | 2.9×10⁷ | 2.4×10⁻¹⁰ |
| 3 中心 ERI / 一次微分 | 3.9×10⁴ / 2.4×10⁵ | 1.5×10⁻¹³ / 3.2×10⁻¹² |
| 2 中心 ERI（l ≤ 6）/ 一次微分（l ≤ 5） | 4.7×10³ / 1.4×10⁴ | 1.2×10⁻¹² / 9.4×10⁻¹³ |
| erf_coulomb / erfc_coulomb（ω = 0.4）、erf 一次微分 | 1.1×10⁵ / 9.9×10⁴ / 9.7×10⁴ | 1.7×10⁻¹³ / 8.5×10⁻¹³ / 2.8×10⁻¹³ |
| `BasisSet`（sto-3g, 6-31g*, 6-311g**, cc-pvdz, cc-pvtz, aug-cc-pvdz, def2-svp） | 殻・係数 411 項目 | 2.7×10⁻¹⁵ |

h 殻が関わる比較で差が 10⁻¹⁰ 程度になるのは、下の 4 倍精度参照値で調べると
**両ライブラリとも**倍精度での誤差がこの程度あるため（libint2 側にも最大 1.6×10⁻⁹ の誤差を観測）。

### 4 倍精度参照値との比較（`test_reference`）

liberi・libint2 とは独立に、`__float128` で McMurchie–Davidson 法と Gaussian の中心微分公式を
実装した参照値（`tests/reference_eri.hpp`）と比べた最大絶対誤差。libint2 では確認できない
i 殻の ERI、h 殻の一次微分、二次微分もここで確認している。

| 範囲 | 最大絶対誤差 |
|---|---:|
| ERI（l ≤ 4） | 4.0×10⁻¹⁴ |
| ERI（h 殻を含む / i 殻を含む） | 1.2×10⁻¹² / 1.2×10⁻¹⁰ |
| 一次微分（l ≤ 3 / g 殻を含む / h 殻を含む） | 6.4×10⁻¹⁴ / 1.9×10⁻¹² / 9.5×10⁻¹² |
| 二次微分（l ≤ 2 / f 殻を含む / g 殻を含む） | 1.8×10⁻¹² / 6.8×10⁻¹² / 6.5×10⁻¹² |
| 3 中心の一次・二次微分（l ≤ 4 / l ≤ 3） | 2.7×10⁻¹³ / 3.9×10⁻¹² |
| 2 中心の ERI（l ≤ 6）・二次微分（l ≤ 4） | 3.0×10⁻¹² / 3.2×10⁻¹² |

そのほか `test_derivatives` で、一次・二次微分が中心差分（h = 10⁻⁴）と一致すること、置換対称性
（(ab|cd) = (ba|cd) = (cd|ab)、微分シェルセットの並べ替えを含む）、`xs_xx` と `xx_xs` の一致を、
`examples/two_electron_derivatives` で固定密度の二電子エネルギーの解析的勾配・ヘッセ行列が
有限差分と 10⁻⁹ 程度で一致することを確認している。`test_api` には 4 スレッドで `Engine` の
コピーを並列に使い、逐次計算とビット単位で一致することの確認も含む。
また、API 層・抜き出した振り分け・Rys・微分ドライバを AddressSanitizer / UndefinedBehaviorSanitizer
付きでビルドし、`test_api`・`test_derivatives`・`test_reference --quick`・`test_vs_libint2` が通ることを確認している
（生成カーネルは非計装）。動作確認は GCC 16.2 と Clang 23.1（x86-64, AVX2）。


## 性能

`benchmarks/bench_vs_libint2`（`-DLIBERI_BUILD_BENCHMARKS=ON`）で、ベンゼンの対称性ユニークな全シェル四重項
（s1 ≥ s2, s3 ≥ s4, (s1s2) ≥ (s3s4)）を 1 スレッドで計算した時間（precision = 10⁻¹⁵、球面調和関数基底、
AMD Ryzen 7 2700X・GCC 16.2・`-O3 -march=native`。libint2 はシステムの 2.13.1）：

| 基底 | 微分次数 | libint2 | liberi | 比 (liberi / libint2) |
|---|---|---:|---:|---:|
| cc-pVDZ（114 関数, l ≤ 2） | 0 | 2.39 s | 1.78 s | 0.74 |
| cc-pVDZ | 1 | 7.46 s | 10.8 s | 1.45 |
| cc-pVTZ（264 関数, l ≤ 3） | 0 | 17.5 s | 28.6 s | 1.64 |
| cc-pVTZ | 1 | 124 s | 203 s | 1.63 |

二次微分（libint2 の比較対象なし）は cc-pVDZ で約 50 s（78 シェルセット／四重項）。
測定時は他の重いプロセスが同時に動いていたため絶対時間には ±10% 程度の揺らぎがある
（libint2 と liberi は同じ実行の中で続けて測っているので、比の方が信頼できる）。

* s/p/d だけの基底では KAGAMI の PH+MD 生成カーネルが libint2 より速い。f を含む基底では、
  非縮約の d/f シェルを含む四重項で PH+MD の四重項ごとの固定費（PH 回転・回転戻し）が償却されず
  libint2 より遅くなり、さらに liberi 側の変換（規格化・球面調和関数）で約 15% 増える。
* 微分は shift-and-fold のため、1 四重項あたり l を上げた通常 ERI を最大 6 個（一次）／21 個（二次）
  計算する（並進不変性で 1 中心分を省いた後の数）。libint2 は微分専用の漸化式を使う。
* **原始関数対データのキャッシュ**と **raised/lowered 同時計算カーネル**（KAGAMI の
  `md_d_kern_ph_pairs`）の効果を、それぞれだけを無効にした版と交互に実行して測った結果：

  | | cc-pVDZ 積分 | cc-pVDZ 一次微分 | cc-pVDZ 二次微分 | cc-pVTZ 積分 | cc-pVTZ 一次微分 |
  |---|---:|---:|---:|---:|---:|
  | 対データキャッシュ | −12% | −5% | — | −2% | 差なし |
  | raised/lowered 同時計算 | — | 差なし（揺らぎ内） | −4% | — | −6% |

  キャッシュは縮約の深い s/p の対（C の 1s など）で効き、非縮約の d/f が支配的な cc-pVTZ では小さい。
  同時計算カーネルは KAGAMI が生成した 10 種類（p・d シェルの微分）にしか無く、liberi では並進不変性で
  最も l の大きい中心（＝このカーネルの対象になりやすい p/d 中心）を計算しないため、一次微分で使われるのは
  raised/lowered の組の約 5%（ベンゼン cc-pVDZ）。対象の中心をあえて残す選び方も試したが、
  最も高価な中心を省く方が速かった（一次微分 1.44 → 1.49 と悪化）ので採用していない。

## ディレクトリ構成

```
include/liberi.hpp            公開ヘッダ（libint2.hpp 相当）
include/liberi/*.h            Shell, BasisSet, Atom, Engine, ShellPair, config
include/liberi/compat/        libint2.hpp 互換シム（namespace libint2 = liberi）
src/*.cpp                     libint2 互換 API 層（規格化・並び・球面変換・微分の並べ替え）
src/kagami/                   KAGAMI から抜き出した積分エンジン（PH+MD, Rys, shift-and-fold）
tests/                        テスト（4 倍精度参照実装 reference_eri.hpp を含む）
examples/                     使用例
benchmarks/                   libint2 との速度比較
```

## ライセンス

Apache License 2.0（[LICENSE](LICENSE)、[NOTICE](NOTICE)）。
`src/kagami/` は KAGAMI（Apache-2.0）由来です。libint2（LGPL-3.0）のソースコードは含まず、
公開インターフェースと出力規約を独自に再実装しています（libint2 はテストでの比較にのみ任意で使用）。
