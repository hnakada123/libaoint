# gtoint

**gtoint** は、ガウス型軌道（GTO）の積分ライブラリです。二電子積分（Coulomb 反発のほか、erf/erfc 減衰
Coulomb、Gaussian ジェミナル、Slater・湯川、δ、r₁₂ という libint2 のすべての二体演算子）と一電子積分
（重なり・運動エネルギー・点電荷のポテンシャル・多極子・opVop）、およびそれらの原子核座標での一次・二次微分を
計算し、[libint2](https://github.com/evaleev/libint) と同じ C++ インターフェース
（`Shell` / `BasisSet` / `Engine` / `Operator` / `BraKet`）で提供します。DIIS、SOAD 初期推定、
密度フィッティング基底の生成、Molden 出力などの libint2 の周辺ユーティリティも同じ形で備えています。
Coulomb 型の ERI は PH+MD（Pople–Hehre 回転 + McMurchie–Davidson）生成カーネルと Rys 求積法、
それ以外の二体演算子は一般の McMurchie–Davidson 経路、一電子積分は McMurchie–Davidson 法で計算します。

```cpp
#include <gtoint.hpp>

gtoint::initialize();
gtoint::BasisSet obs("cc-pvdz", atoms);                     // libint2 と同じ g94 ライブラリを読む
gtoint::Engine eri(gtoint::Operator::coulomb, obs.max_nprim(), obs.max_l(), /*deriv_order=*/1);
const auto& buf = eri.compute(obs[s1], obs[s2], obs[s3], obs[s4]);
// buf[0..11] : d/dA_x, d/dA_y, ..., d/dD_z の (s1 s2|s3 s4) シェルセット

gtoint::Engine nuc(gtoint::Operator::nuclear, obs.max_nprim(), obs.max_l());
nuc.set_params(gtoint::make_point_charges(atoms));          // 核引力には点電荷（原子核）を渡す
const auto& vbuf = nuc.compute(obs[s1], obs[s2]);           // vbuf[0] : (s1|V|s2)
gtoint::finalize();
```

libint2 用に書かれたコードは、`include/gtoint/compat` をインクルードパスに加えるだけで
`#include <libint2.hpp>` / `libint2::...` のまま gtoint で動きます（`examples/libint2_dropin.cpp`）。
対応している範囲と対応していない範囲は「[libint2 互換シム](#libint2-互換シム)」にまとめています。

## できること

| 項目 | 対応 |
|---|---|
| 二電子演算子 | `Operator::coulomb`（1/r₁₂）、`erf_coulomb`・`erfc_coulomb`・`erfx_coulomb`（ω などはパラメータで指定）、Gaussian ジェミナル `cgtg`・`cgtg_x_coulomb`・`delcgtg2`、`stg`（e^{−ζr₁₂}）・`stg_x_coulomb`（湯川 e^{−ζr₁₂}/r₁₂）、`delta`（δ(r₁₂)）、`r12` |
| 一電子演算子 | `Operator::overlap`、`kinetic`（−½∇²）、`nuclear`（点電荷のポテンシャル −Σ_c q_c/\|r − C_c\|。電荷は `set_params(make_point_charges(atoms))` などで指定）、`erf_nuclear`・`erfc_nuclear`・`erfx_nuclear`、多極子 `emultipole1`〜`emultipole3`・`sphemultipole`（原点をパラメータで指定）、`opVop` |
| ブラケット | 二電子：`xx_xx`（4 中心）、`xs_xx`・`xx_xs`（3 中心）、`xs_xs`（2 中心）。一電子：`x_x` |
| 微分次数 | 0、1、2（原子核座標＝シェル中心での幾何微分。点電荷を持つ演算子では点電荷の位置での微分も返す）。`opVop` は 0 のみ |
| 最大角運動量 | 微分 0: l ≤ 6（i）、微分 1: l ≤ 5（h）、微分 2: l ≤ 4（g）。3 中心・2 中心積分のフィッティング側の殻はそれぞれ 1 つ上（l ≤ 7 / 6 / 5）。`opVop` は l ≤ 5 |
| 基底関数 | Cartesian / 実球面調和関数（シェルごとに `pure` を指定）。球面調和関数の並びは standard と Gaussian、Cartesian の規格化は standard と uniform |
| 周辺ユーティリティ | libint2 と同じヘッダ・同じインターフェースで：DIIS（`diis.h`）、SOAD 初期推定と Fock 行列（`soad_fock.h`）、密度フィッティング基底の自動生成（`dfbs_generator.h`）、Molden 出力（`lcao/molden.h`）、ピボット付き Cholesky、微分添字の対応表（`deriv_map.h`、`tensor.h`）、STO-3G の占有数、二体核のコア積分評価器（`TennoGmEval`、`GaussianGmEval`、`GenericGmEval`、`stg_ng_fit`）。行列を扱うものは Eigen が必要（libint2 と同じ） |

出力の規約はすべて libint2（既定ビルド）と同じです。

* シェルセットは (bra1, bra2, ket1, ket2)（一電子積分では (bra, ket)）の関数添字についての
  行優先配列。単位シェルの次元は 1。
* Cartesian 成分は CCA 順（xx, xy, xz, yy, yz, zz, …）で、全成分が xˡ 成分の規格化を共有
  （`Engine::set(CartesianShellNormalization::uniform)` なら各成分が単位規格化）。
  球面調和関数は m = −l, …, +l 順（p も `pure=true` なら y, z, x）。最初の `Engine` を作る前に
  `set_solid_harmonics_ordering(SHGShellOrdering_Gaussian)` とすれば m = 0, +1, −1, … 順。
* `deriv_order=1` は 3N 個（N = 単位シェル以外の中心数: 4, 3, 2）のシェルセットを
  (中心, 軸) 順に、`deriv_order=2` は 3N(3N+1)/2 個を同じ 3N 座標についての
  ヘッセ行列の上三角（対角含む、行優先）の順に返す（4 中心で 12 / 78 個）。
* 一電子積分の微分も同じ並びで、`overlap`・`kinetic`・多極子は N = 2（6 / 21 個）。点電荷を持つ演算子
  （`nuclear`、`erf/erfc/erfx_nuclear`）は点電荷の位置も微分の対象なので、中心は (bra, ket, 電荷 0, 電荷 1, …) の
  N = 2 + 電荷数になる。bra・ket のシェルセットは電荷を固定したシェル中心での微分、電荷のシェルセットは
  その電荷の位置での微分。原子核座標での微分は、その原子に載っているシェルの分と、その原子核の電荷の分を
  呼び出し側で足す（`examples/one_electron_derivatives.cpp`）。
* 成分が複数ある演算子（多極子、`opVop`：`operator_traits<>::nopers`）は微分 1 つにつき nopers 個の
  シェルセットを返し、微分ありでは d·nopers + m 番目が微分 d の成分 m。
* `Shell` のコンストラクタは libint2 と同様に原始関数の規格化を係数に取り込み、縮約を単位規格化する。
* `BasisSet(name, atoms)` は libint2 と同じ Gaussian94 形式の基底ライブラリ（`<name>.g94`）を読み、
  SP シェルの分割、`aug-cc-pVXZ` の合成、Pople 系基底の Cartesian d の規約、殻のラベル
  （J を含む Gaussian の並び：I = 6, J = 7, K = 8, …）も libint2 と同じ。ファイルが無ければ空の基底、
  ファイルに無い元素の原子は殻なしになる（`throw_if_no_match = true` ならそれぞれ
  `std::ios_base::failure`、`std::logic_error`）。

### libint2 との違い

* **`Operator::r12` の値**：gtoint は r₁₂ の積分そのものを返す。libint2 2.13.1 は原始関数の四重項ごとに
  ρ = pq/(p+q)（p, q は bra 対・ket 対の指数の和）倍した値を返し、ρ = 1 のときだけ両者が一致する
  （(ss|r₁₂|ss) の閉じた式と、ジェミナル積分の求積による独立な計算で確認）。コア積分評価器
  `os_core_ints::r12_xx_K_gm_eval` も同じく ρ 倍の違いがある。
* **スクリーニング**：`precision` > 0 のとき、libint2 と同じ定義で殻四重項を丸ごと捨てる。原始関数対の推定値
  ln_scr（既定の `ScreeningMethod::Original` では ln(max|c₁|·max|c₂|) − μ|AB|²、ほかの方式では `ShellPair` の
  Conservative の式。Schwarz 系の推定に要る積分はこの時点で無いので Conservative で代える）の bra 側・ket 側の
  最大値のどちらかが ln precision 未満か、両者の和が ln precision を超えなければ、
  `compute` はすべて null のポインタを返す（`results()[0] == nullptr`。呼び出し側は 0 として扱う）。
  `compute2` に `ShellPair` を渡せば、その推定値を使う。libint2 の既定と同じく、`Original` は広がった
  関数どうしの無視できない積分を落とすことがある（既定の precision で 3×10⁻¹³ の (ab|ab) が落ちる例を確認）。
  `ScreeningMethod::Conservative` か `set_precision(0)` で避けられる。四重項の中では
  |c_a c_b| e^{−μ|AB|²} < precision の原始関数対を省く。一電子積分はスクリーニングしない。
* **一般経路の速度**：`coulomb`・`erf_coulomb`・`erfc_coulomb`・`erfx_coulomb` 以外の二体演算子と、
  `max_am()` を超えるフィッティング殻を含む積分は、一般性を優先した McMurchie–Davidson 経路
  （`src/engine/md_general.cpp`）で計算する。最適化していないので、libint2 の 2〜3 倍（一次微分では 3〜4.5 倍）の
  時間がかかる（「[性能](#性能)」）。
* libint2 2.13.1 は `delcgtg2` の `Engine` をパラメータなしで作るとコンストラクタで `std::bad_any_cast` を
  投げる。gtoint は既定値（項のないジェミナル、積分はすべて 0）で作る。
* 演算子のパラメータは libint2 と同じく 1 つの枠に入り、`set_params` のたびに入れ替わる。演算子が使えない型の
  値が入っていると `std::bad_any_cast` から派生した `Engine::bad_params` を投げる（コンストラクタでは
  その場で、`set_params` の後では次の `compute` で）。libint2 より緩い点が 3 つある：数値はどの算術型でも
  ω として受け付ける、`set(Operator)` は枠の中身（点電荷を含む）を消さない、パラメータを取らない演算子の
  コンストラクタに渡したパラメータは無視する。
* 点電荷を持つ演算子の二次微分のうち、異なる 2 つの点電荷の座標についてのシェルセットは恒等的に 0 で、
  そのポインタはすべて共通の 1 つのゼロ配列を指す。
* `opVop` の幾何微分は未実装（`deriv_order > 0` は `std::invalid_argument`）。
* 一電子積分の微分と、成分が複数ある演算子の微分の並びは、手元の libint2 2.13.1 が一電子積分の微分を
  持たない（`LIBINT2_DERIV_ONEBODY_ORDER 0`）ため libint2 とは照合していない（有限差分と 4 倍精度の
  参照実装で検証）。
* 一般縮約シェル（`contr.size() > 1`）は不可（`BasisSet` は libint2 と同じく 1 縮約ずつに分割する）。
* `max_nprim` による上限はなく、値は互換性のためだけに保持する。
* 独自拡張：`Engine::set_rys_mode(gtoint::RysMode::hrr)` — Rys で計算する四重項
  （g 以上と、PH+MD カーネルのない f）をすべて汎用 Rys+HRR で計算する（照合・切り分け用）。
  既定（`RysMode::automatic`）は型ごとに経路を選ぶ振り分けで、高角運動量ではこちらの方が精度が良い。
* そのほかの独自拡張：`Engine::omega()`・`point_charges()`、`BasisSet::name()`・引数なしの
  `shell2atom()`・`atom2shell()`・`data_path()`、環境変数 `GTOINT_DATA_PATH`、g94 で係数が 2 列ある
  `L` 殻を SP 殻として読むこと（1 列なら Gaussian の規約どおり l = 9）、基底名の `*` をファイル名では
  `s` と書けること。

## libint2 互換シム

`include/gtoint/compat` をインクルードパスの先頭に加えると、libint2 2.13.1 の C++ インターフェース向けの
コードをそのままコンパイルできます。`namespace libint2` は `gtoint` の別名です。CMake では
`gtoint::gtoint` の代わりに `gtoint::libint2_compat` をリンクすれば、このインクルードパスが付きます。

* **ヘッダ** — `<libint2.hpp>` のほか、個別の `<libint2/engine.h>`、`shell.h`、`basis.h`、`atom.h`、
  `braket.h`、`boys.h`、`solidharmonics.h`、`initialize.h`、`cxxapi.h`、`config.h`、`cgshell_ordering.h`、
  `shgshell_ordering.h`、`chemistry/elements.h`、`util/any.h`、`util/timer.h`、`util/configuration.h`、
  周辺ユーティリティの `diis.h`、`soad_fock.h`、`dfbs_generator.h`、`lcao/molden.h`、`pivoted_cholesky.h`、
  `deriv_map.h`、`tensor.h`、`chemistry/sto3g_atomic_density.h` など。
* **マクロ** — `LIBINT_VERSION`（"2.13.1"：シムが従うインターフェースの版）、`LIBINT_MAX_AM`、
  `LIBINT2_MAX_AM_eri`・`_eri1`・`_eri2`（`_3eri`、`_2eri`、`_overlap`、`_opVop` なども同様）、
  `LIBINT2_MAX_DERIV_ORDER`、`LIBINT2_DERIV_ERI_ORDER` などは gtoint の対応範囲（l ≤ 6 / 5 / 4、
  フィッティング側 l ≤ 7 / 6 / 5（`LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri`）、微分は二次まで）を表す。
  `FOR_CART`、`INT_CARTINDEX`、`FOR_SOLIDHARM` なども使える。
  シムでコンパイルされていることは `GTOINT_LIBINT2_COMPAT` で判別できる。
* **実行時の問い合わせ** — `libint2::supports("eri_hhhh_d1")`、`configuration_accessor()`、
  `libint_version()`。
* **Boys 関数とコア積分** — `FmEval_Chebyshev7`、`FmEval_Taylor`、`FmEval_Reference`、`FmEval_Reference2` は
  m ≤ 128 の全域で倍精度の丸め誤差程度の値を返すが、呼び出しごとに級数と漸化式を評価するので libint2 の補間より
  遅い（`Engine` 自身は別の表を使う）。libint2 の `FmEval_Reference` と違い、T が大きくても例外を投げない。
  `TennoGmEval`（湯川・Slater）、`GaussianGmEval`、`GenericGmEval` は m ≤ 128 まで（libint2 の `TennoGmEval` は
  m ≤ 36）。`TennoGmEval::fit_slater` は要求精度を満たす別の Gaussian の組を返す（項数は libint2 とほぼ同じ）。
  `stg_ng_fit` は LAPACK なしで使える（libint2 では `HAVE_LAPACK` のときだけ宣言される）。
* **そのほか** — 球面調和変換（`solidharmonics::`、l ≤ 8）、`Timers`、`math::fac` などの表、
  `chemistry::get_element_info()`、`constants::codata_2022`、周期系の `read_dotxyz_pbc` など。

周辺ユーティリティで libint2 2.13.1 と意図的に違う点：

* `DIIS::extrapolate(x, error, true)` が返す誤差は外挿した誤差 Σ c_k e_k（libint2 はこれに最新の誤差を足した
  値を返す）。混合（mixing fraction ≠ 0）は libint2 が文書に書いている式 Σ c_k((1−f)x_k + f x′_k) で
  実装した。libint2 自身の実装はこのとき配列の範囲外を読むため、比較できていない。
* `molden::Export` は、どの原子にも載っていない殻があると `std::logic_error`（libint2 はその殻を黙って落とし、
  係数がずれたファイルを書く）。係数行列の行は、エクスポータを作った時点の球面調和関数の並びで読む
  （libint2 は常に standard とみなす）。
* `Tensor` の `operator()` と添字つきの `data()` は const でも使える（libint2 の `operator()` は非 const、
  const の `data(index...)` は添字を無視する）。

対応していないもの：

* `<libint2/lcao/1body.h>`。libint2 ではこれはライブラリのヘッダではなく Hartree–Fock の例題プログラムの
  ソース（`main()` を定義し、BTAS が無いと `#error` で止まる）なので、互換の対象になるインターフェースがない。
  シムのものはインクルードすると `#error` で止まる。
* `<libint2.h>` の C API（`Libint_t`、`libint2_build_*`。シムの `libint2.h` はマクロだけを定義する）と、
  それに基づく Fortran・Python インターフェース。生成コードの中間量（`PA_x`、`oo2z` など）を利用側が
  原始関数ごとに詰める低水準の層で、gtoint の計算方式とは別物になる。
* libint2 の低水準の G12 クラス（ジェミナル積分とその交換子）。そのマクロ（`LIBINT_INCLUDE_G12`、
  `LIBINT2_SUPPORT_G12` など）は、libint2 が未対応のビルドでそうするのと同じく未定義にしてある。
  `Engine` のジェミナル演算子（`cgtg` など）はこれに依存しない。
* `libint2` が別名なので、利用側での `namespace libint2 { class Engine; }` のような前方宣言は
  コンパイルできない（ヘッダをインクルードする）。

この範囲は `tests/test_libint2_api.cpp` で固定しています。libint2 の API だけで書いた 1 つのソースを、
シムと（インストールされていれば）実物の libint2 の両方に対してビルドして実行するので、期待値はすべて
libint2 の実際の振る舞いです。シムが対応していない項目は実物側でだけコンパイルされ、シム側の実行結果の
末尾に一覧で出力されます。

## 計算方法

* **通常 ERI** — 四重項の型ごとに計算経路を選ぶ。
  s/p/d の全型と選抜 f 型は PH+MD 生成カーネル（PH 回転フレームで MD、回転戻し）、
  それ以外は Rys 求積（f のみの基底では PH-direct、g 以上は global-frame full-direct、残りは Rys+HRR）。
  Rys の根と重みは N = 1..13 の Chebyshev 補間表（N ≤ 13 で (ii|ii) まで）。
  原始関数対データ（PH+MD 用・Rys 用）は、スレッドごとにシェルの内容をキーとするキャッシュで
  再利用する（ヒット時は内容を全照合）。
* **一次微分** — shift-and-fold：Gaussian の中心微分 ∂g/∂A = 2α g(l+1) − l g(l−1) により、
  微分 ERI を l±1 にずらしたシェルの通常 ERI の線形結合として求める。ずらしたシェルは軸に依存しないので、
  1 中心あたり raised / lowered の通常 ERI を 1 回ずつ計算して x, y, z に fold する。
  生成済みの raised/lowered 同時計算カーネル（p・d シェルの微分の 10 型）が使える場合は、
  2 つを 1 パスで計算する（二次微分の 2 回目のずらしでも使う）。
* **二次微分** — shift-and-fold を 2 回適用する。中心対 (X, Y) ごとに (raised|lowered)×(raised|lowered)
  の四重項を 1 回ずつ計算し 9（同一中心は 6）成分に fold。同一中心の raised→lowered と
  lowered→raised は同じシェルになるので共有する。
* 一次・二次微分とも、libint2 と同様に並進不変性（∂/∂D = −∂/∂A − ∂/∂B − ∂/∂C）を使い、
  最も l の大きい中心（l+1, l+2 の四重項が最も高価な中心）の分は計算せずに他の中心から求める。
* 原始関数対のスクリーニングは libint2 と同じく `precision` 基準（係数を見ない固定閾値
  μ|AB|² > 30 では、高角運動量の締まった原始関数で最大 ~1e-10 の誤差が出るため）。
* **そのほかの二体演算子** — 一般の McMurchie–Davidson 経路：核 g(r₁₂) ごとのコア積分 G_n(ρ, T)
  （Boys 関数の代わり。ジェミナルは閉じた式、湯川・Slater は G_m(T, U) を上向き漸化式・三重対角の
  境界値問題・Gauss–Legendre 求積で、r₁₂ は Boys 関数の差で）から Hermite 積分を作り、E 係数で縮約する。
  l ≤ 8 の殻に使え、max_am() を超えるフィッティング殻を含む Coulomb 型の積分もこの経路で計算する。
  微分は Coulomb と同じ shift-and-fold。
* **一電子積分** — McMurchie–Davidson 法。重なりと運動エネルギーは一次元の重なり積分の漸化式から、
  多極子は同じ一次元積分の原点まわりのモーメントから、点電荷のポテンシャル（erf 減衰を含む）は
  Hermite 展開係数と Hermite Coulomb 積分 R_tuv（Boys 関数）から計算する。点電荷は SIMD の
  レーンに 1 個ずつ載せて 4 個ずつ処理し、積分そのものでは R_tuv を全電荷について足してから縮約する。
  微分は ERI と同じ shift-and-fold。重なりと運動エネルギーは並進不変性（∂/∂B = −∂/∂A）により
  l の小さい方の中心だけを微分する。核引力は 2 つのシェル中心を両方微分し、点電荷の位置での微分は
  その電荷の寄与 V_c についての並進不変性（∂V_c/∂C = −(∂/∂A + ∂/∂B)V_c）から求める。

### 由来

PH+MD カーネルは、論文だけを入力とする clean-room 手順で書かれています。各部分の由来と参考文献は
[`docs/PROVENANCE.md`](docs/PROVENANCE.md) にまとめています。

## 解説ドキュメント

[`docs/`](docs/README.md) に計算方法の解説があります（日本語）。

* [PH 回転 + McMurchie–Davidson（PH+MD）](docs/html/phmd_method.html)、
  [(dp|ps) の計算例](docs/html/dpps_example.html)、[生成器の項の並べ替え](docs/html/generator_reorder_example.html)
* [Rys 求積法](docs/html/rys_method.html)、Rys 多項式の根と重み（[入門](docs/html/rys_polynomials_beginner.html)・
  [実装](docs/html/rys_polynomials_implementation.html)）
* [四重項の型ごとの計算経路（ディスパッチ表）](docs/html/eri_dispatch_matrix.html)
* [一次・二次微分（shift-and-fold）](docs/html/eri_first_derivative.html)
* [円筒対称性による独立成分の削減](docs/theory/cylindrical_symmetry_reduction.md)、
  [PH+MD の clean-room 論文ノート](docs/clean_room/phmd_paper_notes.md)、
  [微分 ERI で効果がなかった方式](docs/dev/derivative_eri_deadends.md)

HTML のページはブラウザで開いて読む形式です（`docs/html/index.html` から辿れます）。

## 生成コードの再生成

`src/engine/generated/` のカーネル、Boys 関数表、Rys 係数表は [`tools/`](tools/README.md) の
生成器で作られています。

```bash
python3 tools/regenerate.py --check   # 同梱のファイルが生成器の出力と一致するか確認
python3 tools/regenerate.py           # PH+MD カーネル・回転戻し・Boys 表を再生成
python3 tools/regenerate.py --rys     # Rys 係数表も再生成（4 倍精度、約 10 分）
```

Python 3（sympy・mpmath）と、Rys 係数表には libquadmath を使える C++ コンパイラが必要です。

## ビルド

必要なもの：C++20 コンパイラ（GCC 16.2 と Clang 23.1 で確認）、CMake 3.20 以降。ライブラリ本体に外部ライブラリは
不要です。行列を扱う周辺ユーティリティのヘッダ（`diis.h`、`soad_fock.h`、`dfbs_generator.h`、`lcao/molden.h`、
`pivoted_cholesky.h`）を使うときだけ Eigen 3 が必要です（ヘッダのみ。テストは見つかれば使う）。
x86-64（AVX2）で検証しています。`GTOINT_NATIVE=OFF`（AVX を使わない経路）はコンパイルのみ確認しています。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build -LE long       # 長いテスト(reference_full)を除いて実行
cmake --install build --prefix /path/to/prefix
```

生成カーネルが大きいため、ライブラリのビルドには数分かかります（16 並列で約 7 分）。

| CMake オプション | 既定 | 内容 |
|---|---|---|
| `GTOINT_NATIVE` | ON | `-march=native` で最適化（配布用バイナリでは OFF に） |
| `GTOINT_BUILD_TESTS` | ON | テストをビルド |
| `GTOINT_BUILD_EXAMPLES` | ON | 例をビルド |
| `GTOINT_BUILD_BENCHMARKS` | OFF | libint2 との速度比較（libint2 が必要） |
| `GTOINT_DATADIR` | 自動 | 基底ライブラリ（.g94）の既定ディレクトリ。空ならインストール済み libint2 のものを探す |
| `BUILD_SHARED_LIBS` | OFF | 共有ライブラリとしてビルド |

基底ライブラリの場所は実行時に `GTOINT_DATA_PATH`、次に `LIBINT_DATA_PATH` 環境変数で上書きできます
（libint2 と同じく、`<dir>/basis` があればその中の、無ければ `<dir>` 直下の `<name>.g94` を読む。
どちらのディレクトリも無ければ `std::system_error`）。

他の CMake プロジェクトからは：

```cmake
find_package(gtoint REQUIRED)
target_link_libraries(myapp PRIVATE gtoint::gtoint)
# libint2 向けに書かれたコード（#include <libint2.hpp>）をそのままビルドする場合
target_link_libraries(legacy PRIVATE gtoint::libint2_compat)
```

## テストと精度

| テスト | 内容 |
|---|---|
| `test_api` | API の振る舞い（シェルセット数、例外、prescale、erf/erfc、単位シェル、一電子演算子と点電荷、g94 読み込み、マルチスレッド、対データキャッシュの安全性、独自拡張と libint2 より緩い点、スクリーニング、一般経路の核が 1/r₁₂ や δ(r₁₂) になる極限での最適化カーネルとの一致、周辺ユーティリティで libint2 と意図的に違う点等） |
| `test_libint2_api` | libint2 API の適合テスト。libint2 の API だけで書いた 1 つのソースを互換シムに対してビルドする（ctest 名 `libint2_api`）。libint2 が見つかれば同じソースを実物に対してもビルドし（`test_libint2_api_reference`）、期待値が libint2 の振る舞いであることを確かめる。マクロ、`Operator`・`BraKet` の値、`Shell`・`ShellPair`・`BasisSet`・`Atom`、`Engine` の設定・パラメータ・例外、s 関数の閉じた式による積分値と微分の並び、Boys 関数とコア積分評価器、球面調和変換、周辺ユーティリティ（DIIS、SOAD、DF 基底生成、Molden 出力など）。実行される項目はシムで 279、実物で 254（片方でだけ実行される項目がある）。シムが対応していない項目はシム側の出力の末尾に一覧 |
| `test_rys_quadrature` | Rys 多項式の根・重みが、独立に計算した Boys 関数のモーメントを再現すること（全 N・全区間境界）。ctest 名は `rys_quadrature_moments` |
| `test_derivatives` | 一次・二次微分と有限差分の一致、並進不変性、置換対称性、`xs_xx`↔`xx_xs`。一般経路の演算子（ジェミナル、Slater・湯川、δ、r₁₂）とフィッティング殻 l = 7 の微分、r₁₂ の積分と微分をジェミナル積分の求積と比較。一電子積分は微分のある全演算子について点電荷の位置での微分も含めた有限差分、並進不変性、bra/ket の対称性、電荷についての加法性 |
| `test_reference` | 独立に実装した 4 倍精度（`__float128`）McMurchie–Davidson 参照値との比較（i 殻、h の一次微分、g の二次微分を含む。一電子積分も同じ範囲） |
| `test_vs_libint2` | 実物の libint2 と全要素比較（libint2 が見つかったときのみ）。全演算子、基底ライブラリの全ファイルの読み込み結果の比較を含む。4 中心 ERI で差が許容誤差を超えた要素は、4 倍精度参照値でどちらがずれているかを判定し、gtoint のずれだけを失敗とする（libquadmath があるとき） |
| `test_utilities_vs_libint2` | 周辺ユーティリティとコア積分評価器を実物の libint2 と比較（libint2 と Eigen が見つかったときのみ。ctest 名 `utilities_vs_libint2`）：STO-3G 占有数、ピボット付き Cholesky、微分添字の対応表、DIIS の 12 通りの設定での反復、SOAD の Fock 行列、DF 基底生成、Molden 出力（ファイル全体を文字単位で）、`TennoGmEval`・`GaussianGmEval`・`GenericGmEval` の各 20 万点前後、`fit_slater`・`stg_ng_fit` の精度。82 項目 |

### libint2 2.13.1 との比較（`test_vs_libint2`）

ランダムな縮約シェル（Cartesian と球面調和関数を混在、一般位置・中心の一致・共線などの配置）について、
全シェルセットの全要素を比較した結果（GCC 16.2, x86-64）：

| 比較 | 要素数 | 最大絶対差 |
|---|---:|---:|
| ERI（l ≤ 4、7 種の配置） | 5.7×10⁶ | 1.3×10⁻¹² |
| ERI（h 殻を含む、l ≤ 5） | 4.4×10⁶ | 4.6×10⁻¹⁰ |
| ERI 一次微分（l ≤ 4、3 種の配置） | 2.9×10⁷ | 2.4×10⁻¹⁰ |
| 3 中心 ERI / 一次微分 | 3.9×10⁴ / 2.4×10⁵ | 1.5×10⁻¹³ / 2.2×10⁻¹² |
| 2 中心 ERI（l ≤ 6）/ 一次微分（l ≤ 5） | 4.7×10³ / 1.4×10⁴ | 1.2×10⁻¹² / 9.4×10⁻¹³ |
| 3・2 中心のフィッティング殻 l ≤ 7（一次微分は l ≤ 6） | 1.2×10⁵ | 1.4×10⁻¹² |
| erf_coulomb / erfc_coulomb（ω = 0.4）、erf 一次微分 | 1.1×10⁵ / 9.9×10⁴ / 9.6×10⁴ | 3.4×10⁻¹³ / 5.9×10⁻¹⁴ / 4.3×10⁻¹⁴ |
| cgtg・cgtg_x_coulomb・delcgtg2（積分 l ≤ 3、一次微分 l ≤ 2） | 1.3×10⁶ | 1.5×10⁻¹⁴ |
| stg・stg_x_coulomb（ζ = 0.3〜2.4。同上） | 9.1×10⁵ | 1.6×10⁻¹² |
| delta（同上） | 4.2×10⁵ | 2.2×10⁻¹⁵ |
| r12（同上。各四重項の原始関数が指数を 1 つだけ持ち、libint2 の値を ρ で割れる場合） | 2.2×10⁵ | 2.8×10⁻¹³ |
| 重なり / 運動エネルギー / 核引力（l ≤ 5。核引力は点電荷 1〜6 個） | 8.6×10³ / 8.2×10³ / 8.9×10³ | 1.2×10⁻¹⁵ / 1.8×10⁻¹⁴ / 7.3×10⁻¹³ |
| erf_nuclear・erfc_nuclear・erfx_nuclear（l ≤ 5、ω = 0〜12） | 2.5×10⁴ | 7.2×10⁻¹³ |
| emultipole1〜3・sphemultipole（l ≤ 5、原点は任意） | 5.0×10⁵ | 1.8×10⁻¹² |
| opVop（l ≤ 5） | 3.7×10⁴ | 2.5×10⁻¹¹（相対 1.5×10⁻⁷） |
| 水分子の S・T・V 行列（sto-3g, 6-31g*, cc-pvdz, cc-pvtz, aug-cc-pvdz） | 1.8×10⁴ | 3.1×10⁻¹³ |
| `BasisSet`（水分子。sto-3g, 6-31g*, 6-311g**, cc-pvdz, cc-pvtz, aug-cc-pvdz, def2-svp と大文字の表記 2 種） | 殻・係数 527 項目 | 2.7×10⁻¹⁵ |
| `BasisSet`（基底ライブラリの全 90 ファイルと、2 ファイルから合成される aug-cc-pV*Z 15 種。Z = 1〜118 の全元素） | 約 10 万殻、4.7×10⁵ 項目 | 殻の構成と指数は一致、係数の相対差 1.7×10⁻¹³ 以下 |

h 殻が関わる比較で差が 10⁻¹⁰ 程度になるのは、下の 4 倍精度参照値で調べると
**両ライブラリとも**倍精度での誤差がこの程度あるため（libint2 側にも最大 1.6×10⁻⁹ の誤差を観測）。
核引力でも、別の乱数サンプルで h 殻を含む要素に差 9.6×10⁻¹² が出たことがあり、参照値に対する誤差は
gtoint 9×10⁻¹⁵、libint2 9.6×10⁻¹² だった。opVop の差は値の大きい（10⁴ 程度の）要素でのもの。
上の要素数と差は、すべての比較が 1 つの乱数列を順に使うため、比較を追加すると後ろの行のサンプルが変わる。
一電子積分の微分は、このビルドの libint2 が持っていない（`LIBINT2_DERIV_ONEBODY_ORDER` = 0）ので
比較していない（下の参照値と有限差分で確認している）。

### libint2 2.14 との比較

既定より範囲を広げて生成した libint2 2.14.1（ERI は積分 l ≤ 6、一次微分 l ≤ 5、二次微分 l ≤ 4、
一電子積分の微分つき）に対しては、上の比較に加えて次も比較する（上の表の範囲の結果はほぼ同じ）。

| 比較 | 要素数 | 最大絶対差 | 参照値で判定した要素：gtoint / libint2 の最大誤差 |
|---|---:|---:|---|
| ERI（i 殻を含む四重項） | 1.5×10⁷ | 1.0×10⁻⁹ | 32 要素：2.7×10⁻¹¹ / 2.2×10⁻⁸ |
| ERI 一次微分（h 殻を含む四重項） | 4.5×10⁷ | 1.0×10⁻⁹ | 24 要素：7.6×10⁻¹² / 1.3×10⁻⁸ |
| ERI 二次微分（l ≤ 3、7 種の配置） | 5.7×10⁷ | 7.6×10⁻¹⁰ | なし |
| ERI 二次微分（g 殻を含む四重項、3 種の配置） | 1.6×10⁸ | 1.0×10⁻⁹ | 19 要素：8.2×10⁻¹² / 9.3×10⁻⁹ |
| 重なり・運動エネルギー・核引力の一次・二次微分（l ≤ 3） | 2.8×10⁵ | 8.2×10⁻¹¹ | — |

差が許容誤差（10⁻⁹ + 10⁻⁹ × |値|）を超えた要素は、4 倍精度参照値で各四重項の最大 8 要素を判定した。
判定した 75 要素のうち 74 要素で libint2 が参照値から許容誤差を超えてずれており（残る 1 要素は両方とも許容誤差内）、
gtoint の参照値に対する誤差は最大 2.7×10⁻¹¹ だった。最大絶対差の欄は許容誤差内に収まった要素の差。
この比較で、gtoint の Rys 経路が殻対の大きい方の角運動量を HRR で移していたために
(ip|hi) で 10⁻⁸、(hp|hf) の一次微分で 1.2×10⁻⁶ の誤差が出ていたことが見つかり、修正した。

### 4 倍精度参照値との比較（`test_reference`）

gtoint・libint2 とは独立に、`__float128` で McMurchie–Davidson 法と Gaussian の中心微分公式を
実装した参照値（`tests/reference_eri.hpp`、一電子積分は `tests/reference_1e.hpp`）と比べた最大絶対誤差。
既定の構成の libint2 では比較できない i 殻の ERI、h 殻の一次微分、二次微分、一電子積分の微分もここで確認している。
各シェルセットで調べる要素は、絶対値最大の要素、ランダムな 4 要素と、2 つの Rys 経路（`RysMode::automatic` と
`RysMode::hrr`）の値の差が最大の要素（一方の経路だけが一部の要素で精度を落とす誤りを拾うため）。

| 範囲 | 最大絶対誤差 |
|---|---:|
| ERI（l ≤ 4） | 5.1×10⁻¹⁵ |
| ERI（h 殻を含む / i 殻を含む） | 3.7×10⁻¹¹ / 5.8×10⁻¹⁰（(ii\|ii)。シェルセットの最大値の 7.7×10⁻⁸） |
| 一次微分（l ≤ 3 / g 殻を含む / h 殻を含む） | 1.1×10⁻¹⁴ / 5.6×10⁻¹⁴ / 4.2×10⁻¹² |
| 二次微分（l ≤ 2 / f 殻を含む / g 殻を含む） | 1.2×10⁻¹³ / 1.4×10⁻¹³ / 1.2×10⁻¹² |
| 3 中心の一次・二次微分（l ≤ 4 / l ≤ 3） | 2.7×10⁻¹³ / 1.2×10⁻¹² |
| 2 中心の ERI（l ≤ 6）・二次微分（l ≤ 4） | 3.0×10⁻¹² / 3.2×10⁻¹² |
| 重なり：積分（l ≤ 6）/ 一次微分（l ≤ 5）/ 二次微分（l ≤ 4） | 3.3×10⁻¹⁶ / 3.6×10⁻¹⁵ / 5.3×10⁻¹⁵ |
| 運動エネルギー：同上 | 3.2×10⁻¹⁴ / 4.3×10⁻¹⁴ / 1.2×10⁻¹³ |
| 核引力：同上（点電荷の位置での微分を含む） | 1.3×10⁻¹³ / 1.5×10⁻¹³ / 5.1×10⁻¹³ |

一電子積分の参照値は、運動エネルギーを対称形 ½⟨∇a|∇b⟩ で、点電荷の位置での微分を R_tuv の添字を上げる式で
計算しており、ライブラリ側（右側の関数の二階微分、並進不変性）とは別の式になっている。
並進不変性の和で打ち消し合って小さくなるシェルセット（遠方の点電荷についての二次微分など）は、
絶対誤差は上の表のままなので、そのシェルセット自身の大きさに対する相対誤差は 10⁻¹²〜10⁻¹¹ 程度になる。

そのほか `test_derivatives` で、一次・二次微分が中心差分（h = 10⁻⁴）と一致すること、置換対称性
（(ab|cd) = (ba|cd) = (cd|ab)、微分シェルセットの並べ替えを含む。積分は l ≤ 6、一次微分は l ≤ 5、二次微分は l ≤ 4。
加えて、Rys 経路が対の大きい方の角運動量を HRR で移して桁を落としていた四重項で (ab|cd) = (ba|dc)）、`xs_xx` と `xx_xs` の一致を、
`examples/two_electron_derivatives` で固定密度の二電子エネルギーの解析的勾配・ヘッセ行列が
有限差分と 10⁻⁹ 程度で一致することを確認している。一電子積分についても、`test_derivatives` で
一次・二次微分（点電荷の位置での微分を含む）と中心差分の一致、全中心についての和が 0 になること、
bra と ket の入れ替え、電荷ごとの結果の和との一致を、`examples/one_electron_derivatives` で
固定密度の一電子エネルギー Σ D(T + V) − Σ W S の勾配・ヘッセ行列が有限差分と 10⁻⁹ 程度で一致することを
確認している。`test_api` には 4 スレッドで `Engine` のコピーを並列に使い、逐次計算とビット単位で
一致することの確認も含む。
また、API 層・抜き出した振り分け・Rys・微分ドライバ・一電子積分のカーネルとドライバを
AddressSanitizer / UndefinedBehaviorSanitizer 付きでビルドし、`test_api`・`test_derivatives`・
`test_reference --quick`・`test_vs_libint2` が通ることを確認している
（生成カーネルは非計装）。動作確認は GCC 16.2 と Clang 23.1（x86-64, AVX2）。


## 性能

`benchmarks/bench_vs_libint2`（`-DGTOINT_BUILD_BENCHMARKS=ON`）で、ベンゼンの対称性ユニークな全シェル四重項
（s1 ≥ s2, s3 ≥ s4, (s1s2) ≥ (s3s4)）を 1 スレッドで計算した時間（precision = 10⁻¹⁵、球面調和関数基底、
AMD Ryzen 7 2700X・GCC 16.2・`-O3 -march=native`。libint2 はシステムの 2.13.1）：

| 基底 | 微分次数 | libint2 | gtoint | 比 (gtoint / libint2) |
|---|---|---:|---:|---:|
| cc-pVDZ（114 関数, l ≤ 2） | 0 | 2.39 s | 1.78 s | 0.74 |
| cc-pVDZ | 1 | 7.46 s | 10.8 s | 1.45 |
| cc-pVTZ（264 関数, l ≤ 3） | 0 | 17.5 s | 28.6 s | 1.64 |
| cc-pVTZ | 1 | 124 s | 203 s | 1.63 |

二次微分（libint2 の比較対象なし）は cc-pVDZ で約 50 s（78 シェルセット／四重項）。
測定時は他の重いプロセスが同時に動いていたため絶対時間には ±10% 程度の揺らぎがある
（libint2 と gtoint は同じ実行の中で続けて測っているので、比の方が信頼できる）。

* s/p/d だけの基底では PH+MD 生成カーネルが libint2 より速い。f を含む基底では、
  非縮約の d/f シェルを含む四重項で PH+MD の四重項ごとの固定費（PH 回転・回転戻し）が償却されず
  libint2 より遅くなり、さらに gtoint 側の変換（規格化・球面調和関数）で約 15% 増える。
* 微分は shift-and-fold のため、1 四重項あたり l を上げた通常 ERI を最大 6 個（一次）／21 個（二次）
  計算する（並進不変性で 1 中心分を省いた後の数）。libint2 は微分専用の漸化式を使う。
* **原始関数対データのキャッシュ**と **raised/lowered 同時計算カーネル**
  （`md_d_kern_ph_pairs`）の効果を、それぞれだけを無効にした版と交互に実行して測った結果：

  | | cc-pVDZ 積分 | cc-pVDZ 一次微分 | cc-pVDZ 二次微分 | cc-pVTZ 積分 | cc-pVTZ 一次微分 |
  |---|---:|---:|---:|---:|---:|
  | 対データキャッシュ | −12% | −5% | — | −2% | 差なし |
  | raised/lowered 同時計算 | — | 差なし（揺らぎ内） | −4% | — | −6% |

  キャッシュは縮約の深い s/p の対（C の 1s など）で効き、非縮約の d/f が支配的な cc-pVTZ では小さい。
  同時計算カーネルは生成済みの 10 種類（p・d シェルの微分）にしか無く、gtoint では並進不変性で
  最も l の大きい中心（＝このカーネルの対象になりやすい p/d 中心）を計算しないため、一次微分で使われるのは
  raised/lowered の組の約 5%（ベンゼン cc-pVDZ）。対象の中心をあえて残す選び方も試したが、
  最も高価な中心を省く方が速かった（一次微分 1.44 → 1.49 と悪化）ので採用していない。

### そのほかの二体演算子

水分子の対称性ユニークな全シェル四重項を 1 スレッドで計算した時間の比（gtoint / libint2 2.13.1。
precision = 10⁻¹²、球面調和関数基底、ジェミナルは 3 項、ζ = 1.2、erfx_coulomb は (ω, λ, σ) = (0.4, 0.3, 0.8)。
AMD Ryzen 7 2700X・GCC 16.2・`-O3 -march=native`。1 回の時間は数十 ms〜1.4 s と短いので揺らぎは大きい）：

| 演算子 | cc-pVDZ 積分 | cc-pVDZ 一次微分 | cc-pVTZ 積分 | cc-pVTZ 一次微分 |
|---|---:|---:|---:|---:|
| coulomb（参考：生成カーネル） | 0.59 | 1.23 | 1.45 | 1.68 |
| erfx_coulomb | 1.56 | 4.52 | 3.22 | 4.34 |
| cgtg | 1.89 | 4.35 | 2.52 | 2.98 |
| cgtg_x_coulomb | 1.82 | 4.40 | 2.25 | 3.18 |
| delcgtg2 | 1.63 | 4.19 | 2.17 | 3.08 |
| stg | 1.74 | 4.33 | 1.97 | 3.39 |
| stg_x_coulomb | 1.86 | 4.55 | 2.08 | 3.36 |
| delta | 2.37 | 4.51 | 2.94 | 2.79 |
| r12 | 2.17 | 4.39 | 2.77 | 2.98 |

* erfx_coulomb の行以外は一般 McMurchie–Davidson 経路。四重項ごとに全 Hermite 積分を作ってから縮約する
  素直な実装で、PH 回転や生成カーネルのような最適化をしていない。微分も shift-and-fold で l を上げた
  四重項を計算するので、libint2 の微分専用の漸化式との差が開く。
* erfc_coulomb と erfx_coulomb は 1/r₁₂ と erf(ωr₁₂)/r₁₂ の 2 回の計算の和で求め、erf の側は
  Rys 求積で計算するので、Coulomb の生成カーネルの速さは出ない。

### 一電子積分

同じベンチマークで、ベンゼンの全シェル対（s1 ≥ s2）の一電子積分を 1 スレッドで計算した時間
（核引力の点電荷は原子核 12 個。libint2 のこのビルドには一電子積分の微分がないので、微分は gtoint のみ）：

| 基底 | 演算子 | libint2 | gtoint | 比 (gtoint / libint2) | gtoint 一次微分 | gtoint 二次微分 |
|---|---|---:|---:|---:|---:|---:|
| cc-pVDZ | 重なり | 0.46 ms | 0.79 ms | 1.7 | 1.3 ms | 2.8 ms |
| cc-pVDZ | 運動エネルギー | 0.56 ms | 1.13 ms | 2.0 | 1.7 ms | 3.8 ms |
| cc-pVDZ | 核引力 | 7.4 ms | 3.6 ms | 0.48 | 20 ms | 81 ms |
| cc-pVTZ | 重なり | 0.93 ms | 1.80 ms | 1.9 | 3.7 ms | 8.9 ms |
| cc-pVTZ | 運動エネルギー | 1.17 ms | 2.43 ms | 2.1 | 4.6 ms | 11 ms |
| cc-pVTZ | 核引力 | 13.7 ms | 8.0 ms | 0.58 | 63 ms | 300 ms |

* 重なりと運動エネルギーは libint2 の約 2 倍の時間がかかる。原始関数対ごとの固定費（指数関数、規格化）と
  API 層での規格化の変換が大半で、絶対時間は ERI に比べて無視できる大きさなので、これ以上は詰めていない。
* 核引力は、点電荷を SIMD のレーンに載せて 4 個ずつ処理するので libint2 の約半分の時間で済む。
* 核引力の微分は点電荷ごとのシェルセットを返すので（電荷 12 個で 1 シェル対あたり一次 42 個、
  二次 903 個。二次のうち実際に計算するのは 21 + 24 × 12 = 309 個で、残りは共通のゼロ配列）、
  時間は電荷の数にほぼ比例する。

## ディレクトリ構成

```
include/gtoint.hpp            公開ヘッダ（libint2.hpp 相当）
include/gtoint/*.h            Shell, BasisSet, Atom, Engine, ShellPair, Operator・BraKet（braket.h）,
                              initialize, config・configuration, Boys 関数, 球面調和変換, Timers
include/gtoint/compat/        libint2 互換シム（libint2.hpp・libint2/*.h、namespace libint2 = gtoint）
src/*.cpp                     libint2 互換 API 層（規格化・並び・球面変換・微分の並べ替え）
src/engine/                   積分エンジン（PH+MD, Rys, 一電子積分, shift-and-fold）
src/engine/generated/         生成カーネル・Rys 係数表（tools/ で再生成）
tools/                        生成器（PH+MD カーネル、回転戻し、Boys 表、Rys 係数表）と解説用スクリプト
docs/                         解説（html/）、理論メモ、clean-room ノート、由来（PROVENANCE.md）
tests/                        テスト（4 倍精度参照実装 reference_eri.hpp・reference_1e.hpp を含む）
examples/                     使用例
benchmarks/                   libint2 との速度比較
```

## ライセンス

Apache License 2.0（[LICENSE](LICENSE)、[NOTICE](NOTICE)）。
libint2（LGPL-3.0）のソースコードは含まず、公開インターフェースと出力規約を独自に再実装しています
（libint2 はテストでの比較にのみ任意で使用）。
