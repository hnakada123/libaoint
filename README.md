# libaoint

**libaoint** は、ガウス型軌道（GTO）の積分ライブラリです。二電子積分（Coulomb 反発のほか、erf/erfc 減衰
Coulomb、Gaussian ジェミナル、Slater・湯川、δ、r₁₂ という libint2 のすべての二体演算子）と一電子積分
（重なり・運動エネルギー・点電荷／ガウス核のポテンシャル・多極子・opVop・任意グリッド点静電ポテンシャル・
3 中心重なり）、およびそれらの原子核座標での一次・二次微分を計算し、[libint2](https://github.com/evaleev/libint) と
同じ C++ インターフェース（`Shell` / `BasisSet` / `Engine` / `Operator` / `BraKet`）および C99 互換 C ABI で提供します。
外部ライブラリへの依存は一切ありません。
Coulomb 型・距離減衰 Coulomb 型の ERI は PH+MD（Pople–Hehre 回転 + McMurchie–Davidson）生成カーネルと Direct Rys 求積法、
それ以外の二体演算子は PH+MD 対象域では同じ生成カーネル（高角運動量では一般 McMurchie–Davidson 経路）、
一電子積分は McMurchie–Davidson 法（3 中心重なりは Obara–Saika 法）で計算します。

```cpp
#include <libaoint.hpp>

libaoint::initialize();
libaoint::BasisSet obs("cc-pvdz", atoms);                  // libint2 と同じ g94 ライブラリを読む
libaoint::Engine eri(libaoint::Operator::coulomb, obs.max_nprim(), obs.max_l(), /*deriv_order=*/1);
const auto& buf = eri.compute(obs[s1], obs[s2], obs[s3], obs[s4]);
// buf[0..11] : d/dA_x, d/dA_y, ..., d/dD_z の (s1 s2|s3 s4) シェルセット

libaoint::Engine nuc(libaoint::Operator::nuclear, obs.max_nprim(), obs.max_l());
nuc.set_params(libaoint::make_point_charges(atoms));       // 核引力には点電荷（原子核）を渡す
const auto& vbuf = nuc.compute(obs[s1], obs[s2]);          // vbuf[0] : (s1|V|s2)
libaoint::finalize();
```

libint2 用に書かれたコードは、`include/libaoint/compat` をインクルードパスに加えるだけで
`#include <libint2.hpp>` / `libint2::...` のまま libaoint で動きます（`examples/libint2_dropin.cpp`）。
対応している範囲と対応していない範囲は「[libint2 互換シム](#libint2-互換シム)」にまとめています。

## できること

| 項目 | 対応 |
|---|---|
| 二電子演算子 | `Operator::coulomb`（1/r₁₂）、`erf_coulomb`・`erfc_coulomb`・`erfx_coulomb`（ω などはパラメータで指定）、Gaussian ジェミナル `cgtg`・`cgtg_x_coulomb`・`delcgtg2`、`stg`（e^{−ζr₁₂}）・`stg_x_coulomb`（湯川 e^{−ζr₁₂}/r₁₂）、`delta`（δ(r₁₂)）、`r12` |
| 一電子演算子 | `Operator::overlap`、`kinetic`（−½∇²）、`nuclear`（点電荷または原子別ガウス核電荷のポテンシャル −Σ_c q_c/\|r − C_c\|。`make_point_charges(atoms)` や `make_gaussian_charges(atoms, zetas)` で指定）、`erf_nuclear`・`erfc_nuclear`・`erfx_nuclear`、多極子 `emultipole1`〜`emultipole3`・`sphemultipole`（原点をパラメータで指定）、`opVop`（0〜2 次微分） |
| 拡張一電子・C ABI | 任意グリッド点静電ポテンシャル `GridPotentialEngine`（`int1e_grids` 相当、1/r・`erf`/`erfc`/`erfx`・0〜2 次微分、`<libaoint/grid_potential.h>`）、3 中心 1 電子重なり `ThreeCenterOverlapEngine`（`int3c1e` 相当、0〜2 次微分・l ≤ 7/6/5、`<libaoint/overlap_3c.h>`）、C99 互換 C ABI（`<libaoint/c_api.h>`） |
| 添字駆動 API・Schwarz スクリーニング | 不変基底コンテキスト `BasisContext`（`<libaoint/context.h>`）、スレッド共有 `const Evaluator` + スレッド局所 `Workspace`（`<libaoint/evaluator.h>`、1 体／2c DF 行列一括 `compute_matrix`、疎点電荷 `compute1_compact`、原子単位・軸マスク微分 `plan_deriv1_atoms` / `compute_deriv1_atoms` / `compute_deriv1_masked` / `compute_deriv2_masked`）、Cauchy–Schwarz 対角上界 `SchwarzBounds`（`max_deriv_order = 0, 1, 2`）と $O(N_{\mathrm{sh}}^2)$ メモリ四重項スクリーナ `Deriv1Screener`（2 ソートリスト双線形早期打切り + 原子グループ並進不変 `BOUND`・密度重み・`skipped_group` 累積誤差ガード）・`Deriv2Screener`（2 次微分 3 ソートリスト早期打切り・同一原子四重項並進不変スキップ、`<libaoint/schwarz.h>`） |
| ブラケット | 二電子：`xx_xx`（4 中心）、`xs_xx`・`xx_xs`（3 中心）、`xs_xs`（2 中心）。一電子：`x_x` |
| 微分次数 | 0、1、2（原子核座標＝シェル中心での幾何微分。点電荷／ガウス核電荷を持つ `nuclear` 系・`opVop` では電荷位置の微分も返す） |
| 最大角運動量 | 微分 0: l ≤ 6（i）、微分 1: l ≤ 5（h）、微分 2: l ≤ 4（g）。3 中心・2 中心積分のフィッティング側の殻および 3 中心 1 電子重なりはそれぞれ 1 つ上（l ≤ 7 / 6 / 5）。`opVop` は l ≤ 5 / 4 / 3 |
| 基底関数 | Cartesian / 実球面調和関数（シェルごとに `pure` を指定）。球面調和関数の並びは standard と Gaussian、Cartesian の規格化は standard と uniform |
| 補助ヘッダ | 球面調和変換（`solidharmonics.h`）、微分添字の対応表（`deriv_map.h`、`tensor.h`）、元素情報（`chemistry/elements.h`）。外部ライブラリ不要（Eigen 非依存） |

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

* **`Operator::r12` の値**：libaoint は r₁₂ の積分そのものを返す。libint2 2.13.1 は原始関数の四重項ごとに
  ρ = pq/(p+q)（p, q は bra 対・ket 対の指数の和）倍した値を返し、ρ = 1 のときだけ両者が一致する
  （(ss|r₁₂|ss) の閉じた式と、ジェミナル積分の求積による独立な計算で確認）。
* **スクリーニング**：`precision` > 0 のとき、libint2 と同じ定義で殻四重項を丸ごと捨てる。原始関数対の推定値
  ln_scr（既定の `ScreeningMethod::Original` では ln(max|c₁|·max|c₂|) − μ|AB|²、ほかの方式では `ShellPair` の
  Conservative の式。Schwarz 系の推定に要る積分はこの時点で無いので Conservative で代える）の bra 側・ket 側の
  最大値のどちらかが ln precision 未満か、両者の和が ln precision を超えなければ、
  `compute` はすべて null のポインタを返す（`results()[0] == nullptr`。呼び出し側は 0 として扱う）。
  `compute2` に `ShellPair` を渡せば、その推定値を使う。libint2 の既定と同じく、`Original` は広がった
  関数どうしの無視できない積分を落とすことがある（既定の precision で 3×10⁻¹³ の (ab|ab) が落ちる例を確認）。
  `ScreeningMethod::Conservative` か `set_precision(0)` で避けられる。四重項の中では
  |c_a c_b| e^{−μ|AB|²} < precision の原始関数対を省く。一電子積分はスクリーニングしない。
* **一般二体演算子の速度**：`coulomb`・距離減衰 Coulomb 以外の二体演算子も、PH+MD 生成カーネルの対象範囲（s/p/d は L ≤ 8、f 殻は L ≤ 7、raised/lowered 微分ペアは L ≤ 8）では
  核ごとのコア積分を差し替えて 1 パスで計算し（湯川・Slater は無除算射影 BVP 消去と 4 レーン AVX2 SIMD を適用）、
  それを超える高角運動量や `max_am()` を超えるフィッティング殻では一般の McMurchie–Davidson 経路
  （`src/engine/md_general.cpp`）を使う。水分子 `cc-pVDZ`〜`cc-pVTZ` では通常積分で libint2 2.14.1 の
  **0.26〜1.10 倍**（湯川・Slater は **0.26〜0.48 倍**）、一次微分で **0.68〜1.89 倍**の時間で計算できる（「[性能](#性能)」）。
* libint2 2.13.1 は `delcgtg2` の `Engine` をパラメータなしで作るとコンストラクタで `std::bad_any_cast` を
  投げる。libaoint は既定値（項のないジェミナル、積分はすべて 0）で作る。
* 演算子のパラメータは libint2 と同じく 1 つの枠に入り、`set_params` のたびに入れ替わる。演算子が使えない型の
  値が入っていると `std::bad_any_cast` から派生した `Engine::bad_params` を投げる（コンストラクタでは
  その場で、`set_params` の後では次の `compute` で）。libint2 より緩い点が 3 つある：数値はどの算術型でも
  ω として受け付ける、`set(Operator)` は枠の中身（点電荷を含む）を消さない、パラメータを取らない演算子の
  コンストラクタに渡したパラメータは無視する。
* 点電荷を持つ演算子（`nuclear` 系・`opVop`）の二次微分のうち、異なる 2 つの電荷の座標についてのシェルセットは恒等的に 0 で、
  そのポインタはすべて共通の 1 つのゼロ配列を指す。
* `opVop` の 1 次・2 次幾何微分も対応（最大角運動量は 0/1/2 次で l ≤ 5 / 4 / 3）。
* 原子別の有限ガウス核電荷モデル（`GaussianCharge` / `make_gaussian_charges` / `gaussian_nuclear_exponent_from_rms_radius`）を `nuclear` 系・`opVop`（0〜2 次微分）で利用可能。
* 一電子積分の微分と、成分が複数ある演算子の微分の並びは、手元の libint2 2.13.1 が一電子積分の微分を
  持たない（`LIBINT2_DERIV_ONEBODY_ORDER 0`）ため libint2 とは照合していない（有限差分、4 倍精度参照実装、および `qcint 6.2.0` と照合検証）。
* 一般縮約シェル（`contr.size() > 1`）は不可（`BasisSet` は libint2 と同じく 1 縮約ずつに分割する）。
* `max_nprim` による上限はなく、値は互換性のためだけに保持する。
* 独自拡張：`BasisContext` / `Workspace` / `Evaluator`（`<libaoint/context.h>`、`<libaoint/evaluator.h>`、添字駆動・呼び出し側バッファ・行列一括評価・原子単位／軸マスク微分）、
  `SchwarzBounds` / `Deriv1Screener` / `Deriv2Screener`（`<libaoint/schwarz.h>`、全定符号二体演算子と 4c/3c/2c DF の d0〜d2 厳密 Cauchy–Schwarz 上界、および $O(N_{\mathrm{sh}}^2)$ メモリの `Bilinear + BOUND` 1 次微分スクリーナ・2 次微分スクリーナ）、
  `GridPotentialEngine`（`<libaoint/grid_potential.h>`、任意グリッド点静電ポテンシャル d0〜d2）、
  `ThreeCenterOverlapEngine`（`<libaoint/overlap_3c.h>`、3 中心 1 電子重なり d0〜d2）、
  C99 互換 C ABI（`<libaoint/c_api.h>`）、`GaussianCharge` / `make_gaussian_charges`、
  `Engine::omega()`・`point_charges()`・`charge_zetas()`、`BasisSet::name()`・引数なしの
  `shell2atom()`・`atom2shell()`・`data_path()`、環境変数 `LIBAOINT_DATA_PATH`、g94 で係数が 2 列ある
  `L` 殻を SP 殻として読むこと（1 列なら Gaussian の規約どおり l = 9）、基底名の `*` をファイル名では
  `s` と書けること。

## libint2 互換シム

`include/libaoint/compat` をインクルードパスの先頭に加えると、libint2 2.13.1 の C++ インターフェース向けの
コードをそのままコンパイルできます。`namespace libint2` は `using namespace ::libaoint;` により `::libaoint` を取り込み、
libint2 固有の互換ヘルパも提供します。CMake では
`libaoint::libaoint` の代わりに `libaoint::libint2_compat` をリンクすれば、このインクルードパスが付きます。

* **ヘッダ** — `<libint2.hpp>` のほか、個別の `<libint2/engine.h>`、`shell.h`、`basis.h`、`atom.h`、
  `braket.h`、`solidharmonics.h`、`initialize.h`、`cxxapi.h`、`config.h`、`cgshell_ordering.h`、
  `shgshell_ordering.h`、`chemistry/elements.h`、`util/any.h`、`util/configuration.h`、
  `deriv_map.h`、`tensor.h` など。
* **マクロ** — `LIBINT_VERSION`（"2.13.1"：シムが従うインターフェースの版）、`LIBINT_MAX_AM`、
  `LIBINT2_MAX_AM_eri`・`_eri1`・`_eri2`（`_3eri`、`_2eri`、`_overlap`、`_opVop` なども同様）、
  `LIBINT2_MAX_DERIV_ORDER`、`LIBINT2_DERIV_ERI_ORDER` などは libaoint の対応範囲（l ≤ 6 / 5 / 4、
  フィッティング側 l ≤ 7 / 6 / 5（`LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri`）、微分は二次まで）を表す。
  `FOR_CART`、`INT_CARTINDEX`、`FOR_SOLIDHARM` なども使える。
  シムでコンパイルされていることは `LIBAOINT_LIBINT2_COMPAT` で判別できる。
* **実行時の問い合わせ** — `libint2::supports("eri_hhhh_d1")`、`configuration_accessor()`、
  `libint_version()`。
* **そのほか** — 球面調和変換（`solidharmonics::`、l ≤ 8）、`math::fac` などの表、
  `chemistry::get_element_info()`、`constants::codata_2022`、周期系の `read_dotxyz_pbc` など。
  `Tensor` の `operator()` と添字つきの `data()` は const でも使える（libint2 の `operator()` は非 const、
  const の `data(index...)` は添字を無視する）。

対応していないもの：

* 積分計算以外の周辺ユーティリティ（`diis.h`、`soad_fock.h`、`dfbs_generator.h`、`lcao/molden.h`、
  `lcao/1body.h`、`pivoted_cholesky.h`、`chemistry/sto3g_atomic_density.h`、`util/timer.h`、および
  独立した `boys.h`／Slater フィット API）。libaoint は分子積分ライブラリ本体に専念し、Eigen 依存を持たない。
* `<libint2.h>` の C API（`Libint_t`、`libint2_build_*`。シムの `libint2.h` はマクロだけを定義する）と、
  それに基づく Fortran・Python インターフェース。生成コードの中間量（`PA_x`、`oo2z` など）を利用側が
  原始関数ごとに詰める低水準の層で、libaoint の計算方式とは別物になる（代わりに C99 互換の `<libaoint/c_api.h>` を提供）。
* libint2 の低水準の G12 クラス（ジェミナル積分とその交換子）。そのマクロ（`LIBINT_INCLUDE_G12`、
  `LIBINT2_SUPPORT_G12` など）は、libint2 が未対応のビルドでそうするのと同じく未定義にしてある。
  `Engine` のジェミナル演算子（`cgtg` など）はこれに依存しない。
* コアの型は `::libaoint` に定義され `namespace libint2` へ `using namespace ::libaoint;` で取り込んでいるため、
  利用側での `namespace libint2 { class Engine; }` のような前方宣言は取り込まれた型と衝突します
  （ヘッダをインクルードしてください）。一方で `namespace libint2` を再オープンして独自の補助型を定義することは可能です。

この範囲は `tests/test_libint2_api.cpp` で固定しています。libint2 の API だけで書いた 1 つのソースを、
シムと（インストールされていれば）実物の libint2 の両方に対してビルドして実行するので、期待値はすべて
libint2 の実際の振る舞いです。シムが対応していない項目は実物側でだけコンパイルされ、シム側の実行結果の
末尾に一覧で出力されます。

## 計算方法

* **通常 ERI** — 四重項の角運動量とスクリーニング後の実効プリミティブ対数 `(K_bra, K_ket)` に対する線形費用包絡線モデル
  （回転の固定費 vs プリミティブ対あたりの限界費用）により計算経路を選ぶ。
  s/p/d の全型（L ≤ 8）と f 殻（L ≤ 7）は 4 レーン AVX2（`__m256d`）PH+MD 生成カーネル（Brayton–McMullen 多段矩形被覆 CSE、
  TSP + 動的計画法によるレジスタ親和ブロック分割、および大型縮約殻 `n_ket ≥ 4` 向けの 4-ket SIMD 二部テンソルネットワーク縮約）で計算する。
  さらに PH 座標系の縮退方位角を `ik` へ整列させた上で `PQy == 0`（3 中心 DF の全四重項、平面分子の全四重項、および一般 3 次元分子でも
  1〜3 原子上に乗る約 6 割の四重項で成立）の鏡映対称性（$C_s$ パリティ選択則）により出力成分と Stage-2 項数を半減する特化カーネルへ自動分岐する。
  PH+MD（l ≤ 3）の逆回転・規格化・球面調和変換はシェル軸ごとの 1 パス融合行列（`axis_transform.cpp`）で実行し、高角運動量（f, g, h, i）の球面調和出力 PH-direct CYL Rys では、疎方位角射影と Pinchon–Hoggan $SO(3)$ Wigner-$D$ 回転（`wigner_so3.cpp`）を
  `(2l+1)⁴` 空間で直接実行し、非縮約の `(gg|gg)` などでも円筒対称性の利得を引き出す。それ以外はハイブリッド 4-ket / 4-root SIMD の
  global-frame Direct Rys 求積を使う。2 中心 DF（`xs_xs`）は球面調和関数の調和性
  （∇²S_lm = 0）を利用した単中心 Hermite MD 評価器で直接計算する。
  Rys の根と重みは N = 1..13 の Chebyshev 補間表（N = 1..9 は定数展開）と Hermite 漸近式で求める。
  原始関数対データ（PH+MD 用・Rys 用）は、全単射の事前ハッシュ `Shell` UID（in-place 書き換え検知つき）と 8-way AVX2 GDSF
  （Greedy-Dual-Size-Frequency）スラブ再利用キャッシュによりスレッドごとに高速再利用する。
* **一次微分** — PH+MD 対象外の非縮約・小縮約四重項は、l+1 拡張 1 次元テーブルから全中心の勾配を 1 回の Rys 根評価で
  構築する 1 パス Direct Rys 微分で計算し、それ以外は shift-and-fold（∂g/∂A = 2α g(l+1) − l g(l−1) により
  raised / lowered の通常 ERI を計算して x, y, z に fold）を使う。L_raised ≤ 8 の全型・全微分スロットを網羅する
  対称性重複排除済み raised/lowered 同時計算カーネル（一般配置 60 種 + `PQy == 0` 共面特化 60 種、各 16 分割）により、
  Boys 関数と相手側対の計算を 1 パスで共有する（二次微分の 2 回目のずらしでも使う）。2 中心 DF の一次・二次微分は
  R_tuv の添字シフトのみで 1 パス計算する。
* **二次微分** — 非縮約・小縮約の高角運動量四重項では l+2 拡張 1 次元テーブルからの 1 パス Direct Rys 二次微分を使い、
  それ以外は shift-and-fold を 2 回適用する。中心対 (X, Y) ごとに (raised|lowered)×(raised|lowered)
  の四重項を 1 回ずつ計算し 9（同一中心は 6）成分に fold。同一中心の raised→lowered と
  lowered→raised は同じシェルになるので共有する。
* 一次・二次微分とも、libint2 と同様に並進不変性（∂/∂D = −∂/∂A − ∂/∂B − ∂/∂C）を使うが、単に `l` が最大の中心ではなく、
  角運動量・プリミティブ縮約数・Direct Rys 拡張軸サイズ・同時計算ペアカーネルの有無から見積もった機会費用（評価コスト）が最大の中心を省き、
  球面調和出力空間で他の中心から求める。
* 原始関数対のスクリーニングは libint2 と同じく `precision` 基準（係数を見ない固定閾値
  μ|AB|² > 30 では、高角運動量の締まった原始関数で最大 ~1e-10 の誤差が出るため）。
* **距離減衰 Coulomb とそのほかの二体演算子** — `erf_coulomb`・`erfc_coulomb`・`erfx_coulomb` は PH+MD 生成カーネル
  および Direct Rys 内で 1/r₁₂ 項と erf(ωr₁₂)/r₁₂ 項を 1 パスで同時評価する。ジェミナル・湯川・Slater・δ・r₁₂ などの
  二体演算子も PH+MD 対象範囲（s/p/d は L ≤ 8、f 殻は L ≤ 7）では PH+MD 生成カーネル（`PQy == 0` 特化を含む）のコア積分を G_n(ρ, T) に差し替えて計算する。
  特に湯川・Slater のコア積分 G_m(T, U) は同次射影座標によるループ内無除算の後退消去と 4 レーン AVX2 SIMD により高速評価し、
  対象範囲外や max_am() を超えるフィッティング殻では一般の McMurchie–Davidson 経路（`src/engine/md_general.cpp`）を使う。
* **一電子積分** — McMurchie–Davidson 法。重なりと運動エネルギーは一次元の重なり積分の漸化式から、
  多極子は同じ一次元積分の原点まわりのモーメントから、点電荷のポテンシャル（erf 減衰を含む）は
  Hermite 展開係数と Hermite Coulomb 積分 R_tuv（4 レーン AVX2 Boys 関数）から計算する。点電荷は SIMD の
  レーンに 1 個ずつ載せて 4 個ずつ処理し、通常積分では R_tuv を全電荷について足してから縮約する。
  核引力の一次・二次微分では次数 l_a + l_b + d までの R^{(c)}_tuv を 4 電荷バッチあたり 1 回だけ構築し、
  添字シフトで全電荷微分・シェル微分へ 1 パス縮約した上で並進不変性により復元する。

### 参考文献・実装の根拠

PH+MD 生成カーネルと座標回転は、公開論文の数式・幾何学的定義に基づく独自実装です（K. Ishimura, S. Nagase, *Theor. Chem. Acc.* **120**, 185–189 (2008), [DOI: 10.1007/s00214-007-0295-5](https://doi.org/10.1007/s00214-007-0295-5)；L. E. McMurchie, E. R. Davidson, *J. Comput. Phys.* **26**, 218–231 (1978)；J. A. Pople, W. J. Hehre, *J. Comput. Phys.* **27**, 161–168 (1978)）。Direct Rys 求積と根・重みの補間表は Dupuis–Rys–King（*J. Chem. Phys.* **65**, 111 (1976)；*J. Comput. Chem.* **4**, 154 (1983)）および Obara–Saika（*J. Chem. Phys.* **84**, 3963 (1986)）、実球面調和空間での $SO(3)$ Wigner-$D$ 回転は Pinchon–Hoggan（*J. Phys. A: Math. Theor.* **40**, 1597 (2007)）に基づきます。

## 解説ドキュメント

[`docs/index.html`](docs/index.html) に利用ガイド・演算子別リファレンス・アルゴリズム解説・精度検証報告書があります（日本語・ブラウザで直接閲覧可能）。

* **入門・組み込みガイド**：[重なり積分の計算](docs/overlap.html)、[基底関数データの作成と渡し方](docs/guide/basis-data.html)、[BasisContext と Evaluator / Workspace](docs/guide/basis-context.html)、[行列・テンソルの一括計算](docs/guide/matrices.html)、[勾配・Hessian への足し込み](docs/guide/gradient-hessian.html)
* **二電子積分・理論解説**：[電子反発積分（Coulomb・交換行列とアルゴリズム概要）](docs/eri/jk.html)、[McMurchie–Davidson 法による分子積分と微分](docs/mcmurchie-davidson.html)、[PH+MD 法による二電子積分とコード生成](docs/phmd.html)、[Pople–Hehre 回転の軸対称性による独立成分削減](docs/cylindrical-symmetry.html)、[漸化式の生成時展開と多段 CSE コード生成](docs/phmd-codegen.html)、[Gauss–Rys 求積法による二電子積分と微分](docs/gauss-rys.html)、[Rys 多項式の根と重みの算出（154 区間 Chebyshev 数表）](docs/rys-quadrature.html)、[二電子積分の経路選択と 28×28 ディスパッチ表](docs/eri-dispatch.html)、[二電子積分の 1 次・2 次微分：shift-and-fold と 1 パス微分](docs/eri-derivatives.html)、[Cauchy–Schwarz 上界による積分と微分の厳密スクリーニング](docs/schwarz-screening.html)
* **微分・用途・精度検証**：[計算できる微分](docs/derivatives.html)、[積分と微分の用途](docs/uses.html)、[4 倍精度参照値による計算精度の検証](docs/accuracy.html)

## 生成コードの再生成

`src/engine/generated/` のカーネル、Boys 関数表、Yukawa 係数表、Rys 係数表は [`tools/`](tools/README.md) の
生成器で作られています。

```bash
python3 tools/regenerate.py --check   # 同梱のファイルが生成器の出力と一致するか確認
python3 tools/regenerate.py           # PH+MD カーネル・Boys 表・Yukawa 表を再生成
python3 tools/regenerate.py --rys     # Rys 係数表も再生成（4 倍精度、約 10 分）
```

Python 3（sympy・mpmath）と、Rys 係数表には libquadmath を使える C++ コンパイラが必要です。

## ビルド

必要なもの：C++20 コンパイラ（GCC 16.2 と Clang 23.1 で確認）、CMake 3.20 以降。ライブラリ本体・テストとも外部ライブラリは
不要です（Eigen 等への依存はありません）。
x86-64（AVX2）で検証しています。`LIBAOINT_NATIVE=OFF`（AVX を使わない経路）はコンパイルのみ確認しています。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build -LE long       # 長いテスト(reference_full)を除いて実行
cmake --install build --prefix /path/to/prefix
```

生成カーネルが大きいため、ライブラリのビルドには数分かかります（16 並列で約 7 分）。

| CMake オプション | 既定 | 内容 |
|---|---|---|
| `LIBAOINT_NATIVE` | ON | `-march=native` で最適化（配布用バイナリでは OFF に） |
| `LIBAOINT_BUILD_TESTS` | ON | テストをビルド |
| `LIBAOINT_BUILD_EXAMPLES` | ON | 例をビルド |
| `LIBAOINT_BUILD_BENCHMARKS` | OFF | libint2 との速度比較（libint2 が必要） |
| `LIBAOINT_DATADIR` | 自動 | 基底ライブラリ（.g94）の既定ディレクトリ。空ならインストール済み libint2 のものを探す |
| `BUILD_SHARED_LIBS` | OFF | 共有ライブラリとしてビルド |

基底ライブラリの場所は実行時に `LIBAOINT_DATA_PATH`、次に `LIBINT_DATA_PATH` 環境変数で上書きできます
（libint2 と同じく、`<dir>/basis` があればその中の、無ければ `<dir>` 直下の `<name>.g94` を読む。
どちらのディレクトリも無ければ `std::system_error`）。
libaoint 本体は基底関数データ一式を同梱していないため、libint2 未導入の環境では
`python3 tools/fetch_basis.py --preset standard`（要 `pip install basis_set_exchange`）で定番の `.g94` ファイルを
生成するか、Basis Set Exchange から取得して `LIBAOINT_DATA_PATH` で指定してください
（詳細は [`docs/guide/basis-data.html`](docs/guide/basis-data.html)）。

他の CMake プロジェクトからは：

```cmake
find_package(libaoint REQUIRED)
target_link_libraries(myapp PRIVATE libaoint::libaoint)
# libint2 向けに書かれたコード（#include <libint2.hpp>）をそのままビルドする場合
target_link_libraries(legacy PRIVATE libaoint::libint2_compat)
```

## テストと精度

| テスト | 内容 |
|---|---|
| `test_api` | API の振る舞い（シェルセット数、例外、prescale、erf/erfc、単位シェル、一電子演算子と点電荷、g94 読み込み、マルチスレッド、対データキャッシュの安全性、独自拡張と libint2 より緩い点、スクリーニング、一般経路の核が 1/r₁₂ や δ(r₁₂) になる極限での最適化カーネルとの一致、周辺ユーティリティで libint2 と意図的に違う点等） |
| `test_libint2_api` | libint2 API の適合テスト。libint2 の API だけで書いた 1 つのソースを互換シムに対してビルドする（ctest 名 `libint2_api`）。libint2 が見つかれば同じソースを実物に対してもビルドし（`test_libint2_api_reference`）、期待値が libint2 の振る舞いであることを確かめる。マクロ、`Operator`・`BraKet` の値、`Shell`・`ShellPair`・`BasisSet`・`Atom`、`Engine` の設定・パラメータ・例外、s 関数の閉じた式による積分値と微分の並び、球面調和変換、`Tensor`・`DerivMapGenerator` を検証 |
| `test_c_api` | C99 互換 C ABI（`<libaoint/c_api.h>`：`Engine`、`BasisContext`、`Workspace`、`Evaluator`、`SchwarzBounds`、`Deriv1Screener` 等）を `-std=c99 -Wall -Wextra -Werror` で検証 |
| `test_evaluator` | `BasisContext`・`Workspace`・`Evaluator` の添字駆動 1 体／4c・3c・2c DF 評価、`compute_matrix`、`compute1_compact`、原子単位・軸マスク 1 次／2 次微分、およびマルチスレッド共有 `const Evaluator` を `-std=c++17 -Wall -Wextra -Werror` で検証 |
| `test_schwarz` | `SchwarzBounds` の折り返し対角自己積分（$E_{ij}, D^a_{ij,u}, D^b_{ij,u}, G_{i,u}$・$l=5$ を含む）と全定符号二体演算子・4c/3c/2c DF 上界、拡散関数ケース、全 15 原子配置クラス、`Deriv1Screener`（`Bilinear` / `Class`）および `BOUND` 原子群スクリーニング（`skipped_group` 累積誤差ガードを含む）の見逃しゼロ保証と 2 電子 RHF 勾配精度を検証 |
| `test_extensions` | `opVop` d1/d2、原子別ガウス核モデル、`GridPotentialEngine`、`ThreeCenterOverlapEngine` の有限差分・並進不変性・4 倍精度照合テスト |
| `test_rys_quadrature` | Rys 多項式の根・重みが、独立に計算した Boys 関数のモーメントを再現すること（全 N・全区間境界）。ctest 名は `rys_quadrature_moments` |
| `test_derivatives` | 一次・二次微分と有限差分の一致、並進不変性、置換対称性、`xs_xx`↔`xx_xs`。一般経路の演算子（ジェミナル、Slater・湯川、δ、r₁₂）とフィッティング殻 l = 7 の微分、r₁₂ の積分と微分をジェミナル積分の求積と比較。一電子積分は微分のある全演算子について点電荷の位置での微分も含めた有限差分、並進不変性、bra/ket の対称性、電荷についての加法性 |
| `test_reference` | 独立に実装した 4 倍精度（`__float128`）McMurchie–Davidson 参照値との比較（i 殻、h の一次微分、g の二次微分を含む。一電子積分も同じ範囲） |
| `test_vs_libint2` | 実物の libint2 と全要素比較（libint2 が見つかったときのみ）。全演算子、基底ライブラリの全ファイルの読み込み結果の比較を含む。4 中心 ERI で差が許容誤差を超えた要素は、4 倍精度参照値でどちらがずれているかを判定し、libaoint のずれだけを失敗とする（libquadmath があるとき） |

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
libaoint 9×10⁻¹⁵、libint2 9.6×10⁻¹² だった。opVop の差は値の大きい（10⁴ 程度の）要素でのもの。
上の要素数と差は、すべての比較が 1 つの乱数列を順に使うため、比較を追加すると後ろの行のサンプルが変わる。
一電子積分の微分は、このビルドの libint2 が持っていない（`LIBINT2_DERIV_ONEBODY_ORDER` = 0）ので
比較していない（下の参照値と有限差分で確認している）。

### libint2 2.14 との比較

既定より範囲を広げて生成した libint2 2.14.1（ERI は積分 l ≤ 6、一次微分 l ≤ 5、二次微分 l ≤ 4、
一電子積分の微分つき）に対しては、上の比較に加えて次も比較する（上の表の範囲の結果はほぼ同じ）。

| 比較 | 要素数 | 最大絶対差 | 参照値で判定した要素：libaoint / libint2 の最大誤差 |
|---|---:|---:|---|
| ERI（i 殻を含む四重項） | 1.5×10⁷ | 1.0×10⁻⁹ | 32 要素：2.7×10⁻¹¹ / 2.2×10⁻⁸ |
| ERI 一次微分（h 殻を含む四重項） | 4.5×10⁷ | 1.0×10⁻⁹ | 24 要素：7.6×10⁻¹² / 1.3×10⁻⁸ |
| ERI 二次微分（l ≤ 3、7 種の配置） | 5.7×10⁷ | 7.6×10⁻¹⁰ | なし |
| ERI 二次微分（g 殻を含む四重項、3 種の配置） | 1.6×10⁸ | 1.0×10⁻⁹ | 19 要素：8.2×10⁻¹² / 9.3×10⁻⁹ |
| 重なり・運動エネルギー・核引力の一次・二次微分（l ≤ 3） | 2.8×10⁵ | 8.2×10⁻¹¹ | — |

差が許容誤差（10⁻⁹ + 10⁻⁹ × |値|）を超えた要素は、4 倍精度参照値で各四重項の最大 8 要素を判定した。
判定した 75 要素のうち 74 要素で libint2 が参照値から許容誤差を超えてずれており（残る 1 要素は両方とも許容誤差内）、
libaoint の参照値に対する誤差は最大 2.7×10⁻¹¹ だった。最大絶対差の欄は許容誤差内に収まった要素の差。
この比較で、libaoint の Rys 経路が殻対の大きい方の角運動量を HRR で移していたために
(ip|hi) で 10⁻⁸、(hp|hf) の一次微分で 1.2×10⁻⁶ の誤差が出ていたことが見つかり、修正した。

### 4 倍精度参照値との比較（`test_reference`）

libaoint・libint2 とは独立に、`__float128` で McMurchie–Davidson 法と Gaussian の中心微分公式を
実装した参照値（`tests/reference_eri.hpp`、一電子積分は `tests/reference_1e.hpp`）と比べた最大絶対誤差。
既定の構成の libint2 では比較できない i 殻の ERI、h 殻の一次微分、二次微分、一電子積分の微分もここで確認している。
各シェルセットで調べる要素は、絶対値最大の要素とランダムな 4 要素。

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

### 精度検証の報告書（`accuracy_q128`）

実在の分子と基底関数（cc-pVDZ〜cc-pV6Z、aug-cc-pVQZ、def2-TZVP）からシェルの組を角運動量ごとに選び、
libaoint の値を上と同じ 4 倍精度参照値と比べた報告書を [`docs/accuracy.html`](docs/accuracy.html) にまとめている
（4 中心 ERI とその一次・二次微分、3 中心・2 中心、Coulomb 以外の 10 演算子、一電子積分。検証環境、コンパイルオプション、
参照値の計算方法、`Engine` の既定の精度設定で落とされる積分の大きさを含む）。他の積分ライブラリは使わない。
Coulomb 以外の核の 4 倍精度コア積分は `tests/reference_kernels.hpp` にある。

```bash
cmake --build build --target accuracy_q128      # -DLIBAOINT_BUILD_BENCHMARKS=ON、libquadmath が必要
./build/benchmarks/accuracy_q128 --out docs/accuracy/results.jsonl
python3 benchmarks/accuracy_report.py           # docs/accuracy.html を作り直す
```

報告書の 06 節は、高い角運動量で誤差が大きくなる原因の調査である（`benchmarks/accuracy_cause.cpp`）。
原因は Direct Rys 経路の水平移送（対の一方の中心から他方の中心へ角運動量を移す引き算）の桁落ちで、
同じ積分を一般 MD 経路で計算した値、Rys 求積の根と重みを 4 倍精度の値（`tests/reference_rys.hpp`）に
リンク時に差し替えた値（`benchmarks/accuracy_rys_override.cpp`）、対の中の順序を入れ替えた値を比べている。
要点は [`benchmarks/accuracy_cause.md`](benchmarks/accuracy_cause.md) にまとめてある。

```bash
cmake --build build --target accuracy_cause     # 静的ライブラリのビルドが必要
./build/benchmarks/accuracy_cause --out docs/accuracy/cause.jsonl
python3 benchmarks/accuracy_report.py
```


## 性能

詳細な精度・速度比較レポートは [`benchmarks/benchmark_report_schwarz.html`](benchmarks/benchmark_report_schwarz.html)（Cauchy–Schwarz スクリーニング組み込み `libaoint` vs `libint2 2.14.1` vs `qcint 6.2.0` の d0/d1/d2 3 ライブラリ比較）、[`benchmarks/benchmark_report.html`](benchmarks/benchmark_report.html)（対 `libint2 2.14.1` 全演算子比較）、[`benchmarks/benchmark_report_qcint.html`](benchmarks/benchmark_report_qcint.html)（対 `qcint 6.2.0` 全重複機能比較）、および [`benchmarks/benchmark_report.md`](benchmarks/benchmark_report.md) にまとめています。
`benchmarks/bench_vs_libint2`（`-DLIBAOINT_BUILD_BENCHMARKS=ON`）で、対称性ユニークな全シェル四重項
（s1 ≥ s2, s3 ≥ s4, (s1s2) ≥ (s3s4)）を 1 スレッドで計算した時間（precision = 10⁻¹⁵、球面調和関数基底、
AMD Ryzen 7 2700X・GCC 16.2・`-O3 -march=native`・**libint2 2.14.1** AVX2 ビルド）：

### 4 中心 Coulomb ERI（ベンゼン・水分子）

| 分子・基底 | 関数数 / 最大 l | 微分 0 (`libint2` / `libaoint`, 比) | 微分 1 (`libint2` / `libaoint`, 比) | 微分 2 (`libint2` / `libaoint`, 比) |
|---|---|---:|---:|---:|
| ベンゼン `cc-pVDZ` | 114 / l ≤ 2 | 2.132 / 0.984 s (**0.46**) | 6.035 / 5.532 s (**0.92**) | 29.368 / 27.557 s (**0.94**) |
| ベンゼン `cc-pVTZ` | 264 / l ≤ 3 | 14.109 / 12.380 s (**0.88**) | 88.982 / 93.315 s (1.05) | — |
| 水 `cc-pVDZ` | 24 / l ≤ 2 | 0.008 / 0.003 s (**0.33**) | 0.020 / 0.015 s (**0.75**) | 0.084 / 0.070 s (**0.83**) |
| 水 `cc-pVTZ` | 58 / l ≤ 3 | 0.045 / 0.033 s (**0.73**) | 0.256 / 0.253 s (**0.99**) | 1.639 / 1.488 s (**0.91**) |
| 水 `cc-pVQZ` | 115 / l ≤ 4 | 0.461 / 0.431 s (**0.93**) | 4.155 / 3.660 s (**0.88**) | 30.023 / 24.122 s (**0.80**) |
| 水 `cc-pV5Z` | 201 / l ≤ 5 | 5.178 / 4.003 s (**0.77**) | 54.346 / 39.896 s (**0.73**) | — |
| 水 `cc-pV6Z` | 322 / l ≤ 6 | 50.611 / 30.135 s (**0.60**) | — | — |

* 上表 16 条件のうち **15 条件で libint2 2.14.1 より高速**（**0.33〜0.99 倍**）、残るベンゼン `cc-pVTZ` 一次微分も **1.05 倍**と同等水準で動作する。
* s/p/d/f 基底（`cc-pVDZ`〜`cc-pVTZ`）では AVX2 PH+MD 生成カーネル（多段 CSE・TSP 分割・`PQy == 0` 鏡映パリティ特化）、事前ハッシュ `Shell` UID + GDSF キャッシュ、および `(K_bra, K_ket)` 比較優位ディスパッチにより、`cc-pVDZ` 通常積分で約 **2.2〜3.1 倍高速**、`cc-pVTZ` 通常積分でも **0.73〜0.88 倍**（1.14〜1.37 倍高速）を達成する。
* g/h/i 殻を含む高角運動量領域（`cc-pVQZ`〜`cc-pV6Z`）では、Pinchon–Hoggan $SO(3)$ Wigner-$D$ 回転と疎方位角射影を組み合わせた PH-direct CYL、ハイブリッド SIMD Direct Rys、および 1 パス Direct Rys 微分により **0.60〜0.93 倍（1.08〜1.68 倍高速）**と全域で libint2 2.14.1 を上回り、かつ 4 倍精度参照値に対する丸め誤差も 2〜3 桁小さい。
* ベンゼンの密度フィッティングは、`cc-pVDZ` + `cc-pVDZ-JKFIT` の 3 中心 ERI が 0/1/2 次微分で 1.03 / 1.88 / 1.86 倍、`cc-pVTZ` + `cc-pVTZ-JKFIT` では 2 中心 ERI が 1.55 / 1.35 / 1.03 倍、3 中心 ERI が 1.48 / 1.73 / 1.33 倍。

### そのほかの二体演算子

水分子の対称性ユニークな全シェル四重項を 1 スレッドで計算した時間の比（libaoint / libint2 2.14.1。
precision = 10⁻¹²、球面調和関数基底、erf/erfc は ω = 0.4、erfx_coulomb は (ω, λ, σ) = (0.4, 0.3, 0.8)、
ジェミナルは 3 項、ζ = 1.2、複数回平均）：

| 演算子 | cc-pVDZ 積分 | cc-pVDZ 一次微分 | cc-pVTZ 積分 | cc-pVTZ 一次微分 |
|---|---:|---:|---:|---:|
| coulomb（参考：生成カーネル） | **0.37** | **0.82** | **0.78** | 1.02 |
| erf_coulomb | **0.33** | **0.79** | **0.73** | 1.03 |
| erfc_coulomb | **0.31** | **0.83** | **0.76** | 1.13 |
| erfx_coulomb | **0.33** | **0.82** | **0.73** | 1.10 |
| cgtg | **0.83** | 1.50 | 1.07 | 1.42 |
| cgtg_x_coulomb | **0.74** | 1.73 | **0.91** | 1.44 |
| delcgtg2 | **0.96** | 1.89 | 1.10 | 1.47 |
| stg | **0.26** | **0.68** | **0.48** | 1.04 |
| stg_x_coulomb | **0.27** | **0.70** | **0.46** | 1.05 |
| delta | **0.73** | 1.28 | 1.02 | 1.11 |
| r12 | **0.74** | 1.39 | 1.06 | 1.41 |

* 距離減衰 Coulomb（`erf`・`erfc`・`erfx`）は PH+MD（`PQy == 0` 共面特化を含む）・Direct Rys の両経路で 1/r₁₂ と erf(ωr₁₂)/r₁₂ を 1 パス同時評価するため、`cc-pVDZ` 通常積分で **0.31〜0.33 倍**（3.0〜3.2 倍高速）・一次微分 **0.79〜0.83 倍**、`cc-pVTZ` 通常積分でも **0.73〜0.76 倍**と高速に動作する。
* Slater・湯川（`stg`・`stg_x_coulomb`）は無除算射影 BVP 消去と 4 レーン AVX2 SIMD コア積分により、通常積分で **0.26〜0.48 倍**（2.1〜3.8 倍高速）、`cc-pVDZ` 一次微分で **0.68〜0.70 倍**、`cc-pVTZ` 一次微分でも **1.04〜1.05 倍**を達成する。
* ジェミナル・δ・r₁₂ も L ≤ 8 で PH+MD 生成カーネル（一次微分は raised/lowered 同時計算カーネルを含む）を利用し、通常積分で **0.73〜1.10 倍**で動作する。

### 一電子積分

ベンゼンの全シェル対（s1 ≥ s2）の一電子積分を 1 スレッドで計算した時間
（核引力の点電荷は原子核 12 個、対 libint2 2.14.1）：

| 基底 | 演算子 | 微分 0 (`libint2` / `libaoint`, 比) | 微分 1 (`libint2` / `libaoint`, 比) | 微分 2 (`libint2` / `libaoint`, 比) |
|---|---|---:|---:|---:|
| cc-pVDZ | 重なり | 0.47 / 0.63 ms (1.33) | 0.64 / 1.08 ms (1.67) | 1.20 / 2.52 ms (2.10) |
| cc-pVDZ | 運動エネルギー | 0.55 / 0.95 ms (1.71) | 0.75 / 1.51 ms (2.02) | 1.15 / 3.54 ms (3.07) |
| cc-pVDZ | 核引力 | 7.42 / 3.49 ms (**0.47**) | 10.61 / 9.16 ms (**0.86**) | 30.42 / 31.60 ms (1.04) |
| cc-pVTZ | 重なり | 0.96 / 1.47 ms (1.52) | 1.80 / 3.21 ms (1.78) | 4.49 / 8.25 ms (1.84) |
| cc-pVTZ | 運動エネルギー | 1.14 / 2.06 ms (1.80) | 2.00 / 4.17 ms (2.09) | 4.12 / 10.31 ms (2.50) |
| cc-pVTZ | 核引力 | 13.35 / 7.85 ms (**0.59**) | 26.76 / 30.05 ms (1.12) | 154.56 / 130.48 ms (**0.84**) |

* 重なりと運動エネルギーは原始関数対ごとの固定費と API 層での規格化変換が大半を占め、絶対時間は数 ms と ERI に比べて無視できる大きさ。
* 核引力は点電荷 4 レーン AVX2 SIMD と 1 パス Hermite R^{(c)}_tuv 微分により、通常積分で **0.47〜0.59 倍**、
  `cc-pVDZ` 一次微分（**0.86 倍**）や `cc-pVTZ` 二次微分（**0.84 倍**）でも libint2 2.14.1 より速い。
* 核引力の微分は点電荷ごとのシェルセットを返すので（電荷 12 個で 1 シェル対あたり一次 42 個、
  二次 903 個。二次のうち実際に計算するのは 21 + 24 × 12 = 309 個で、残りは共通のゼロ配列）、
  時間は電荷の数にほぼ比例する。

## ディレクトリ構成

```
include/libaoint.hpp          公開ヘッダ（libint2.hpp 相当）
include/libaoint/*.h          Shell, BasisSet, Atom, Engine, BasisContext（context.h）, Evaluator / Workspace（evaluator.h）,
                              SchwarzBounds / Deriv1Screener / Deriv2Screener（schwarz.h）, ShellPair, Operator・BraKet（braket.h）,
                              GridPotentialEngine（grid_potential.h）, ThreeCenterOverlapEngine（overlap_3c.h）,
                              C99 C ABI（c_api.h）, initialize, config・configuration, 球面調和変換,
                              deriv_map, tensor
include/libaoint/chemistry/   元素情報（elements.h）
include/libaoint/compat/      libint2 互換シム（libint2.hpp・libint2/*.h、using namespace ::libaoint）
src/*.cpp                     公開 C++ / C99 API 層（規格化・並び・球面変換・微分の並べ替え・スクリーニング）
src/engine/                   積分エンジン（PH+MD, Direct Rys, Wigner-D, 一電子積分, 3c1e 重なり, 一般二体核, 2 中心 DF）
src/engine/generated/         生成カーネル・ディスパッチ表・Boys 表・Yukawa 表・Rys 係数表（tools/ で再生成）
tools/                        生成器（phmd_codegen/, Boys 表, Yukawa 表, Rys 係数表）・解説用スクリプト・単体テスト
docs/                         公式ホームページ（index.html）・利用ガイド・演算子別解説・理論解説・精度検証報告書
tests/                        テスト（4 倍精度参照実装 reference_eri.hpp・reference_1e.hpp・reference_kernels.hpp・reference_rys.hpp を含む）
examples/                     使用例
benchmarks/                   libint2・qcint との速度・精度比較（ベンチマーク報告書を含む）、
                              4 倍精度参照値による精度検証（accuracy_q128・accuracy_cause、報告書は docs/accuracy.html）
```

## ライセンス

Apache License 2.0（[LICENSE](LICENSE)、[NOTICE](NOTICE)）。
libint2（LGPL-3.0）のソースコードは含まず、公開インターフェースと出力規約を独自に再実装しています
（libint2 はテストでの比較にのみ任意で使用）。
