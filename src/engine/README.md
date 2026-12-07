# src/engine — 積分エンジン

gtoint の内部エンジンです。4 つのシェルの二電子積分（Coulomb 型と、ジェミナル・
Slater・湯川・δ・r₁₂ などの一般の核）と、2 つのシェルの一電子積分（重なり・運動エネルギー・
多極子・点電荷のポテンシャル・opVop）、およびそれらの原子核座標での一次・二次微分を
計算します。カーネル本体は内部規約（成分ごとに規格化した Cartesian）で計算しつつ、
回転戻し・規格化・実球面調和関数変換は `axis_transform.{hpp,cpp}` / `wigner_so3.{hpp,cpp}`
によって 1 パスに融合して `ShellAxisMode`（`uniform_cartesian` / `xl_cartesian` /
`pure_standard` / `pure_gaussian`）へ直接変換します。API 層（`src/engine.cpp`）は
シェル変換・スクリーニング・シェルセットの並べ替え・二電子積分での並進不変性による 1 中心分の復元を担います。
すべての記号は `gtoint::engine` 名前空間にあります。

## ファイル

| ファイル | 内容 |
|---|---|
| `eri_quartet.{hpp,cpp}` | 四重項ディスパッチャと shift-and-fold 一次・二次微分オーケストレータ。PH+MD と Rys の比較優位費用包絡線振り分け、raised/lowered 同時評価ドライバ、並進不変性で省略する中心の選択 `choose_derivative_dropped_center` |
| `simd.hpp` | 統一 4 レーン SIMD 型 `Vec4d`（x86 AVX/FMA・ARM64 NEON・スカラー自動フォールバック）、`hsum` / `hsum4` / 水平加算ヘルパ |
| `boys_eval.hpp` | スカラー・中間域厳密漸化式（40 ≤ T < 72）・4 レーン SIMD Boys 関数評価 |
| `math_tables.hpp` | 共通の `constexpr` 組合せ補助関数（`ncart`, `odd_double_factorial`, `standard_to_gaussian_row`, `cartesian_component_corrections` 宣言） |
| `ph_frame.hpp` | Pople–Hehre（PH）座標系回転（縮退方位角整列を含む）、共面判定、正準順序化、テンソル並べ替え |
| `pair_cache.{hpp,cpp}` | 事前ハッシュ `Shell` UID + 8-way AVX2 GDSF 原始関数対キャッシュ（PH+MD 用と Rys 用、アリーナ満杯時の安全な世代リセット対応） |
| `axis_transform.{hpp,cpp}` | 融合 4 軸回転戻し・規格化・Cartesian↔球面調和変換（二電子・一電子共有）とスレッド局所作業バッファ |
| `wigner_so3.{hpp,cpp}` | Pinchon–Hoggan 実 $SO(3)$ Wigner-$D$ 回転と疎方位角 CYL 射影 |
| `rys_direct.{hpp,cpp}` | Direct Rys バックエンド（Global Direct / PH-CYL Direct）、遅延初期化 2D 計画キャッシュ、1 パス SIMD 一次・二次微分 |
| `df_2center.{hpp,cpp}` | 2 中心 DF 積分（`BraKet::xs_xs`, deriv_order = 0..2）専用 1 パス McMurchie–Davidson Hermite 評価器 |
| `core_yukawa.cpp`, `generated/fast_yukawa_tables.inc` | 一般二体核のコア積分 G_n(ρ, T)（Boys、erf、Gaussian ジェミナル、δ、r₁₂、湯川、Slater）。単一スカラー・4 レーン `Vec4d` 実装、射影 BVP（T ≤ 30）＋ Thomas 三重対角 BVP（大 T／高次） |
| `md_general.{hpp,cpp}` | 一般経路：任意の二体核 g(r₁₂) の McMurchie–Davidson 四重項（l ≤ 8）および δ 核 1D 因子分解経路 |
| `md_eri.hpp`, `md_eri_helpers.cpp` | シェルの型（事前ハッシュ UID メタデータを含む）、Cartesian 成分の表、成分規格化係数 `cartesian_component_corrections` |
| `md_eri_simd.hpp` | 生成カーネルの共通型・`PhRotation::core` 経由の明示的コア積分パラメータ・TN-UV 用スレッド局所スクラッチ・単一／共面／ペア自動生成ディスパッチ `.inc` の取り込み |
| `generated/boys_grid_cheb_data.cpp` | Boys 関数の補間表（単一 TU、`tools/gen_chebyshev_boys_grid.py` で生成） |
| `generated/md_d_kern_ph_*.cpp`, `md_f_kern_ph_*.cpp`, `phmd_{single,coplanar}_dispatch.inc`, `generated_sources.cmake` | PH+MD 生成カーネル（s・p・d の全型と選抜 f 型、および `PQy == 0` 共面鏡映パリティ特化版）と自動生成ディスパッチ・CMake マニフェスト |
| `generated/md_d_kern_ph_pairs_*.cpp`, `md_d_kern_ph_pairs_coplanar_*.cpp`, `phmd_pair_dispatch.inc` | raised/lowered 同時計算カーネル 60 種（一般配置 + `PQy == 0` 共面特化、各 16 分割） |
| `rys_eri.{hpp,cpp}` | Rys 求積による ERI（Rys+HRR・1 パス RSH 対応・不要 HGP 段スキップ・低 l 用テンプレート） |
| `rys_quad.{hpp,cpp}`, `rys_cheb_coeffs.hpp`, `generated/rys_cheb_coeffs.cpp` | Rys 多項式の根と重み（N = 1..13 テンプレート特化 Chebyshev 補間表と Hermite 漸近式） |
| `derivative_shift.{hpp,cpp}` | 微分用にずらしたシェル（$x^l$ 規格化規約）の生成と成分対応表・係数 |
| `md_1e.{hpp,cpp}` | 一電子積分のカーネル（McMurchie–Davidson）：重なり、運動エネルギー、Cartesian 多極子、点電荷の（erf 減衰つきの）ポテンシャルおよび 1 パス一次・二次微分 |
| `one_electron.{hpp,cpp}` | 一電子積分のシェル対ドライバ：積分と、shift-and-fold／1 パスによる一次・二次微分（点電荷の位置での微分を含む）、opVop |

`generated/` のファイルはすべて `tools/` の生成器で作ったもので、
`python3 tools/regenerate.py` で再生成できます（[`tools/README.md`](../../tools/README.md)）。

## 設計上の要点

* **環境変数を読まない**：振り分けの経験則はすべてコンパイル時に固定している。
* **原始関数対のスクリーニング**：係数を見ない固定閾値（μ|AB|² > 30 など）は、高角運動量の
  締まった原始関数で最大 1e-10 程度の絶対誤差を生む。そこで libint2 と同じく、Engine の
  `precision` に基づく判定 |c_a c_b| exp(−μ|AB|²) < precision で対を捨てる。
  四重項全体を捨てる判定（bra 対と ket 対の推定値の和が ln precision に届かなければ結果は null）は
  API 層（`src/engine.cpp`）で libint2 の定義どおりに行う。
* **単位殻**（3・2 中心積分用の指数 0 の s 関数）を扱えるよう、指数 0 の原始関数の規格化定数を 1 とする。
* **PH+MD と Rys の振り分け**：角運動量だけでなく、スクリーニング後の実効プリミティブ対数 `(K_bra, K_ket)` と共面性に対する線形費用包絡線（回転固定費 vs プリミティブ対限界費用）で比較優位な経路を選ぶ（基礎となる型ごとの経路は [`docs/html/eri_dispatch_matrix.html`](../../docs/html/eri_dispatch_matrix.html)）。球面調和出力の高角運動量殻（f〜i）では Pinchon–Hoggan $SO(3)$ Wigner-$D$ 回転と疎方位角射影を組み合わせた PH-direct CYL も利用する。
* **微分**：一次・二次微分のドライバは、四重項の全中心・全軸を一度に求める。ずらした殻は軸に
  依存しないので、ずらした通常 ERI は 1 回だけ計算して x・y・z へ fold する。同一中心の二次微分では
  raised→lowered と lowered→raised の四重項を共有する。fold の成分対応表と係数は (l, 軸) だけで
  決まるので一度だけ作ってキャッシュし、ずらした殻（$x^l$ 規格化係数を変換、l ± 1）は四重項ごとに 1 回だけ作る。
* **原始関数対データのキャッシュ**：libint2 型の `Engine` はシェル番号を受け取らないので、
  `to_engine_shell` 時に全フィールドから一意な事前ハッシュ `Shell` UID を付与（in-place 書き換えも検知）し、
  8-way セットアソシアティブ AVX2 タグ探索と GDSF（Greedy-Dual-Size-Frequency）スラブ再利用置換を備えた
  スレッド局所キャッシュ（PH+MD 用と Rys 用）で高速参照する。
* **raised/lowered 同時計算カーネル**：同じ中心の raised と lowered の四重項が同じ正準順序・PH 座標系を
  共有し、`L_raised ≤ 8` の対称性重複排除済み生成カーネル（一般配置 60 種 + `PQy == 0` 共面特化 60 種）が
  あるとき、2 つを 1 パスで計算する（Boys 関数と相手側対の計算を共有）。一次微分と、二次微分の 2 回目の
  ずらし（X≠Y と同一中心）の両方で使う。カーネルは 2 つの原始関数対の並びが同一であることを要求するので、
  この場合だけスクリーニングを raised・lowered の両方の大きさの最大値で判定する。
* **並進不変性**で 1 中心分を省く処理（角運動量・縮約プリミティブ数・Direct Rys 拡張軸サイズ・ペアカーネル有無から見積もった機会費用が最大の中心を省き、他の中心の和の符号反転で埋める）は
  API 層（`src/engine.cpp`）で行う。ここのドライバは `center_mask` で指定された中心だけを計算する。

## 一電子積分

* **カーネル**（`md_1e.cpp`）：原始関数対ごとに、重なりと運動エネルギーは一次元の重なり積分
  s[i][j] = E^{ij}_0 の 2 添字漸化式から、点電荷の引力は Hermite 展開係数 E^{ij}_t と
  Hermite Coulomb 積分 R_tuv（Boys 関数からの漸化式）から求める。スクリーニングはしない。
* **点電荷は SIMD のレーンに 1 個ずつ**載せる。R_tuv の漸化式の形は電荷によらないので、
  4 個の電荷を 1 回の漸化式で処理できる。積分そのもの（微分次数 0）では R_tuv を全電荷について
  足してから基底関数と縮約するので、縮約は電荷の数によらず 1 回で済む。一次・二次微分は
  `compute_nuclear_deriv{1,2}_1pass` が 1 回の Boys + Hermite $R$ 評価を共有しつつ 1 パスで計算する。
* **Boys 関数**は二電子積分と同じ補間表を使う。表の外（T ≥ 40）で使う漸近式は e^{−T} に比例する項を
  落としており、一電子積分で必要な次数（m ≤ 12）ではこの項が T ≈ 66 まで倍精度に効く
  （T = 40、m = 12 で相対 10⁻⁷）ので、40 ≤ T < 72 では e^{−T} を含む上向き漸化式を使う。
* **微分**（`one_electron.cpp`）は重なり・運動エネルギー・多極子について二電子積分と同じ shift-and-fold。
  ずらしたシェル（`make_derivative_shifted_shell` で $x^l$ 規格化係数を変換）の積分を軸によらず 1 回ずつ計算し、
  成分対応表で fold する。
  対応表（一次と、2 回のずらしを合成した二次）は (l, 軸) だけで決まるので最初に 1 回だけ作る。
  * 重なり・運動エネルギー：並進不変性（∂/∂B = −∂/∂A）により、l の小さい方の中心だけを微分する
    （一次で 2 回、二次で 3 回のカーネル呼び出し）。
  * 点電荷の引力：シェル中心 A・B の微分は両方とも計算し、電荷 c の位置での微分は、その電荷の寄与
    V_c についての並進不変性 ∂V_c/∂C = −(∂/∂A + ∂/∂B)V_c から求める（libint2 と同じ）。
    二次微分では AA・BB・AB の各ブロックを電荷ごとに作り、AC = −(AA + AB)、CC = AA + AB + BA + BB
    とする。異なる 2 つの電荷についての二次微分は恒等的に 0 なので保持しない。
    遠方の電荷では CC が AA 等に比べて小さくなり、和で桁落ちする（絶対誤差は AA 等の 10⁻¹³ 程度のまま）。
* 出力のシェルセットの並び（`one_electron.hpp`）は、一次微分までは libint2 と同じ
  （A, B, 電荷 0, 電荷 1, … の順に各 3 成分）。二次微分は (A, B) の 21 個に電荷ごとの 24 個が続く形で、
  libint2 の上三角の並びへの対応付けは API 層が行う。

対象外：opVop の微分、RI／DF の行列演算、SP まとめ殻、Fock／密度行列との縮約（SOAD の Fock 行列は
`include/gtoint/soad_fock.h` が Engine を使って組む）。
